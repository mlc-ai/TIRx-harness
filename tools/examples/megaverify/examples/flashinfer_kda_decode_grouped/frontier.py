# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's grouped-CTA recurrent-KDA decode (decode T=1 and verify T>1)."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.kda import recurrent_kda_decode_grouped as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts"}
_RACE = {"racecheck": "error"}  # Racecheck on the original: a padding row's load of slot 0 (the repair)


def dec(label, **kw):
    """A decode config whose committed pool has exactly the rows' slots."""
    config = original._dec(label, **kw)
    config["pool_size"] = config["num_seqs"]
    return config


def ver(label, **kw):
    return original._case(label, **kw)


_SMALL_CASES = (
    # Decode (T = 1, 128 threads): 4 rows, the benchmark row at its real shape.
    dec("dec_hv16_b4", num_seqs=4),
    # Padding rows (3 of 7): no state load since the repair, output zeroed.
    {**dec("dec_hv16_b7_padded", num_seqs=7, padded_slots=3), "expected_verdicts": _RACE},
    # A zero-length row: its token position is the next row's; it zeroes no output.
    dec("dec_hv16_b6_empty", num_seqs=6, empty_rows=1),
    # Three orphan tokens past cu[N], zeroed by the CTAs with n == 0, vz == 0.
    dec("dec_hv16_b4_orphan", num_seqs=4, orphan_tokens=3),
    # Verify (T = 8, 64 threads): every token's state written to its scratch slot; the benchmark's per-CTA work.
    ver("ver_t8_hv16_b4", num_seqs=4),
    {**ver("ver_t8_hv16_b4_padded", num_seqs=4, padded_slots=2), "expected_verdicts": _RACE},
)
_CHECKER_CASES = _SMALL_CASES
# The benchmark at its real shape: verify T = 8 on the largest grid (128 rows, 8192 CTAs); the decode rows are small
# (dec_hv16_b4 is one).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] == "ver_t8_hv16_b128"
)


def _cost(label, *, series, size, **kwargs):
    return {**ver(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(_cost(f"cost_ver_b{b}", series="sequences", size=b, num_seqs=b) for b in (4, 16, 64))

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def _params(config):
    """A case's parameters as the GPU varies them (not the seed or the pool length)."""
    return {key: value for key, value in _config(config).items() if key not in ("seed", "pool_size")}


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = tuple(
    {**config, "label": "gpu_" + config["label"]}
    for config in covering(
        original.CONFIGS,
        pairs=("mode", "num_tokens", "lower_bound", "num_value_heads", "padded_slots"),
        covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
        view=_params,
    )
)


_FAULTS = {
    # The original: every row loads its (clamped) slot0 tile.
    "restore_padding_load": Fault(
        '            state_rows = txl.local_scalar("uint64", init=txl.cast(raw0 >= 0, "uint64"))\n',
        '            state_rows = txl.local_scalar("uint64", init=txl.uint64(1))\n',
        {"dec_hv16_b7_padded": {"verdict": "error"},
         "ver_t8_hv16_b4_padded": {"verdict": "error"}}),
    # The CTA barrier between phase A's shared staging and phase B's reads (two thread mappings).
    "no_phase_barrier": Fault(
        "            txl.cuda.cta_sync()\n",
        "",
        {"dec_hv16_b4": {"verdict": "error"}, "ver_t8_hv16_b4": {"verdict": "error"}}),
    # A zero-length row zeroes its token position, which is the next row's (S2).
    "empty_row_zeroes_next_row": Fault(
        "txl.And(in_row, part == 0)",
        "txl.And(seq_len >= 0, part == 0)",
        {"dec_hv16_b6_empty": {"verdict": "error"}}),
    # The orphan zeroing starts at the first token, over the rows' outputs (S2, S3).
    "orphans_from_first_token": Fault(
        "                with txl.serial(covered, q_total, unroll=False) as pos:\n",
        "                with txl.serial(0, q_total, unroll=False) as pos:\n",
        {"dec_hv16_b4_orphan": {"verdict": "error"}}),
    # Every launch take removed.
    "no_launch_take": Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ", {"dec_hv16_b4": {"verdict": "error"}}, None),
}


class FlashinferKdaDecodeGrouped(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = _SMALL_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_kda_decode_grouped/plan.md).
    defects = (
        Defect('padding row reads slot 0 while its owner CTA writes it', kind='sync', ptx='8.7.1', control='restore_padding_load', upstream='racecheck'),
    )

    def checker_inputs(self, config):
        c = _config(config)
        spec = original._specialization(c)
        n, t, h, hv = spec["NUM_SEQS"], spec["NUM_TOKENS"], spec["NUM_HEADS"], spec["NUM_VALUE_HEADS"]
        d, q_total, stride = original.HEAD_DIM, spec["Q_TOTAL"], spec["STATE_SLOT_STRIDE"]
        padded = int(c.get("padded_slots", 0))
        rng = np.random.default_rng(int(c["seed"]))

        def bf16(shape, gain, shift=0.0):
            return (gain * rng.standard_normal(shape, dtype=np.float32) + shift).astype(ml_dtypes.bfloat16).reshape(-1)

        lengths = original._row_lengths(n, t, int(c.get("empty_rows", 0)) if c["mode"] == "decode" else 0)
        cu = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        if c["mode"] == "decode":
            idx = np.arange(n, dtype=np.int32).reshape(n, 1)
        else:
            scratch = c.get("scratch_steps") or t
            idx = (np.arange(n, dtype=np.int32)[:, None] * scratch + np.arange(t, dtype=np.int32)[None, :]).astype(np.int32)
        if padded:
            idx[n - padded:, :] = -1
        lower_bound = c.get("lower_bound", original.DEFAULT_LOWER_BOUND)
        beta = 1.0 / (1.0 + np.exp(-0.5 * rng.standard_normal((q_total, hv), dtype=np.float32)))
        return {
            "q": bf16((q_total, h, d), 0.5),
            "k": bf16((q_total, h, d), 0.5),
            "v": bf16((q_total, hv, d), 0.5),
            "g": bf16((q_total, hv, d), 0.5, -1.0),
            "beta": beta.astype(ml_dtypes.bfloat16).reshape(-1),
            "a_log": 0.2 * rng.standard_normal(h, dtype=np.float32),
            "dt_bias": 0.1 * rng.standard_normal(h * d, dtype=np.float32),
            "cu": cu,
            "ssm_idx": idx.reshape(-1),
            "nat": np.ones(n, np.int32),
            "state": bf16((spec["STATE_ELEMENTS"],), 0.01),
            "out": np.zeros(q_total * hv * d, ml_dtypes.bfloat16),
            "q_total": np.int32(q_total),
            "g_stride_q": np.int32(hv * d),
            "state_slot_stride": np.int64(stride),
            "scale": np.float32(d**-0.5),
            "lower_bound": np.float32(lower_bound if lower_bound is not None else 0.0),
        }




EXAMPLE = FlashinferKdaDecodeGrouped()
