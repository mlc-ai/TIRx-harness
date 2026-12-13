# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's one-warp recurrent-KDA decode."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.kda import recurrent_kda_decode_one_warp as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts"}


def case(label, **overrides):
    """An original config with a state pool of exactly the sequences' slots (the pool size changes only the
    buffer length, not the kernel)."""
    config = original._case(label, **overrides)
    config["pool_size"] = config["num_seqs"]
    return config


_SMALL_CASES = (
    # 128 sequence heads: TILE_ROWS 8 (tree reduction), 16 CTAs a head; the benchmark's row at its real shape.
    case("hv16_b8_tr8_lb", num_seqs=8),
    # 192 sequence heads: the smallest TILE_ROWS 16 shape (dual accumulation), the benchmark's per-CTA work.
    case("hv16_b12_tr16_lb", num_seqs=12),
    # Racecheck reports the original's padding-row load of slot 0 against sequence 0's write-back (the repair).
    {**case("hv16_b16_tr16_lb_padded", num_seqs=16, padded_slots=5), "expected_verdicts": {"racecheck": "error"}},
)
_CHECKER_CASES = _SMALL_CASES
# The benchmark at its real shape: TILE_ROWS 16 on the largest grid (128 sequences, 16384 CTAs); the TILE_ROWS 8
# row is the small frontier hv16_b8_tr8_lb.
_PRESSURE_CASES = tuple(
    {**config, "pool_size": config["num_seqs"], "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] == "hv16_b128_tr16_lb"
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(
    _cost(f"cost_b{b}", series="sequences", size=b, num_seqs=b) for b in (16, 32, 64)
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def _params(config):
    """A case's parameters as the GPU varies them: the schedule the sequence-head count selects, not the seed or the
    pool length."""
    c = _config(config)
    return {**{key: value for key, value in c.items() if key not in ("seed", "pool_size")},
            "tile_rows": original._specialization(c)["TILE_ROWS"]}


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = tuple(
    {**config, "label": "gpu_" + config["label"]}
    for config in covering(
        original.CONFIGS,
        pairs=("tile_rows", "lower_bound", "num_value_heads", "padded_slots", "slot_stride_pad"),
        covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
        view=_params,
    )
)


_FAULTS = {
    # The original: every row loads its (clamped) slot's tile.
    "restore_padding_load": Fault(
        '            state_rows = txl.local_scalar("uint64", init=txl.cast(init_raw_slot >= 0, "uint64"))\n',
        '            state_rows = txl.local_scalar("uint64", init=txl.uint64(1))\n',
        {"hv16_b16_tr16_lb_padded": {"verdict": "error"}}),
    # The warp barrier between the output zeroing (lanes below TILE_ROWS) and the output stores (lane k_lane == j).
    "no_warp_sync_after_zero": Fault(
        "            txl.cuda.warp_sync()\n",
        "",
        {"hv16_b8_tr8_lb": {"verdict": "error"}}),
    # Every launch take removed.
    "no_launch_take": Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ", {"hv16_b12_tr16_lb": {"verdict": "error"}}, None),
}


class FlashinferKdaDecodeOneWarp(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = _SMALL_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_kda_decode_one_warp/plan.md).
    defects = (
        Defect('padding row loads slot 0 state racing active CTA write-back', kind='sync', ptx='8.7.1', control='restore_padding_load', upstream='racecheck'),
    )

    def checker_inputs(self, config):
        c = _config(config)
        spec = original._specialization(c)
        n, h, hv = spec["NUM_SEQS"], spec["NUM_HEADS"], spec["NUM_VALUE_HEADS"]
        d = original.HEAD_DIM
        rng = np.random.default_rng(int(c["seed"]))

        def bf16(shape, gain):
            return (gain * rng.standard_normal(shape, dtype=np.float32)).astype(ml_dtypes.bfloat16).reshape(-1)

        slots = np.arange(n, dtype=np.int32)
        padded = int(c.get("padded_slots", 0))
        if padded:
            slots[n - padded:] = -1
        lower_bound = c.get("lower_bound", original.DEFAULT_LOWER_BOUND)
        beta = 1.0 / (1.0 + np.exp(-0.5 * rng.standard_normal((n, hv), dtype=np.float32)))
        return {
            "q": bf16((n, h, d), 0.5),
            "k": bf16((n, h, d), 0.5),
            "v": bf16((n, hv, d), 0.5),
            "g": (0.5 * rng.standard_normal((n, hv, d), dtype=np.float32) - 1.0).astype(ml_dtypes.bfloat16).reshape(-1),
            "beta": beta.astype(ml_dtypes.bfloat16).reshape(-1),
            "state": bf16((spec["STATE_ELEMENTS"],), 0.01),
            "out": np.zeros(n * hv * d, ml_dtypes.bfloat16),
            "a_log": (0.2 * rng.standard_normal(h, dtype=np.float32)),
            "dt_bias": (0.1 * rng.standard_normal(h * d, dtype=np.float32)),
            "cu_seqlens": np.arange(n + 1, dtype=np.int32),
            "ssm_state_indices": slots,
            "scale": np.float32(d**-0.5),
            "eps": np.float32(original.L2_EPS),
            "lower_bound": np.float32(lower_bound if lower_bound is not None else 0.0),
        }




EXAMPLE = FlashinferKdaDecodeOneWarp()
