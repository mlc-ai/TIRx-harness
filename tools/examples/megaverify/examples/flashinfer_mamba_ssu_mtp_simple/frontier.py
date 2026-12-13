# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's selective-state-update MTP simple kernel."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.mamba import selective_state_update_mtp_simple as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run"}

# Small shapes; `_ctas_per_head` is fixed because the original derives it from the device's SM count.
_TINY = dict(batch=1, nheads=1, dim=16, dstate=64, tokens=2, heads_per_group=1, index_dtype="int32",
             accepted_dtype="int32", _ctas_per_head=1)


def case(label, **overrides):
    return original._case(label, **{**_TINY, **overrides})


_SMALL_CASES = (
    case("bf16_two_tokens"),
    # dim 128 on one CTA: 8 passes of 16 rows through the 2-stage ring, each stage used four times (S1).
    case("f32_deep_passes", state_dtype="float32", dim=128, dstate=96, has_z=True),
    case("int16_intermediate", state_dtype="int16", has_intermediate_states=True),
    case("rank2_dest", batch=2, has_dst_indices=True, index_rank=2, has_num_accepted_tokens=True),
    case("varlen_empty", batch=2, mode="varlen_empty", tokens=3, update_state=False),
    case("varlen_variable", batch=2, mode="varlen_variable", tokens=3, has_intermediate_states=True),
    case("padded", batch=2, pad_every=2, has_d=False, has_dt_bias=False),
    # The original passes cvt.rs.f16x2 an unmasked Philox word (records/flashinfer_mamba_ssu_mtp_simple/plan.md): upstream NumSim rejects it.
    {**case("philox10", state_dtype="float16", philox_rounds=10),
     "expected_verdicts": {"racecheck": "error", "synccheck": "error"}},
    # Several CTAs per head (a DIM partition each), two heads per B/C group, two passes per CTA.
    case("two_ctas_grouped", batch=2, nheads=4, heads_per_group=2, dim=64, tokens=4, _ctas_per_head=2),
    case("four_ctas_int16_dest", batch=2, nheads=2, dim=64, state_dtype="int16", has_dst_indices=True,
         index_rank=2, _ctas_per_head=4),
)
# The benchmark's heaviest per-CTA work (dim 128 on one CTA a head at 148 SMs: 8 passes, 4 tokens) at 64 heads.
_LARGE_CASES = (case("large_b2_h64_d128_s128_t4", batch=2, nheads=64, dim=128, dstate=128, tokens=4,
                     heads_per_group=8, _ctas_per_head=1),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape (4096 CTAs each): the heaviest per-CTA work, and the official sweep's float32 row
# at 64 sequences (6 tokens, one read-only slot shared by every sequence).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("b64_h64_d128_s128_t4_r8", "b64_h64_d64_s128_t6_r8_statef32_official")
) + (
    # The checker performance standard (examples/perf_standard.py): 8192 CTAs.
    case("pressure_b64_h64_d64_s128_t4", batch=64, nheads=64, dim=64, dstate=128, tokens=4, heads_per_group=8,
         _ctas_per_head=2),
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(
    _cost(f"cost_batch{b}", series="batch", size=b, batch=b, nheads=16, dim=64, dstate=128, tokens=4,
          heads_per_group=8, _ctas_per_head=2)
    for b in (4, 8, 16)
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)

_STATE_DTYPES = {"bfloat16": ml_dtypes.bfloat16, "float16": np.float16, "float32": np.float32, "int16": np.int16}


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("state_dtype", "weight_dtype", "index_dtype", "accepted_dtype", "mode", "has_dst_indices",
           "has_intermediate_states", "update_state"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


_FAULTS = {
    # The barrier after the preparation phase's cp.async wait: every warp reads x, B, C and dt staged by others.
    "no_barrier_after_staging": Fault(
        "            txl.ptx.cp.async_.wait_group(0)\n            txl.ptx.bar.sync(txl.uint32(0))\n\n"
        "            random_seed",
        "            txl.ptx.cp.async_.wait_group(0)\n\n            random_seed",
        {"two_ctas_grouped": {"verdict": "error"}}),
    # The barrier before the output loop: a warp stores the outputs of rows other warps computed.
    "no_barrier_before_outputs": Fault(
        "            txl.ptx.bar.sync(txl.uint32(0))\n            with txl.serial((NTOKENS + 3) // 4) as output_iter:",
        "            with txl.serial((NTOKENS + 3) // 4) as output_iter:",
        {"two_ctas_grouped": {"verdict": "error"}}),
    # The barrier after a pass's cp.async of the next pass's rows (S1): threads read rows other threads copied,
    # and the copy after it overwrites the stage still being read.
    "no_barrier_after_next_pass": Fault(
        "                    txl.ptx.cp.async_.wait_group(0)\n                    txl.ptx.bar.sync(txl.uint32(0))\n",
        "                    txl.ptx.cp.async_.wait_group(0)\n",
        {"f32_deep_passes": {"verdict": "error"}}),
    # The cp.async wait of the next pass's rows: the barrier orders the copies' issue, not their completion.
    "no_cp_async_wait_next_pass": Fault(
        "                    txl.ptx.cp.async_.commit_group()\n                    txl.ptx.cp.async_.wait_group(0)\n",
        "                    txl.ptx.cp.async_.commit_group()\n",
        {"f32_deep_passes": {"verdict": "error"}}),
    # Variable lengths (S3): the output loop past the sequence's tokens stores into the next sequence's rows.
    "output_past_sequence": Fault(
        "                step: txl.int32 = warp + output_iter * 4\n"
        "                with txl.if_(step < active_seq_len), txl.then_():\n",
        "                step: txl.int32 = warp + output_iter * 4\n"
        "                with txl.if_(step < NTOKENS), txl.then_():\n",
        {"varlen_variable": {"verdict": "error"}}),
    # The repair (records/flashinfer_mamba_ssu_mtp_simple/plan.md): the Philox word unmasked, as the source passes it to cvt.rs.f16x2.
    "source_unmasked_rbits": Fault(
        "txl.bitwise_and(random_words[pair_idx % 2], txl.uint32(0x1FFF1FFF))",
        "random_words[pair_idx % 2]",
        {"philox10": {"verdict": "error"}}),
    # Every launch take removed.
    "no_launch_take": Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ", {"bf16_two_tokens": {"verdict": "error"}}, None),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


def _indices(c, spec):
    """The checker's source and destination slots (per token with ``index_rank`` 2) in the kernel's index type:
    sequence i reads slot i (the padding slot -1 every ``pad_every`` sequences from the first; slot 0 for every
    sequence in the official sweep) and writes slot b + i."""
    b, t = spec["BATCH"], spec["NTOKENS"]
    idx_stride = t if int(c["index_rank"]) == 2 else 1
    src = np.zeros(spec["INDEX_ELEMENTS"], spec["INDEX_DTYPE"])
    dst = np.zeros_like(src)
    pad_every = int(c.get("pad_every", 0))
    for i in range(b):
        # The official sweep: every sequence reads slot 0 (shared_state_slot; no update).
        src[i * idx_stride:(i + 1) * idx_stride] = (
            -1 if pad_every and i % pad_every == 0 else 0 if c.get("shared_state_slot") else i)
        dst[i * idx_stride:(i + 1) * idx_stride] = b + i
    return src, dst


class FlashinferMambaSsuMtpSimple(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_mamba_ssu_mtp_simple/plan.md).
    defects = (
        Defect('cvt.rs.f16x2 given unmasked Philox rbits (reserved bits set)', kind='usage', ptx='9.7.10.24', control='source_unmasked_rbits', upstream='racecheck,synccheck'),
        # Not found by MK (no alignment rule yet): compute-sanitizer and the B200 fault.
        Defect('ld.shared.v4 of s_out at an 8-byte-aligned address (dim 128 on one CTA, tokens % 4 != 0)', kind='access', ptx='6.4.1'),
    )

    def checker_inputs(self, config):
        c = _config(config)
        spec = original._specialization(c)
        b, h, dim, ds, t = (spec[k] for k in ("BATCH", "NHEADS", "DIM", "DSTATE", "NTOKENS"))
        groups = h // spec["HEADS_PER_GROUP"]
        rng = np.random.default_rng(int(c.get("seed", 0)) + 20260810)
        bf = ml_dtypes.bfloat16
        state_t = _STATE_DTYPES[spec["STATE_DTYPE"]]
        weight_t = bf if spec["WEIGHT_DTYPE"] == "bfloat16" else np.float32
        mode = str(c["mode"])
        lengths = (
            [(i % t) + 1 for i in range(b)] if mode == "varlen_variable"
            else [0] + [t] * (b - 1) if mode == "varlen_empty"
            else [t] * b
        )
        bounds = np.array([0, *np.cumsum(lengths)], spec["CU_SEQLENS_DTYPE"])
        idx_stride, idx_t = (t, 1) if int(c["index_rank"]) == 2 else (1, 0)
        src, dst = _indices(c, spec)
        batch_factor = 1 if spec["HAS_CU_SEQLENS"] else t

        def normal(n, dtype, scale=1.0):
            return (scale * rng.standard_normal(n, dtype=np.float32)).astype(dtype)

        if spec["SCALE_STATE"]:
            state = rng.integers(-32767, 32767, spec["STATE_ELEMENTS"], dtype=np.int16)
            state_scale = (rng.random(spec["SCALE_ELEMENTS"], dtype=np.float32) + 0.5) / 32767.0
        else:
            state = normal(spec["STATE_ELEMENTS"], state_t, 0.5)
            state_scale = np.ones(spec["SCALE_ELEMENTS"], np.float32)
        return {
            "state": state,
            "state_scale": state_scale,
            "x": normal(spec["X_ELEMENTS"], bf),
            "dt": normal(spec["DT_ELEMENTS"], weight_t, 0.1),
            "matrix_a": -rng.random(h, dtype=np.float32) - 1.0,
            "matrix_b": normal(spec["BC_ELEMENTS"], bf),
            "matrix_c": normal(spec["BC_ELEMENTS"], bf),
            "d_weight": normal(h, weight_t),
            "z": normal(spec["X_ELEMENTS"], bf),
            "dt_bias": (rng.random(h, dtype=np.float32) - 4.0).astype(weight_t),
            "state_indices": src,
            "dst_indices": dst,
            "intermediate_states": np.zeros(spec["INTERMEDIATE_ELEMENTS"], state_t),
            "intermediate_indices": np.arange(max(b, 1), dtype=spec["INDEX_DTYPE"]),
            "intermediate_scales": np.ones(spec["INTERMEDIATE_SCALE_ELEMENTS"], np.float32),
            "cu_seqlens": bounds,
            "num_accepted_tokens": np.full(max(b, 1), 2, spec["ACCEPTED_DTYPE"]),
            "rand_seed": np.array([42], np.int64),
            "output": np.zeros(spec["X_ELEMENTS"], bf),
            "state_stride_batch": np.int64(h * dim * ds * int(c.get("state_stride_factor", 1))),
            "state_scale_stride_batch": np.int64(h * dim if spec["SCALE_STATE"] else 0),
            "x_stride_batch": np.int64(batch_factor * h * dim),
            "x_stride_mtp": np.int64(h * dim),
            "dt_stride_batch": np.int64(batch_factor * h),
            "dt_stride_mtp": np.int64(h),
            "b_stride_batch": np.int64(batch_factor * groups * ds),
            "b_stride_mtp": np.int64(groups * ds),
            "c_stride_batch": np.int64(batch_factor * groups * ds),
            "c_stride_mtp": np.int64(groups * ds),
            "z_stride_batch": np.int64(batch_factor * h * dim),
            "z_stride_mtp": np.int64(h * dim),
            "out_stride_batch": np.int64(batch_factor * h * dim),
            "out_stride_mtp": np.int64(h * dim),
            "state_indices_stride_batch": np.int64(idx_stride),
            "state_indices_stride_t": np.int64(idx_t),
            "dst_indices_stride_batch": np.int64(idx_stride),
            "dst_indices_stride_t": np.int64(idx_t),
            "cache_steps": np.int32(t),
            "nheads_runtime": np.int32(h),
            "ngroups_runtime": np.int32(groups),
            "dt_softplus": np.int32(int(bool(c.get("dt_softplus", True)))),
            "update_state": np.int32(int(bool(c.get("update_state", True)))),
            "pad_slot_id": np.int32(-1),
        }


EXAMPLE = FlashinferMambaSsuMtpSimple()
