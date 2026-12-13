# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's NVFP4 per-token quantization."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.quantization import nvfp4_quantize_per_token as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts"}


def case(label, dtype="float16", m=3, k=1024, sf_layout="linear", zero_row=False):
    return {**original._cfg(dtype, m, k, sf_layout, False, zero_row), "label": label}


_SMALL_CASES = (
    case("fp16_linear_one_block", m=1, k=16),
    case("bf16_linear_128_blocks", "bfloat16", m=3, k=2048),
    case("fp16_128x4_pad_columns", m=3, k=1040, sf_layout="128x4"),
    case("fp16_128x4_four_iterations", m=2, k=8256, sf_layout="128x4"),
    case("fp16_8x4_pad_columns", m=9, k=1040, sf_layout="8x4"),
)
# The benchmark's heaviest per-CTA work (one row of k = 7168: 448 blocks on 128 threads) on 128 CTAs.
_LARGE_CASES = tuple(
    case(f"large_fp16_{layout}_m128_k7168", m=128, k=7168, sf_layout=layout) for layout in ("linear", "128x4")
)
# The benchmark's heaviest rows at their real shape (16384 CTAs), both layouts.
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if (config["m"], config["k"]) == (16384, 7168)
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(
    _cost(f"cost_rows_m{m}", series="rows", size=m, m=m, k=2048) for m in (128, 512, 2048)
) + tuple(
    _cost(f"cost_hidden_k{k}", series="hidden", size=k, m=128, k=k) for k in (1024, 4096, 16384)
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)

# The CTA barrier of `row_scale`.
_BARRIER = "            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(_PER_TOKEN_THREADS))\n"


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The enable_pdl=True specialization adds the griddepcontrol pair, but the source's launch does not carry
# programmatic stream serialization (original.py): the launch is serialized and its wait a no-op. MK checks it as
# such; the GPU matrices cover both specializations.
_PDL_CASES = tuple({**c, "label": c["label"] + "_pdl", "enable_pdl": True} for c in _SMALL_CASES[:1])
_CHECKER_CASES = _CHECKER_CASES + _PDL_CASES
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)

# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("dtype", "sf_layout", "zero_row", "enable_pdl"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


_FAULTS = {
    "no_barrier_after_warp_maxima": Fault(
        "                txl.ptx.st.shared.f32(red_buf.ptr_to([warp]), warp_amax)\n" + _BARRIER,
        "                txl.ptx.st.shared.f32(red_buf.ptr_to([warp]), warp_amax)\n",
        {"bf16_linear_128_blocks": {"verdict": "error"}}),
    # ---- every launch take removed ----
    "no_launch_take": _without(
        "mk.take(launcher, ", ("fp16_linear_one_block",), new="(lambda *_, **__: None)(launcher, ", count=None),
    # ---- idle threads (S2): a thread past the row's last block quantizes one more ----
    "idle_threads_quantize_past_row": _without(
        "        with txl.while_(sf_col2 < nsb):\n",
        ("fp16_linear_one_block",),
        new="        with txl.while_(sf_col2 < nsb + 1):\n"),
    # ---- boundaries (S3): the uneven amax loop reads past the row; padding columns overlap the last block ----
    "row_scale_reads_past_row": _without(
        "            with txl.while_(sf_col < nsb):\n",
        ("fp16_128x4_four_iterations",),
        new="            with txl.while_(sf_col < nsb + 1):\n"),
    "padding_columns_overlap_last_block": _without(
        'sf_pad = txl.local_scalar("int32", init=nsb + tx)',
        ("fp16_128x4_pad_columns",),
        new='sf_pad = txl.local_scalar("int32", init=nsb - 1 + tx)'),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferNvfp4QuantizePerToken(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def checker_inputs(self, config):
        c = _config(config)
        m, k = int(c["m"]), int(c["k"])
        host = np.float16 if c["dtype"] == "float16" else ml_dtypes.bfloat16
        rng = np.random.default_rng(42)
        a = rng.standard_normal((m, k), dtype=np.float32)
        if c["zero_row"]:
            a[0] = 0.0
        return {
            "in_global": a.astype(host).reshape(-1),
            "out_global": np.zeros(m * (k // 2), np.uint8),
            "sf_out": np.zeros(original._sf_numel(m, k, c["sf_layout"]), np.uint8),
            "pts_out": np.zeros(m, np.float32),
            "m_rows": m,
            "gsi": np.array([1.0 / (448.0 * 6.0)], np.float32),
        }





EXAMPLE = FlashinferNvfp4QuantizePerToken()
