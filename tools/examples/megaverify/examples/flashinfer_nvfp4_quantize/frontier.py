# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's NVFP4 quantization (linear and swizzled kernels)."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.quantization import nvfp4_quantize as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "sms"}
_DEFAULT_SMS = 148


def case(label, dtype="float16", m=3, k=1024, sf_layout="linear", fuse_silu=False, sms=_DEFAULT_SMS):
    return {**original._cfg(dtype, m, k, sf_layout, fuse_silu), "label": label, "sms": sms}


_SMALL_CASES = (
    case("fp16_linear_one_block", m=1, k=16),
    # sms 1: 4 CTAs; 4288 blocks, so the first 192 threads run a third round
    case("fp16_linear_persistent", m=67, k=1024, sms=1),
    case("bf16_128x4_pad_columns", "bfloat16", m=3, k=1040, sf_layout="128x4"),
    case("fp16_128x4_column_loop", m=2, k=8208, sf_layout="128x4"),
    case("fp16_128x4_persistent", m=40, k=1024, sf_layout="128x4", sms=1),
    case("fp16_128x4_silu", m=3, k=1024, sf_layout="128x4", fuse_silu=True),
    case("bf16_8x4_pad_rows", "bfloat16", m=13, k=1024, sf_layout="8x4"),
)
# The benchmark's 4096 x 4096 rows at their real shape: 592 CTAs, three to four grid-stride rounds.
_LARGE_CASES = tuple(
    {**config, "label": "large_" + config["label"], "sms": _DEFAULT_SMS}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("fp16_linear_m4096_k4096", "fp16_128x4_m4096_k4096")
)
# The benchmark's heaviest rows (16384 x 7168: about 24 rounds per thread on 592 CTAs, both kernels) and its SwiGLU
# row.
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"], "sms": _DEFAULT_SMS}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("fp16_linear_m16384_k7168", "fp16_128x4_m16384_k7168", "fp16_128x4_m4096_k3584_silu")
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

def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The enable_pdl=True specialization adds the griddepcontrol pair, but the source's launch does not carry
# programmatic stream serialization (original.py): the launch is serialized and its wait a no-op. MK checks it as
# such; the GPU matrices cover both specializations.
_PDL_CASES = tuple({**c, "label": c["label"] + "_pdl", "enable_pdl": True} for c in _SMALL_CASES[:1])
_CHECKER_CASES = _CHECKER_CASES + _PDL_CASES
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


# A configuration's parameters (on the default SM count).
def _same_as(config):
    return {**_config(config), "sms": config.get("sms", _DEFAULT_SMS)}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("dtype", "sf_layout", "fuse_silu", "enable_pdl"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_same_as,
)


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


_FAULTS = {
    "linear_give_before_stores": Fault(
        "                    # Source order: SF byte store, then the output store (:351/:357).\n",
        "                    mk.give(launcher, sf_idx, owns=owns)\n"
        "                    # Source order: SF byte store, then the output store (:351/:357).\n",
        {"fp16_linear_one_block": {"verdict": "error"}}),
    "swizzled_give_before_stores": Fault(
        "                                    # Source order: SF byte store, then output (:619/:625).\n",
        "                                    mk.give(launcher, item, owns=owns)\n"
        "                                    # Source order: SF byte store, then output (:619/:625).\n",
        {"fp16_128x4_persistent": {"verdict": "error"}}),
    # ---- every launch take removed ----
    "no_launch_take": _without(
        "mk.take(launcher, ", ("fp16_linear_one_block",), new="(lambda *_, **__: None)(launcher, ", count=None),
    # ---- idle threads (S2): past the last block, past block_x in a warp-rounded CTA, rows past the padding ----
    "idle_threads_take_block": _without(
        "            with txl.while_(sf_idx < total_sf):\n",
        ("fp16_linear_one_block", "fp16_linear_persistent"),
        new="            with txl.while_(sf_idx < total_sf + 1):\n"),
    "threads_past_block_x_work": _without(
        "            with txl.if_(tx < block_x), txl.then_():\n",
        ("bf16_128x4_pad_columns",),
        new="            with txl.if_(tx < block_x + 32), txl.then_():\n"),
    "rows_past_padding_work": _without(
        "                with txl.if_(row_idx2 < padded_rows), txl.then_():\n",
        ("bf16_128x4_pad_columns",),
        new="                with txl.if_(row_idx2 < padded_rows + 128), txl.then_():\n"),
    # ---- boundaries (S3): padding rows and columns, the column loop's last round ----
    "padding_rows_quantized": _without(
        "                    with txl.if_(row_idx2 >= m_rows):\n",
        ("fp16_128x4_persistent",),
        new="                    with txl.if_(row_idx2 >= padded_rows):\n"),
    "padding_columns_overlap_last_block": _without(
        'pad_col = txl.local_scalar("int32", init=nsb + sf_idx_in_row)',
        ("bf16_128x4_pad_columns",),
        new='pad_col = txl.local_scalar("int32", init=nsb - 1 + sf_idx_in_row)'),
    "column_loop_past_row": _without(
        "                        with txl.while_(sc < nsb):\n",
        ("fp16_128x4_column_loop",),
        new="                        with txl.while_(sc < nsb + 1):\n"),
    # ---- schedule (S6): the grid stride one block short, so a thread's next block is another thread's ----
    "grid_stride_overlap": _without(
        "txl.assign(sf_idx, sf_idx + stride)",
        ("fp16_linear_persistent",),
        new="txl.assign(sf_idx, sf_idx + stride - 1)"),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferNvfp4Quantize(Example):
    original, program = original, program

    def get_kernel(self, module, case):
        # The SM count the original's launch helpers read (no GPU offline): each case's own (sms=1 cases run the
        # persistent paths).
        original._SM_COUNT_CACHE = int(case.get("sms", _DEFAULT_SMS))
        return super().get_kernel(module, case)
    backend = _OFFLINE_BACKEND
    meta = frozenset(['sms'])
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def checker_inputs(self, config):
        c = _config(config)
        m, k, layout = int(c["m"]), int(c["k"]), c["sf_layout"]
        host = np.float16 if c["dtype"] == "float16" else ml_dtypes.bfloat16
        rng = np.random.default_rng(42)
        a = rng.standard_normal((m, k * (2 if c["fuse_silu"] else 1)), dtype=np.float32)
        values = {
            "in_global": a.astype(host).reshape(-1),
            "out_global": np.zeros(m * (k // 2), np.uint8),
            "sf_out": np.zeros(original._sf_numel(m, k, layout), np.uint8),
            "m_rows": m,
            "gs": np.array([1.25], np.float32),
        }
        if layout == "linear":
            values["total_sf"] = m * (k // original.NVFP4_SF_VEC_SIZE)
        else:
            values["padded_rows"] = original._padded_m(m, layout)
        return values





EXAMPLE = FlashinferNvfp4Quantize()
