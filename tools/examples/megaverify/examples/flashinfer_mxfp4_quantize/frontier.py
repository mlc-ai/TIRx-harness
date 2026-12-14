# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's MXFP4 quantization (linear and swizzled kernels, 1 and 4 threads per block)."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.quantization import mxfp4_quantize as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "sms"}
_DEFAULT_SMS = 148  # more than 80 SMs: one thread per scale block; at most 80: four (`_use_4t`)


def case(label, dtype="float16", m=3, k=1024, sf_layout="linear", sms=_DEFAULT_SMS):
    return {**original._cfg(dtype, m, k, sf_layout), "label": label, "sms": sms}


_SMALL_CASES = (
    # one thread per block (more than 80 SMs)
    case("fp16_linear_one_block", m=1, k=32),
    case("bf16_linear_odd", "bfloat16", m=13, k=1056),
    case("fp16_128x4_pad_rows", m=120, k=1024, sf_layout="128x4"),
    case("bf16_128x4_pad_columns", "bfloat16", m=3, k=1056, sf_layout="128x4"),
    case("fp16_128x4_column_loop", m=2, k=16544, sf_layout="128x4"),
    case("bf16_8x4_pad_rows", "bfloat16", m=13, k=1024, sf_layout="8x4"),
    # four threads per block (at most 80 SMs); sms 1: every block on 4 CTAs
    case("fp16_linear_4t_loop", m=47, k=1056, sms=1),
    case("fp16_linear_4t_one_batch", m=4, k=1024, sms=1),
    case("fp16_linear_4t_two_in_flight", m=4096, k=32, sms=3),
    # A second block at the row's end (stride 2560 of 4096 blocks): its bound check decides.
    case("fp16_linear_4t_second_at_end", m=4096, k=32, sms=5),
    case("fp16_linear_4t_unrolled", m=1024, k=2048, sms=6),
    case("fp16_128x4_4t_rows", m=13, k=1056, sf_layout="128x4", sms=1),
    case("fp16_128x4_4t_one_batch", m=128, k=128, sf_layout="128x4", sms=1),
    case("fp16_128x4_4t_two_rows_in_flight", m=4096, k=128, sf_layout="128x4", sms=3),
    case("bf16_128x4_4t_column_loop", "bfloat16", m=2, k=4128, sf_layout="128x4", sms=1),
)
# The benchmark's 4096 x 4096 rows at their real shape: 592 CTAs, a second grid-stride round for part of them.
_LARGE_CASES = tuple(
    {**config, "label": "large_" + config["label"], "sms": _DEFAULT_SMS}
    for config in original.BENCH_CONFIGS
    if config["dtype"] == "float16" and (config["m"], config["k"]) == (4096, 4096)
)
# The benchmark's heaviest rows (16384 x 7168: about 12 grid-stride rounds per thread on 592 CTAs), both kernels.
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"], "sms": _DEFAULT_SMS}
    for config in original.BENCH_CONFIGS
    if (config["m"], config["k"]) == (16384, 7168)
)
# Upstream Racecheck/Synccheck stop at a 4T shuffle whose full member mask names lanes that left the loop (their
# engine requires every named lane; PTX waits only for non-exited ones), on the original and the erased program.
_SHUFFLE_STOP = {"racecheck": "error", "synccheck": "error", "racecheck-port": "error", "synccheck-port": "error"}
_UPSTREAM = {"fp16_linear_4t_loop", "fp16_128x4_4t_rows", "bf16_128x4_4t_column_loop"}
_CHECKER_CASES = tuple(
    {**c, "expected_verdicts": _SHUFFLE_STOP} if c["label"] in _UPSTREAM else c for c in _SMALL_CASES + _LARGE_CASES
)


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
    pairs=("dtype", "sf_layout", "enable_pdl"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_same_as,
)


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


_FAULTS = {
    "linear_give_before_scale": Fault(
        '                        st_global_u8(txl.address_of(sf_out[sf_idx]), txl.cast(scale_ue8m0_u32, "uint8"))\n',
        "                        mk.give(launcher, sf_idx, owns=owns)\n"
        '                        st_global_u8(txl.address_of(sf_out[sf_idx]), txl.cast(scale_ue8m0_u32, "uint8"))\n',
        {"bf16_linear_odd": {"verdict": "error"}}),
    "swizzled_4t_give_before_scale": Fault(
        "                    _st_scale_4t(\n"
        "                        txl.address_of(sf_out[sf_offset(row_idx, sf_idx_in_row)]), scale0, thread_in_sf\n",
        "                    mk.give(launcher, item, owns=owns)\n"
        "                    _st_scale_4t(\n"
        "                        txl.address_of(sf_out[sf_offset(row_idx, sf_idx_in_row)]), scale0, thread_in_sf\n",
        {"fp16_128x4_4t_two_rows_in_flight": {"verdict": "error"}}),
    # ---- every launch take removed ----
    "no_launch_take": _without(
        "mk.take(launcher, ", ("fp16_linear_one_block",), new="(lambda *_, **__: None)(launcher, ", count=None),
    # ---- idle threads (S2): past the last block, past block_x in a warp-rounded CTA, rows past the padding ----
    "idle_threads_take_block": _without(
        "                with txl.while_(sf_idx < total_sf_blocks):\n",
        ("fp16_linear_one_block", "fp16_linear_4t_loop"),
        new="                with txl.while_(sf_idx < total_sf_blocks + 1):\n"),
    "threads_past_block_x_work": _without(
        "            with txl.if_(tx < block_x), txl.then_():\n",
        ("bf16_128x4_pad_columns", "fp16_128x4_4t_rows"),
        new="            with txl.if_(tx < block_x + 32), txl.then_():\n"),
    "rows_past_padding_work": _without(
        "                with txl.if_(row_idx2 < padded_m), txl.then_():\n",
        ("bf16_128x4_pad_columns",),
        new="                with txl.if_(row_idx2 < padded_m + 128), txl.then_():\n"),
    # ---- boundaries (S3): padding rows and columns, the second block in flight, the unrolled tail ----
    "padding_rows_quantized": _without(
        "                    with txl.if_(row_idx2 >= m):\n",
        ("fp16_128x4_pad_rows",),
        new="                    with txl.if_(row_idx2 >= padded_m):\n"),
    "padding_columns_overlap_last_block": _without(
        'pad_col = txl.local_scalar("int32", init=nsb + sf_idx_in_row)',
        ("bf16_128x4_pad_columns",),
        new='pad_col = txl.local_scalar("int32", init=nsb - 1 + sf_idx_in_row)'),
    "second_column_block_past_row": _without(
        "with txl.if_(sc1 < nsb), txl.then_():",
        ("bf16_128x4_4t_column_loop",),
        new="with txl.if_(sc1 < nsb + 1), txl.then_():", count=2),
    "second_linear_block_past_end": _without(
        "with txl.if_(sf_idx1 < total_sf_blocks), txl.then_():",
        ("fp16_linear_4t_second_at_end",),
        new="with txl.if_(sf_idx1 < total_sf_blocks + 1), txl.then_():", count=2),
    "unrolled_tail_past_end": _without(
        "with txl.if_(tail_idx < total_sf_blocks), txl.then_():",
        ("fp16_linear_4t_unrolled",),
        new="with txl.if_(tail_idx < total_sf_blocks + 1), txl.then_():"),
    # ---- schedule (S6): the grid stride one block short, so a thread's next block is another thread's ----
    "grid_stride_overlap": _without(
        "txl.assign(sf_idx, sf_idx + sf_stride * (2 if pipeline_two else 1))",
        ("fp16_linear_4t_loop",),
        new="txl.assign(sf_idx, sf_idx + sf_stride * (2 if pipeline_two else 1) - 1)"),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferMxfp4Quantize(Example):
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
        return {
            "in_global": rng.standard_normal((m, k), dtype=np.float32).astype(host).reshape(-1),
            "out_global": np.zeros(m * (k // 2), np.uint8),
            "sf_out": np.zeros(original._sf_numel(m, k, layout), np.uint8),
        }





EXAMPLE = FlashinferMxfp4Quantize()
