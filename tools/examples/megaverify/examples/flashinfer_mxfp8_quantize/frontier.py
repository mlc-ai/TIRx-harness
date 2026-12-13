# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's MXFP8 quantization (linear and swizzled kernels)."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.quantization import mxfp8_quantize as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "sms"}
_DEFAULT_SMS = 148


def case(label, dtype="float16", m=3, k=1024, sf_layout="linear", sms=_DEFAULT_SMS):
    return {**original._cfg(dtype, m, k, sf_layout), "label": label, "sms": sms}


_SMALL_CASES = (
    case("fp16_linear_one_block", m=1, k=32),
    # sms 1: 4 CTAs; 2144 blocks, so CTA 0 runs a fifth, partial round
    case("fp16_linear_persistent", m=67, k=1024, sms=1),
    case("bf16_128x4_pad_columns", "bfloat16", m=3, k=1056, sf_layout="128x4"),
    # 263 blocks per row on 128 thread groups: an uneven column loop and one padding column
    case("fp16_128x4_column_loop", m=2, k=8416, sf_layout="128x4"),
    case("fp16_128x4_persistent", m=40, k=1024, sf_layout="128x4", sms=1),
    case("bf16_8x4_pad_rows", "bfloat16", m=13, k=1024, sf_layout="8x4"),
)


# The benchmark's 4096 x 4096 rows at their real shape: 592 CTAs, three to four grid-stride rounds.
_LARGE_CASES = tuple(
    {**config, "label": "large_" + config["label"], "sms": _DEFAULT_SMS}
    for config in original.BENCH_CONFIGS
    if config["dtype"] == "float16" and (config["m"], config["k"]) == (4096, 4096)
)
# The benchmark's heaviest rows (16384 x 7168: about 24 grid-stride rounds per thread on 592 CTAs), both kernels.
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"], "sms": _DEFAULT_SMS}
    for config in original.BENCH_CONFIGS
    if (config["m"], config["k"]) == (16384, 7168)
)
# Upstream Racecheck/Synccheck stop at a shuffle whose full member mask names lanes that left the grid-stride
# loop (their engine requires every named lane; PTX waits only for non-exited ones), on the original and on the
# erased program alike. Racecheck also reports the original's duplicate row writes (the repair).
_SHUFFLE_STOP = {"racecheck": "error", "synccheck": "error", "racecheck-port": "error", "synccheck-port": "error"}
_UPSTREAM = {
    "fp16_linear_one_block": _SHUFFLE_STOP,
    "bf16_128x4_pad_columns": _SHUFFLE_STOP,
    "fp16_128x4_column_loop": _SHUFFLE_STOP,
}
_CHECKER_CASES = tuple(
    {**c, "expected_verdicts": _UPSTREAM[c["label"]]} if c["label"] in _UPSTREAM else c
    for c in _SMALL_CASES + _LARGE_CASES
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
_PDL_CASES = tuple({**c, "label": c["label"] + "_pdl", "enable_pdl": True} for c in _CHECKER_CASES[:1])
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
    'restore_extra_threads': Fault(
        '            if rows_per_block * threads_per_row != block_x:\n',
        '            if False:\n',
        {'bf16_128x4_pad_columns': {'verdict': 'error'}}),
    'linear_give_before_scale': Fault(
        ('                    )\n'
         '                    with txl.if_(thread_in_sf == 0), txl.then_():\n'),
        ('                    )\n'
         '                    mk.give(launcher, item, owns=owns)\n'
         '                    with txl.if_(thread_in_sf == 0), txl.then_():\n'),
        {'fp16_linear_one_block': {'verdict': 'error'}}),
    'swizzled_give_before_scale': Fault(
        ('                )\n'
         '                with txl.if_(thread_in_unit == 0), txl.then_():\n'),
        ('                )\n'
         '                mk.give(launcher, item, owns=owns)\n'
         '                with txl.if_(thread_in_unit == 0), txl.then_():\n'),
        {'fp16_128x4_persistent': {'verdict': 'error'}}),
    # ---- every launch take removed ----
    "no_launch_take": _without(
        "mk.take(launcher, ", ("fp16_linear_one_block",), new="(lambda *_, **__: None)(launcher, ", count=None),
    # ---- idle threads (S2): past the last block, row slots past the padded rows in the last CTA ----
    "idle_threads_take_block": _without(
        "            with txl.while_(sf_idx < total_sf):\n",
        ("fp16_linear_one_block", "fp16_linear_persistent"),
        new="            with txl.while_(sf_idx < total_sf + 1):\n"),
    "rows_past_padding_work": _without(
        "            row_valid = row_idx2 < padded_rows\n",
        ("bf16_128x4_pad_columns",),
        new="            row_valid = row_idx2 < padded_rows + 128\n"),
    # ---- boundaries (S3): padding rows and columns, the column loop's last round ----
    "padding_rows_quantized": _without(
        "                    with txl.if_(row_idx2 >= m_rows):\n",
        ("fp16_128x4_persistent",),
        new="                    with txl.if_(row_idx2 >= padded_rows):\n"),
    "padding_columns_overlap_last_block": _without(
        'pad_col2 = txl.local_scalar("int32", init=nsb + sf_col_idx)',
        ("bf16_128x4_pad_columns",),
        new='pad_col2 = txl.local_scalar("int32", init=nsb - 1 + sf_col_idx)'),
    "column_loop_past_row": _without(
        "                        with txl.while_(sc < nsb):\n",
        ("fp16_128x4_column_loop",),
        new="                        with txl.while_(sc < nsb + 1):\n"),
    # ---- schedule (S6): the grid stride one block short, so a thread's next block is another thread's ----
    "grid_stride_overlap": _without(
        "txl.assign(sf_idx, sf_idx + grid_x * sfbpt)",
        ("fp16_linear_persistent",),
        new="txl.assign(sf_idx, sf_idx + grid_x * sfbpt - 1)"),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferMxfp8Quantize(Example):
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
    # The original's defects the checker found (the port repairs them; records/flashinfer_mxfp8_quantize/plan.md).
    defects = (
        Defect("extra threads re-quantize next batch's first row (duplicate stores)", kind='same-value', ptx='8.7.1', control='restore_extra_threads', upstream='racecheck'),
    )

    def checker_inputs(self, config):
        c = _config(config)
        m, k, layout = int(c["m"]), int(c["k"]), c["sf_layout"]
        host = np.float16 if c["dtype"] == "float16" else ml_dtypes.bfloat16
        rng = np.random.default_rng(42)
        values = {
            "in_global": rng.standard_normal((m, k), dtype=np.float32).astype(host).reshape(-1),
            "out_global": np.zeros(m * k, np.uint8),
            "sf_out": np.zeros(original._sf_numel(m, k, layout), np.uint8),
        }
        if layout == "linear":
            values["total_sf"] = m * (k // original.SF_VEC_SIZE)
        else:
            values["m_rows"] = m
            values["padded_rows"] = original._padded_m(m, layout)
        return values





EXAMPLE = FlashinferMxfp8Quantize()
