# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's stable top-k value sort (one CTA per row, in place)."""

from __future__ import annotations

import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from examples.support import helper_fault
from . import program
from tirx_kernels.ported.flashinfer.topk import stable_sort_topk_by_value as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts"}
_HOST = {"float32": np.float32, "float16": np.float16, "bfloat16": ml_dtypes.bfloat16}


def case(dtype, num_rows, k, pattern="unique"):
    return original._cfg(dtype, num_rows, k, pattern)


# Every (BLOCK_THREADS, ITEMS_PER_THREAD) rung: (32, 4) k 2, (64, 8) k 300, (64, 9) k 576, (256, 8) k 2048 with 32-bit
# keys; (32, 8) k 256, (128, 8) k 1024 with 16-bit keys.
_SMALL_CASES = (
    *(case("float32", 2, k) for k in (2, 300, 576, 2048)),
    case("float16", 2, 256),
    case("bfloat16", 2, 1024),
)
# The widest rung on a saturated grid (64 rows of 2048).
_LARGE_CASES = tuple({**c, "label": "large_" + c["label"]} for c in (case("float32", 64, 2048),))
# The benchmark at its real shape: the largest grid (256 rows), 16-bit keys on a saturated grid.
_PRESSURE_CASES = tuple(
    {**c, "label": "pressure_" + c["label"]} for c in (case("float32", 256, 256), case("float16", 64, 512))
)
# Upstream Racecheck asks for review on every frontier, on the original and the erased program alike: the sort's
# shared union is read through one view after a write through another ("stale-name read through pool alias").
_UNION_REVIEW = {"racecheck": "review", "racecheck-port": "review"}
_CHECKER_CASES = tuple({**c, "expected_verdicts": _UNION_REVIEW} for c in _SMALL_CASES + _LARGE_CASES)
_PRESSURE_CASES = tuple({**c, "expected_verdicts": _UNION_REVIEW} for c in _PRESSURE_CASES)


def _cost(label, *, series, size, **kwargs):
    return {**case(**kwargs), "label": label, "series": series, "size": int(size)}


_COST_CASES = tuple(_cost(f"cost_rows{r}", series="rows", size=r, dtype="float32", num_rows=r, k=512) for r in (16, 64, 256))

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=("dtype", "pattern"), covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
                     view=_config)

_FAULTS = {
    # The task's declaration (the launch's take).
    "values_read_only": Fault(
        "                W(out_val[row_base : row_base + k]),\n",
        "                R(out_val[row_base : row_base + k]),\n",
        {"f32_r2_k300": {"verdict": "error"}}),
    # The digit passes reuse the sort's shared union (S1): the next pass ranks over the exchange still being read.
    # The sort's CTA barriers live in the shared helper block_radix_sort.
    "no_pass_barrier": helper_fault(
        "R, W = mk.permission.R, mk.permission.W\n", "emit_block_radix_sort_rolled",
        "tirx_kernels.ported.flashinfer.utils.block_radix_sort",
        "        with txl.if_(begin < num_passes * RADIX_BITS), txl.then_():\n            bar_sync()\n",
        "        with txl.if_(begin < num_passes * RADIX_BITS), txl.then_():\n            pass\n",
        {"f32_r2_k300": {"verdict": "error"}, "f16_r2_k256": {"verdict": "error"}}),
    # Padding past k (S2, S3): the writeback one slot past the row, into the next row's CTA.
    "writeback_past_k": Fault(
        "                with txl.if_(pos3 < k), txl.then_():\n",
        "                with txl.if_(pos3 < k + 1), txl.then_():\n",
        {"f32_r2_k300": {"verdict": "error"}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferStableSortTopkByValue(Example):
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
        rows, k, pattern = int(c["num_rows"]), int(c["k"]), c["pattern"]
        rng = np.random.default_rng(1234)
        if pattern == "tie_heavy":
            values = rng.integers(0, 4, (rows, k)).astype(np.float32)
        elif pattern == "all_equal":
            values = np.full((rows, k), 1.5, np.float32)
        elif pattern == "neg":
            values = -(rng.random((rows, k), dtype=np.float32) * 8 + 0.5)
        else:
            values = rng.standard_normal((rows, k), dtype=np.float32) * 4
        indices = (np.arange(rows * k, dtype=np.int32) % 1_000_003).reshape(rows, k)
        if pattern == "padded":
            values[:, k // 2:] = 0.0
            indices[:, k // 2:] = -1
        return {"out_idx": indices.reshape(-1), "out_val": values.astype(_HOST[c["dtype"]]).reshape(-1)}




EXAMPLE = FlashinferStableSortTopkByValue()
