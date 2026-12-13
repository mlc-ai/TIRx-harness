# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's filtered top-k: the unified kernel and the finalizer, checked as separate
launches (`kernel`: "main" or "finalize")."""

from __future__ import annotations

import ml_dtypes
import numpy as np
from tirx_kernels.ported.flashinfer.topk.radix_topk_single_cta import aux_elements, page_table_batch

from examples.example import Example, Fault, covering
from examples.support import helper_fault
from . import program
from tirx_kernels.ported.flashinfer.topk import filtered_topk as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "kernel", "tag"}
_HOST = {"float32": np.float32, "float16": np.float16, "bfloat16": ml_dtypes.bfloat16}
TIE_SMALL, TIE_LARGE = original.TIE_SMALL, original.TIE_LARGE


def main(*args, **kwargs):
    return {**original._cfg(*args, **kwargs), "kernel": "main"}


def fin(*args, **kwargs):
    config = original._cfg(*args, **kwargs)
    return {**config, "label": "finalize_" + config["label"], "kernel": "finalize"}


_SMALL_CASES = (
    main("float32", "basic", 2, 4096, 256),
    main("float32", "basic", 2, 4096, 256, deterministic=True),
    main("float16", "basic", 2, 2048, 512),
    main("bfloat16", "basic", 2, 4096, 128, pattern="tie_heavy"),
    main("float32", "basic", 1, 131072, 256, pattern="quantized"),
    main("float32", "basic", 2, 4096, 256, tie_break=TIE_SMALL),
    # Ties at the pivot under a tie break: the contiguous collector's block scan runs.
    main("float32", "basic", 2, 4096, 256, tie_break=TIE_SMALL, pattern="tie_heavy"),
    # More threshold-bin ties than SMEM_INPUT_SIZE (16384): the 16-bit refine overflows to its full-row rehistogram.
    main("bfloat16", "basic", 1, 65536, 128, pattern="tie_heavy"),
    main("float32", "basic", 2, 4096, 1),
    main("float32", "basic", 2, 4096, 2048, tie_break=TIE_LARGE),
    main("float32", "page_table", 4, 4096, 256, row_starts=True, page_table_row_starts=True, row_to_batch=True),
    main("float32", "page_table", 2, 4096, 256, deterministic=True),
    main("float32", "ragged", 2, 4096, 256),
    main("float32", "ragged", 2, 4096, 256, trivial=True),
    main("float32", "basic", 2, 4096, 256, dsa_graph_safe=True),
    fin("float32", "basic", 2, 4096, 256, deterministic=True),
    fin("float16", "basic", 2, 4096, 512, deterministic=True),
    fin("float32", "page_table", 4, 4096, 256, tie_break=TIE_SMALL, row_to_batch=True),
    fin("float32", "ragged", 2, 4096, 256, deterministic=True),
)
# The benchmark's heaviest row (524288 elements, one CTA's), and long rows with the largest k.
_LARGE_CASES = tuple({**c, "label": "large_" + c["label"]} for c in (main("float32", "basic", 16, 65536, 2048),
                                                                      main("float32", "basic", 1, 524288, 256,
                                                                           deterministic=True)))
# The benchmark at its real shape: the largest grid (256 rows), the heaviest rows, the 16-bit overflow fallback.
_PRESSURE_CASES = tuple(
    {**c, "label": "pressure_" + c["label"], "kernel": "main"}
    for c in original.BENCH_CONFIGS
    if c["label"] in ("f32_plain_r256_l8192_k256", "f32_plain_det_r2_l524288_k256_endbit",
                      "f16_plain_r2_l131072_k256_tie_heavy")
)
# Upstream verdicts on the finalizer, on the original and the erased program alike: Racecheck asks for review on the
# sort's shared union (read through one view after a write through another); the transform-only finalizer declares
# a shared pool with no allocation, which the upstream NumSim build cannot compile ("cannot find value
# `numsim_cta_shared_backing`").
_UNION_REVIEW = {"racecheck": "review", "racecheck-port": "review"}
_EMPTY_POOL_CRASH = {"racecheck": "crash", "synccheck": "crash", "racecheck-port": "crash", "synccheck-port": "crash"}


# Upstream Synccheck stops at its 10^6 events per run on 256 rows of 8192 (1,118,592 events), on both programs.
_EVENT_LIMIT = {"synccheck": "incomplete", "synccheck-port": "incomplete"}


def _upstream(c):
    if c.get("kernel") != "finalize":
        return _EVENT_LIMIT if c["num_rows"] * c["length"] >= 256 * 8192 else {}
    plan = original._validate(c["dtype"], c["mode"], c["num_rows"], c["length"], c["k"], c["deterministic"],
                              c["tie_break"], c["dsa_graph_safe"])
    return _UNION_REVIEW if plan["finalize"]["sort_local_indices"] else _EMPTY_POOL_CRASH


_CHECKER_CASES = tuple(
    {**c, "expected_verdicts": _upstream(c)} if _upstream(c) else c for c in _SMALL_CASES + _LARGE_CASES
)
_PRESSURE_CASES = tuple({**c, "expected_verdicts": _upstream(c)} if _upstream(c) else c for c in _PRESSURE_CASES)


def _cost(label, *, series, size, **kwargs):
    return {**main(**kwargs), "label": label, "series": series, "size": int(size)}


_COST_CASES = tuple(
    _cost(f"cost_rows{r}", series="rows", size=r, dtype="float32", mode="basic", num_rows=r, length=16384, k=256)
    for r in (4, 16, 64)
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)
_ANCHOR = "R, W = mk.permission.R, mk.permission.W\n"
_HELPERS = "tirx_kernels.ported.flashinfer.utils."
_ENTRY = {"filtered_topk_ops": "emit_filtered_topk_main", "block_radix_sort": "emit_block_radix_sort"}


def _helper(module, old, new, expect, count=1):
    """A control in a shared helper (the kernels' CTA barriers live in ``filtered_topk_ops`` and
    ``block_radix_sort``): the mutant program rebinds the helper's entry to a copy with ``old`` replaced."""
    return helper_fault(_ANCHOR, _ENTRY[module], _HELPERS + module, old, new, {f: "error" for f in expect}, count)


_FAULTS = {
    # ---- the tasks' declarations ----
    "no_candidate_arena": Fault(
        "                (s_hist2, s_indices, s_scal, s_input) + ((s_scan,) if det else ()),\n",
        "                (s_hist2, s_indices, s_scal) + ((s_scan,) if det else ()),\n",
        {"f32_plain_r2_l4096_k256": "error"}),
    "sorted_values_read_only": Fault(
        "            owns += (W(out_val[row_out : row_out + k]),)\n",
        "            owns += (R(out_val[row_out : row_out + k]),)\n",
        {"finalize_f32_plain_det_r2_l4096_k256": "error"}),
    # ---- the CTA barriers (in the helpers) ----
    # S1: the suffix scan's eight ping-pong steps without their barrier.
    "no_scan_step_barrier": _helper(
        "filtered_topk_ops",
        '            st_shared_u32(s_hist2, dst + tx, txl.reinterpret(value, ty="uint32"))\n        bar_sync()\n',
        '            st_shared_u32(s_hist2, dst + tx, txl.reinterpret(value, ty="uint32"))\n',
        ("f32_plain_r2_l4096_k256",)),
    # S2: k resolved by the coarse pass (row 0 of k = 1): the collected indices read without the barrier.
    "no_coarse_exit_barrier": _helper(
        "filtered_topk_ops",
        "                cfg,\n            )\n            bar_sync()\n        with txl.else_():\n",
        "                cfg,\n            )\n        with txl.else_():\n",
        ("f32_plain_r2_l4096_k1",)),
    # S3: ties broken by the CUB-scan collector: its raking reads before every thread placed its count.
    "no_raking_barrier": _helper(
        "filtered_topk_ops",
        "    st_shared_u32(s_scan, off, value)\n    bar_sync()\n",
        "    st_shared_u32(s_scan, off, value)\n",
        ("f32_plain_tsmall_r2_l4096_k256_tie_heavy",)),
    # S5: the fp32 overflow fallback: the next round clears the histogram the last round's pick still reads.
    "no_fallback_round_barrier": _helper(
        "filtered_topk_ops",
        "            bar_sync()\n            with txl.if_(remain == 0), txl.then_():\n",
        "            with txl.if_(remain == 0), txl.then_():\n",
        ("f32_plain_r1_l131072_k256_quantized",)),
    # S5: the 16-bit overflow fallback: the threshold bin re-histogrammed before the histogram is cleared.
    "no_16bit_rehist_barrier": _helper(
        "filtered_topk_ops",
        "            bar_sync()\n            for_each_score(\n                inp,\n                row_in,\n"
        "                tx,\n                row_len,\n                lambda bits, index: body_rehist_threshold_bin(",
        "            for_each_score(\n                inp,\n                row_in,\n"
        "                tx,\n                row_len,\n                lambda bits, index: body_rehist_threshold_bin(",
        ("bf16_plain_r1_l65536_k128_tie_heavy",)),
    # S5: the finalizer's block radix sort: the exchange scatters over the rank counters still being read.
    "no_sort_exchange_barrier": _helper(
        "block_radix_sort",
        "        bar_sync()\n        emit_scatter_to_blocked_u32(xchg_keys, keys, ranks, tx, items_per_thread)\n",
        "        emit_scatter_to_blocked_u32(xchg_keys, keys, ranks, tx, items_per_thread)\n",
        ("finalize_f32_plain_det_r2_l4096_k256",), count=None),
}


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("dtype", "mode", "deterministic", "tie_break", "dsa_graph_safe", "row_starts", "page_table_row_starts",
           "row_to_batch", "trivial", "pattern"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


def _scores(c, rng):
    rows, length, k, pattern = c["num_rows"], c["length"], c["k"], c["pattern"]
    if pattern == "quantized":
        return rng.integers(0, 6, (rows, length)).astype(np.float32)
    if pattern == "tie_heavy":
        return np.where(rng.integers(0, 3, (rows, length)) == 0, 2.0, 1.0).astype(np.float32)
    return rng.standard_normal((rows, length), dtype=np.float32)


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferFilteredTopk(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(['kernel', 'tag'])
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def get_kernel(self, module, config):
        build = module.get_finalize_kernel if config.get("kernel") == "finalize" else module.get_kernel
        return build(**_config(config), backend_config=_OFFLINE_BACKEND)

    def checker_inputs(self, config):
        c = _config(config)
        rows, length, k, mode = c["num_rows"], c["length"], c["k"], c["mode"]
        rng = np.random.default_rng(1234)
        lengths = np.full(rows, length, np.int32)
        if mode != "basic" and c["trivial"]:
            lengths[:] = min(k, length)
        starts = np.zeros(rows, np.int32)
        if mode != "basic" and c["row_starts"]:
            starts = (np.arange(rows) % 8).astype(np.int32)
            lengths = np.maximum(lengths - starts, min(k, length)).astype(np.int32)
        pt_starts = starts.copy() if mode == "page_table" else np.zeros(rows, np.int32)
        if mode == "page_table" and c["page_table_row_starts"]:
            pt_starts = (np.arange(rows) % 4).astype(np.int32)
        r2b = np.zeros(rows, np.int32)
        if mode == "page_table":
            batch = page_table_batch(rows, c["row_to_batch"])
            if c["row_to_batch"]:
                r2b = (np.arange(rows) % batch).astype(np.int32)
            aux, aux_stride = np.arange(batch * length, dtype=np.int32), length
        elif mode == "ragged":
            aux, aux_stride = (np.arange(rows) * length).astype(np.int32), 1
        else:
            aux, aux_stride = np.zeros(1, np.int32), 1
        assert aux.size == aux_elements(mode, rows, length, c["row_to_batch"])
        host = _HOST[c["dtype"]]
        if config.get("kernel") == "finalize":
            # The main kernel's output: each row's selected local indices (a permutation's prefix) and values.
            idx = np.stack([rng.permutation(int(lengths[r]))[:k] for r in range(rows)]).astype(np.int32)
            val = rng.standard_normal((rows, k), dtype=np.float32).astype(host)
            return {"out_idx": idx.reshape(-1), "out_val": val.reshape(-1), "aux": aux, "pt_starts_g": pt_starts,
                    "row_to_batch_g": r2b, "aux_stride": np.int64(aux_stride)}
        return {
            "inp": _scores(c, rng).astype(host).reshape(-1),
            "out_idx": np.zeros(rows * k, np.int32),
            "out_val": np.zeros(rows * k, host),
            "aux": aux,
            "lengths_g": lengths,
            "row_starts_g": starts,
            "pt_starts_g": pt_starts,
            "row_to_batch_g": r2b,
            "aux_stride": np.int64(aux_stride),
        }





EXAMPLE = FlashinferFilteredTopk()
