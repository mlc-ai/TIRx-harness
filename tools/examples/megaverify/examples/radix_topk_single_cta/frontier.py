# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Single-CTA radix top-k validation matrices: every mode, both collect paths, short and long rows."""

from __future__ import annotations

import os
from contextlib import contextmanager

import ml_dtypes
import numpy as np

from examples.example import META, Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.topk import radix_topk_single_cta as original


def case(label, *, mode="basic", deterministic=False, dtype="float32", rows=2, lengths="full", ties=False,
         row_starts=False, pt_row_starts=False, row_to_batch=False, length=128, k=None, random=False, sms=None):
    """``rows`` rows of ``length`` elements, k = 16 (k = length for basic ``trivial``), on two SMs.

    ``lengths``: ``full`` every row has the full length; ``short`` every row no longer than k; ``mixed`` even
    rows no longer than k, odd rows full; ``tail`` rows 1 to 3 elements short of the full length (a staging
    tail); ``trivial`` basic mode with k equal to the row length.
    ``ties``: the keys take four values, so the k-th value repeats and the equal-to-pivot path collects.
    ``random``: normally distributed keys (the benchmark shapes) instead of an ascending ramp.
    ``sms``: the SM count the launch plan reads (grid = min(sms, rows); rows past the grid loop on its CTAs).
    """
    return {
        "label": label, "mode": mode, "deterministic": deterministic, "dtype": dtype, "rows": rows,
        "lengths": lengths, "ties": ties, "row_starts": row_starts, "pt_row_starts": pt_row_starts,
        "row_to_batch": row_to_batch, "length": length,
        "k": k if k is not None else (length if lengths == "trivial" else 16), "random": random,
        **({"sms": sms} if sms is not None else {}),
    }


@contextmanager
def _sms(count):
    """The SM count the original's launch plan reads (``hardware_num_sms``) while a kernel is built."""
    name = "TIRX_PREPARE_NUM_SMS"
    old = os.environ.get(name)
    if count is not None:
        os.environ[name] = str(count)
    try:
        yield
    finally:
        if count is not None:
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


def _bench(mode, deterministic, rows, length, k, dtype="float32", label=None):
    """A benchmark shape of the original (its 148-SM grid); ``size`` is its element count."""
    series = f"{mode}_{'det' if deterministic else 'nondet'}"
    return {**case(label or f"bench_{series}_r{rows}_l{length}", mode=mode, deterministic=deterministic,
                   dtype=dtype, rows=rows, length=length, k=k, random=True), "series": series, "size": rows * length}


_BENCH_SHAPES = ((8, 8192, 256), (64, 32768, 512), (256, None, 1024))

# The original's benchmark shapes, per path; the largest is its single-CTA maximum length.
_COST_CASES = tuple(
    _bench(mode, det, rows, length or original._max_single_cta_length("float32", det), k)
    for mode, det in (("basic", False), ("basic", True), ("page_table", False))
    for rows, length, k in _BENCH_SHAPES
)

# Upstream on the 150-row and benchmark-grid shapes: Synccheck stops with an incomplete analysis on the original and
# the port.
_PERSISTENT = {"synccheck": "incomplete", "synccheck-port": "incomplete"}
_MAYBE_INCOMPLETE = {"synccheck": ("clean", "incomplete"), "synccheck-port": ("clean", "incomplete")}
# The original's non-deterministic collection ends without a CTA barrier: a CTA's next row stages over s_ordered
# while slower threads still read it. Every frontier with a second main-path row on a CTA shows it.
_CROSS_ROW_RACE = {"racecheck": "error"}

_SMALL_CASES = (
    # sms 1: every row on one CTA, each row's shared memory and select state reused by the next (S1, S6).
    {**case("basic_nondet", rows=3, ties=True, sms=1), "expected_verdicts": _CROSS_ROW_RACE},
    # sms 2, 5 rows: rows 0, 2, 4 on CTA 0 and 1, 3 on CTA 1 (the grid stride).
    case("basic_det_ties", deterministic=True, ties=True, rows=5, sms=2),
    case("basic_trivial", lengths="trivial"),
    case("page_table_nondet_ties", mode="page_table", ties=True, rows=3, sms=1),
    case("page_table_det_mixed", mode="page_table", deterministic=True, lengths="mixed", rows=4, sms=1),
    case("page_table_starts_batch", mode="page_table", row_starts=True, pt_row_starts=True, row_to_batch=True),
    # Rows 0 and 2 copy (no longer than k), rows 1 and 3 select on the same CTA: row 3 stages after row 1's ties.
    {**case("ragged_nondet_mixed", mode="ragged", lengths="mixed", rows=4, sms=1),
     "expected_verdicts": _CROSS_ROW_RACE},
    case("ragged_det_ties", mode="ragged", deterministic=True, ties=True, lengths="tail", rows=3, sms=1),
    case("ragged_short_starts", mode="ragged", lengths="short", row_starts=True),
    case("basic_bf16_det_ties", dtype="bfloat16", deterministic=True, ties=True),
    case("ragged_f16_nondet", mode="ragged", dtype="float16"),
)


def _per_cta(label, mode, deterministic, dtype="float32"):
    """The benchmark's per-CTA work on one CTA: two rows of the single-CTA maximum length (256 rows on 148 CTAs)."""
    return case(label, mode=mode, deterministic=deterministic, dtype=dtype, rows=2, k=1024, random=True, sms=1,
                length=original._max_single_cta_length(dtype, deterministic))


_LARGE_CASES = (
    {**_per_cta("large_basic_nondet_maxchunk", "basic", False),
     "expected_verdicts": {**_MAYBE_INCOMPLETE, **_CROSS_ROW_RACE}},
    {**_per_cta("large_page_table_det_maxchunk", "page_table", True), "expected_verdicts": _MAYBE_INCOMPLETE},
    {**_per_cta("large_bf16_ragged_nondet_maxchunk", "ragged", False, "bfloat16"),
     "expected_verdicts": {**_MAYBE_INCOMPLETE, **_CROSS_ROW_RACE}},
)
# The benchmark's maximum-length rows at their real shape (256 rows on 148 CTAs): the longest 32-bit rows, the
# deterministic page-table rows, the longest 16-bit rows.
_PRESSURE_CASES = tuple(
    {**_bench(mode, det, 256, original._max_single_cta_length(dtype, det), 1024, dtype,
              label=f"pressure_{original._DT_TAG[dtype]}_{mode}_{'det' if det else 'nondet'}_r256_maxchunk"),
     "expected_verdicts": {**_PERSISTENT, **({} if det else _CROSS_ROW_RACE)}}
    for dtype, mode, det in (("float32", "basic", False), ("float32", "page_table", True),
                             ("bfloat16", "ragged", False))
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES

_GPU_BENCH_CASES = tuple(
    config for config in original.BENCH_CONFIGS if config["label"] not in {item["label"] for item in original.CONFIGS}
)


def _config(c):
    trivial = c["lengths"] == "trivial"
    return {
        "dtype": c["dtype"], "mode": c["mode"], "num_rows": c["rows"], "length": c["length"],
        "k": c["k"], "deterministic": c["deterministic"], "row_starts": c["row_starts"],
        "page_table_row_starts": c["pt_row_starts"], "row_to_batch": c["row_to_batch"], "trivial": trivial,
    }


def _is_gpu_case(config):
    return "lengths" not in config


def _params(config):
    """A case's parameters in the original's form."""
    c = original._normalize_config(config) if _is_gpu_case(config) else _config(config)
    return {key: value for key, value in c.items() if key not in META}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("dtype", "mode", "deterministic", "row_starts", "page_table_row_starts", "row_to_batch", "trivial"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_params,
)


_FAULTS = {
    'source_cross_row_race': Fault(
        ('                            # slower threads may still read here.\n'
         '                            bar_sync()\n'
         '                            mk.give(launcher, item, owns=owned)\n'),
        ('                            # slower threads may still read here.\n'
         '                            mk.give(launcher, item, owns=owned)\n'),
        {'basic_nondet': {'verdict': 'error'}, 'ragged_nondet_mixed': {'verdict': 'error'}}),
    'no_barrier_after_reset': Fault(
        ('                        st_shared_u32(s_scalars, 4, txl.uint32(0))\n'
         '                    bar_sync()\n'
         '                    mk.give(launcher, item, owns=owned)\n'),
        ('                        st_shared_u32(s_scalars, 4, txl.uint32(0))\n'
         '                    mk.give(launcher, item, owns=owned)\n'),
        {'basic_nondet': {'verdict': 'error'}}),
    'no_barrier_after_histogram': Fault(
        ('                                atom_shared_add_u32(s_hist, txl.cast(bucket, "int32"), txl.uint32(1))\n'
         '                        bar_sync()\n'
         '                        mk.give(launcher, item, owns=owned)\n'),
        ('                                atom_shared_add_u32(s_hist, txl.cast(bucket, "int32"), txl.uint32(1))\n'
         '                        mk.give(launcher, item, owns=owned)\n'),
        {'basic_bf16_det_ties': {'verdict': 'error'}}),
    'remap_without_barrier': Fault(
        ('                        mk.give(cta_join, row_idx, at=(0,), owns=(indices,))\n'
         '                        mk.give(launcher, item, owns=tuple(p for p in owned if p is not indices))\n'
         '                    else:\n'
         '                        mk.give(launcher, item, owns=owned)\n'
         '                if not deterministic:\n'
         '                    item = row_idx\n'
         '                    tie_scratch = (R(s_ordered[0:row_len]), ADD(s_scalars[4:5]))\n'
         '                    owned = (*tie_scratch, APPEND(out_idx[row_out : row_out + k])) + (\n'
         '                        (APPEND(out_val[row_out : row_out + k]),) if basic else ()\n'
         '                    )\n'
         '                    with mk.task("emit_ties", item):\n'
         '                        mk.take(launcher, item, owns=owned)\n'
         '                        with txl.serial(tx, row_len, step=BLOCK_THREADS, unroll=2) as i:\n'
         '                            key4 = txl.cast(ld_key(s_ordered, i), "uint32")\n'
         '                            with txl.if_(key4 == pivot), txl.then_():\n'
         '                                pos2 = txl.cast(atom_shared_add_u32(s_scalars, 4, txl.uint32(1)), "int32")\n'
         '                                with txl.if_(pos2 < k), txl.then_():\n'
         '                                    _emit(out_idx, out_val, row_out, i, pivot, pos2, offset, basic, ragged, is32, dtype)\n'
         '                        if page_table:\n'
         "                            # The last emission: the indices and the scratch go to the remap's barrier.\n"
         '                            mk.give(cta_join, row_idx, at=(0,), owns=owned)\n'
         '                        else:\n'
         "                            # Not in the source: the next row's staging rewrites s_ordered, which\n"
         '                            # slower threads may still read here.\n'
         '                            bar_sync()\n'
         '                            mk.give(launcher, item, owns=owned)\n'
         '                if page_table:\n'
         "                    # The source's barrier: every thread receives the row's indices, then rewrites its slots.\n"
         '                    # No barrier follows; the indices and the page-table row stay with the task. The\n'
         "                    # non-deterministic collection's scratch, ordered by the barrier, goes back to the launch.\n"
         '                    scratch = () if deterministic else tie_scratch\n'
         '                    with mk.task("remap_selected", row_idx):\n'
         '                        mk.take(cta_join, row_idx, at=(0,), owns=(W(out_idx[row_out : row_out + k]), *scratch))\n'),
        ('                        mk.give(launcher, row_idx, owns=(indices,))\n'
         '                        mk.give(launcher, item, owns=tuple(p for p in owned if p is not indices))\n'
         '                    else:\n'
         '                        mk.give(launcher, item, owns=owned)\n'
         '                if not deterministic:\n'
         '                    item = row_idx\n'
         '                    tie_scratch = (R(s_ordered[0:row_len]), ADD(s_scalars[4:5]))\n'
         '                    owned = (*tie_scratch, APPEND(out_idx[row_out : row_out + k])) + (\n'
         '                        (APPEND(out_val[row_out : row_out + k]),) if basic else ()\n'
         '                    )\n'
         '                    with mk.task("emit_ties", item):\n'
         '                        mk.take(launcher, item, owns=owned)\n'
         '                        with txl.serial(tx, row_len, step=BLOCK_THREADS, unroll=2) as i:\n'
         '                            key4 = txl.cast(ld_key(s_ordered, i), "uint32")\n'
         '                            with txl.if_(key4 == pivot), txl.then_():\n'
         '                                pos2 = txl.cast(atom_shared_add_u32(s_scalars, 4, txl.uint32(1)), "int32")\n'
         '                                with txl.if_(pos2 < k), txl.then_():\n'
         '                                    _emit(out_idx, out_val, row_out, i, pivot, pos2, offset, basic, ragged, is32, dtype)\n'
         '                        if page_table:\n'
         "                            # The last emission: the indices and the scratch go to the remap's barrier.\n"
         '                            mk.give(launcher, row_idx, owns=owned)\n'
         '                        else:\n'
         "                            # Not in the source: the next row's staging rewrites s_ordered, which\n"
         '                            # slower threads may still read here.\n'
         '                            bar_sync()\n'
         '                            mk.give(launcher, item, owns=owned)\n'
         '                if page_table:\n'
         "                    # The source's barrier: every thread receives the row's indices, then rewrites its slots.\n"
         '                    # No barrier follows; the indices and the page-table row stay with the task. The\n'
         "                    # non-deterministic collection's scratch, ordered by the barrier, goes back to the launch.\n"
         '                    scratch = () if deterministic else tie_scratch\n'
         '                    with mk.task("remap_selected", row_idx):\n'
         '                        mk.take(launcher, row_idx, owns=(W(out_idx[row_out : row_out + k]), *scratch))\n'),
        {'page_table_nondet_ties': {'verdict': 'error'}, 'page_table_det_mixed': {'verdict': 'clean'}}),
    'no_barrier_in_scan': Fault(
        ('                                st_shared_pair_u32(s_scan, rake_off2, sel_gt, sel_eq)\n'
         '                                bar_sync()\n'
         '                                with txl.if_(tx < RAKING_THREADS), txl.then_():\n'),
        ('                                st_shared_pair_u32(s_scan, rake_off2, sel_gt, sel_eq)\n'
         '                                with txl.if_(tx < RAKING_THREADS), txl.then_():\n'),
        {'ragged_det_ties': {'verdict': 'error'}}),
    # The deterministic collection's last barrier: the next row on the CTA stages over s_ordered (S1).
    'no_barrier_after_det_emit': Fault(
        '                                bar_sync()\n                    if page_table and deterministic:\n',
        '                    if page_table and deterministic:\n',
        {'basic_det_ties': {'verdict': 'error'}}),
    # Rows no longer than k (S2): the copy loop one slot past k, into the next row's outputs.
    'copy_past_k': Fault(
        '                    with txl.serial(tx, k, step=BLOCK_THREADS) as i2:\n',
        '                    with txl.serial(tx, k + 1, step=BLOCK_THREADS) as i2:\n',
        {'ragged_short_starts': {'verdict': 'error'}}),
    # The persistent grid stride one row short (S6): a CTA's next row is another CTA's.
    'grid_stride_overlap': Fault(
        '            txl.assign(row_idx, row_idx + grid)\n',
        '            txl.assign(row_idx, row_idx + grid - 1)\n',
        {'basic_det_ties': {'verdict': 'error'}}),
    # Every launch take removed.
    'no_launch_take': Fault(
        'mk.take(launcher, ', '(lambda *_, **__: None)(launcher, ', {'basic_nondet': {'verdict': 'error'}}, None),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class RadixTopkSingleCta(Example):
    original, program = original, program
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    meta = frozenset(["sms"])
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/radix_topk_single_cta/plan.md).
    defects = (
        Defect('no CTA barrier after nondet tie collection; next row overwrites s_ordered', kind='sync', ptx='8.7.1', control='source_cross_row_race', upstream='racecheck'),
    )

    def get_kernel(self, module, config):
        c = original._normalize_config(config) if _is_gpu_case(config) else _config(config)
        with _sms(config.get("sms")):
            return module.get_kernel(**c)

    def checker_inputs(self, config):
        c = _config(config)
        rows, length, k, mode = c["num_rows"], c["length"], c["k"], c["mode"]
        row = np.arange(rows)
        row_len = np.full(rows, length, dtype=np.int32)
        if config["lengths"] == "short":
            row_len = np.full(rows, k - 3, dtype=np.int32)
        elif config["lengths"] == "mixed":
            row_len = np.where(row % 2 == 0, k, length).astype(np.int32)
        elif config["lengths"] == "tail":
            row_len = (length - 1 - row % 3).astype(np.int32)
        starts = (row % 8).astype(np.int32) if config["row_starts"] else np.zeros(rows, dtype=np.int32)
        if config["row_starts"]:
            row_len = np.minimum(row_len, length - starts).astype(np.int32)
        batch = original.page_table_batch(rows, config["row_to_batch"])
        aux_elems = original.aux_elements(mode, rows, length, config["row_to_batch"])
        aux = (np.arange(aux_elems, dtype=np.int32) if mode == "page_table"
               else (row * 1000).astype(np.int32) if mode == "ragged" else np.zeros(aux_elems, dtype=np.int32))
        keys = (np.random.default_rng(0).standard_normal(rows * length).astype(np.float32) if config["random"]
                else np.linspace(-1, 1, rows * length, dtype=np.float32))
        if config["ties"]:
            keys = np.round(keys * 1.5) / 1.5
        host = {"float32": np.float32, "float16": np.float16, "bfloat16": ml_dtypes.bfloat16}[c["dtype"]]
        return {
            "inp": keys.astype(host),
            "out_idx": np.zeros(rows * k, dtype=np.int32),
            "out_val": np.zeros(rows * k, dtype=host),
            "aux": aux,
            "lengths_g": row_len,
            "row_starts_g": starts,
            "pt_starts_g": (row % 4).astype(np.int32) if config["pt_row_starts"] else np.zeros(rows, dtype=np.int32),
            "row_to_batch_g": ((row % batch).astype(np.int32) if config["row_to_batch"]
                               else np.zeros(rows, dtype=np.int32)),
            "aux_stride": length,
        }

    def checker_options(self, config):
        return {"num_sm": 148 if "size" in config else 2}


EXAMPLE = RadixTopkSingleCta()
