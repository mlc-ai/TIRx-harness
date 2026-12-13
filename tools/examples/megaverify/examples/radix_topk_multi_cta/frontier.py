# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Multi-CTA radix top-k validation matrices: groups of CTAs per row, the rows looped over the groups."""

from __future__ import annotations

import os
from contextlib import contextmanager

import ml_dtypes
import numpy as np

from examples.example import META, Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.topk import radix_topk_multi_cta as original


def case(label, *, mode="page_table", deterministic=True, ctas=2, rows=1, dtype="float32",
         lengths="full", row_starts=False, pt_row_starts=False, row_to_batch=False, length=None, sms=None):
    """Groups of ``ctas`` CTAs (the length is chosen for that, or ``length``) over ``rows`` rows.

    ``lengths``: ``full`` every row has the full length; ``short`` even rows of max(k + 1, 4000) elements (the
    trailing CTAs get an empty chunk), odd rows full; ``trivial`` every row no longer than k; ``mixed`` even
    rows no longer than k, odd rows full.
    ``sms``: the SM count the launch plan reads (min(sms // ctas, rows) groups; rows past them loop on them).
    """
    return {
        "label": label, "mode": mode, "deterministic": deterministic, "ctas": ctas, "rows": rows,
        "dtype": dtype, "lengths": lengths, "row_starts": row_starts, "pt_row_starts": pt_row_starts,
        "row_to_batch": row_to_batch, **({"length": length} if length is not None else {}),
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


# Marker erasure is not the source: the accepted port replaces the meeting
# fences with the Counter's release adds and orders the last arriver's cleanup.

_SMALL_CASES = (
    # sms 2: one group of two CTAs takes both rows (8 histogram generations on the three-slot ring).
    case("page_table_det", rows=2, sms=2),
    # sms 4: two groups; group 0 takes rows 0, 2, 4 (12 generations), group 1 rows 1, 3.
    case("basic_nondet", mode="basic", deterministic=False, rows=5, sms=4),
    # One group: rows 0 and 2 are copied, rows 1 and 3 select. The original's every-CTA short-row copy races on
    # out_idx; the port copies from CTA 0.
    {**case("ragged_mixed", mode="ragged", rows=4, lengths="mixed", row_starts=True, sms=2),
     "expected_verdicts": {"racecheck": "error"}},
    # Three CTAs a group: row 0 (4000 elements) is a partial chunk on CTA 0 and an empty one on CTAs 1 and 2.
    case("ragged_nondet_empty_chunk", mode="ragged", deterministic=False, ctas=3, rows=2, lengths="short"),
    case("page_table_nondet_starts_batch", deterministic=False, rows=2, row_starts=True, pt_row_starts=True,
         row_to_batch=True),
    case("basic_f16_det", mode="basic", dtype="float16", rows=2, sms=2),
    # k = length: every CTA copies its chunk; only the exit meeting.
    case("basic_det_trivial", mode="basic", lengths="trivial"),
)
# The benchmark's widest group (ten CTAs a row, 524288 elements) at its real shape: two groups of one row each.
_LARGE_CASES = (case("large_basic_nondet_l524288", mode="basic", deterministic=False, ctas=10, rows=2,
                     length=524288),)
# The benchmark's 148-row shapes at their real size: 74 groups of two CTAs, two rows each.
_PRESSURE_CASES = (
    case("pressure_f32_basic_nondet_r148", mode="basic", deterministic=False, rows=148),
    case("pressure_f32_page_table_det_r148", rows=148),
    case("pressure_bf16_ragged_nondet_r148", mode="ragged", deterministic=False, dtype="bfloat16", rows=148),
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES

def upstream_smem_misaligned(config):
    """The pinned tirx-lite pool places ``s_last`` (uint32) right after an odd-length 16-bit ``s_ordered``
    without 4-byte alignment, so the original itself faults with a misaligned address on these configs;
    the old toolchain aligned it."""
    c = original._normalize_config(config)
    plan = original._validate(c["dtype"], c["mode"], c["num_rows"], c["length"], c["k"], c["deterministic"],
                              c["row_starts"] and c["mode"] != "basic")
    return original.dtype_bytes(c["dtype"]) == 2 and plan["chunk_size"] % 2 == 1


_GPU_BENCH_CASES = tuple(
    config for config in original.BENCH_CONFIGS if not upstream_smem_misaligned(config))

def _config(c):
    dtype, mode, rows = c["dtype"], c["mode"], c["rows"]
    length = c.get("length") or original.length_for(dtype, c["deterministic"], c["ctas"],
                                                    16 // original.dtype_bytes(dtype))
    assert length is not None, f"no {dtype} length with {c['ctas']} CTAs a group"
    k = length if (mode == "basic" and c["lengths"] == "trivial") else 256
    return {
        "dtype": dtype, "mode": mode, "num_rows": rows, "length": length, "k": k,
        "deterministic": c["deterministic"], "row_starts": c["row_starts"],
        "page_table_row_starts": c["pt_row_starts"], "row_to_batch": c["row_to_batch"],
        "trivial": c["lengths"] == "trivial", "short_rows": c["lengths"] == "short",
        "reuse_workspace": False,
    }


def _is_gpu_case(config):
    return "ctas" not in config


def _gpu_config(config):
    """A case in the original's own form: a checker frontier through ``_config``, then the original's defaults."""
    return original._normalize_config(config if _is_gpu_case(config) else _config(config))


def _params(config):
    """A case's parameters in the original's form."""
    return {key: value for key, value in _gpu_config(config).items() if key not in META}


# The original's configurations that run on the GPU and, with the frontiers, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    tuple(c for c in original.CONFIGS if not upstream_smem_misaligned(c)),
    pairs=("dtype", "mode", "deterministic", "row_starts", "page_table_row_starts", "row_to_batch", "trivial",
           "short_rows", "reuse_workspace"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_params,
)


_FAULTS = {
    # ---- the repairs (the original's defects) ----
    'every_cta_copies_ragged_short_row': Fault(
        "                                with txl.if_(cta_in_group == 0), txl.then_():\n"
        "                                    with txl.serial(tx, k, step=BLOCK_THREADS) as i2:",
        "                                with txl.if_(txl.bool(True)), txl.then_():\n"
        "                                    with txl.serial(tx, k, step=BLOCK_THREADS) as i2:",
        {'ragged_mixed': {'verdict': 'error', 'pattern': 'overlap|unordered'}}),
    'no_barrier_after_equal': Fault(
        "                            # The source has this barrier only before the page-table remap (records/radix_topk_multi_cta/plan.md).\n"
        "                            bar_sync()\n",
        "                            pass  # validation fault: removed the barrier ending equal\n",
        {'basic_nondet': {'verdict': 'error'}, 'page_table_nondet_starts_batch': {'verdict': 'error'}}),
    'no_cleanup_take': Fault(
        "                    mk.take(meet, meet_id(), at=meet_at(), owns=cleared)\n",
        "                    pass  # validation fault: removed the cleanup take\n",
        {'ragged_mixed': {'verdict': 'error', 'pattern': 'permission'},
         'basic_det_trivial': {'verdict': 'error', 'pattern': 'permission'}}),
    # ---- the meetings (S4): both CTA barriers around phase += 1, a poll one arrival short ----
    'no_meeting_barriers': Fault(
        "                mk.take(meet, meet_id(), at=meet_at(), owns=owns)\n"
        "            if join is None:\n"
        "                bar_sync()\n"
        "            else:\n"
        "                mk.take(cta_join, join[0], at=(0,), owns=join[1])\n"
        "            txl.assign(phase, phase + txl.int32(1))\n"
        "            bar_sync()\n",
        "                mk.take(meet, meet_id(), at=meet_at(), owns=owns)\n"
        "            txl.assign(phase, phase + txl.int32(1))\n",
        {'page_table_det': {'verdict': 'error', 'pattern': 'permission'}}),
    'early_meeting_poll': Fault(
        "                mk.take(meet, meet_id(), at=meet_at(), owns=owns)\n",
        "                mk.take(meet, meet_id(), at=(arrival_word, (phase + 1) * ctas_per_group - 1), owns=owns)\n",
        {'basic_nondet': {'verdict': 'error'}}),
    # ---- the histogram ring (S1): CTA 0 zeroes the slot the group still reads ----
    'ring_slot_zeroed_early': Fault(
        "                            G + txl.int32(1), txl.int32(3)\n",
        "                            G + txl.int32(2), txl.int32(3)\n",
        {'page_table_det': {'verdict': 'error'}, 'basic_f16_det': {'verdict': 'error'}}),
    # ---- the deterministic emission's last barrier: the remap meeting, then other CTAs read the slices ----
    'no_barrier_before_det_end_row': Fault(
        "                                    bar_sync()\n                            end_row()\n",
        "                            end_row()\n",
        {'page_table_det': {'verdict': 'error'}}),
    # ---- empty and partial chunks (S2, S3): every CTA stages a whole chunk. Out of bounds when the last row starts
    # past 0 (row_starts); otherwise the over-read stays in row 0's padding, which the take covers. ----
    'chunk_past_row': Fault(
        "                        txl.assign(actual, txl.min(txl.int32(chunk), row_len - chunk_start))\n",
        "                        txl.assign(actual, txl.int32(chunk))\n",
        {'ragged_mixed': {'verdict': 'error'}}),
    # ---- the row loop over the groups (S6): one group short, so two groups take the same rows ----
    'group_stride_overlap': Fault(
        "            row_idx = group_id + it * txl.int32(num_groups)\n",
        "            row_idx = group_id + it * txl.int32(num_groups - 1)\n",
        {'basic_nondet': {'verdict': 'error'}}),
    'no_launch_take': Fault(
        'mk.take(launcher, ', '(lambda *_, **__: None)(launcher, ', {'basic_nondet': {'verdict': 'error'}}, None),
    # ---- the Counter link contracts (TIRx-harness tools/docs/megaverify/impl-contracts.md): one precondition
    # broken each ----
    'contract_c_count': Fault(
        '            return arrival_word, (phase + 1) * ctas_per_group\n',
        '            return arrival_word, phase + 1\n',
        {'page_table_det': {'verdict': 'error',
                            'pattern': r'take of state\[\d+:\d+\] \(W\) from its link: .*have 2 live \w+ shares of '
                                       r'which 1 are given to it|a give binds generation .* of Counter link \d+ '
                                       r'handoff \d+ after that handoff released'}}),
    # Without the marker the reset's store is outside the protocol: C-excl, known from the link's declaration
    # whichever operation is delivered first.
    'contract_c_reset_presence': Fault(
        '                    mk.init(meet, at=arrival_word)\n', '                    pass\n',
        {'page_table_det': {'verdict': 'error',
                            'pattern': r'C-reset: Counter word .* counted from its launch value but the launch does '
                                       r'not end with its reset|accesses a Counter word outside its protocol '
                                       r'\(C-excl\)'}}),
    'contract_c_excl': Fault(
        '                mk.take(launcher, 0, owns=(*scratch, *inputs, *between_rows))\n',
        '                mk.take(launcher, 0, owns=(*scratch, *inputs, *between_rows))\n'
        '                st_global_u32(state, arrival_word, txl.uint32(0))\n',
        {'page_table_det': {'verdict': 'error', 'pattern': r'write of .* in Task "between" .*: no permission covers it'}}),
}


class RadixTopkMultiCta(Example):
    original, program = original, program
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    meta = frozenset(["sms"])
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/radix_topk_multi_cta/plan.md).
    defects = (
        Defect('every CTA copies a short row: write/write race on out_idx', kind='same-value', ptx='8.7.1', control='every_cta_copies_ragged_short_row', upstream='racecheck'),
        Defect('equal lacks closing CTA barrier: s_ordered reuse race', kind='sync', ptx='8.7.1', control='no_barrier_after_equal'),
        Defect('last arriver clears workspace without acquire', kind='sync', ptx='8.7.1', control='no_cleanup_take'),
    )

    def get_kernel(self, module, config):
        with _sms(config.get("sms")):
            return module.get_kernel(**_gpu_config(config))

    def checker_inputs(self, config):
        c = _config(config)
        rows, length, k = c["num_rows"], c["length"], c["k"]
        lengths = config["lengths"]
        row = np.arange(rows)
        row_len = np.full(rows, length, dtype=np.int32)
        if lengths == "short":
            row_len = np.where(row % 2 == 0, max(k + 1, 4000), length).astype(np.int32)
        elif lengths == "trivial":
            row_len = np.full(rows, min(k, length), dtype=np.int32)
        elif lengths == "mixed":
            row_len = np.where(row % 2 == 0, k, length).astype(np.int32)
        starts = (row % 8).astype(np.int32) if config["row_starts"] else np.zeros(rows, dtype=np.int32)
        if config["row_starts"]:
            row_len = np.maximum(row_len - starts, k).astype(np.int32)
        batch = original.page_table_batch(rows, config["row_to_batch"])
        aux_elems = original.aux_elements(c["mode"], rows, length, config["row_to_batch"])
        aux = (np.arange(aux_elems, dtype=np.int32) if c["mode"] == "page_table"
               else np.zeros(aux_elems, dtype=np.int32))
        host = {"float32": np.float32, "float16": np.float16, "bfloat16": ml_dtypes.bfloat16}[c["dtype"]]
        return {
            "inp": np.linspace(-1, 1, rows * length, dtype=np.float32).astype(host),
            "out_idx": np.zeros(rows * k, dtype=np.int32),
            "out_val": np.zeros(rows * k, dtype=host),
            "aux": aux,
            "lengths_g": row_len,
            "row_starts_g": starts,
            "pt_starts_g": ((row % 4).astype(np.int32) if config["pt_row_starts"]
                            else np.zeros(rows, dtype=np.int32)),
            "row_to_batch_g": ((row % batch).astype(np.int32) if config["row_to_batch"]
                               else np.zeros(rows, dtype=np.int32)),
            "state": np.zeros(original.WORKSPACE_WORDS, dtype=np.uint32),
            "aux_stride": length,
        }

    def checker_options(self, config):
        # The SM count the launch plan assumed: every group resident (a group's CTAs wait for each other).
        return {"num_sm": config.get("sms", 148)}





EXAMPLE = RadixTopkMultiCta()
