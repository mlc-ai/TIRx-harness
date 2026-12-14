# This file is a TIRx port of code from MSA
# (https://github.com/MiniMax-AI/MSA @ 80434d7f), Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for MSA's sparse-attention flat-schedule preparation kernel."""

from __future__ import annotations


import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.msa import sparse_prepare_flat_schedule as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "target", "max_count"}
_NUM_SMS = 148


def case(label, *, batch, seqlen_k, head_kv=1, seqlen_q=None, topk=8, qhead_per_kv=8, blk_kv=128,
         pattern="uniform", target=None, max_count=6):
    """``target`` fixes the chunk size (None: the host's balanced target); row fanouts are drawn in
    ``0 .. max_count`` (a row's sink block gets ``max_count`` too)."""
    config = original._case(label=label, batch=batch, seqlen_q=seqlen_q or seqlen_k, seqlen_k=seqlen_k,
                            head_kv=head_kv, qhead_per_kv=qhead_per_kv, topk=topk, blk_kv=blk_kv,
                            seqlen_pattern=pattern)
    return {**config, "target": target, "max_count": max_count}


_SMALL_CASES = (
    # Rows split into up to three chunks of 2: lanes 0-2 of a warp each claim a slot.
    case("uniform_b2_h2_split", batch=2, seqlen_k=512, head_kv=2, target=2),
    # Ragged batches: the level bands differ, the decode's binary search does real work.
    case("varlen_b5_h1", batch=5, seqlen_k=640, pattern="varlen", target=3),
    # More than 32 chunks in a row: lanes loop.
    case("long_rows_b1", batch=1, seqlen_k=256, target=1, max_count=40),
    # Rows with no fanout emit nothing; a grid tail of warps without a row.
    case("sparse_b3_h3", batch=3, seqlen_k=384, head_kv=3, target=4, max_count=1),
)
# The original's largest benchmark shape: one 131072-token prefill, one kv head (1024 rows).
_LARGE_CASES = (case("large_prefill_b1_k131072_h1", batch=1, seqlen_k=131072, max_count=600),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark's largest grid: 128 decode batches of 512 rows at four kv heads (65536 CTAs).
_PRESSURE_CASES = (case("pressure_decode_b128_k65536_h4", batch=128, seqlen_q=8, seqlen_k=65536, head_kv=4,
                        qhead_per_kv=16, topk=32),)


def _cost(n):
    return {**case(f"cost_rows{n}", batch=1, seqlen_k=128 * n, head_kv=2, target=4, max_count=12),
            "series": "rows", "size": n}


_COST_CASES = tuple(_cost(n) for n in (256, 512, 1024))
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _schedule_inputs(config):
    c = config
    seqlens_k = original._seqlens_k(c["batch"], c["seqlen_k"], c["blk_kv"], c["seqlen_pattern"])
    batch_of_row, level_of_row = original.row_coords(seqlens_k, c["blk_kv"])
    rows = len(batch_of_row)
    total_q = sum(original._seqlens_q(seqlens_k, c["seqlen_q"]))
    rng = np.random.default_rng(1234)
    counts = rng.integers(0, c["max_count"] + 1, (c["head_kv"], rows))
    counts[:, np.array(level_of_row) == 0] = c["max_count"]
    target = c["target"] or original.target_q_per_cta(
        total_q=total_q, topk=c["topk"], blk_kv=c["blk_kv"], head_kv=c["head_kv"],
        qhead_per_kv=c["qhead_per_kv"], num_sms=_NUM_SMS)
    chunks = int(np.where(counts > 0, (counts + target - 1) // target, 0).sum())
    capacity = max(chunks, original.flat_schedule_capacity(total_rows=rows, total_q=total_q, topk=c["topk"],
                                                           head_kv=c["head_kv"], target=target))
    k2q = np.zeros((c["head_kv"], rows + 1), np.int32)
    k2q[:, 1:] = counts.cumsum(axis=1)
    return seqlens_k, rows, k2q, target, capacity


_GPU_ONLY = covering(original.CONFIGS, covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda c: {k: v for k, v in c.items() if k not in _META})

_FAULTS = {
    # The slot table written without its permission.
    "no_table": Fault(
        "        APPEND(scheduler_metadata[:]),\n",
        "",
        {"uniform_b2_h2_split": {"verdict": "error"}}),
    # Lane 0 reads the CSR bounds of the next row too: one past its permission.
    "short_bounds": Fault(
        "R(k2q_row_ptr[lo : lo + txl.if_then_else(decodes, 2, 0)])",
        "R(k2q_row_ptr[lo : lo + txl.if_then_else(decodes, 1, 0)])",
        {"varlen_b5_h1": {"verdict": "error"}}),
    # The grid-tail guard dropped: lane 0 of a warp without a row decodes one it has no permission for.
    "no_tail_guard": Fault(
        "    with txl.if_(row_head_idx < total_row_heads), txl.then_():\n",
        "    with txl.if_(row_head_idx >= 0), txl.then_():\n",
        {"sparse_b3_h3": {"verdict": "error"}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class MsaSparsePrepareFlatSchedule(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(['max_count', 'target'])
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def checker_inputs(self, config):
        seqlens_k, rows, k2q, target, capacity = _schedule_inputs(config)
        cu = np.zeros(len(seqlens_k) + 1, np.int32)
        cu[1:] = np.cumsum(seqlens_k)
        return {
            "k2q_row_ptr": k2q.reshape(-1),
            "cu_seqlens_k": cu,
            "scheduler_metadata": np.zeros(capacity * original.WORK_FIELDS, np.int32),
            "work_count": np.zeros(1, np.int32),
            "total_rows": np.int32(rows),
            "num_batches": np.int32(len(seqlens_k)),
            "target": np.int32(target),
            "work_capacity": np.int32(capacity),
            "num_heads_kv": np.int32(config["head_kv"]),
            "blk_kv": np.int32(config["blk_kv"]),
        }


EXAMPLE = MsaSparsePrepareFlatSchedule()
