# This file is a TIRx port of code from MSA
# (https://github.com/MiniMax-AI/MSA @ 80434d7f), Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for MSA's sparse-attention forward split-slot preparation kernel."""

from __future__ import annotations


import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.msa import sparse_prepare_fwd_split_atomic as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "target", "every", "invalid", "spare_ctas"}


def case(label, *, batch, seqlen_k, seqlen_q=None, head_kv=1, topk=64, blk_kv=128, pattern="uniform", target=8,
         every=3, invalid=0, spare_ctas=2):
    """Row ``r`` of head ``h`` references the queries ``q`` with ``(q + r + h) % every == 0``; ``invalid`` of each
    row's entries are -1 (the guard skips them); ``spare_ctas`` grid CTAs past ``work_count`` exit at once."""
    config = original._case(label=label, batch=batch, seqlen_q=seqlen_q or seqlen_k, seqlen_k=seqlen_k,
                            head_kv=head_kv, qhead_per_kv=8, topk=topk, blk_kv=blk_kv, seqlen_pattern=pattern)
    return {**config, "target": target, "every": every, "invalid": invalid, "spare_ctas": spare_ctas}


_SMALL_CASES = (
    case("uniform_b2_h2", batch=2, seqlen_k=512, seqlen_q=64, head_kv=2),
    case("varlen_b3", batch=3, seqlen_k=512, seqlen_q=96, pattern="varlen", target=5),
    # More edges in a row than CTA threads: three rows of 300 edges (a batch's queries are at most its keys), one
    # item each; threads 0-43 loop a second, partial stride.
    case("long_rows", batch=1, seqlen_k=384, seqlen_q=300, every=1, target=600),
    # Degrees above topk: the capacity guard drops the extra edges' stores; invalid (-1) q indices.
    case("over_topk_invalid", batch=1, seqlen_k=1024, seqlen_q=32, every=1, topk=3, invalid=2),
)
# The original's largest benchmark shape: a 131072-token prefill, one kv head.
_LARGE_CASES = (case("large_prefill_b1_k131072_h1", batch=1, seqlen_k=131072, seqlen_q=4096, every=16,
                    target=64, topk=1024),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark's largest grid: 128 decode batches of 512 rows at four kv heads, a work item a row.
_PRESSURE_CASES = (case("pressure_decode_b128_k65536_h4", batch=128, seqlen_k=65536, seqlen_q=8, head_kv=4,
                        topk=32),)


def _cost(n):
    return {**case(f"cost_rows{n}", batch=1, seqlen_k=128 * n, seqlen_q=512, head_kv=2, every=8, target=16,
                   topk=n), "series": "rows", "size": n}


_COST_CASES = tuple(_cost(n) for n in (64, 128, 256))
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


_GPU_ONLY = covering(original.CONFIGS, covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=_config)

_FAULTS = {
    # The threads read thread 0's row before the barrier.
    "no_publish_wait": Fault(
        "        bar_sync()\n",
        "",
        {"uniform_b2_h2": {"verdict": "error"}}),
    # The row's split slots written without their permission.
    "no_edge_take": Fault(
        "            W(k2q_qsplit_indices[edges : edges + txl.max(row_count, 0)]),\n",
        "",
        {"long_rows": {"verdict": "error"}}),
    # The split counters incremented without their permission.
    "no_counter_take": Fault(
        "        ADD(split_counts[:]),\n",
        "",
        {"uniform_b2_h2": {"verdict": "error"}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class MsaSparsePrepareFwdSplitAtomic(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(['every', 'invalid', 'spare_ctas', 'target'])
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def checker_inputs(self, c):
        seqlens_k = original._seqlens_k(c["batch"], c["seqlen_k"], c["blk_kv"], c["seqlen_pattern"])
        seqlens_q = original._seqlens_q(seqlens_k, c["seqlen_q"])
        batch_of_row, level_of_row = original.row_coords(seqlens_k, c["blk_kv"])
        rows, heads, target = len(batch_of_row), c["head_kv"], c["target"]
        cu_q = np.zeros(len(seqlens_q) + 1, np.int32)
        cu_q[1:] = np.cumsum(seqlens_q)
        row_ptr = np.zeros((heads, rows + 1), np.int32)
        entries = [[] for _ in range(heads)]
        for h in range(heads):
            for r in range(rows):
                qs = [q for q in range(seqlens_q[batch_of_row[r]]) if (q + r + h) % c["every"] == 0]
                qs[: c["invalid"]] = [-1] * min(c["invalid"], len(qs))
                entries[h] += qs
                row_ptr[h, r + 1] = len(entries[h])
        nnz = max(1, max(len(e) for e in entries))
        q_indices = np.full((heads, nnz), -1, np.int32)
        for h in range(heads):
            q_indices[h, : len(entries[h])] = entries[h]
        work = []
        for r in range(rows):
            for h in range(heads):
                count = int(row_ptr[h, r + 1] - row_ptr[h, r])
                for begin in range(0, count, target):
                    work.append((h, r, begin, min(target, count - begin), batch_of_row[r], level_of_row[r]))
        capacity = len(work) + c["spare_ctas"]
        metadata = np.zeros((capacity, original.WORK_FIELDS), np.int32)
        metadata[: len(work)] = np.array(work, np.int32).reshape(-1, original.WORK_FIELDS)
        total_q = int(cu_q[-1])
        return {
            "k2q_row_ptr": row_ptr.reshape(-1),
            "k2q_q_indices": q_indices.reshape(-1),
            "scheduler_metadata": metadata.reshape(-1),
            "work_count": np.array([len(work)], np.int32),
            "k2q_qsplit_indices": np.zeros(heads * nnz, np.int32),
            "split_counts": np.zeros(max(total_q, 1) * heads, np.int32),
            "cu_seqlens_q": cu_q,
            "total_rows": np.int32(rows),
            "num_batches": np.int32(len(seqlens_k)),
            "work_capacity": np.int32(capacity),
            "nnz_capacity": np.int32(nnz),
            "total_q": np.int32(total_q),
            "num_heads_kv": np.int32(heads),
            "max_seqlen_q": np.int32(max(seqlens_q)),
            "topk": np.int32(c["topk"]),
        }


EXAMPLE = MsaSparsePrepareFwdSplitAtomic()
