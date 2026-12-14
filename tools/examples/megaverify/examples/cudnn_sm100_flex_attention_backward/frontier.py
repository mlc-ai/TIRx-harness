# Copyright (c) 2025, Ted Zadouri, Markus Hoehnerbach, Jay Shah, Tri Dao.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ edc7c2833327d699d70b616c6f264b6ae92599b2), Copyright (c) 2025, Ted Zadouri, Markus Hoehnerbach, Jay Shah, Tri Dao.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 Flex Attention backward main kernel (the one-CTA kernel and the cooperative
two-CTA D128/D192 kernels)."""

from __future__ import annotations

import math

import ml_dtypes
import numpy as np
from tirx_kernels.ported.cudnn.flex_attention import flex_attention_backward_sm100 as spec

from examples.example import META, Defect, Example, Fault, covering, warned
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.flex_attention._flex_attention_backward_sm100 import kernel as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}


def case(label, **overrides):
    return spec._config(label, **overrides)


def _cooperative(c):
    return (int(c["head_dim"]), int(c["head_dim_v"])) in ((128, 128), (192, 128))


def _lengths(c):
    b = int(c["batch"])
    if c["varlen"]:
        return tuple(int(x) for x in c["seqlen_q"]), tuple(int(x) for x in c["seqlen_kv"])
    return (int(c["seqlen_q"]),) * b, (int(c["seqlen_kv"]),) * b


def _attended(c, q_length, k_length, sample, mask_head):
    """The sample's (queries, keys) mask of one mask head: data._make_endpoints on the CPU, decoded as the source
    does (``[0, e0)`` then ``[e1, e2)``, ``[e3, e4)``, ...)."""
    from tirx_kernels.ported.cudnn.flex_attention._flex_attention_backward_sm100 import data

    if q_length == k_length and c["mask_type"] in data._PRODUCTION_MASKS:
        ends = data._production_endpoints(c["mask_type"], q_length)
    else:
        ends = data._sample_endpoints(c["mask_type"], q_length, k_length, int(c.get("mask_nfunc", 1)),
                                      sample * int(c["num_q_heads"]) + mask_head)
    ends = ends.numpy().astype(np.int64)
    keys = np.arange(k_length, dtype=np.int64)[None, :]
    mask = keys < ends[0][:, None]
    for i in range(1, ends.shape[0] - 1, 2):
        mask |= (keys >= ends[i][:, None]) & (keys < ends[i + 1][:, None])
    return mask


def _plan(c):
    """The backward K2Q plan of the source (``mask_block_cnt/idx/offset``, ``full_block_*``, packed masks and dQ
    write orders), built on the CPU from the configuration's mask: per (mask head, sample, key task), the query
    blocks that attend the task, partial (with the source's per-thread mask words) or full, ascending; the
    write order of a query block's tasks follows the launch order of their CTAs."""
    cooperative = _cooperative(c)
    ktile = 256 if cooperative else 128
    ranks = 2 if cooperative else 1
    q_lengths, k_lengths = _lengths(c)
    batch, heads = int(c["batch"]), int(c["num_q_heads"])
    mask_heads = heads if "per_head" in c.get("mask_head_mode", "broadcast") else 1
    q_blocks = [(n + 127) // 128 for n in q_lengths]
    tasks = [(n + ktile - 1) // ktile for n in k_lengths]
    # The dQ write rank of a (query block, key block) edge: its place among the query block's key blocks, descending
    # when deterministic (cuDNN planner: dispatch.py spt = deterministic and not use_hd256; plan/kernels/common.py
    # _dq_write_rank reverses the rank under spt). Not deterministic: the kernel reads no rank.
    descending = bool(c["deterministic"])
    rows = []  # per plan row: (partial edges, full edges), each a list of (q block, words or None, order)
    for mask_head in range(mask_heads):
        for sample in range(batch):
            ql, kl = q_lengths[sample], k_lengths[sample]
            mask = _attended(c, ql, kl, sample, mask_head)
            padded = np.zeros((q_blocks[sample] * 128, tasks[sample] * ktile), bool)
            padded[:ql, :kl] = mask
            blocks = padded.reshape(q_blocks[sample], 128, tasks[sample], ktile)
            visits = {}
            sample_rows = []
            for task in range(tasks[sample]):
                partial, full = [], []
                for qb in range(q_blocks[sample]):
                    tile = blocks[qb, :, task, :]
                    if not tile.any():
                        continue
                    whole = tile.all() and (qb + 1) * 128 <= ql and (task + 1) * ktile <= kl
                    if whole:
                        full.append([qb, None])
                    else:
                        # Thread ctid (key row crow = ctid % 128 of rank r, query column group wg = ctid // 128):
                        # word rep, bit j holds key task*ktile + r*128 + crow, query qb*128 + wg*32 + rep*64 + j.
                        t = tile.T.reshape(ranks, 128, 2, 2, 32)  # (rank, crow, rep, wg, bit) over keys x queries
                        t = t.transpose(0, 3, 1, 2, 4)  # (rank, wg, crow, rep, bit)
                        words = (t.astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)
                        partial.append([qb, words.reshape(ranks, 256 * 2)])
                    visits.setdefault(qb, []).append(task)
                sample_rows.append((partial, full))
            for qb, visitors in visits.items():
                order = sorted(visitors, reverse=descending)
                for task in visitors:
                    for edge in sample_rows[task][0] + sample_rows[task][1]:
                        if edge[0] == qb:
                            edge.append(order.index(task))
            rows.extend(sample_rows)
    counts = {"partial_count": [], "full_count": [], "partial_offset": [], "full_offset": []}
    index = {"partial": [], "full": []}
    orders = {"partial": [], "full": []}
    masks = []
    for partial, full in rows:
        for kind, edges in (("partial", partial), ("full", full)):
            counts[kind + "_count"].append(len(edges))
            counts[kind + "_offset"].append(len(index[kind]))
            index[kind].extend(e[0] for e in edges)
            orders[kind].extend(e[2] for e in edges)
        masks.extend(e[1] for e in partial)
    i32 = lambda x: np.asarray(x or [0], np.int32)  # noqa: E731
    cu_k_blocks = np.concatenate(([0], np.cumsum(tasks))).astype(np.int32)
    return {**{k: i32(v) for k, v in counts.items()},
            "partial_index": i32(index["partial"]), "full_index": i32(index["full"]),
            "dq_write_order": i32(orders["partial"]), "dq_write_order_full": i32(orders["full"]),
            "packed_mask": (np.concatenate([m.reshape(-1) for m in masks]) if masks else np.zeros(1, np.uint32)),
            "cu_k_blocks": cu_k_blocks}


def _values(rng, n, dtype):
    numpy_type = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.float16
    return aligned_copy((0.125 * rng.standard_normal(n, dtype=np.float32)).astype(numpy_type))


def _tensor_map(base, dtype, shape, strides, box, swizzle):
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    return TensorMap(base=base, dtype=dtype, global_shape=shape, global_strides=strides, box_shape=box,
                     element_strides=(1,) * len(shape), swizzle=swizzle, fill_mode="none").numpy()


_SWIZZLE = {16: "32B", 32: "64B", 64: "128B"}


_SMALL_CASES = (
    # ---- the one-CTA kernel ----
    # Causal MHA at exact dimensions (the TMA-stored dK/dV epilogue): 4 query blocks and 4 key tasks, partial
    # diagonal and full edges, up to 4 edges a task (both Q stages and the one-stage rings reused), a 45-query tail,
    # and an empty key task (keys past the queries: the zero fill).
    case("d64_causal_mha", seqlen_q=429, seqlen_kv=513, num_q_heads=2, num_kv_heads=2, head_dim=64, head_dim_v=64,
         mask_type="causal"),
    # Deterministic GQA at padded dimensions (FP32 dK/dV accumulators): per-head mixed masks, both semaphore
    # orders (dQ per query block, dK/dV per key block and query head), batch 2.
    case("d40_dv72_det_gqa2_mixed", batch=2, seqlen_q=257, seqlen_kv=260, num_q_heads=4, num_kv_heads=2,
         head_dim=40, head_dim_v=72, dtype="float16", deterministic=True, mask_type="mixed",
         mask_head_mode="per_head", mask_nfunc=19),
    # Varlen, deterministic, D8 (the source's descending-K schedule), GQA: a one-query sample.
    case("d8_dv24_varlen_det_gqa2_local", batch=2, seqlen_q=(257, 1), seqlen_kv=(129, 257), num_q_heads=2,
         num_kv_heads=1, head_dim=8, head_dim_v=24, dtype="float16", deterministic=True, varlen=True,
         mask_type="local", mask_head_mode="segment_local"),
    # Varlen MHA at exact dimensions (the vector-stored dK/dV epilogue and its zero fill), not deterministic (the
    # source's head-major varlen schedule).
    case("d64_dv32_varlen_mha_document", batch=2, seqlen_q=(300, 70), seqlen_kv=(390, 130), num_q_heads=2,
         num_kv_heads=2, head_dim=64, head_dim_v=32, varlen=True, mask_type="document_causal"),
    # Varlen MHA, deterministic, D32 (the plain varlen schedule; dQ orders only).
    case("d32_varlen_det_mha_sink", batch=2, seqlen_q=(200, 260), seqlen_kv=(260, 200), num_q_heads=2,
         num_kv_heads=2, head_dim=32, head_dim_v=32, deterministic=True, varlen=True, mask_type="sink_local"),
    # Full mask (full edges only), five query blocks a task, D16 (the narrowest staging), one head.
    case("d16_full_mha", seqlen_q=640, seqlen_kv=256, num_q_heads=1, num_kv_heads=1, head_dim=16, head_dim_v=16,
         mask_type="full"),
    # D128 with Dv8 (padded Dv: FP32 accumulators at MHA), zero-stride K/V heads.
    case("d128_dv8_mha_hstu", seqlen_q=257, seqlen_kv=257, num_q_heads=2, num_kv_heads=2, head_dim=128,
         head_dim_v=8, dtype="float16", mask_type="hstu", zero_stride_kv_heads=True),
    # ---- the cooperative two-CTA kernels (D128 and D192 with Dv128) ----
    # Causal MHA (TMA-stored dK/dV): 3 query blocks, 3 key pairs (the last one empty: the zero fill), a key tail.
    case("c128_causal_mha", seqlen_q=300, seqlen_kv=520, num_q_heads=2, num_kv_heads=2, head_dim=128,
         head_dim_v=128, mask_type="causal"),
    case("c192_causal_mha", seqlen_q=300, seqlen_kv=520, num_q_heads=2, num_kv_heads=2, head_dim=192,
         head_dim_v=128, mask_type="causal"),
    # Deterministic GQA (FP32 dK/dV accumulators, both semaphore orders), per-head mixed masks, batch 2.
    case("c192_det_gqa2_mixed", batch=2, seqlen_q=257, seqlen_kv=300, num_q_heads=4, num_kv_heads=2,
         head_dim=192, head_dim_v=128, deterministic=True, mask_type="mixed", mask_head_mode="per_head",
         mask_nfunc=19),
    case("c128_det_gqa2_mixed", batch=2, seqlen_q=257, seqlen_kv=300, num_q_heads=4, num_kv_heads=2,
         head_dim=128, head_dim_v=128, deterministic=True, mask_type="mixed", mask_head_mode="per_head",
         mask_nfunc=19),
    # Deterministic MHA (dQ orders, the 16-column dQ slices), sink-local.
    case("c128_det_mha_sink", seqlen_q=400, seqlen_kv=300, num_q_heads=2, num_kv_heads=2, head_dim=128,
         head_dim_v=128, deterministic=True, mask_type="sink_local"),
    # Varlen, not deterministic (the source's head-major schedule), MHA (vector-stored dK/dV and the zero fill).
    case("c192_varlen_mha_document", batch=2, seqlen_q=(300, 70), seqlen_kv=(520, 130), num_q_heads=2,
         num_kv_heads=2, head_dim=192, head_dim_v=128, varlen=True, mask_type="document_causal"),
    case("c128_varlen_mha_local", batch=2, seqlen_q=(300, 70), seqlen_kv=(520, 130), num_q_heads=2,
         num_kv_heads=2, head_dim=128, head_dim_v=128, varlen=True, mask_type="local",
         mask_head_mode="segment_local"),
    # Varlen, deterministic, GQA (the plain varlen schedule).
    case("c128_varlen_det_gqa2", batch=2, seqlen_q=(257, 1), seqlen_kv=(129, 300), num_q_heads=2,
         num_kv_heads=1, head_dim=128, head_dim_v=128, deterministic=True, varlen=True, mask_type="causal"),
    # One CTA pair: five query blocks over one key pair (full mask), so every one-stage ring of both cooperative
    # kernels turns five times (2 x 1 + 1 and more).
    case("c128_full_mha_q640_k256", seqlen_q=640, seqlen_kv=256, num_q_heads=1, num_kv_heads=1, head_dim=128,
         head_dim_v=128, mask_type="full"),
    case("c192_full_mha_q640_k256", seqlen_q=640, seqlen_kv=256, num_q_heads=1, num_kv_heads=1, head_dim=192,
         head_dim_v=128, mask_type="full"),
)
_BENCH = {c["label"]: c for c in spec.BENCH_CONFIGS}
# The original's benchmark shapes MK can run (4096 to 16385 keys): every closed source plan of the one-CTA kernel
# (p16 causal, p18 document, p20 local, p24 tree, p26 task-major tree, p36 batched sink), its varlen schedules
# (p17 descending K, p34 head-major, p35 plain), GQA task-major (p33), and the cooperative kernels' coverage rows
# (p40-p47). The 131072-token rows are beyond the checker's time limit (records/cudnn_sm100_flex_attention_backward/plan.md, Known gaps).
# Rows that took over 200 s run half their heads (fewer CTAs; the same keys and queries a CTA, so the same edges and
# ring wraps a CTA, and the GQA ratio kept where there is one).
_HALF_HEADS = {"p17": (4, 1), "p33": (4, 1), "p34": (2, 2), "p35": (4, 1), "p41": (4, 1), "p43": (4, 1),
               "p45": (4, 1), "p46": (2, 2), "p47": (4, 1)}
_LARGE_CASES = tuple({**_BENCH[label], "label": "large_" + label, **(
    {"num_q_heads": _HALF_HEADS[label[:3]][0], "num_kv_heads": _HALF_HEADS[label[:3]][1]}
    if label[:3] in _HALF_HEADS else {})} for label in (
    "p17_d8_dv8_float16_varlen_det_gqa4_causal", "p22_d64_dv64_bfloat16_fixed_sink_local",
    "p33_d64_dv64_coverage1", "p34_d64_dv64_coverage2",
    "p35_d64_dv64_coverage3", "p36_d72_dv40_coverage0", "p40_d128_dv128_coverage0", "p41_d128_dv128_coverage1",
    "p42_d128_dv128_coverage2", "p43_d128_dv128_coverage3", "p44_d192_dv128_coverage0",
    "p45_d192_dv128_coverage1", "p46_d192_dv128_coverage2", "p47_d192_dv128_coverage3"))
# The heaviest benchmark rows MK can run at their real shape, one per kernel: GQA 8:1 over 16385 keys (one-CTA,
# D128 and D192 cooperative), all eight query heads.
_PRESSURE_CASES = tuple({**_BENCH[label], "label": "pressure_" + label} for label in (
    "p33_d64_dv64_coverage1", "p41_d128_dv128_coverage1", "p45_d192_dv128_coverage1"))
# Two series of the one-CTA kernel at p22's keys (8192, sink-local, D64): edges per task (1024 to 4096 queries,
# one head) and CTAs (1, 2, 4 heads at 4096 queries); one of the cooperative kernel (D128, causal, 4096 keys):
# edges per pair.
_COST_CASES = tuple(
    {**case(f"cost_queries{n}", seqlen_q=n, seqlen_kv=8192, num_q_heads=1, num_kv_heads=1, head_dim=64,
            head_dim_v=64, mask_type="sink_local"), "series": "queries", "size": n} for n in (1024, 2048, 4096)
) + tuple(
    {**case(f"cost_heads{n}", seqlen_q=4096, seqlen_kv=8192, num_q_heads=n, num_kv_heads=n, head_dim=64,
            head_dim_v=64, mask_type="sink_local"), "series": "heads", "size": n} for n in (1, 2, 4)
) + tuple(
    {**case(f"cost_pair_queries{n}", seqlen_q=n, seqlen_kv=4096, num_q_heads=1, num_kv_heads=1, head_dim=128,
            head_dim_v=128, mask_type="causal"), "series": "pair_queries", "size": n} for n in (1024, 2048, 4096))


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    spec.CONFIGS,
    pairs=("head_dim", "dtype", "deterministic", "varlen", "mask_type", "mask_head_mode", "zero_stride_kv_heads"),
    covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + tuple(spec.BENCH_CONFIGS),
    view=lambda case: {key: value for key, value in case.items() if key not in META | {"seed"}})

_ERROR = {"verdict": "error"}
G, C, D = "d64_causal_mha", "c128_causal_mha", "c192_causal_mha"
CDET = "c192_det_gqa2_mixed"

_FAULTS = {
    # ---- the repairs (records/cudnn_sm100_flex_attention_backward/plan.md, changes 2-9): one site per (kernel, situation, mechanism) of each change ----
    'g_mma_fence_dv': warned(Fault('                mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)\n                txl.ptx.tcgen05.fence__after_thread_sync()\n                _mma_tmem_chain(t_dv, t_s, d_do_mn, id_dv, v_transpose_step, txl.uint32(0), elected)',
        '                mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)\n                _mma_tmem_chain(t_dv, t_s, d_do_mn, id_dv, v_transpose_step, txl.uint32(0), elected)', {G: _ERROR}), 'W-tcgen'),
    'g_mma_fence_last_dk': warned(Fault('                mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)\n                txl.ptx.tcgen05.fence__after_thread_sync()\n                _mma_tmem_chain(',
        '                mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)\n                _mma_tmem_chain(', {G: _ERROR}), 'W-tcgen'),
    'g_compute_fence_s_loaded': warned(Fault('                txl.ptx["tcgen05.wait::ld.sync.aligned"]()\n                txl.ptx.tcgen05.fence__before_thread_sync()\n                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))',
        '                txl.ptx["tcgen05.wait::ld.sync.aligned"]()\n                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))', {G: _ERROR}), 'W-tcgen'),
    'g_compute_fence_p': warned(Fault('                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))\n                txl.ptx.tcgen05.fence__after_thread_sync()\n                for rep in range(2):',
        '                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))\n                for rep in range(2):', {G: _ERROR}), 'W-tcgen'),
    'g_compute_fence_p_stored': warned(Fault('                txl.ptx["tcgen05.wait::st.sync.aligned"]()\n                txl.ptx.tcgen05.fence__before_thread_sync()\n                txl.ptx.fence.proxy.async_.shared__cta()',
        '                txl.ptx["tcgen05.wait::st.sync.aligned"]()\n                txl.ptx.fence.proxy.async_.shared__cta()', {G: _ERROR}), 'W-tcgen'),
    'g_compute_fence_dkdv': warned(Fault("                    mk.take(dkdv_full_link, int(is_dk), at=(dkdv_cons.stage, dkdv_cons.phase), owns=dkdv(is_dk))\n                    txl.ptx.tcgen05.fence__after_thread_sync()\n                    # The completion wait orders TCGen's async shared-memory",
        "                    mk.take(dkdv_full_link, int(is_dk), at=(dkdv_cons.stage, dkdv_cons.phase), owns=dkdv(is_dk))\n                    # The completion wait orders TCGen's async shared-memory", {G: _ERROR}), 'W-tcgen'),
    'g_compute_fence_dkdv_loaded': warned(Fault('                            mk.give(kv_order, kv_handoff + txl.int64(1), at=(kv_semaphore_index, kv_lock + txl.int32(1)),\n                                    owns=(), weight=1)\n                    txl.ptx.tcgen05.fence__before_thread_sync()\n                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():',
        '                            mk.give(kv_order, kv_handoff + txl.int64(1), at=(kv_semaphore_index, kv_lock + txl.int32(1)),\n                                    owns=(), weight=1)\n                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():', {G: _ERROR}), 'W-tcgen'),
    'c_mma_fence_dp_d192': warned(Fault('                                owns=tm(dp_release, both=True))\n                        txl.ptx.tcgen05.fence__after_thread_sync()\n                        with txl.if_(elected != txl.uint32(0)), txl.then_():\n                            _mma2_ts(tdk',
        '                                owns=tm(dp_release, both=True))\n                        with txl.if_(elected != txl.uint32(0)), txl.then_():\n                            _mma2_ts(tdk', {D: _ERROR}), 'W-tcgen'),
    'c_compute_fence_s': warned(Fault('                    mk.take(s_full_link, edge, at=(s_cons.stage, s_cons.phase), owns=tm(s_cols))\n                    txl.ptx.tcgen05.fence__after_thread_sync()\n                    scores = txl.alloc_local((64,), "float32")',
        '                    mk.take(s_full_link, edge, at=(s_cons.stage, s_cons.phase), owns=tm(s_cols))\n                    scores = txl.alloc_local((64,), "float32")', {C: _ERROR}), 'W-tcgen'),
    'c_compute_fence_s_loaded': warned(Fault('                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()\n                    txl.ptx.tcgen05.fence__before_thread_sync()\n                    if is_d192:',
        '                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()\n                    if is_d192:', {C: _ERROR}), 'W-tcgen'),
    'c_compute_fence_p': warned(Fault('                    txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))\n                    txl.ptx.tcgen05.fence__after_thread_sync()\n                    for rep in range(2):',
        '                    txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))\n                    for rep in range(2):', {C: _ERROR}), 'W-tcgen'),
    'c_compute_fence_p_stored': warned(Fault('                    txl.ptx["tcgen05.wait::st.sync.aligned"]()\n                    txl.ptx.tcgen05.fence__before_thread_sync()\n                    txl.ptx.fence.proxy.async_.shared__cta()',
        '                    txl.ptx["tcgen05.wait::st.sync.aligned"]()\n                    txl.ptx.fence.proxy.async_.shared__cta()', {C: _ERROR}), 'W-tcgen'),
    'c_compute_fence_dkdv': warned(Fault('                            owns=(staging(is_dk, warp=(wg, warp_in_wg)), tm(dk_cols if is_dk else dv_cols)))\n                    txl.ptx.tcgen05.fence__after_thread_sync()\n                    tmem_offset = t_dk if is_dk else t_v',
        '                            owns=(staging(is_dk, warp=(wg, warp_in_wg)), tm(dk_cols if is_dk else dv_cols)))\n                    tmem_offset = t_dk if is_dk else t_v', {C: _ERROR}), 'W-tcgen'),
    'c_compute_fence_dkdv_loaded': warned(Fault('                            mk.give(kv_order, kv_handoff + txl.int64(1), at=(kv_sem_index, kv_lock + txl.int32(1)),\n                                    owns=(), weight=1)\n                    txl.ptx.tcgen05.fence__before_thread_sync()\n                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():',
        '                            mk.give(kv_order, kv_handoff + txl.int64(1), at=(kv_sem_index, kv_lock + txl.int32(1)),\n                                    owns=(), weight=1)\n                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():', {C: _ERROR}), 'W-tcgen'),

    # ---- the original's cross-CTA scope (records/cudnn_sm100_flex_attention_backward/plan.md): its arrivals on the peer's barriers and the waits for them ----
    # ---- the links ----
    # The loader overwrites a Q stage without waiting for q_empty; the MMA reads Q without waiting for q_full.
    "g_no_q_empty_take": Fault("""                mk.take(q_empty_link, edge, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=q_stage(q_prod.stage, q_released(edge)))
""", "", {G: _ERROR}),
    "g_no_q_full_take": Fault(
        """                    mk.take(q_full_link, edge, at=(q_cons.stage, q_cons.phase), owns=q_stage(q_cons.stage))
""", "", {G: _ERROR}),
    # K does not travel with the first Q fill.
    "g_k_not_carried": Fault("owns=(q_stage(q_prod.stage), smem(off_sk, 256 * tile_dim, first)))",
                             "owns=(q_stage(q_prod.stage),))", {G: _ERROR}),
    # The epilogue writes its staging (the Q and dO buffers) without taking it from dkdv_full.
    "g_no_staging": Fault("at=(dkdv_cons.stage, dkdv_cons.phase), owns=dkdv(is_dk))",
                          "at=(dkdv_cons.stage, dkdv_cons.phase), owns=dkdv(is_dk)[:1])", {G: _ERROR}),
    "c_no_q_full_peer": Fault("""                        mk.take(q_full_link, edge, at=(q_cons.stage, q_cons.phase),
                                owns=smem(off_sq, q_bytes_cta, both=True))""", """                        mk.take(q_full_link, edge, at=(q_cons.stage, q_cons.phase),
                                owns=smem(off_sq, q_bytes_cta))""", {C: _ERROR}),
    "c_no_exchange_take": Fault("owns=exchange_buffers(edge > txl.int32(0), mine=True))", "owns=())", {C: _ERROR, D: _ERROR}),
    # D128: the dS release without S's upper half, which the dQ MMA then overwrites (the split's TMEM handoff).
    "c_no_s_high_release": Fault("owns=own_half() + (tm(s_high),))", "owns=own_half())", {C: _ERROR}),
    "c_no_staging": Fault("owns=(staging(is_dk, warp=(wg, warp_in_wg)), tm(dk_cols if is_dk else dv_cols)))",
                          "owns=(tm(dk_cols if is_dk else dv_cols),))", {C: _ERROR}),
    "c_no_dq_staging_d192": Fault(
        """mk.take(dq_full_link, edge, at=(dq_cons.stage, dq_cons.phase),
                                owns=(smem(off_sdq, 16384), tm(dq_cols)))""",
        "mk.take(dq_full_link, edge, at=(dq_cons.stage, dq_cons.phase), owns=(tm(dq_cols),))", {D: _ERROR}),
    # ---- the one-CTA kernel's own synchronization without a link ----
    # S1: the compute warps read an edge's LSE stage before it landed (the two-stage LSE ring).
    "g_no_lse_full_wait": Fault("\n                mk.take(lse_full_link, edge, at=(lse_cons.stage, lse_cons.phase), "
                                "owns=R(lse_cells(lse_cons.stage)))\n", "\n", {G: _ERROR}),
    # S1: the loader's bulk copy overwrites an LSE stage the compute warps have not released (the split's link).
    "g_no_lse_empty_take": Fault("""                mk.take(lse_empty_link, edge, at=(q_prod.stage, q_prod.phase ^ 1), owns=W(lse_cells(q_prod.stage)))
""", "", {G: _ERROR}),
    # S1: the compute warps read the row sums before the loader's bulk copy lands (the split's link).
    "g_no_sum_full_take": Fault("""                mk.take(sum_full_link, edge, at=(sum_cons.stage, sum_cons.phase), owns=R(sum_cells))
""", "", {G: _ERROR}),
    # S1: the reduce warps restage dQ into the stage the previous-but-one bulk reduce-add still reads.
    "g_dq_no_wait_group": Fault("                        txl.ptx.cp.async_.bulk.wait_group.read(1)\n",
                                "                        pass\n", {G: _ERROR}),
    # ---- the declared global memory ----
    "g_short_box": Fault("(txl.min(row, rows), txl.min(row + txl.int32(128), rows))",
                         "(txl.min(row, rows), txl.min(row + txl.int32(127), rows))", {G: _ERROR}),
    "g_short_dq_rows": Fault("dq_live = txl.Select(q_block_live, txl.int64(128 * tile_dim), txl.int64(0))",
                             "dq_live = txl.Select(q_block_live, txl.int64(128 * tile_dim - 1), txl.int64(0))", {G: _ERROR}),
    "g_short_outputs": Fault(
        "return W(output[at : at + txl.Select(txl.cast(i, \"int64\") < live, txl.int64(dim), txl.int64(0))])\n                return mk.permission.each(128, row)\n\n            return rows(",
        "return W(output[at : at + txl.Select(txl.cast(i, \"int64\") < live, txl.int64(dim - 1), txl.int64(0))])\n                return mk.permission.each(128, row)\n\n            return rows(",
        {G: _ERROR}),
    "c_short_box": Fault("(txl.min(row, extent), txl.min(row + txl.int32(rows), extent))",
                         "(txl.min(row, extent), txl.min(row + txl.int32(rows - 1), extent))", {C: _ERROR}),
    "c_short_kv_accumulators": Fault(
        "for base, dim in ((dk_base, head_dim), (dv_base, head_dim_v)))\n            first = physical",
        "for base, dim in ((dk_base, head_dim - 1), (dv_base, head_dim_v)))\n            first = physical",
        {CDET: _ERROR}),
}


class CudnnSm100FlexAttentionBackward(Example):
    original, program = original, program

    def gpu_entry(self, case):
        """The public module, whose run_test the GPU test runs."""
        return spec
    backend = _OFFLINE_BACKEND
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = tuple(spec.BENCH_CONFIGS)
    faults = _FAULTS
    defects = (
        Defect("no tcgen05.fence after the waits of the Tensor Memory handoffs", kind="tcgen05", ptx="9.7.17.6.4",
               control="g_mma_fence_dv"),
        Defect("no tcgen05.fence before the arrives of the Tensor Memory handoffs", kind="tcgen05", ptx="9.7.17.6.4",
               control="g_compute_fence_s_loaded"),
        Defect("CTA-scope arrives and waits for the CTA pair's Tensor Memory handoffs to CTA 0", kind="scope",
               ptx="9.7.14.16.16", control=None),
        Defect("CTA-scope arrives publishing each CTA's dS and the copied halves to CTA 0's MMA", kind="scope",
               ptx="9.7.14.16.16", control=None),
        Defect("exchange staging rewritten with the copy's completion seen only through the CTA-scope relay",
               kind="scope", ptx="9.7.9.26.1", control=None),
    )

    def checker_inputs(self, config):
        c = self.arguments(config)
        cooperative = _cooperative(c)
        ktile = 256 if cooperative else 128
        varlen = bool(c["varlen"])
        dtype = c["dtype"]
        batch, heads, kv_heads = int(c["batch"]), int(c["num_q_heads"]), int(c["num_kv_heads"])
        d, dv = int(c["head_dim"]), int(c["head_dim_v"])
        tile_d, tile_dv = (d + 15) // 16 * 16, (dv + 15) // 16 * 16
        q_lengths, k_lengths = _lengths(c)
        q_blocks = max((n + 127) // 128 for n in q_lengths)
        tasks = max((n + ktile - 1) // ktile for n in k_lengths)
        rng = np.random.default_rng(int(c["seed"]))
        data = {}
        if varlen:
            q_rows, k_rows = sum(q_lengths), sum(k_lengths)
        else:
            q_rows, k_rows = q_lengths[0], k_lengths[0]

        def operand(rows, nh, width):
            return _values(rng, (batch if not varlen else 1) * rows * nh * width, dtype)

        def tmap(values, rows, nh, width, features, box_rows):
            if varlen:
                shape, strides = (width, rows, nh), (nh * width * 2, width * 2)
            else:
                shape, strides = (width, rows, nh, batch), (nh * width * 2, width * 2, rows * nh * width * 2)
            box = (features, box_rows) + (1,) * (len(shape) - 2)
            return _tensor_map(values, dtype, shape, strides, box, _SWIZZLE[features])

        q, do = operand(q_rows, heads, d), operand(q_rows, heads, dv)
        k, v = operand(k_rows, kv_heads, d), operand(k_rows, kv_heads, dv)
        if cooperative:
            data["q_map"] = tmap(q, q_rows, heads, d, 64, 64)
            data["qt_map"] = tmap(q, q_rows, heads, d, 32 if d == 192 else 64, 128)
            data["k_map"] = tmap(k, k_rows, kv_heads, d, 64, 128)
            data["kt_map"] = tmap(k, k_rows, kv_heads, d, 32 if d == 192 else 64, 256)
            data["v_map"] = tmap(v, k_rows, kv_heads, dv, 64, 128)
            data["do_map"] = tmap(do, q_rows, heads, dv, 64, 128)
            data["dot_map"] = tmap(do, q_rows, heads, dv, 64, 64)
        else:
            data["q_map"] = tmap(q, q_rows, heads, d, math.gcd(64, tile_d), 128)
            data["k_map"] = tmap(k, k_rows, kv_heads, d, math.gcd(64, tile_d), 128)
            data["v_map"] = tmap(v, k_rows, kv_heads, dv, math.gcd(64, tile_dv), 128)
            data["do_map"] = tmap(do, q_rows, heads, dv, math.gcd(64, tile_dv), 128)
        element = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.float16
        dk_output = aligned_copy(np.zeros((batch if not varlen else 1) * k_rows * kv_heads * d, element))
        dv_output = aligned_copy(np.zeros((batch if not varlen else 1) * k_rows * kv_heads * dv, element))
        data["dk_output"], data["dv_output"] = dk_output, dv_output
        exact_mha = heads == kv_heads and d % 16 == 0 and dv % 16 == 0
        if exact_mha and not varlen:
            for name, values, width in (("dk_map", dk_output, d), ("dv_map", dv_output, dv)):
                ncol = math.gcd(64, width // 2)
                swizzle = {16: "none", 32: "32B", 64: "64B", 128: "128B"}[ncol * 2]
                data[name] = _tensor_map(values, dtype, (width, k_rows, kv_heads, batch),
                                         (kv_heads * width * 2, width * 2, k_rows * kv_heads * width * 2),
                                         (ncol, 128, 1, 1), swizzle)
        plan = _plan(c)
        i32 = lambda x: np.asarray(x, np.int32)  # noqa: E731
        prefix = lambda xs: [sum(xs[:i]) for i in range(len(xs) + 1)]  # noqa: E731
        data["cu_q"] = i32(prefix(q_lengths)) if varlen else i32([0])
        data["cu_k"] = i32(prefix(k_lengths)) if varlen else i32([0])
        for name in ("partial_count", "partial_index", "full_count", "full_index", "dq_write_order",
                     "dq_write_order_full", "partial_offset", "full_offset", "packed_mask"):
            data[name] = plan[name]
        data["cu_k_blocks"] = plan["cu_k_blocks"]
        data["sequence_desc"] = np.zeros(1, np.int32)
        data["work_desc"] = np.zeros(1, np.int32)
        ranks = 2 if cooperative else 1
        data["dq_semaphore"] = np.zeros(batch * heads * q_blocks * ranks, np.int32)
        data["dk_semaphore"] = np.zeros(batch * kv_heads * tasks * 2 * ranks, np.int32)
        data["dv_semaphore"] = np.zeros(batch * kv_heads * tasks * 2 * ranks, np.int32)
        if varlen:
            q_storage = (sum(q_lengths) + (batch + 1) * 128 - 1) // 128 * 128
            k_storage = (sum(k_lengths) + (batch + 1) * ktile - 1) // ktile * ktile
        else:
            q_storage, k_storage = batch * q_blocks * 128, batch * tasks * ktile
        sum_plane = heads * q_storage
        total = 2 * sum_plane + heads * q_storage * tile_d + kv_heads * k_storage * (tile_d + tile_dv)
        workspace = aligned_copy(np.zeros(total, np.float32))
        workspace[: 2 * sum_plane] = 0.25 * rng.standard_normal(2 * sum_plane, dtype=np.float32)
        data["workspace"] = workspace
        scale = 1.0 / math.sqrt(d) if c["softmax_scale"] is None else float(c["softmax_scale"])
        data["softmax_scale"] = np.float32(scale)
        return data


EXAMPLE = CudnnSm100FlexAttentionBackward()
