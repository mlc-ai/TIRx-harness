# Copyright (c) 2025, Siyu Wang, Shengbin Di, Yuxi Chi, Johnsonms,
# Linfeng Zheng, Haoyan Huang, Lanbo Li, Yun Zhong, Man Yuan, Minmin Sun,
# Yong Li, Wei Lin.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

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
# (https://github.com/NVIDIA/cudnn-frontend @ 2497bee508e6337c086f0993f68b41cabce97436), Copyright (c) 2025, Siyu Wang, Shengbin Di, Yuxi Chi, Johnsonms, Linfeng Zheng, Haoyan Huang, Lanbo Li, Yun Zhong, Man Yuan, Minmin Sun, Yong Li, Wei Lin.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 FlexAttention forward kernel (head dim 256, one- and two-CTA)."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import META, Defect, Example, Fault, covering, warned
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.flex_attention import forward_hd256_sm100 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}


# Upstream Racecheck asks for review where a correction warp stores to the TMEM columns it just loaded (the rescale:
# PTX's pipelined tcgen05.ld -> tcgen05.st pair), on the original and on the marker-erased program.
_REVIEW = {"racecheck": "review", "racecheck-port": "review"}
# With two CTAs the marker-erased program calls the fence.release.sync_restrict helper of the shared=True link, which
# NumSim does not model (as in flash_attention_backward).
_PAIR = {"racecheck-port": "incomplete", "synccheck-port": "incomplete"}
# Upstream NumSim rejects the varlen Q/K/V TensorMaps (zero batch stride); MK and the GPU run them.
_VARLEN = "upstream NumSim rejects the Q/K/V TensorMaps' zero batch stride (varlen)"


def case(label, *, sms=None, upstream=None, **overrides):
    """``sms``: the SMs the launch runs on (``None``: every cluster at once, one work item each); fewer SMs make the
    running clusters claim the others' work items through CLC, so every ring, TMEM stage and staging buffer is
    reused across items."""
    extra = {}
    if upstream is not None:
        extra["upstream_not_run" if isinstance(upstream, str) else "expected_verdicts"] = upstream
    return {**original._config(label, **overrides), "sms": sms, **extra}


# ---- the mask plan, on the CPU ---------------------------------------------------------------------------------
# cuDNN Frontend's create_mask_plan (original.prepare_data) builds the plan on the GPU. _plan computes the same
# arrays from the configuration's mask endpoints (original._make_single_mask_endpoints): per (mask head, plan row),
# the 128-key blocks the rows attend, partial ones with the source's per-thread mask words, full ones (every row and
# key in range and attended), ascending; the work queue in ForwardSchedulePlan/ForwardScheduleOrder's order
# (sections by cost, tasks by cost, zero-cost tasks last). A frontier's GPU run checks that the planner's arrays
# equal these (_check_planner).

def _attended(ends, length):
    """The (queries, keys) mask of one sample: ``[0, e0)`` then ``[e1, e2)``, ``[e3, e4)``, ... per query."""
    ends = np.asarray(ends, np.int64)
    keys = np.arange(length, dtype=np.int64)[None, :]
    mask = keys < ends[0][:, None]
    for i in range(1, ends.shape[0] - 1, 2):
        mask |= (keys >= ends[i][:, None]) & (keys < ends[i + 1][:, None])
    return mask


def _plan(c):
    import torch

    lengths = original._lengths_for_config(c)
    batch = len(lengths)
    hq, hkv = int(c["num_q_heads"]), int(c["num_kv_heads"])
    group = int(c["cta_group_size"])
    varlen = c["sequence_mode"] == "varlen"
    tile = 128 * group
    ends = [original._make_single_mask_endpoints(torch, c["mask"], n).numpy() for n in lengths]
    mask_heads = hq if c["per_head_mask"] else 1
    m_blocks = [(n + tile - 1) // tile for n in lengths]
    if varlen:
        row_begin = [sum(m_blocks[:b]) for b in range(batch)]
        rows = sum(m_blocks)
    else:
        row_begin = [b * max(m_blocks) for b in range(batch)]
        rows = batch * max(m_blocks)
    entries = {(h, r): ([], []) for h in range(mask_heads) for r in range(rows)}
    for h in range(mask_heads):
        for b, n in enumerate(lengths):
            attended = _attended(ends[b], n)
            k_blocks = (n + 127) // 128
            padded = np.zeros((m_blocks[b] * tile, k_blocks * 128), bool)
            padded[:n, :n] = attended
            for m in range(m_blocks[b]):
                for nb in range(k_blocks):
                    block = padded[m * tile:(m + 1) * tile, nb * 128:(nb + 1) * 128]
                    if not block.any():
                        continue
                    if block.all() and (m + 1) * tile <= n and (nb + 1) * 128 <= n:
                        entries[h, row_begin[b] + m][1].append((nb, None))
                    else:
                        # Rank r, thread t, word w, bit j: query m*tile + 128 r + t, key 128 nb + 32 w + j.
                        words = (block.reshape(group, 128, 4, 32).astype(np.uint64)
                                 << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)
                        entries[h, row_begin[b] + m][0].append((nb, words))
    out = {}
    for kind, which in (("mask", 0), ("full", 1)):
        counts, offsets, index = [], [0], []
        for h in range(mask_heads):
            for r in range(rows):
                listed = entries[h, r][which]
                counts.append(len(listed))
                index.extend(e[0] for e in listed)
                offsets.append(offsets[-1] + len(listed))
        out[f"{kind}_block_cnt"] = np.array(counts, np.int32)
        out[f"{kind}_block_offset"] = np.array(offsets, np.int32)
        out[f"{kind}_block_idx"] = np.array(index, np.int32)
    words = [e[1] for h in range(mask_heads) for r in range(rows) for e in entries[h, r][0]]
    out["mask_payload"] = np.stack(words).reshape(-1) if words else np.zeros(0, np.uint32)
    q_offsets = [sum(lengths[:b]) for b in range(batch)] if varlen else [b * lengths[0] for b in range(batch)]
    out["sequence_desc"] = np.array([value for b, n in enumerate(lengths) for value in (
        q_offsets[b], q_offsets[b], n, n, row_begin[b], m_blocks[b], (n + 127) // 128, 0)], np.int32)
    ratio = hq // hkv
    task, cost, section = {}, {}, {}
    for b, n in enumerate(lengths):
        per_section = 1
        while per_section * 2 <= hkv and n * 1024 * per_section * 2 <= 50 * 1024 * 1024:
            per_section *= 2
        for m in range(m_blocks[b]):
            r = row_begin[b] + m
            for head in range(hq):
                t = r * hq + head
                listed = entries[head if mask_heads != 1 else 0, r]
                task[t] = (m, head, b, min(tile, n - m * tile))
                cost[t] = len(listed[0]) + len(listed[1])
                section[t] = b * hkv + (head // ratio) // per_section
    sections = batch * hkv
    section_cost = [sum(cost[t] for t in task if section[t] == s) for s in range(sections)]
    walk = {s: [] for s in range(sections)}
    for b in range(batch):
        for kv in range(hkv):
            for r in range(row_begin[b], row_begin[b] + m_blocks[b]):
                for offset in range(ratio):
                    t = r * hq + kv * ratio + offset
                    walk[section[t]].append(t)
    order = []
    for s in sorted(range(sections), key=lambda s: -section_cost[s]):
        order.extend(sorted((t for t in walk[s] if cost[t] > 0), key=lambda t: -cost[t]))
    for s in range(sections):
        order.extend(t for t in walk[s] if cost[t] == 0)
    out["fwd_work_desc"] = np.array([task[t] for t in order], np.int32).reshape(-1)
    return out


# ---- the cases -------------------------------------------------------------------------------------------------
_SMALL_CASES = (
    # One CTA, fixed, MHA, the analytic causal plan (causal_dense_cta1): 8 items on 2 SMs, 1-2 blocks each.
    case("cta1_fixed_mha_causal", seqlen=256, sms=2, seed=1, upstream=_REVIEW),
    # The same plan at GQA 4 in fp16: the ternary maximum, the pipelined rescale, Q evict-first.
    case("cta1_fixed_gqa4_causal_fp16", seqlen=256, num_kv_heads=1, dtype="float16", sms=2, seed=2, upstream=_REVIEW),
    # Two CTAs, fixed, MHA, the analytic causal plan (causal_dense_plan) with the general K/V order: 8 items on one
    # cluster.
    case("cta2_fixed_mha_causal", cta_group_size=2, seqlen=512, sms=2, seed=3, upstream={**_REVIEW, **_PAIR}),
    # The same at GQA 4 in fp16: the plan's own K/V order, the pipelined rescale.
    case("cta2_fixed_gqa4_causal_fp16", cta_group_size=2, seqlen=512, num_kv_heads=1, dtype="float16", sms=2,
         seed=4, upstream={**_REVIEW, **_PAIR}),
    # The general plan (partial blocks with mask words, full blocks), varlen (direct output stores), batch 3, GQA 4.
    case("cta1_varlen_gqa4_longformer", mask="longformer", sequence_mode="varlen", num_kv_heads=1, seqlen=387,
         sms=2, seed=5, upstream=_VARLEN),
    case("cta2_varlen_mha_hstu_fp16_nolse", mask="hstu", dtype="float16", cta_group_size=2, sequence_mode="varlen",
         seqlen=259, return_lse=False, sms=2, seed=6, upstream=_VARLEN),
    case("cta2_varlen_mha_tree_bfs", mask="tree_bfs", cta_group_size=2, sequence_mode="varlen", seqlen=383, sms=2,
         seed=7, upstream=_VARLEN),
    # Fixed general plans: per-head masks; sink-local at GQA 4 (fp16) with full blocks and a 1-row tail; causal at
    # two CTAs off the analytic plan (a tail tile).
    case("cta1_fixed_mha_tree_dfs_per_head", mask="tree_dfs", per_head_mask=True, seqlen=384, sms=2, seed=8,
         upstream=_REVIEW),
    case("cta1_fixed_gqa4_sink_local_fp16", mask="sink_local", dtype="float16", num_kv_heads=1, seqlen=1025, sms=4,
         seed=9, upstream=_REVIEW),
    case("cta2_fixed_mha_document_causal", mask="document_causal", cta_group_size=2, seqlen=700, sms=2, seed=10,
         upstream={**_REVIEW, **_PAIR}),
    # Empty plan rows (one all -inf block an item), without LSE.
    case("cta2_fixed_gqa4_empty_fp16_nolse", mask="empty", dtype="float16", cta_group_size=2, num_kv_heads=1,
         seqlen=300, return_lse=False, sms=2, seed=11, upstream=_PAIR),
    case("cta1_fixed_mha_empty_nolse", mask="empty", seqlen=200, return_lse=False, sms=2, seed=12),
    # One SM: CLC hands all 8 items of the analytic causal plan to one CTA (about 12 blocks through the two-stage K and
    # V rings, both Q stages, the score, P, O, statistics and sum handoffs, the output staging and the CLC response).
    case("cta1_fixed_mha_causal_sm1", seqlen=256, sms=1, seed=13),
)
_BENCH = {c["label"]: c for c in original.BENCH_CONFIGS}


def _large(row, label, **changes):
    """Benchmark row ``row`` on fewer clusters, each with the row's work (about 28 items a cluster: the row's 4096
    items of one CTA, or 2048 of two, on 148 SMs)."""
    return {**_BENCH[row], "label": label, "upstream_not_run": "large frontier (upstream on the small ones)",
            **changes}


_LARGE_CASES = (
    # Local attention (512 keys back): 28 items of 5 blocks a CTA.
    _large("p_local_bf16_cta1_fixed_mha_lse", "large_local_bf16_cta1_fixed_mha_s3584_sm4", seqlen=3584, sms=4),
    # Sink-local at two CTAs, varlen GQA 4: 32 items of up to 6 blocks a cluster.
    _large("p_sink_local_fp16_cta2_varlen_gqa4_lse", "large_sink_local_fp16_cta2_varlen_gqa4_s4096_sm4",
           seqlen=4096, sms=4),
    # Document-causal, one head: documents of 4096-16384 tokens, items of up to 64 blocks, ~26 items a CTA.
    _large("p_document_causal_bf16_cta1_fixed_mha_lse", "large_document_causal_bf16_cta1_fixed_h1_s16384_sm5",
           seqlen=16384, num_q_heads=1, num_kv_heads=1, sms=5),
)
# Items a CTA (local, 5 blocks an item: 8, 16, 32 items on 4 SMs), blocks an item (causal, one head: up to 8, 16, 32
# blocks), items a cluster (sink-local at two CTAs: 16, 32, 64 items on 2 clusters).
_COST_CASES = tuple(
    {**case(f"cost_items{n}", mask="local", seqlen=n * 128, sms=4, seed=20), "series": "items", "size": n}
    for n in (8, 16, 32)
) + tuple(
    {**case(f"cost_blocks{n}", seqlen=n * 128, num_q_heads=1, num_kv_heads=1, sms=2, seed=21), "series": "blocks",
     "size": n} for n in (8, 16, 32)
) + tuple(
    {**case(f"cost_cluster_items{n}", mask="sink_local", cta_group_size=2, seqlen=n * 128, sms=4, seed=22),
     "series": "cluster_items", "size": n} for n in (16, 32, 64)
)
_BENCH_CASES = tuple(original.BENCH_CONFIGS)
# The real-budget backstop: the cheapest benchmark row (local, 5 blocks an item) at its real shape on the device's
# 148 SMs (4096 items, about 28 a CTA through CLC).
_PRESSURE_CASES = (
    {**_BENCH["p_local_bf16_cta1_fixed_mha_lse"], "label": "pressure_local_bf16_cta1_fixed_mha_lse", "sms": 148,
     "upstream_not_run": "pressure frontier (upstream on the small ones)"},
)
# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = tuple({**config, "sms": None} for config in covering(
    original.CONFIGS, pairs=("mask", "cta_group_size", "sequence_mode", "dtype", "per_head_mask", "return_lse"),
    covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _BENCH_CASES,
    view=lambda case: {key: value for key, value in case.items() if key not in META | {"seed", "sms"}}))

_ERROR = {"verdict": "error"}
C1, C2 = "cta1_fixed_mha_causal", "cta2_fixed_mha_causal"
SL, VL, DC = "cta1_fixed_gqa4_sink_local_fp16", "cta1_varlen_gqa4_longformer", "cta2_fixed_mha_document_causal"


def _drop(old, *frontiers, new="", count=1):
    return Fault(old, new, {f: _ERROR for f in frontiers}, count)


_FAULTS = {
    # ---- each repair undone (records/cudnn_sm100_flex_attention_forward_hd256/plan.md, differences 2-3) ----
    # The softmax's S load after score_full, without the fence.
    "no_score_fence": warned(_drop("""                # Port: tcgen05 fences around the Tensor Memory handoffs (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                score = txl.alloc_local((128,), "float32")
""", C1, C2, new="""                score = txl.alloc_local((128,), "float32")
"""), 'W-tcgen'),
    # p_full without the fence after the P store.
    "no_p_full_fence": warned(_drop("""                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_full_link, p_stage, at=(p_stage,), pred=txl.bool(True),
""", C1, C2, new="""                mk.give(p_full_link, p_stage, at=(p_stage,), pred=txl.bool(True),
"""), 'W-tcgen'),
    # The rescale after o_full, without the fence.
    "no_rescale_fence": warned(_drop("""                    mk.take(o_full_link, 0, at=(0, o_phase), owns=o_cols())
                    txl.ptx.tcgen05.fence__after_thread_sync()
""", C1, C2, new="""                    mk.take(o_full_link, 0, at=(0, o_phase), owns=o_cols())
"""), 'W-tcgen'),
    # o_empty after the rescale, without the fence.
    "no_rescale_release_fence": warned(_drop("""                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    # O, with the statistics cells read above (stage advanced since).
""", C1, C2, new="""                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # O, with the statistics cells read above (stage advanced since).
"""), 'W-tcgen'),
    # The final O loads after o_full, without the fence.
    "no_final_fence": warned(_drop("""                mk.take(o_full_link, 0, at=(0, o_phase), owns=o_cols())
                txl.ptx.tcgen05.fence__after_thread_sync()
                if not varlen:""", C1, VL, new="""                mk.take(o_full_link, 0, at=(0, o_phase), owns=o_cols())
                if not varlen:"""), 'W-tcgen'),
    # The final o_empty without the fence.
    "no_final_release_fence": warned(_drop("""                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(o_empty_link, 0, at=(0,), pred=txl.bool(True), owns=o_cols())
""", C1, VL, new="""                mk.give(o_empty_link, 0, at=(0,), pred=txl.bool(True), owns=o_cols())
"""), 'W-tcgen'),
    # CTA 1's arrivals on CTA 0's score_empty, p_full, o_empty at the source's CTA scope.
    # The deallocation handshake at the source's CTA scope.
    # clc_empty at the source's CTA scope with two CTAs.
    # ---- each wait, arrive and fence of the original removed ----
    "no_score_full_wait": _drop("""                mk.take(score_full_link, score_stage, at=(score_stage, score_phase), owns=score_cols(score_stage))
""", C1, C2, "cta1_fixed_mha_empty_nolse"),
    "no_score_empty_wait": _drop("""                        mk.take(score_empty_link, score_stage, at=(score_stage, score_phase),
                                owns=score_rest(score_stage, **both))
""", C1, C2),
    "no_stats_full_wait": _drop("""                    mk.take(stats_full_link, stats_stage, at=(stats_stage, stats_phase), owns=stats_cols(stats_stage))
                    # Port""", SL, new="""                    # Port"""),
    "no_rescale_o_full_wait": _drop("""                    mk.take(o_full_link, 0, at=(0, o_phase), owns=o_cols())
                    txl.ptx.tcgen05.fence__after_thread_sync()
""", SL),
    "no_sum_full_wait": _drop("""                mk.take(sum_full_link, 0, at=(0, sum_phase), owns=W(sum_smem[:]))
""", C1),
    "no_score_wait_ld": _drop("""                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # The score columns but P's""", C1, new="""                # The score columns but P's"""),
    "no_p_wait_st": _drop("""                txl.ptx.tcgen05.wait__st.sync.aligned()
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_full_link, p_stage, at=(p_stage,), pred=txl.bool(True),
""", C1, new="""                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_full_link, p_stage, at=(p_stage,), pred=txl.bool(True),
"""),
    "no_staging_proxy_fence": _drop("""                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.fence.proxy.async_.shared__cta()
""", C1, new="""                        txl.ptx.tcgen05.wait__ld.sync.aligned()
"""),
    "no_staging_barrier": _drop("""                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
""", C1, new="""                        txl.ptx.fence.proxy.async_.shared__cta()
"""),
    "no_staging_bulk_wait": _drop("""                            txl.ptx.cp.async_.bulk.commit_group(pred=leader)
                            txl.ptx.cp.async_.bulk.wait_group.read(0)
""", C1, new="""                            txl.ptx.cp.async_.bulk.commit_group(pred=leader)
"""),
    "no_clc_proxy_fence": _drop("""            txl.ptx.fence.proxy.async_.shared__cta()
            mk.give(clc_empty_link""", C1, C2, new="""            mk.give(clc_empty_link"""),
    "no_tmem_mailbox_barrier": _drop("""            # TMEM's address, which the MMA warp publishes (bar.sync 1).
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
""", C1, new="""            # TMEM's address, which the MMA warp publishes (bar.sync 1).
"""),
    # ---- each link without its memory ----
    "k_full_without_k": _drop("mk.take(k_full_link, k_stage, at=(k_stage, k_phase), owns=k_slot(k_stage, **both))",
                              C1, C2, new="mk.take(k_full_link, k_stage, at=(k_stage, k_phase), owns=())"),
    "k_empty_without_k": _drop("""                        mk.take(k_empty_link, k_stage, at=(k_stage, k_phase), owns=k_slot(k_stage))
                        leader""", C1, C2, "cta1_fixed_mha_causal_sm1",
                              new="""                        mk.take(k_empty_link, k_stage, at=(k_stage, k_phase), owns=())
                        leader"""),
    "clc_full_without_response": _drop(
        "mk.take(clc_full_link, 0, at=(0, clc_consumer_phase), owns=R(clc_response[:]))", C1, C2,
        "cta1_fixed_mha_causal_sm1",
        new="mk.take(clc_full_link, 0, at=(0, clc_consumer_phase), owns=())"),
    "clc_empty_without_response": _drop("""                    mk.take(clc_empty_link, 0, at=(0, clc_producer_phase), owns=W(clc_response[:], **both))
                    with txl.if_(txl.cuda.elect_sync())""", C1, C2,
        new="""                    mk.take(clc_empty_link, 0, at=(0, clc_producer_phase), owns=())
                    with txl.if_(txl.cuda.elect_sync())"""),
    # ---- the launch's pieces one row short ----
    "short_out_box": _drop("rows = (txl.min(physical_m * 128, total_q), txl.min(physical_m * 128 + 128, total_q))",
                           C1, new="rows = (txl.min(physical_m * 128, total_q), txl.min(physical_m * 128 + 127, total_q))"),
    "short_k_box": _drop("(k_row, k_row + 128 // cta_group),", C1, C2, new="(k_row, k_row + 128 // cta_group - 1),"),
}


def _config(c):
    return {key: value for key, value in c.items()
            if key not in ("sms", "series", "size", "expected_verdicts", "upstream_not_run")}


class CudnnSm100FlexAttentionForwardHd256(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset({"sms"})
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits of Tensor Memory handoffs", kind="tcgen05",
               ptx="9.7.17.6.4", control="no_score_fence"),
        Defect("no tcgen05.fence::before_thread_sync before the arrivals of Tensor Memory handoffs", kind="tcgen05",
               ptx="9.7.17.6.4", control="no_p_full_fence"),
        Defect("CTA 1's arrivals on CTA 0's score_empty/p_full/o_empty at CTA scope", kind="scope", ptx="8.7",
               control=None),
        Defect("the cta_group::2 deallocation handshake at CTA scope", kind="scope", ptx="8.7, 9.7.17.7.1",
               control=None),
        Defect("CTA 1's clc_empty arrivals at CTA scope before CTA 0's next try_cancel", kind="scope", ptx="8.7",
               control=None),
    )

    def get_kernel(self, module, c):
        """With the original's ptxas register-usage level (original._compile_tirx)."""
        from tirx_kernels.runner import resolve_backend_config

        arguments = self.arguments(c)
        level = original._ptxas_register_usage_level(arguments)
        backend = resolve_backend_config(self.backend, defaults={
            "cuda": {"ptxas": ["--register-usage-level=" + str(level)]}})
        return module.get_kernel(**arguments, backend_config=backend)

    def checker_inputs(self, c):
        """original.prepare_data's arguments in NumPy: the plan on the CPU (_plan), random operands."""
        c = _config(c)
        lengths = original._lengths_for_config(c)
        batch, total = len(lengths), int(c["seqlen"])
        hq, hkv = int(c["num_q_heads"]), int(c["num_kv_heads"])
        varlen = c["sequence_mode"] == "varlen"
        element = ml_dtypes.bfloat16 if c["dtype"] == "bfloat16" else np.float16
        rng = np.random.default_rng(int(c["seed"]))
        rows = total if varlen else batch * total

        def operand(heads):
            return aligned_copy(rng.standard_normal(rows * heads * 256, dtype=np.float32).astype(element), 1024)

        plan = _plan(c)
        nonempty = lambda values: values if values.size else np.zeros(1, values.dtype)  # noqa: E731
        prefix = np.array([sum(lengths[:b]) for b in range(batch + 1)], np.int32)
        return {
            "q": operand(hq), "k": operand(hkv), "v": operand(hkv),
            "out": aligned_copy(np.zeros(rows * hq * 256, element), 1024),
            "lse": np.full((total if varlen else batch * total) * hq, original._LSE_SENTINEL, np.float32),
            "cu_q": prefix if varlen else np.zeros(batch + 1, np.int32),
            "cu_k": prefix.copy() if varlen else np.zeros(batch + 1, np.int32),
            **{name: nonempty(plan[name]) for name in (
                "sequence_desc", "mask_block_cnt", "mask_block_offset", "mask_block_idx", "full_block_cnt",
                "full_block_offset", "full_block_idx", "mask_payload", "fwd_work_desc")},
            "softmax_scale_log2": np.float32(original._LOG2_E / 16.0),
            "softmax_scale": np.float32(1.0 / 16.0),
        }

    def checker_options(self, c):
        return {} if c["sms"] is None else {"num_sm": c["sms"]}


EXAMPLE = CudnnSm100FlexAttentionForwardHd256()
