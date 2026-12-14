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

"""cuDNN SM100 FlexAttention forward (HD256) with its synchronization declared as tasks and links; see records/cudnn_sm100_flex_attention_forward_hd256/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.flex_attention.forward_hd256_sm100 import (
    _LN2,
    _NEG_INF,
    _TMA_CACHE,
    _TMA_CACHE_EVICT_FIRST,
    _TMA_CACHE_EVICT_LAST,
    _exp2,
    _ld_shared_f32,
    _load_i32,
    _load_u32x4,
    _log2,
    _packed,
    _packed_sum_source_128,
    _rcp,
    _reduce_max_128,
    _reduce_max_128_ternary,
    _st_shared_f32,
    _tmem_load16,
    _tmem_load2,
    _tmem_load32,
    _tmem_store16,
    _tmem_store2,
    _wait,
)

R, W = mk.permission.R, mk.permission.W


class _DirectWait:
    """The source's ``_wait``: ``txl.cuda.mbarrier_wait(bar, phase)``, without the barrier's ``phase ^ offset`` term."""

    def _wait(self, stage, phase):
        txl.cuda.mbarrier_wait(self.buf.ptr_to([stage]), phase)


_DIRECT = {}


def _wait_directly(bar):
    """Make a linked barrier's takes wait as the source does (its phase offset is 0)."""
    assert bar.phase_offset == 0
    base = type(bar)
    if base not in _DIRECT:
        _DIRECT[base] = type(f"Direct{base.__name__}", (_DirectWait, base), {})
    bar.__class__ = _DIRECT[base]


def _make_kernel(*, backend_config=None, **config):
    hq = int(config["num_q_heads"])
    hkv = int(config["num_kv_heads"])
    total_q = int(config["seqlen"])
    total_k = total_q
    dtype = config["dtype"]
    cta_group = int(config["cta_group_size"])
    varlen = config["sequence_mode"] == "varlen"
    has_lse = bool(config["return_lse"])
    per_head_mask = bool(config["per_head_mask"])
    analytic_causal_cta2_fixed = (
        config["mask"] == "causal"
        and cta_group == 2
        and not varlen
        and hq == 4
        and dtype in ("bfloat16", "float16")
        and hkv in (1, 4)
    )
    analytic_causal_cta1_fixed = (
        config["mask"] == "causal"
        and dtype in ("bfloat16", "float16")
        and cta_group == 1
        and not varlen
        and hq == 4
        and hkv in (1, 4)
    )
    contiguous_full_hstu_fixed = (
        config["mask"] == "hstu"
        and not varlen
        and hq == 4
        and total_q == 131072
        and (
            (dtype == "bfloat16" and hkv == 1)
            or (cta_group == 1 and dtype in ("bfloat16", "float16") and hkv == 4)
        )
    )
    batch = int(config.get("batch", 3 if varlen and total_q < 4096 else 1))
    if dtype not in ("bfloat16", "float16"):
        raise ValueError("dtype must be bfloat16 or float16")
    if cta_group not in (1, 2):
        raise ValueError("cta_group_size must be 1 or 2")
    if hq <= 0 or hkv <= 0 or hq % hkv:
        raise ValueError("num_q_heads must be a positive multiple of num_kv_heads")
    if total_q <= 0:
        raise ValueError("seqlen must be positive")

    ratio = hq // hkv
    elem_dtype = "bfloat16" if dtype == "bfloat16" else "float16"
    elem_dtype_name = dtype
    hmask = hq if per_head_mask else 1
    if varlen and batch > 1:
        q_lengths = [total_q // batch] * batch
        for i in range(total_q % batch):
            q_lengths[i] += 1
        if batch >= 3 and min(q_lengths) > 2:
            q_lengths[0] -= 1
            q_lengths[-1] += 1
    else:
        q_lengths = [total_q] * batch
    logical_tile = 128 * cta_group
    causal_dense_plan = analytic_causal_cta2_fixed and all(
        length % logical_tile == 0 for length in q_lengths
    )
    causal_dense_cta1 = analytic_causal_cta1_fixed and all(
        length % logical_tile == 0 for length in q_lengths
    )
    total_m_blocks = sum((length + logical_tile - 1) // logical_tile for length in q_lengths)
    task_count = total_m_blocks * hq
    smem_bytes = {(1, False): 230272, (1, True): 197504, (2, False): 164736, (2, True): 131968}[
        (cta_group, varlen)
    ]
    q_stage_bytes = 32768
    kv_stage_bytes = 32768 if cta_group == 1 else 16384
    sq_offset = 384
    sk_offset = 65920
    sv_offset = 131456 if cta_group == 1 else 98688
    so_offset = (196992 if cta_group == 1 else 131456) if not varlen else -1
    sum_offset = (
        (229760 if cta_group == 1 else 164224)
        if not varlen
        else (196992 if cta_group == 1 else 131456)
    )
    qk_idesc = {
        (1, "bfloat16"): 0x08200490,
        (1, "float16"): 0x08200010,
        (2, "bfloat16"): 0x10200490,
        (2, "float16"): 0x10200010,
    }[(cta_group, dtype)]
    pv_idesc = {
        (1, "bfloat16"): 0x08210490,
        (1, "float16"): 0x08210010,
        (2, "bfloat16"): 0x10210490,
        (2, "float16"): 0x10210010,
    }[(cta_group, dtype)]
    tma_g2s_4d = (
        "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
        if cta_group == 1
        else "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2"
    )
    tma_g2s_5d = (
        "cp.async.bulk.tensor.5d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
        if cta_group == 1
        else "cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2"
    )
    tma_s2g_5d = "cp.async.bulk.tensor.5d.global.shared::cta.tile.bulk_group.L2::cache_hint"
    q_tma_cache = (
        _TMA_CACHE_EVICT_FIRST
        if hkv == 1 and (causal_dense_plan or causal_dense_cta1)
        else _TMA_CACHE
    )
    kv_tma_cache = _TMA_CACHE_EVICT_LAST if hkv == 1 else _TMA_CACHE
    mma_f16 = f"tcgen05.mma.cta_group::{cta_group}.kind::f16"
    tmem_alloc = f"tcgen05.alloc.cta_group::{cta_group}.sync.aligned.shared::cta.b32"
    tmem_dealloc = f"tcgen05.dealloc.cta_group::{cta_group}.sync.aligned.b32"
    tmem_relinquish = f"tcgen05.relinquish_alloc_permit.cta_group::{cta_group}.sync.aligned"

    def prepare_host(params):
        def encode(tensor, dims, strides, box):
            descriptor = txl.stack_alloca("tensormap", 1)
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                descriptor,
                elem_dtype_name,
                len(dims),
                tensor.data,
                *dims,
                *strides,
                *box,
                *((1,) * len(dims)),
                0,
                3,
                2,
                0,
            )
            return descriptor

        q = params["q"]
        k = params["k"]
        v = params["v"]
        out = params["out"]
        map_q_tokens = total_q
        map_k_tokens = total_k
        q_batch_stride = 0 if varlen else total_q * hq * 512
        kv_batch_stride = 0 if varlen else total_k * hkv * 512
        qo_dims = (256, ratio, map_q_tokens, hkv, batch)
        qo_strides = (512, hq * 512, ratio * 512, q_batch_stride)
        # Tensor-map boxes describe each CTA's share.  CTA-group::2 combines
        # both shares in the completion transaction: Q remains M128 per CTA,
        # while K contributes N64 per CTA.  V contributes D128 per CTA.
        qo_box = (64, 1, 128, 1, 1)
        kv_dims = (256, map_k_tokens, hkv, batch)
        kv_strides = (hkv * 512, 512, kv_batch_stride)
        k_box = (64, 128 // cta_group, 1, 1)
        v_box = (64, 128, 1, 1)
        maps = [
            encode(q, qo_dims, qo_strides, qo_box),
            encode(k, kv_dims, kv_strides, k_box),
            encode(v, kv_dims, kv_strides, v_box),
        ]
        if not varlen:
            maps.append(encode(out, qo_dims, qo_strides, (64, 1, 128, 1, 1)))
        return tuple(maps)

    def kernel_body(
        q,
        k,
        v,
        out,
        lse,
        cu_q,
        cu_k,
        sequence_desc,
        mask_block_cnt,
        mask_block_offset,
        mask_block_idx,
        full_block_cnt,
        full_block_offset,
        full_block_idx,
        mask_payload,
        fwd_work_desc,
        softmax_scale_log2,
        softmax_scale,
        host,
    ):
        del q, k, v
        if varlen:
            q_map, k_map, v_map = host
            o_map = None
        else:
            q_map, k_map, v_map, o_map = host

        if cta_group == 1:
            cta_rank = txl.int32(0)
        else:
            cta_rank = txl.cuda.cluster_cta_id("x")
        block_x = txl.cta_id()
        task = txl.local_scalar("int32", init=block_x // cta_group)
        work_valid = txl.local_scalar("int32", init=1)
        clc_consumer_phase = txl.local_scalar("int32", init=0)
        logical_m = txl.local_scalar("int32", init=0)
        head = txl.local_scalar("int32", init=0)
        batch_idx = txl.local_scalar("int32", init=0)
        q_valid = txl.local_scalar("int32", init=0)
        q_begin = txl.local_scalar("int32", init=0)
        k_begin = txl.local_scalar("int32", init=0)
        partial_count = txl.local_scalar("int32", init=0)
        full_count = txl.local_scalar("int32", init=0)
        partial_base = txl.local_scalar("int32", init=0)
        full_base = txl.local_scalar("int32", init=0)

        def load_work_metadata():
            txl.assign(logical_m, _load_i32(fwd_work_desc, task * 4))
            txl.assign(head, _load_i32(fwd_work_desc, task * 4 + 1))
            txl.assign(batch_idx, _load_i32(fwd_work_desc, task * 4 + 2))
            txl.assign(q_valid, _load_i32(fwd_work_desc, task * 4 + 3))
            txl.assign(q_begin, _load_i32(sequence_desc, batch_idx * 8))
            txl.assign(k_begin, _load_i32(sequence_desc, batch_idx * 8 + 1))
            plan_outer = _load_i32(sequence_desc, batch_idx * 8 + 4) + logical_m
            plan_head = head if hmask != 1 else txl.int32(0)
            plan_row = plan_head * total_m_blocks + plan_outer
            if causal_dense_plan:
                txl.assign(partial_count, cta_group)
                txl.assign(full_count, logical_m * cta_group)
                txl.assign(partial_base, plan_row * cta_group)
            else:
                txl.assign(partial_count, _load_i32(mask_block_cnt, plan_row))
                txl.assign(full_count, _load_i32(full_block_cnt, plan_row))
                txl.assign(partial_base, _load_i32(mask_block_offset, plan_row))
                txl.assign(full_base, _load_i32(full_block_offset, plan_row))

        physical_m = logical_m * cta_group + cta_rank
        loop_blocks = txl.max(partial_count + full_count, 1)
        kv_head = head // ratio
        head_in_kv = head - kv_head * ratio
        warp = txl.warp_id()
        lane = txl.lane_id()
        tid = txl.thread_id()
        tid128 = tid & 127
        is_leader_cta = cta_rank == 0

        with txl.if_(warp == 9), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(q_map))
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
        with txl.if_(warp == 11), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))
        if not varlen:
            with txl.if_(warp == 4), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(o_map))

        arena = txl.alloc_tensor((smem_bytes,), "uint8", scope="shared.dyn", align=1024)
        smem = txl.smem_pool(base=arena)
        pool = smem.pool
        q_full = txl.TMABar(pool, 2)
        q_empty = txl.TCGen05Bar(pool, 2)
        k_full = txl.TMABar(pool, 2)
        k_empty = txl.TCGen05Bar(pool, 2)
        v_full = txl.TMABar(pool, 2)
        v_empty = txl.TCGen05Bar(pool, 2)
        score_full = txl.TCGen05Bar(pool, 2)
        score_empty = txl.MBarrier(pool, 2)
        p_full = txl.MBarrier(pool, 2)
        p_empty = txl.TCGen05Bar(pool, 2)
        stats_full = txl.MBarrier(pool, 2)
        stats_empty = txl.MBarrier(pool, 2)
        sum_full = txl.MBarrier(pool, 1)
        sum_empty = txl.MBarrier(pool, 1)
        o_full = txl.TCGen05Bar(pool, 1)
        o_empty = txl.MBarrier(pool, 1)
        tmem_dealloc_bar = txl.MBarrier(pool, 1, leader=(tid == 8 * 32))
        tmem_mailbox = pool.alloc((1,), "uint32", align=8)
        clc_full = txl.TMABar(pool, 1)
        clc_empty = txl.MBarrier(pool, 1)
        clc_response = pool.alloc((4,), "uint32", align=16)
        if pool.offset > sq_offset:
            raise AssertionError("shared protocol prefix exceeded source sQ offset")
        pool.alloc((sq_offset - pool.offset,), "uint8")
        pool.alloc((smem_bytes - pool.offset,), "uint8")
        if pool.offset != smem_bytes:
            raise AssertionError("shared arena size changed")

        q_smem = txl.decl_tensor(
            (2 * q_stage_bytes // 2,),
            elem_dtype_name,
            data=txl.ptr_byte_offset(
                arena.data, sq_offset, ty=txl.Ptr(elem_dtype_name, "shared.dyn")
            ),
            scope="shared.dyn",
            align=1024,
        )
        k_smem = txl.decl_tensor(
            (2 * kv_stage_bytes // 2,),
            elem_dtype_name,
            data=txl.ptr_byte_offset(
                arena.data, sk_offset, ty=txl.Ptr(elem_dtype_name, "shared.dyn")
            ),
            scope="shared.dyn",
            align=1024,
        )
        v_smem = txl.decl_tensor(
            (2 * kv_stage_bytes // 2,),
            elem_dtype_name,
            data=txl.ptr_byte_offset(
                arena.data, sv_offset, ty=txl.Ptr(elem_dtype_name, "shared.dyn")
            ),
            scope="shared.dyn",
            align=1024,
        )
        sum_smem = txl.decl_tensor(
            (128,),
            "float32",
            data=txl.ptr_byte_offset(arena.data, sum_offset, ty=txl.Ptr("float32", "shared.dyn")),
            scope="shared.dyn",
            align=16,
        )
        if not varlen:
            # Port: the staging's extent, 128 x 128 (records/cudnn_sm100_flex_attention_forward_hd256/plan.md); the source declares 128 x 256 past the arena's end.
            o_smem = txl.decl_tensor(
                (128 * 128,),
                elem_dtype_name,
                data=txl.ptr_byte_offset(
                    arena.data, so_offset, ty=txl.Ptr(elem_dtype_name, "shared.dyn")
                ),
                scope="shared.dyn",
                align=1024,
            )

        q_full.init(1)
        q_empty.init(1)
        k_full.init(1)
        k_empty.init(1)
        v_full.init(1)
        v_empty.init(1)
        score_full.init(1)
        score_empty.init(128 * cta_group)
        p_full.init(128 * cta_group)
        p_empty.init(1)
        stats_full.init(128)
        stats_empty.init(128)
        sum_full.init(128)
        sum_empty.init(128)
        o_full.init(1)
        o_empty.init(128 * cta_group)
        if cta_group == 2:
            tmem_dealloc_bar.init(32)
        clc_full.init(1)
        clc_empty.init(384 * cta_group)
        txl.ptx.fence.mbarrier_init.release.cluster()
        if cta_group == 2:
            txl.ptx.barrier.cluster.arrive.relaxed()
            txl.ptx.barrier.cluster.wait()
        else:
            txl.cuda.cta_sync()

        # The TMA rings run between the load warps' Tasks and the attention Task, the CLC response from the
        # scheduler to every role; every other handoff stays inside the attention Task (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
        cluster = cta_group == 2
        both = {"ctas": (0, 2)} if cluster else {}
        launcher = mk.link()
        for bar in (q_full, q_empty, k_full, k_empty, v_full, v_empty, clc_full, clc_empty, score_full, score_empty,
                    p_full, p_empty, stats_full, stats_empty, sum_full, sum_empty, o_full, o_empty):
            _wait_directly(bar)
        ring_full = {"domain": "cluster"} if cluster else {}
        ring_empty = {"cta_group": 2, "cta_mask": txl.uint16(3)} if cluster else {}
        q_full_link = mk.link(mk.contracts.Mbarrier, q_full, **ring_full)
        q_empty_link = mk.link(mk.contracts.Mbarrier, q_empty, **ring_empty)
        k_full_link = mk.link(mk.contracts.Mbarrier, k_full, **ring_full)
        k_empty_link = mk.link(mk.contracts.Mbarrier, k_empty, **ring_empty)
        v_full_link = mk.link(mk.contracts.Mbarrier, v_full, **ring_full)
        v_empty_link = mk.link(mk.contracts.Mbarrier, v_empty, **ring_empty)
        # The CLC response: CTA 0's try_cancel writes it into every CTA of the cluster (clc_full), every thread
        # reads its own CTA's copy and returns it to CTA 0 (clc_empty).
        clc_full_link = mk.link(mk.contracts.Mbarrier, clc_full, remote=lane)
        if cluster:
            # Port: each give carries its CTA's shared memory only (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
            clc_empty_link = mk.link(mk.contracts.Mbarrier, clc_empty, remote=0)
        else:
            clc_empty_link = mk.link(mk.contracts.Mbarrier, clc_empty, remote=0)
        q_elems = q_stage_bytes // 2
        kv_elems = kv_stage_bytes // 2

        def q_slot(stage, own=W, size=q_elems, **ctas):
            return own(q_smem[stage * q_elems : stage * q_elems + size], **ctas)

        def k_slot(stage, **ctas):
            return W(k_smem[stage * kv_elems : stage * kv_elems + kv_elems], **ctas)

        def v_slot(stage, **ctas):
            return W(v_smem[stage * kv_elems : stage * kv_elems + kv_elems], **ctas)

        for stage in range(2):
            mk.give(q_empty_link, stage, at=(stage, 1), completion="init", owns=q_slot(stage, **both))
            mk.give(k_empty_link, stage, at=(stage, 1), completion="init", owns=k_slot(stage, **both))
            mk.give(v_empty_link, stage, at=(stage, 1), completion="init", owns=v_slot(stage, **both))
        mk.give(clc_empty_link, 0, at=(0, 1), completion="init", owns=W(clc_response[:], **both))
        # The roles' Tensor Memory and shared hand-offs (records/cudnn_sm100_flex_attention_forward_hd256/plan.md): the MMA's commits reach both CTAs, the softmax
        # and correction warps of each CTA arrive on CTA 0's barriers.
        score_full_link = mk.link(mk.contracts.Mbarrier, score_full, **ring_empty)
        score_empty_link = mk.link(mk.contracts.Mbarrier, score_empty, remote=0)
        p_full_link = mk.link(mk.contracts.Mbarrier, p_full, remote=0)
        p_empty_link = mk.link(mk.contracts.Mbarrier, p_empty, **ring_empty)
        o_full_link = mk.link(mk.contracts.Mbarrier, o_full, **ring_empty)
        o_empty_link = mk.link(mk.contracts.Mbarrier, o_empty, remote=0)
        stats_full_link = mk.link(mk.contracts.Mbarrier, stats_full)
        stats_empty_link = mk.link(mk.contracts.Mbarrier, stats_empty)
        sum_full_link = mk.link(mk.contracts.Mbarrier, sum_full)
        sum_empty_link = mk.link(mk.contracts.Mbarrier, sum_empty)

        def tcols(first, width, **ctas):
            """Tensor Memory columns [first, first + width) of every lane."""
            return (W((tmem_mailbox, 0, 128, first, first + width), **ctas),)

        # Score stage s: columns [128 s, 128 s + 128); P its first 64, the statistics the next 2, the rest after.
        def p_cols(stage, **ctas):
            return tcols(stage * 128, 64, **ctas)

        def stats_cols(stage, when=True, **ctas):
            """The statistics cells; none where ``when`` is false (a runtime condition)."""
            return tcols(stage * 128 + 64, 2 if when is True else txl.if_then_else(when, 2, 0), **ctas)

        def score_rest(stage, **ctas):
            return tcols(stage * 128 + 66, 62, **ctas)

        def score_cols(stage, **ctas):
            return tcols(stage * 128, 128, **ctas)

        def o_cols(**ctas):
            return tcols(256, 256, **ctas)

        for stage in range(2):
            mk.give(score_empty_link, stage, at=(stage, 1), completion="init", owns=score_rest(stage, **both))
            mk.give(p_empty_link, stage, at=(stage, 1), completion="init", owns=())
            mk.give(stats_empty_link, stage, at=(stage, 1), completion="init", owns=())
        mk.give(o_empty_link, 0, at=(0, 1), completion="init", owns=o_cols(**both))
        mk.give(sum_empty_link, 0, at=(0, 1), completion="init", owns=W(sum_smem[:]))
        cluster_index = block_x // cta_group

        def launch_id(slot):
            """A launcher take of the CTA's own: slot 0-15 of its cluster's block before the work items' ids."""
            return -1 - (cluster_index * 16 + slot) * cta_group - cta_rank

        def item_id(kind):
            """A launcher take of the work item ``task``."""
            return (task * 16 + kind) * cta_group + cta_rank

        def metadata():
            arrays = (sequence_desc, fwd_work_desc, mask_block_cnt, mask_block_offset, mask_block_idx,
                      full_block_cnt, full_block_offset, full_block_idx, mask_payload)
            return tuple(R(array[:]) for array in arrays)

        class _Occurrence:
            """A role's part of a Task occurrence: entered and left around each CLC step (records/cudnn_sm100_flex_attention_forward_hd256/plan.md)."""

            def __init__(self, name, item, **scope):
                self.name, self.item, self.scope_kw, self.scope = name, item, scope, None

            def enter(self):
                self.scope = mk.task(self.name, self.item, **self.scope_kw)
                self.scope.__enter__()

            def leave(self):
                self.scope.__exit__(None, None, None)
                self.scope = None

        # Each role's own occurrence (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
        mma_task = _Occurrence("mma", cluster_index, **({"scope": "cluster"} if cluster else {}))
        softmax_task = _Occurrence("softmax", cluster_index, **({"scope": "cluster"} if cluster else {}))
        correction_task = _Occurrence("correction", cluster_index, **({"scope": "cluster"} if cluster else {}))
        # The load warps' own occurrences: the Q/K/V rings run between them and the MMA's (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
        qk_load = _Occurrence("qk_load", cluster_index, **({"scope": "cluster"} if cluster else {}))
        v_load = _Occurrence("v_load", cluster_index, **({"scope": "cluster"} if cluster else {}))

        def advance2(stage, phase):
            txl.assign(stage, stage + 1)
            with txl.if_(stage == 2), txl.then_():
                txl.assign(stage, 0)
                txl.assign(phase, phase ^ 1)

        def tma_full_ptr(barrier, stage):
            local = txl.cuda.cvta_generic_to_shared(barrier.ptr_to([stage]))
            if cta_group == 1:
                return local
            mapped = txl.local_scalar("uint32")
            txl.ptx.mapa.shared__cluster.u32(mapped, local, txl.uint32(0))
            return mapped

        def tma_g2s_dst(pointer):
            if cta_group == 1:
                return pointer
            cluster_pointer = txl.local_scalar("uint64")
            txl.ptx.cvta.to.shared__cluster.u64(cluster_pointer, pointer)
            return txl.cast(cluster_pointer, "uint32")

        def advance_work():
            """The CLC step: each thread's read of its CTA's response is a Task of its own, between the items of
            its role (records/cudnn_sm100_flex_attention_forward_hd256/plan.md)."""
            response = _Occurrence("clc_response", block_x)
            response.enter()
            mk.take(clc_full_link, 0, at=(0, clc_consumer_phase), owns=R(clc_response[:]))
            payload = txl.local_scalar("uint128")
            payload_lo = txl.local_scalar("uint64")
            payload_hi = txl.local_scalar("uint64")
            canceled = txl.local_scalar("uint32")
            next_cta = txl.local_scalar("uint32", init=txl.uint32(0xFFFFFFFF))
            txl.ptx.ld.shared.v2.b64(payload_lo, payload_hi, txl.address_of(clc_response[0]))
            txl.ptx.mov.b128(payload, payload_lo, payload_hi)
            txl.ptx.clusterlaunchcontrol.query_cancel.is_canceled.pred.b128(canceled, payload)
            txl.ptx.clusterlaunchcontrol.query_cancel.get_first_ctaid__x.b32.b128(
                next_cta, payload, pred=canceled
            )
            txl.assign(work_valid, txl.cast(canceled, "int32"))
            with txl.if_(canceled != 0), txl.then_():
                txl.assign(task, txl.cast(next_cta // txl.uint32(cta_group), "int32"))
            txl.ptx.fence.proxy.async_.shared__cta()
            mk.give(clc_empty_link, 0, at=(0,), pred=txl.bool(True), owns=R(clc_response[:]))
            response.leave()
            txl.assign(clc_consumer_phase, clc_consumer_phase ^ 1)

        def selected_nblock(step):
            if causal_dense_plan:
                return txl.if_then_else(
                    step < cta_group, logical_m * cta_group + step, step - cta_group
                )
            elif causal_dense_cta1:
                result = txl.local_scalar("int32", init=txl.int32(0))
                with txl.if_(partial_count + full_count > 0), txl.then_():
                    with txl.if_(step < partial_count):
                        with txl.then_():
                            txl.assign(result, logical_m * cta_group + step)
                        with txl.else_():
                            txl.assign(result, step - partial_count)
                return result
            else:
                result = txl.local_scalar("int32", init=txl.int32(0))
                with txl.if_(partial_count + full_count > 0), txl.then_():
                    with txl.if_(step < partial_count):
                        with txl.then_():
                            txl.assign(result, _load_i32(mask_block_idx, partial_base + step))
                        with txl.else_():
                            txl.assign(
                                result, _load_i32(full_block_idx, full_base + step - partial_count)
                            )
                return result

        def issue_mma(dst, a, b, idesc, accumulate):
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                if cta_group == 1:
                    txl.ptx[mma_f16](
                        txl.cast(dst, "uint32"),
                        a,
                        b,
                        txl.uint32(idesc),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.cast(accumulate, "bool"),
                    )
                else:
                    txl.ptx[mma_f16](
                        txl.cast(dst, "uint32"),
                        a,
                        b,
                        txl.uint32(idesc),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.cast(accumulate, "bool"),
                    )

        def commit_tcgen(link, stage, owns):
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                mk.give(link, stage, at=(stage,), completion="tcgen05", owns=owns)

        def fill(link, stage, tx, owns, leader):
            """Port: the source arms the full barrier before its copies; here CTA 0's leader lane arrives with the
            bytes after them, and another CTA's copies (completing on CTA 0's barrier) give without an arrival
            (records/cudnn_sm100_flex_attention_forward_hd256/plan.md)."""
            with txl.if_((leader != 0) & is_leader_cta), txl.then_():
                mk.give(link, stage, at=(stage,), completion="target", tx=tx, owns=owns)
            if cluster:
                with txl.if_((leader != 0) & (cta_rank != 0)), txl.then_():
                    mk.give(link, stage, at=(stage,), completion="target", owns=owns)

        roles = txl.specialize(chain_dispatch=True)
        r_softmax = roles.role("softmax", warps=range(0, 4), regs=240)
        r_correction = roles.role("correction", warps=range(4, 8), regs=128)
        r_mma = roles.role("mma", warps=[8], regs=72)
        r_qk_load = roles.role("qk_load", warps=[9], regs=72)
        r_scheduler = roles.role("scheduler", warps=[10], regs=72)
        r_v_load = roles.role("v_load", warps=[11], regs=72)

        with r_qk_load:
            q_stage = txl.local_scalar("int32", init=0)
            q_phase = txl.local_scalar("int32", init=1)
            k_stage = txl.local_scalar("int32", init=0)
            k_phase = txl.local_scalar("int32", init=1)
            qk_load.enter()
            mk.take(launcher, launch_id(0), owns=metadata())
            qk_load.leave()
            with txl.while_(work_valid != 0):
                qk_load.enter()
                load_work_metadata()
                for qk_iter in range(2):
                    mk.take(q_empty_link, q_stage, at=(q_stage, q_phase), owns=q_slot(q_stage))
                    leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
                    q_row = q_begin + physical_m * 128 if varlen else physical_m * 128
                    mk.take(launcher, item_id(qk_iter), owns=R((q_map, (qk_iter * 128, qk_iter * 128 + 128),
                                                                (head_in_kv, head_in_kv + 1), (q_row, q_row + 128),
                                                                (kv_head, kv_head + 1), (batch_idx, batch_idx + 1))))
                    for band in range(2):
                        q_token = q_begin + physical_m * 128 if varlen else physical_m * 128
                        txl.ptx[tma_g2s_5d](
                            tma_g2s_dst(
                                q_smem.ptr_to([q_stage * (q_stage_bytes // 2) + band * 128 * 64])
                            ),
                            txl.address_of(q_map),
                            txl.int32(qk_iter * 128 + band * 64),
                            head_in_kv,
                            q_token,
                            kv_head,
                            batch_idx,
                            tma_full_ptr(q_full, q_stage),
                            q_tma_cache,
                            pred=leader,
                        )
                    fill(q_full_link, q_stage, 32768 if cta_group == 1 else 65536, q_slot(q_stage), leader)
                    advance2(q_stage, q_phase)

                def load_k_block(nblock):
                    for qk_iter in range(2):
                        mk.take(k_empty_link, k_stage, at=(k_stage, k_phase), owns=k_slot(k_stage))
                        leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
                        k_row = k_begin + nblock * 128 + cta_rank * 64
                        mk.take(launcher, item_id(2), owns=R((k_map, (qk_iter * 128, qk_iter * 128 + 128),
                                                              (k_row, k_row + 128 // cta_group),
                                                              (kv_head, kv_head + 1), (batch_idx, batch_idx + 1))))
                        for band in range(2):
                            local_band_elems = 128 * 64 if cta_group == 1 else 64 * 64
                            txl.ptx[tma_g2s_4d](
                                tma_g2s_dst(
                                    k_smem.ptr_to(
                                        [k_stage * (kv_stage_bytes // 2) + band * local_band_elems]
                                    )
                                ),
                                txl.address_of(k_map),
                                txl.int32(qk_iter * 128 + band * 64),
                                k_begin + nblock * 128 + cta_rank * 64,
                                kv_head,
                                batch_idx,
                                tma_full_ptr(k_full, k_stage),
                                kv_tma_cache,
                                pred=leader,
                            )
                        fill(k_full_link, k_stage, 32768, k_slot(k_stage), leader)
                        advance2(k_stage, k_phase)

                step = txl.local_scalar("int32", init=0)
                if causal_dense_plan and (hkv == 1 or dtype == "float16"):
                    with txl.while_(step < cta_group):
                        load_k_block(logical_m * cta_group + step)
                        txl.assign(step, step + 1)
                    txl.assign(step, 0)
                    with txl.while_(step < full_count):
                        load_k_block(step)
                        txl.assign(step, step + 1)
                elif causal_dense_cta1:
                    with txl.while_(step < cta_group):
                        load_k_block(logical_m * cta_group + step)
                        txl.assign(step, step + 1)
                    txl.assign(step, 0)
                    with txl.while_(step < full_count):
                        load_k_block(step)
                        txl.assign(step, step + 1)
                elif contiguous_full_hstu_fixed:
                    full_start = txl.local_scalar("int32", init=0)
                    with txl.if_(full_count > 0), txl.then_():
                        txl.assign(full_start, _load_i32(full_block_idx, full_base))
                    with txl.while_(step < partial_count):
                        load_k_block(_load_i32(mask_block_idx, partial_base + step))
                        txl.assign(step, step + 1)
                    txl.assign(step, 0)
                    with txl.while_(step < full_count):
                        load_k_block(full_start + step)
                        txl.assign(step, step + 1)
                else:
                    with txl.while_(step < loop_blocks):
                        load_k_block(selected_nblock(step))
                        txl.assign(step, step + 1)
                qk_load.leave()
                advance_work()
            qk_load.enter()
            mk.take(k_empty_link, k_stage, at=(k_stage, k_phase), owns=k_slot(k_stage))
            mk.take(q_empty_link, q_stage, at=(q_stage, q_phase), owns=q_slot(q_stage))
            qk_load.leave()

        with r_v_load:
            v_stage = txl.local_scalar("int32", init=0)
            v_phase = txl.local_scalar("int32", init=1)
            v_load.enter()
            mk.take(launcher, launch_id(1), owns=metadata())
            v_load.leave()
            with txl.while_(work_valid != 0):
                v_load.enter()
                load_work_metadata()

                def load_v_block(nblock):
                    for dv_iter in range(2):
                        mk.take(v_empty_link, v_stage, at=(v_stage, v_phase), owns=v_slot(v_stage))
                        leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
                        v_col = dv_iter * 128 + (cta_rank * 64 if cta_group == 2 else 0)
                        mk.take(launcher, item_id(3), owns=R((v_map, (v_col, v_col + 128 // cta_group),
                                                              (k_begin + nblock * 128, k_begin + nblock * 128 + 128),
                                                              (kv_head, kv_head + 1), (batch_idx, batch_idx + 1))))
                        if cta_group == 1:
                            for band in range(2):
                                txl.ptx[tma_g2s_4d](
                                    tma_g2s_dst(
                                        v_smem.ptr_to(
                                            [v_stage * (kv_stage_bytes // 2) + band * 128 * 64]
                                        )
                                    ),
                                    txl.address_of(v_map),
                                    txl.int32(dv_iter * 128 + band * 64),
                                    k_begin + nblock * 128,
                                    kv_head,
                                    batch_idx,
                                    tma_full_ptr(v_full, v_stage),
                                    kv_tma_cache,
                                    pred=leader,
                                )
                        else:
                            txl.ptx[tma_g2s_4d](
                                tma_g2s_dst(v_smem.ptr_to([v_stage * (kv_stage_bytes // 2)])),
                                txl.address_of(v_map),
                                txl.int32(dv_iter * 128) + cta_rank * 64,
                                k_begin + nblock * 128,
                                kv_head,
                                batch_idx,
                                tma_full_ptr(v_full, v_stage),
                                kv_tma_cache,
                                pred=leader,
                            )
                        fill(v_full_link, v_stage, 32768, v_slot(v_stage), leader)
                        advance2(v_stage, v_phase)

                step = txl.local_scalar("int32", init=0)
                if causal_dense_plan and (hkv == 1 or dtype == "float16"):
                    with txl.while_(step < cta_group):
                        load_v_block(logical_m * cta_group + step)
                        txl.assign(step, step + 1)
                    txl.assign(step, 0)
                    with txl.while_(step < full_count):
                        load_v_block(step)
                        txl.assign(step, step + 1)
                elif causal_dense_cta1:
                    with txl.while_(step < cta_group):
                        load_v_block(logical_m * cta_group + step)
                        txl.assign(step, step + 1)
                    txl.assign(step, 0)
                    with txl.while_(step < full_count):
                        load_v_block(step)
                        txl.assign(step, step + 1)
                elif contiguous_full_hstu_fixed:
                    full_start = txl.local_scalar("int32", init=0)
                    with txl.if_(full_count > 0), txl.then_():
                        txl.assign(full_start, _load_i32(full_block_idx, full_base))
                    with txl.while_(step < partial_count):
                        load_v_block(_load_i32(mask_block_idx, partial_base + step))
                        txl.assign(step, step + 1)
                    txl.assign(step, 0)
                    with txl.while_(step < full_count):
                        load_v_block(full_start + step)
                        txl.assign(step, step + 1)
                else:
                    with txl.while_(step < loop_blocks):
                        load_v_block(selected_nblock(step))
                        txl.assign(step, step + 1)
                v_load.leave()
                advance_work()
            v_load.enter()
            mk.take(v_empty_link, v_stage, at=(v_stage, v_phase), owns=v_slot(v_stage))
            v_load.leave()

        with r_mma:
            tmem_base = txl.local_scalar("uint32")
            # TMEM is allocated, published and deallocated outside the roles' Tasks (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
            txl.ptx[tmem_alloc](txl.address_of(tmem_mailbox[0]), txl.uint32(512))
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            mma_task.enter()
            # With cta_group 2 the leader's MMA writes both CTAs' Tensor Memory: the pair's MMA warps take both in one
            # take (the leader's id), so the leader is ordered after the take of the peer's too (C1). The score
            # stages' P and statistics columns; their other columns come with score_empty's init gives, O with
            # o_empty's.
            tmem_take = launch_id(2) + cta_rank if cta_group == 2 else launch_id(2)
            mk.take(launcher, tmem_take, owns=p_cols(0, **both) + stats_cols(0, **both) + p_cols(1, **both)
                    + stats_cols(1, **both) + metadata())
            mma_task.leave()
            q_stage = txl.local_scalar("int32", init=0)
            q_phase = txl.local_scalar("int32", init=0)
            k_stage = txl.local_scalar("int32", init=0)
            k_phase = txl.local_scalar("int32", init=0)
            v_stage = txl.local_scalar("int32", init=0)
            v_phase = txl.local_scalar("int32", init=0)
            score_stage = txl.local_scalar("int32", init=0)
            score_phase = txl.local_scalar("int32", init=1)
            p_stage = txl.local_scalar("int32", init=0)
            p_phase = txl.local_scalar("int32", init=0)
            o_phase = txl.local_scalar("int32", init=1)
            accumulated = txl.local_scalar("int32", init=0)
            step = txl.local_scalar("int32", init=0)
            with txl.if_(is_leader_cta), txl.then_():
                with txl.while_(work_valid != 0):
                    mma_task.enter()
                    load_work_metadata()
                    txl.assign(accumulated, 0)
                    txl.assign(step, 0)
                    with txl.while_(step < loop_blocks):
                        mk.take(score_empty_link, score_stage, at=(score_stage, score_phase),
                                owns=score_rest(score_stage, **both))
                        for qk_iter in range(2):
                            txl.assign(q_stage, qk_iter)
                            # The source waits for Q at every block; the item's first wait takes it.
                            mk.take(q_full_link, q_stage, at=(q_stage, q_phase), owns=q_slot(
                                q_stage, R, txl.if_then_else(step == 0, q_elems, 0), **both))
                            mk.take(k_full_link, k_stage, at=(k_stage, k_phase), owns=k_slot(k_stage, **both))
                            q_desc = txl.SmemDescriptor()
                            q_desc.init(
                                q_smem.ptr_to([q_stage * (q_stage_bytes // 2)]),
                                ldo=1024,
                                sdo=64,
                                swizzle=3,
                            )
                            q_desc.make_lo_uniform()
                            k_desc = txl.SmemDescriptor()
                            k_desc.init(
                                k_smem.ptr_to([k_stage * (kv_stage_bytes // 2)]),
                                ldo=1024,
                                sdo=64,
                                swizzle=3,
                            )
                            k_desc.make_lo_uniform()
                            for kphase in range(8):
                                qk_offset = (kphase & 3) * 2 + (kphase // 4) * 1024
                                k_qk_offset = (kphase & 3) * 2 + (kphase // 4) * (1024 // cta_group)
                                issue_mma(
                                    tmem_base + score_stage * 128,
                                    q_desc.add_16B_offset(qk_offset),
                                    k_desc.add_16B_offset(k_qk_offset),
                                    qk_idesc,
                                    (qk_iter != 0) or (kphase != 0),
                                )
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                mk.give(k_empty_link, k_stage, at=(k_stage,), completion="tcgen05",
                                        owns=k_slot(k_stage, **both))
                            advance2(k_stage, k_phase)
                        commit_tcgen(score_full_link, score_stage, score_cols(score_stage, **both))
                        advance2(score_stage, score_phase)

                        with txl.if_(step != 0), txl.then_():
                            # P of the previous block, with its statistics cells when that block was the item's
                            # first; the statistics of the others come back with the correction's o_empty (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
                            mk.take(p_full_link, p_stage, at=(p_stage, p_phase),
                                    owns=p_cols(p_stage, **both) + stats_cols(p_stage, step == 1, **both))
                            mk.take(o_empty_link, 0, at=(0, o_phase),
                                    owns=o_cols(**both) + stats_cols(p_stage, step != 1, **both))
                            # Port: the PV reads P and accumulates into O after the threads' stores (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            for dv_iter in range(2):
                                mk.take(v_full_link, v_stage, at=(v_stage, v_phase), owns=v_slot(v_stage, **both))
                                v_desc = txl.SmemDescriptor()
                                v_desc.init(
                                    v_smem.ptr_to([v_stage * (kv_stage_bytes // 2)]),
                                    ldo=1024,
                                    sdo=64,
                                    swizzle=3,
                                )
                                v_desc.make_lo_uniform()
                                for kphase in range(8):
                                    issue_mma(
                                        tmem_base + 256 + dv_iter * 128,
                                        tmem_base + p_stage * 128 + kphase * 8,
                                        v_desc.add_16B_offset(kphase * 128),
                                        pv_idesc,
                                        (accumulated != 0) | (kphase != 0),
                                    )
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    mk.give(v_empty_link, v_stage, at=(v_stage,), completion="tcgen05",
                                            owns=v_slot(v_stage, **both))
                                advance2(v_stage, v_phase)
                            commit_tcgen(o_full_link, 0, o_cols(**both))
                            txl.assign(o_phase, o_phase ^ 1)
                            commit_tcgen(p_empty_link, p_stage, ())
                            advance2(p_stage, p_phase)
                            txl.assign(accumulated, 1)
                        txl.assign(step, step + 1)

                    for stage in range(2):
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(q_empty_link, stage, at=(stage,), completion="tcgen05",
                                    owns=q_slot(stage, R, **both))
                    mk.take(p_full_link, p_stage, at=(p_stage, p_phase),
                            owns=p_cols(p_stage, **both) + stats_cols(p_stage, loop_blocks == 1, **both))
                    mk.take(o_empty_link, 0, at=(0, o_phase),
                            owns=o_cols(**both) + stats_cols(p_stage, loop_blocks != 1, **both))
                    # Port: as above (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    for dv_iter in range(2):
                        mk.take(v_full_link, v_stage, at=(v_stage, v_phase), owns=v_slot(v_stage, **both))
                        v_desc = txl.SmemDescriptor()
                        v_desc.init(
                            v_smem.ptr_to([v_stage * (kv_stage_bytes // 2)]),
                            ldo=1024,
                            sdo=64,
                            swizzle=3,
                        )
                        v_desc.make_lo_uniform()
                        for kphase in range(8):
                            issue_mma(
                                tmem_base + 256 + dv_iter * 128,
                                tmem_base + p_stage * 128 + kphase * 8,
                                v_desc.add_16B_offset(kphase * 128),
                                pv_idesc,
                                (accumulated != 0) | (kphase != 0),
                            )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(v_empty_link, v_stage, at=(v_stage,), completion="tcgen05",
                                    owns=v_slot(v_stage, **both))
                        advance2(v_stage, v_phase)
                    commit_tcgen(o_full_link, 0, o_cols(**both))
                    txl.assign(o_phase, o_phase ^ 1)
                    commit_tcgen(p_empty_link, p_stage, ())
                    advance2(p_stage, p_phase)
                    txl.assign(q_phase, q_phase ^ 1)
                    mma_task.leave()
                    advance_work()
                mma_task.enter()
                mk.take(score_empty_link, score_stage, at=(score_stage, score_phase),
                        owns=score_rest(score_stage, **both))
                mk.take(o_empty_link, 0, at=(0, o_phase), owns=o_cols(**both))
                mma_task.leave()
            with txl.if_(cta_rank != 0), txl.then_():
                with txl.while_(work_valid != 0):
                    advance_work()

            txl.ptx[tmem_relinquish]()
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            if cta_group == 2:
                tmem_dealloc_bar.arrive(0, remote=1 - cta_rank)
                _wait(tmem_dealloc_bar, 0, 0)
            txl.ptx[tmem_dealloc](tmem_base, txl.uint32(512))

        with r_softmax:
            tmem_base = txl.local_scalar("uint32")
            # TMEM's address, which the MMA warp publishes (bar.sync 1).
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            softmax_task.enter()
            mk.take(launcher, launch_id(3), owns=metadata())
            softmax_task.leave()
            row_hi = txl.shift_left(txl.cast((warp % 4) * 32, "uint32"), txl.uint32(16))
            score_stage = txl.local_scalar("int32", init=0)
            score_phase = txl.local_scalar("int32", init=0)
            p_stage = txl.local_scalar("int32", init=0)
            p_phase = txl.local_scalar("int32", init=1)
            stats_stage = txl.local_scalar("int32", init=0)
            stats_phase = txl.local_scalar("int32", init=1)
            sum_phase = txl.local_scalar("int32", init=1)
            row_max = txl.local_scalar("float32", init=txl.float32(_NEG_INF))
            row_sum = txl.local_scalar("float32", init=txl.float32(0.0))
            step = txl.local_scalar("int32", init=0)

            def softmax_step(mask_mode, step):
                mk.take(score_full_link, score_stage, at=(score_stage, score_phase), owns=score_cols(score_stage))
                # Port: tcgen05 fences around the Tensor Memory handoffs (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                score = txl.alloc_local((128,), "float32")
                for fragment in range(4):
                    regs = txl.alloc_local((32,), "float32")
                    _tmem_load32(regs, tmem_base + score_stage * 128 + fragment * 32 + row_hi)
                    with txl.unroll(32) as j:
                        txl.assign(score[fragment * 32 + j], regs[j])
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # The score columns but P's and the statistics', which this block's softmax writes next (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
                mk.give(score_empty_link, score_stage, at=(score_stage,), pred=txl.bool(True),
                        owns=score_rest(score_stage))

                if mask_mode == "empty":
                    with txl.unroll(128) as j:
                        txl.assign(score[j], txl.float32(_NEG_INF))
                elif mask_mode == "partial":
                    if causal_dense_cta1:
                        with txl.unroll(128) as j:
                            txl.assign(
                                score[j],
                                txl.if_then_else(j <= tid128, score[j], txl.float32(_NEG_INF)),
                            )
                    elif causal_dense_plan:
                        with txl.if_(step == cta_rank), txl.then_():
                            with txl.unroll(128) as j:
                                txl.assign(
                                    score[j],
                                    txl.if_then_else(j <= tid128, score[j], txl.float32(_NEG_INF)),
                                )
                        with txl.if_(step > cta_rank), txl.then_():
                            with txl.unroll(128) as j:
                                txl.assign(score[j], txl.float32(_NEG_INF))
                    else:
                        payload_linear = (
                            (partial_base + step) * cta_group + cta_rank
                        ) * 128 * 4 + tid128 * 4
                        words = _load_u32x4(mask_payload, payload_linear)
                        with txl.unroll(128) as j:
                            keep = (
                                txl.bitwise_and(
                                    txl.shift_right(words[j // 32], txl.uint32(j & 31)),
                                    txl.uint32(1),
                                )
                                != 0
                            )
                            txl.assign(
                                score[j], txl.if_then_else(keep, score[j], txl.float32(_NEG_INF))
                            )

                old_max = txl.local_scalar("float32", init=row_max)
                if hkv == 1 and (causal_dense_plan or causal_dense_cta1):
                    txl.assign(row_max, _reduce_max_128_ternary(score, row_max))
                else:
                    txl.assign(row_max, _reduce_max_128(score, row_max))
                safe_max = txl.local_scalar(
                    "float32",
                    init=txl.if_then_else(
                        row_max != txl.float32(_NEG_INF), row_max, txl.float32(0.0)
                    ),
                )
                mk.take(stats_empty_link, stats_stage, at=(stats_stage, stats_phase), owns=())
                stats_values = txl.alloc_local((2,), "float32")
                txl.assign(stats_values[0], old_max)
                txl.assign(stats_values[1], safe_max)
                _tmem_store2(stats_values, tmem_base + score_stage * 128 + 64 + row_hi)
                txl.ptx.tcgen05.wait__st.sync.aligned()
                txl.ptx.tcgen05.fence__before_thread_sync()
                # The item's first statistics go to the MMA with P (the correction warps do not read them).
                mk.give(stats_full_link, stats_stage, at=(stats_stage,), owns=stats_cols(stats_stage, step != 0))
                advance2(stats_stage, stats_phase)

                mk.take(p_empty_link, p_stage, at=(p_stage, p_phase), owns=())
                negative_max_scale = txl.local_scalar(
                    "float32", init=-safe_max * softmax_scale_log2
                )
                with txl.unroll(64) as pair:
                    base = pair * 2
                    _packed(
                        "fma.rn.f32x2",
                        score,
                        base,
                        score[base],
                        score[base + 1],
                        softmax_scale_log2,
                        softmax_scale_log2,
                        negative_max_scale,
                        negative_max_scale,
                    )
                with txl.unroll(128) as j:
                    txl.assign(score[j], _exp2(score[j]))
                packed_p = txl.alloc_local((64,), "uint32")
                with txl.unroll(64) as pair:
                    base = pair * 2
                    if dtype == "bfloat16":
                        txl.ptx.cvt.rn.bf16x2.f32(packed_p[pair], score[base + 1], score[base])
                    else:
                        txl.ptx.cvt.rn.f16x2.f32(packed_p[pair], score[base + 1], score[base])
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                    txl.cast(tmem_base + p_stage * 128 + row_hi, "uint32"),
                    *(packed_p[i] for i in range(32)),
                )
                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                    txl.cast(tmem_base + p_stage * 128 + 32 + row_hi, "uint32"),
                    *(packed_p[32 + i] for i in range(32)),
                )
                txl.ptx.tcgen05.wait__st.sync.aligned()
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_full_link, p_stage, at=(p_stage,), pred=txl.bool(True),
                        owns=p_cols(p_stage) + stats_cols(p_stage, step == 0))
                advance2(p_stage, p_phase)
                acc_scale = txl.local_scalar(
                    "float32",
                    init=_exp2(softmax_scale_log2 * (old_max - safe_max)) * txl.float32(0.5),
                )
                txl.assign(row_sum, _packed_sum_source_128(score, row_sum, acc_scale))
                advance2(score_stage, score_phase)

            with txl.while_(work_valid != 0):
                softmax_task.enter()
                load_work_metadata()
                txl.assign(row_max, txl.float32(_NEG_INF))
                txl.assign(row_sum, txl.float32(0.0))
                txl.assign(step, 0)
                with txl.if_(partial_count + full_count == 0), txl.then_():
                    softmax_step("empty", txl.int32(0))
                with txl.if_(partial_count + full_count != 0), txl.then_():
                    txl.assign(step, 0)
                    with txl.while_(step < partial_count):
                        softmax_step("partial", step)
                        txl.assign(step, step + 1)
                    txl.assign(step, partial_count)
                    with txl.while_(step < partial_count + full_count):
                        softmax_step("full", step)
                        txl.assign(step, step + 1)
                mk.take(sum_empty_link, 0, at=(0, sum_phase), owns=W(sum_smem[:]))
                _st_shared_f32(sum_smem, tid128, row_sum)
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(sum_full_link, 0, at=(0,), owns=W(sum_smem[:]))
                if has_lse:
                    first = (q_begin + physical_m * 128 if varlen else physical_m * 128) + (
                        head * total_q if varlen else (batch_idx * hq + head) * total_q)
                    rows = txl.max(txl.min(q_valid - cta_rank * 128, 128), 0)
                    mk.take(launcher, item_id(4), owns=W(lse[first : first + rows]))
                    valid_row = cta_rank * 128 + tid128 < q_valid
                    with txl.if_(valid_row), txl.then_():
                        value = txl.local_scalar("float32", init=txl.float32(_NEG_INF))
                        with txl.if_((row_sum != 0.0) & (row_sum == row_sum)), txl.then_():
                            txl.assign(
                                value, softmax_scale * row_max + _log2(row_sum) * txl.float32(_LN2)
                            )
                        token = (
                            q_begin + physical_m * 128 + tid128
                            if varlen
                            else physical_m * 128 + tid128
                        )
                        lse_index = (
                            head * total_q + token
                            if varlen
                            else (batch_idx * hq + head) * total_q + token
                        )
                        txl.ptx.st.global_.f32(lse.ptr_to([lse_index]), value)
                txl.assign(sum_phase, sum_phase ^ 1)
                softmax_task.leave()
                advance_work()
            softmax_task.enter()
            mk.take(p_empty_link, p_stage, at=(p_stage, p_phase), owns=())
            mk.take(stats_empty_link, stats_stage, at=(stats_stage, stats_phase), owns=())
            softmax_task.leave()
            txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(288))

        with r_correction:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(288))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            correction_task.enter()
            staging = (W(o_smem[:]),) if not varlen else ()
            mk.take(launcher, launch_id(4), owns=staging + metadata())
            correction_task.leave()
            row_hi = txl.shift_left(txl.cast((warp % 4) * 32, "uint32"), txl.uint32(16))
            stats_stage = txl.local_scalar("int32", init=0)
            stats_phase = txl.local_scalar("int32", init=0)
            o_phase = txl.local_scalar("int32", init=0)
            sum_phase = txl.local_scalar("int32", init=0)
            with txl.while_(work_valid != 0):
                correction_task.enter()
                load_work_metadata()
                mk.take(stats_full_link, stats_stage, at=(stats_stage, stats_phase), owns=())
                mk.give(stats_empty_link, stats_stage, at=(stats_stage,), owns=())
                advance2(stats_stage, stats_phase)
                step = txl.local_scalar("int32", init=1)
                with txl.while_(step < loop_blocks):
                    mk.take(stats_full_link, stats_stage, at=(stats_stage, stats_phase), owns=stats_cols(stats_stage))
                    # Port: tcgen05 fences around the Tensor Memory handoffs (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    stats_values = txl.alloc_local((2,), "float32")
                    _tmem_load2(stats_values, tmem_base + stats_stage * 128 + 64 + row_hi)
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    scale = txl.local_scalar(
                        "float32",
                        init=_exp2(softmax_scale_log2 * (stats_values[0] - stats_values[1])),
                    )
                    mk.give(stats_empty_link, stats_stage, at=(stats_stage,), owns=())
                    advance2(stats_stage, stats_phase)
                    mk.take(o_full_link, 0, at=(0, o_phase), owns=o_cols())
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    if causal_dense_plan or (causal_dense_cta1 and hkv == 1):
                        values0 = txl.alloc_local((16,), "float32")
                        values1 = txl.alloc_local((16,), "float32")
                        _tmem_load16(values0, tmem_base + 256 + row_hi)
                        for flat_fragment in range(1, 16):
                            current_values = values1 if flat_fragment & 1 else values0
                            previous_values = values0 if flat_fragment & 1 else values1
                            _tmem_load16(
                                current_values, tmem_base + 256 + flat_fragment * 16 + row_hi
                            )
                            with txl.unroll(8) as pair:
                                base = pair * 2
                                _packed(
                                    "mul.rn.f32x2",
                                    previous_values,
                                    base,
                                    previous_values[base],
                                    previous_values[base + 1],
                                    scale,
                                    scale,
                                )
                            _tmem_store16(
                                previous_values, tmem_base + 256 + (flat_fragment - 1) * 16 + row_hi
                            )
                        with txl.unroll(8) as pair:
                            base = pair * 2
                            _packed(
                                "mul.rn.f32x2",
                                values1,
                                base,
                                values1[base],
                                values1[base + 1],
                                scale,
                                scale,
                            )
                        _tmem_store16(values1, tmem_base + 256 + 15 * 16 + row_hi)
                    else:
                        for dv_iter in range(2):
                            for fragment in range(8):
                                values = txl.alloc_local((16,), "float32")
                                address = tmem_base + 256 + dv_iter * 128 + fragment * 16 + row_hi
                                _tmem_load16(values, address)
                                with txl.unroll(8) as pair:
                                    base = pair * 2
                                    _packed(
                                        "mul.rn.f32x2",
                                        values,
                                        base,
                                        values[base],
                                        values[base + 1],
                                        scale,
                                        scale,
                                    )
                                _tmem_store16(values, address)
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    # O, with the statistics cells read above (stage advanced since).
                    mk.give(o_empty_link, 0, at=(0,), pred=txl.bool(True), owns=o_cols() + stats_cols(1 - stats_stage))
                    txl.assign(o_phase, o_phase ^ 1)
                    txl.assign(step, step + 1)

                mk.take(sum_full_link, 0, at=(0, sum_phase), owns=W(sum_smem[:]))
                row_sum = _ld_shared_f32(sum_smem, tid128)
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(sum_empty_link, 0, at=(0,), owns=W(sum_smem[:]))
                valid_sum = (row_sum != 0.0) & (row_sum == row_sum)
                out_scale = txl.local_scalar(
                    "float32", init=txl.if_then_else(valid_sum, _rcp(row_sum), txl.float32(0.0))
                )
                mk.take(o_full_link, 0, at=(0, o_phase), owns=o_cols())
                txl.ptx.tcgen05.fence__after_thread_sync()
                if not varlen:
                    for dv_iter in range(2):
                        for fragment in range(4):
                            values = txl.alloc_local((32,), "float32")
                            _tmem_load32(
                                values, tmem_base + 256 + dv_iter * 128 + fragment * 32 + row_hi
                            )
                            with txl.unroll(16) as pair:
                                base = pair * 2
                                _packed(
                                    "mul.rn.f32x2",
                                    values,
                                    base,
                                    values[base],
                                    values[base + 1],
                                    out_scale,
                                    out_scale,
                                )
                            packed_o = txl.alloc_local((16,), "uint32")
                            with txl.unroll(16) as pair:
                                base = pair * 2
                                if dtype == "bfloat16":
                                    txl.ptx.cvt.rn.bf16x2.f32(
                                        packed_o[pair], values[base + 1], values[base]
                                    )
                                else:
                                    txl.ptx.cvt.rn.f16x2.f32(
                                        packed_o[pair], values[base + 1], values[base]
                                    )
                            with txl.unroll(4) as vec:
                                d0 = dv_iter * 128 + fragment * 32 + vec * 8
                                local_d = d0 - dv_iter * 128
                                band = local_d // 64
                                minor = local_d - band * 64
                                raw_byte = (
                                    so_offset + band * 128 * 64 * 2 + tid128 * 128 + minor * 2
                                )
                                swizzled = raw_byte ^ ((raw_byte >> 3) & 0x70)
                                txl.ptx.st.shared.v4.u32(
                                    o_smem.ptr_to([(swizzled - so_offset) // 2]),
                                    packed_o[vec * 4],
                                    packed_o[vec * 4 + 1],
                                    packed_o[vec * 4 + 2],
                                    packed_o[vec * 4 + 3],
                                )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                        with txl.if_(warp == 4), txl.then_():
                            rows = (txl.min(physical_m * 128, total_q), txl.min(physical_m * 128 + 128, total_q))
                            mk.take(launcher, item_id(5 + dv_iter), owns=W((
                                o_map, (dv_iter * 128, dv_iter * 128 + 128), (head_in_kv, head_in_kv + 1), rows,
                                (kv_head, kv_head + 1), (batch_idx, batch_idx + 1))))
                            leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
                            for band in range(2):
                                txl.ptx[tma_s2g_5d](
                                    txl.address_of(o_map),
                                    txl.int32(dv_iter * 128 + band * 64),
                                    head_in_kv,
                                    physical_m * 128,
                                    kv_head,
                                    batch_idx,
                                    o_smem.ptr_to([band * 128 * 64]),
                                    _TMA_CACHE,
                                    pred=leader,
                                )
                            txl.ptx.cp.async_.bulk.commit_group(pred=leader)
                            txl.ptx.cp.async_.bulk.wait_group.read(0)
                        txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
                else:
                    warp_row = (warp % 4) * 32

                    def output_row(i):
                        row = q_begin + physical_m * 128 + warp_row + i
                        size = txl.if_then_else(cta_rank * 128 + warp_row + i < q_valid, 256, 0)
                        return W(out[(row * hq + head) * 256 : (row * hq + head) * 256 + size])

                    mk.take(launcher, item_id(5), owns=mk.permission.each(32, output_row))
                    for dv_iter in range(2):
                        for fragment in range(4):
                            values = txl.alloc_local((32,), "float32")
                            _tmem_load32(
                                values, tmem_base + 256 + dv_iter * 128 + fragment * 32 + row_hi
                            )
                            with txl.unroll(16) as pair:
                                base = pair * 2
                                _packed(
                                    "mul.rn.f32x2",
                                    values,
                                    base,
                                    values[base],
                                    values[base + 1],
                                    out_scale,
                                    out_scale,
                                )
                            packed_o = txl.alloc_local((16,), "uint32")
                            with txl.unroll(16) as pair:
                                base = pair * 2
                                if dtype == "bfloat16":
                                    txl.ptx.cvt.rn.bf16x2.f32(
                                        packed_o[pair], values[base + 1], values[base]
                                    )
                                else:
                                    txl.ptx.cvt.rn.f16x2.f32(
                                        packed_o[pair], values[base + 1], values[base]
                                    )
                            valid_row = cta_rank * 128 + tid128 < q_valid
                            token = q_begin + physical_m * 128 + tid128
                            with txl.unroll(16) as pair:
                                d0 = dv_iter * 128 + fragment * 32 + pair * 2
                                out_base = (token * hq + head) * 256 + d0
                                txl.ptx.st.global_.b32(
                                    out.ptr_to([out_base]), packed_o[pair], pred=valid_row
                                )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(o_empty_link, 0, at=(0,), pred=txl.bool(True), owns=o_cols())
                txl.assign(o_phase, o_phase ^ 1)
                txl.assign(sum_phase, sum_phase ^ 1)
                correction_task.leave()
                advance_work()
            correction_task.enter()
            if not varlen:
                with txl.if_(warp == 4), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
            correction_task.leave()
            txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(288))

        with r_scheduler:
            clc_producer_phase = txl.local_scalar("int32", init=1)
            issue = _Occurrence("clc_issue", block_x)
            with txl.if_(is_leader_cta), txl.then_():
                with txl.while_(work_valid != 0):
                    issue.enter()
                    mk.take(clc_empty_link, 0, at=(0, clc_producer_phase), owns=W(clc_response[:], **both))
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        txl.ptx[
                            "clusterlaunchcontrol.try_cancel.async.shared::cta"
                            ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                        ](txl.address_of(clc_response[0]), txl.address_of(clc_full.buf[0]))
                    # Port: the source arms each CTA's clc_full before its try_cancel (records/cudnn_sm100_flex_attention_forward_hd256/plan.md).
                    with txl.if_(lane < cta_group), txl.then_():
                        if cluster:
                            with txl.if_(lane == 0):
                                with txl.then_():
                                    mk.give(clc_full_link, 0, at=(0,), completion="target", tx=16,
                                            owns=W(clc_response[:], **both))
                                with txl.else_():
                                    mk.give(clc_full_link, 0, at=(0,), completion="target", tx=16, owns=())
                        else:
                            mk.give(clc_full_link, 0, at=(0,), completion="target", tx=16,
                                    owns=W(clc_response[:]))
                    issue.leave()
                    txl.assign(clc_producer_phase, clc_producer_phase ^ 1)
                    advance_work()
                issue.enter()
                mk.take(clc_empty_link, 0, at=(0, clc_producer_phase), owns=W(clc_response[:], **both))
                issue.leave()
            with txl.if_(cta_rank != 0), txl.then_():
                with txl.while_(work_valid != 0):
                    advance_work()

    def kernel(
        q,
        k,
        v,
        out,
        lse,
        cu_q,
        cu_k,
        sequence_desc,
        mask_block_cnt,
        mask_block_offset,
        mask_block_idx,
        full_block_cnt,
        full_block_offset,
        full_block_idx,
        mask_payload,
        fwd_work_desc,
        softmax_scale_log2,
        softmax_scale,
    ):
        host = prepare_host(
            {
                "q": q,
                "k": k,
                "v": v,
                "out": out,
                "lse": lse,
                "cu_q": cu_q,
                "cu_k": cu_k,
                "sequence_desc": sequence_desc,
                "mask_block_cnt": mask_block_cnt,
                "mask_block_offset": mask_block_offset,
                "mask_block_idx": mask_block_idx,
                "full_block_cnt": full_block_cnt,
                "full_block_offset": full_block_offset,
                "full_block_idx": full_block_idx,
                "mask_payload": mask_payload,
                "fwd_work_desc": fwd_work_desc,
                "softmax_scale_log2": softmax_scale_log2,
                "softmax_scale": softmax_scale,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                block=384,
                grid=task_count * cta_group,
                cluster=2 if cta_group == 2 else None,
                preferred_cluster=2 if cta_group == 2 else None,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(
                min_blocks_per_sm=1, required_block_size=cta_group == 2
            ),
            backend_config=backend_config,
        )

        if cta_group == 2:
            kernel_body(
                q,
                k,
                v,
                out,
                lse,
                cu_q,
                cu_k,
                sequence_desc,
                mask_block_cnt,
                mask_block_offset,
                mask_block_idx,
                full_block_cnt,
                full_block_offset,
                full_block_idx,
                mask_payload,
                fwd_work_desc,
                softmax_scale_log2,
                softmax_scale,
                host,
            )
        else:
            kernel_body(
                q,
                k,
                v,
                out,
                lse,
                cu_q,
                cu_k,
                sequence_desc,
                mask_block_cnt,
                mask_block_offset,
                mask_block_idx,
                full_block_cnt,
                full_block_offset,
                full_block_idx,
                mask_payload,
                fwd_work_desc,
                softmax_scale_log2,
                softmax_scale,
                host,
            )

    kernel.__annotations__ = {
        "q": txl.Tensor((txl.int64(),), elem_dtype),
        "k": txl.Tensor((txl.int64(),), elem_dtype),
        "v": txl.Tensor((txl.int64(),), elem_dtype),
        "out": txl.Tensor((txl.int64(),), elem_dtype),
        "lse": txl.Tensor((txl.int64(),), "float32"),
        "cu_q": txl.Tensor((txl.int64(),), "int32"),
        "cu_k": txl.Tensor((txl.int64(),), "int32"),
        "sequence_desc": txl.Tensor((txl.int64(),), "int32"),
        "mask_block_cnt": txl.Tensor((txl.int64(),), "int32"),
        "mask_block_offset": txl.Tensor((txl.int64(),), "int32"),
        "mask_block_idx": txl.Tensor((txl.int64(),), "int32"),
        "full_block_cnt": txl.Tensor((txl.int64(),), "int32"),
        "full_block_offset": txl.Tensor((txl.int64(),), "int32"),
        "full_block_idx": txl.Tensor((txl.int64(),), "int32"),
        "mask_payload": txl.Tensor((txl.int64(),), "uint32"),
        "fwd_work_desc": txl.Tensor((txl.int64(),), "int32"),
        "softmax_scale_log2": "float32",
        "softmax_scale": "float32",
    }
    return txl.kernel()(kernel)


def get_kernel(*, backend_config=None, **config):
    return _make_kernel(**config, backend_config=backend_config).func
