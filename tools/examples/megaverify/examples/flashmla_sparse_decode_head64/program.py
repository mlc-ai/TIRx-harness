# This file is a TIRx port of code from FlashMLA
# (https://github.com/deepseek-ai/FlashMLA @ 9241ae3e), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashMLA sparse decode head64 (main + split combine) decomposed into tasks; see records/flashmla_sparse_decode_head64/plan.md."""

from typing import Any
from unittest import SkipTest

import torch
from tvm_tirx.ir import PrimType, PtrType

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import cache_backend_config

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashmla.sparse_decode_head64 import (
    _KV_TMA_CACHE_HINT,
    _MMA_WS_F16,
    _Q_TMA_CACHE_HINT,
    _TCGEN_CP_128X256,
    _TMA_G2S_4D_CACHE,
    _TMA_G2S_5D_CACHE,
    _TMA_GATHER4_2D_CACHE,
    _TMA_S2G_4D,
    B_H,
    B_TOPK,
    BAR_EVERYONE_SYNC,
    BAR_WG0_SYNC,
    BAR_WG0_WARP02,
    BF16_BYTES,
    D_V,
    KERNEL_META,
    LN_2,
    LOG_2_E,
    MAX_INIT_VAL,
    NUM_BUFS,
    NUM_INDEX_BUFS,
    NUM_THREADS,
    ModelType,
    _cfg,
    _desc_add_16B_offset,
    _kernel_shape_params,
    _load_scaled_tmem_chunk,
    _main_presence_mask,
    _replace_smem_desc_addr,
    _tmem_load,
    _tmem_store,
)

R, W = mk.permission.R, mk.permission.W


def make_main_kernel(model_type, presence, use_pdl=False, *, backend_config=None):
    is_v32 = model_type is ModelType.V32
    (
        have_topk_length,
        have_attn_sink,
        have_extra_kv,
        have_extra_indices,
        have_extra_topk_length,
    ) = presence
    d_qk = 576 if is_v32 else 512
    d_nope = 512 if is_v32 else 448
    num_scales = 4 if is_v32 else 8
    tma_k_stride = 656 if is_v32 else 576
    q_tail_start = 256 if is_v32 else 224
    rope_tile = 32 if is_v32 else 64
    rows_per_group = B_TOPK // (128 // 8)
    cols_per_group = d_nope // (8 * 8)
    kv_rope_start = (d_nope + (16 if is_v32 else 0)) // BF16_BYTES
    source_smem_size = 232192 if is_v32 else 218848

    @txl.kernel()
    def sparse_flashmla_decode_head64_main(
        q: txl.Tensor((txl.int64(),), "bfloat16"),
        kv: txl.Tensor((txl.int64(),), "bfloat16"),
        indices: txl.Tensor((txl.int64(),), "int32"),
        topk_length: txl.Tensor((txl.int64(),), "int32"),
        attn_sink: txl.Tensor((txl.int64(),), "float32"),
        lse: txl.Tensor((txl.int64(),), "float32"),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        lse_accum: txl.Tensor((txl.int64(),), "float32"),
        o_accum: txl.Tensor((txl.int64(),), "float32"),
        tile_scheduler_metadata: txl.Tensor((txl.int64(),), "int32"),
        num_splits: txl.Tensor((txl.int64(),), "int32"),
        extra_kv: txl.Tensor((txl.int64(),), "bfloat16"),
        extra_indices: txl.Tensor((txl.int64(),), "int32"),
        extra_topk_length: txl.Tensor((txl.int64(),), "int32"),
        kv_rope_tensormap: txl.Ptr(txl.TensorMap),
        kv_nope_tensormap: txl.Ptr(txl.TensorMap),
        extra_kv_rope_tensormap: txl.Ptr(txl.TensorMap),
        extra_kv_nope_tensormap: txl.Ptr(txl.TensorMap),
        q_strided_tensormap: txl.Ptr(txl.TensorMap),
        q_tail_tensormap: txl.Ptr(txl.TensorMap),
        out_tensormap: txl.Ptr(txl.TensorMap),
        sm_scale_div_log2: "float32",
        stride_q_b: "int32",
        stride_q_s_q: "int32",
        stride_q_h_q: "int32",
        stride_kv_block: "int32",
        stride_kv_row: "int32",
        stride_indices_b: "int32",
        stride_indices_s_q: "int32",
        stride_lse_b: "int32",
        stride_lse_s_q: "int32",
        stride_o_b: "int32",
        stride_o_s_q: "int32",
        stride_o_h_q: "int32",
        stride_extra_kv_block: "int32",
        stride_extra_kv_row: "int32",
        tma_coords_step_per_block: "int32",
        tma_coords_step_per_extra_block: "int32",
        stride_extra_indices_b: "int32",
        stride_extra_indices_s_q: "int32",
        stride_lse_accum_split: "int32",
        stride_lse_accum_s_q: "int32",
        stride_o_accum_split: "int32",
        stride_o_accum_s_q: "int32",
        stride_o_accum_h_q: "int32",
        b: "int32",
        s_q: "int32",
        topk: "int32",
        extra_topk: "int32",
        num_blocks: "int32",
        extra_num_blocks: "int32",
        page_block_size: "int32",
        extra_page_block_size: "int32",
        num_sm_parts: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(s_q, num_sm_parts, 1), block=12 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        s_q_idx, partition_idx, _ = txl.cta_id()
        warp_idx = txl.warp_id()
        lane_idx = txl.lane_id()
        idx_in_warpgroup = txl.cuda.thread_in_warpgroup()
        with txl.if_(warp_idx == 0), txl.then_():
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                for _prefetch_i in range(8):
                    txl.ptx.prefetch.tensormap(txl.address_of(out_tensormap))
                txl.ptx.prefetch.tensormap(txl.address_of(q_strided_tensormap))
                if is_v32:
                    txl.ptx.prefetch.tensormap(txl.address_of(q_tail_tensormap))
                txl.ptx.prefetch.tensormap(txl.address_of(kv_nope_tensormap))
                txl.ptx.prefetch.tensormap(txl.address_of(kv_rope_tensormap))
        smem = txl.smem_pool()
        pool = smem.pool
        u_base = pool.offset
        if is_v32:
            k_union = smem.alloc((NUM_BUFS, B_TOPK, D_V + 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
            k_union_end = pool.offset
            k_full = k_union
            pool.move_base_to(u_base)
            k_rope = smem.alloc((NUM_BUFS, B_TOPK, D_V + 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM).buf
            pool.move_base_to(k_union_end)
        else:
            k_full = smem.alloc((NUM_BUFS, B_TOPK, D_V), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
            k_union_end = pool.offset
            pool.move_base_to(u_base)
            k_rope = smem.alloc((NUM_BUFS, B_TOPK, 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
            pool.move_base_to(k_union_end)
        raw_nope = pool.alloc((NUM_BUFS, B_TOPK, d_nope // 8), "uint64", align=1024)
        kv_union_end = pool.offset
        pool.move_base_to(u_base)
        q_sw128 = smem.alloc((B_H, 512), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        q_sw128_end = pool.offset
        if is_v32:
            pool.move_base_to(q_sw128_end)
            q_sw64 = smem.alloc((B_H, 64), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM).buf
        o_union_base = pool.offset
        o_smem = smem.alloc((B_H, D_V), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        o_bf16_end = pool.offset
        pool.move_base_to(o_union_base)
        o_accum_storage = pool.alloc(((B_H - 1) * (D_V + 8) + D_V,), "float32", align=1024)
        qo_union_end = pool.offset
        pool.move_base_to(max(kv_union_end, qo_union_end, o_bf16_end))
        sp_union_base = pool.offset
        p_exchange = pool.alloc((4, 32 * (B_TOPK // 2)), "float32", align=16)
        sp_union_end = pool.offset
        pool.move_base_to(sp_union_base)
        s_smem_gemm = smem.alloc((B_H, B_TOPK), "bfloat16", align=1024)
        mk_s_end = pool.offset
        pool.move_base_to(sp_union_end)
        pv_b_lo_desc = txl.SmemDescriptor()
        pv_b_lo_desc.init(k_full.ptr_to([0, 0, 0]), ldo=512, sdo=64, swizzle=3)
        pv_b_hi_desc = txl.SmemDescriptor()
        pv_b_hi_desc.init(k_full.ptr_to([0, 0, 0]), ldo=512, sdo=64, swizzle=3)
        pv_a_lo_desc = txl.SmemDescriptor()
        pv_a_lo_desc.init(s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0)
        pv_a_hi_desc = txl.SmemDescriptor()
        pv_a_hi_desc.init(s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0)
        q_main_cp_desc = txl.local_scalar("uint64")
        txl.cuda.tcgen05.encode_matrix_descriptor(
            txl.address_of(q_main_cp_desc),
            txl.reinterpret(txl.uint64(0), ty=txl.handle().ty),
            1,
            64,
            3,
        )
        if is_v32:
            q_tail_cp_desc = txl.local_scalar("uint64")
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(q_tail_cp_desc),
                txl.reinterpret(txl.uint64(0), ty=txl.handle().ty),
                1,
                32,
                2,
            )
        rowwise_buf = pool.alloc((128,), "float32", align=16)
        is_token_valid = pool.alloc((NUM_INDEX_BUFS, B_TOPK // 8), "int8", align=16)
        tma_coord = pool.alloc((NUM_INDEX_BUFS, B_TOPK), "int32", align=16)
        scales_e8m0 = pool.alloc((NUM_INDEX_BUFS, B_TOPK * num_scales), "uint8", align=16)
        tmem_start_addr = pool.alloc((4,), "uint32", align=16)
        bar_last_store_done = txl.MBarrier(pool, 1)
        bar_q_tma = txl.TMABar(pool, 1)
        bar_q_utccp = txl.TCGen05Bar(pool, 1)
        bar_rope_ready = txl.TMABar(pool, NUM_BUFS)
        bar_nope_ready = txl.MBarrier(pool, NUM_BUFS)
        bar_raw_ready = txl.TMABar(pool, NUM_BUFS)
        bar_raw_free = txl.MBarrier(pool, NUM_BUFS)
        bar_valid_ready = txl.MBarrier(pool, NUM_INDEX_BUFS)
        bar_valid_free = txl.MBarrier(pool, NUM_INDEX_BUFS)
        bar_qk_done = txl.TCGen05Bar(pool, NUM_BUFS)
        bar_so_ready = txl.MBarrier(pool, NUM_BUFS)
        bar_sv_done = txl.TCGen05Bar(pool, NUM_BUFS)
        # One byte view of the K, raw, Q, output staging and S/P arenas, for the permissions (records/flashmla_sparse_decode_head64/plan.md).
        mk_pool_end = pool.offset
        pool.move_base_to(u_base)
        phys = pool.alloc((sp_union_end - u_base,), "uint8")
        pool.move_base_to(mk_pool_end)
        smem.commit(size=source_smem_size)

        launcher = mk.link()
        last_store_done_l = mk.link(mk.contracts.Mbarrier, bar_last_store_done)
        q_tma_l = mk.link(mk.contracts.Mbarrier, bar_q_tma)
        q_utccp_l = mk.link(mk.contracts.Mbarrier, bar_q_utccp)
        rope_ready_l = mk.link(mk.contracts.Mbarrier, bar_rope_ready)
        nope_ready_l = mk.link(mk.contracts.Mbarrier, bar_nope_ready)
        raw_ready_l = mk.link(mk.contracts.Mbarrier, bar_raw_ready)
        raw_free_l = mk.link(mk.contracts.Mbarrier, bar_raw_free)
        valid_ready_l = mk.link(mk.contracts.Mbarrier, bar_valid_ready)
        valid_free_l = mk.link(mk.contracts.Mbarrier, bar_valid_free)
        qk_done_l = mk.link(mk.contracts.Mbarrier, bar_qk_done)
        so_ready_l = mk.link(mk.contracts.Mbarrier, bar_so_ready)
        sv_done_l = mk.link(mk.contracts.Mbarrier, bar_sv_done)

        # Byte offsets in `phys` (records/flashmla_sparse_decode_head64/plan.md, shared memory table).
        k_stage_bytes = (k_union_end - u_base) // NUM_BUFS
        k_nope_bytes = B_TOPK * d_nope * BF16_BYTES
        raw_stage_bytes = B_TOPK * d_nope
        raw_lo = kv_union_end - u_base - NUM_BUFS * raw_stage_bytes
        o_hi = qo_union_end - u_base
        o_lo = o_hi - ((B_H - 1) * (D_V + 8) + D_V) * 4
        s_hi = mk_s_end - u_base
        s_lo = s_hi - B_H * B_TOPK * BF16_BYTES
        p_lo, p_hi = sp_union_base - u_base, sp_union_end - u_base

        def smin(a, b):
            return min(a, b) if isinstance(a, int) and isinstance(b, int) else txl.min(a, b)

        def smax(a, b):
            return max(a, b) if isinstance(a, int) and isinstance(b, int) else txl.max(a, b)

        def piece(lo, hi, present=True):
            if present is True:
                return W(phys[lo:hi])
            return W(phys[lo:txl.if_then_else(present, hi, lo)])

        def at_stage(stage, values):
            return txl.if_then_else(stage == 0, values[0], values[1])

        def kn(stage, present=True):
            # The NoPE columns of a K stage: the dequant warps' stores, the QK and PV reads.
            lo = stage * k_stage_bytes
            return piece(lo, lo + k_nope_bytes, present)

        def kr(stage, present=True):
            # The RoPE columns of a K stage: warp 6's gathers, the QK (MODEL1: and PV) reads.
            lo = stage * k_stage_bytes + k_nope_bytes
            return piece(lo, lo + k_stage_bytes - k_nope_bytes, present)

        def raw_out(stage, present=True):
            # The part of a raw stage under the output staging (all of it, but V32 stage 1's tail).
            lo = raw_lo + stage * raw_stage_bytes
            hi = smin(lo + raw_stage_bytes, o_hi)
            return piece(lo, hi, present)

        def raw_rest(stage, present=True):
            # The part of a raw stage above the output staging: V32 stage 1's tail, otherwise nothing.
            hi = raw_lo + (stage + 1) * raw_stage_bytes
            lo = smax(raw_lo + stage * raw_stage_bytes, smin(o_hi, hi))
            return piece(lo, hi, present)

        def raw_all(stage, present=True):
            return (raw_out(stage, present), raw_rest(stage, present))

        def q_arena():
            # R_Q: Q's shared memory is K stage 0.
            return (kn(0), kr(0))

        def out_pieces(present=True):
            # The output staging's producer pieces: K stage 1 and the raw stages' parts under it.
            return (kn(1, present), kr(1, present), raw_out(0, present), raw_out(1, present))

        def q_boxes(batch):
            boxes = (R((q_strided_tensormap, (0, 512), (0, B_H), (s_q_idx, s_q_idx + 1), (batch, batch + 1))),)
            if is_v32:
                boxes += (R((q_tail_tensormap, (0, 32), (0, B_H), (16, 18), (s_q_idx, s_q_idx + 1),
                             (batch, batch + 1))),)
            return boxes

        def kv_rows(tensor_map, total_rows, cols, rows, present=True):
            # A gather4's four source rows, clipped to the TensorMap (an invalid row reads nothing).
            def clip(x):
                return txl.min(txl.max(x, 0), total_rows)

            return tuple(R((tensor_map, cols, (clip(r), txl.if_then_else(present, clip(r + 1), clip(r)))))
                         for r in rows)

        def gather_sources(nope_map, extra_map, extra_rows_total, cols, rows, extra_block):
            # The rows of the original KV cache, or of the extra cache past the original top-k.
            kv_total = num_blocks * tma_coords_step_per_block
            if not have_extra_kv:
                return kv_rows(nope_map, kv_total, cols, rows)
            return (kv_rows(nope_map, kv_total, cols, rows, txl.Not(extra_block))
                    + kv_rows(extra_map, extra_rows_total, cols, rows, extra_block))

        def out_free():
            # The output staging's bytes above the raw stages (MODEL1), only WG0's.
            return piece(smin(raw_lo + NUM_BUFS * raw_stage_bytes, o_hi), o_hi)

        def s_arena():
            return piece(s_lo, s_hi)

        def p_gaps():
            # p_exchange without S (S cycles through the MMA warp).
            return (piece(p_lo, s_lo), piece(s_hi, p_hi))

        def tm(col, width, own=W, warp=None):
            if warp is None:
                return tuple(own((tmem_start_addr, r, r + 32, col, col + width)) for r in range(0, 128, 32))
            return (own((tmem_start_addr, warp * 32, (warp + 1) * 32, col, col + width)),)

        def q_tmem():
            return tm(256, 144 if is_v32 else 128)

        def valid_bits(stage):
            off = txl.if_then_else(idx_in_warpgroup >= 64, 4, 0)
            return R(is_token_valid[stage, off:off + 4])

        def index_stage(stage):
            return (W(is_token_valid[stage, 0:B_TOPK // 8]), W(tma_coord[stage, 0:B_TOPK]),
                    W(scales_e8m0[stage, 0:B_TOPK * num_scales]))

        def load_scheduler_meta(dst):
            # kernel.cuh:80-88 / KU_LDG_256.  Keep one 32-byte operation,
            # including its cache operators and L2 prefetch size; the eighth
            # int32 word is intentionally loaded even though it is reserved.
            txl.ptx["ld.global.nc.L1::no_allocate.L2::evict_normal.L2::256B.v4.u64"](
                dst[0], dst[1], dst[2], dst[3], tile_scheduler_metadata.ptr_to([partition_idx * 8])
            )

        def unpack_scheduler_meta(word_count):
            # The roles that never take the split path stop after the block
            # range; only the scale/exp role needs the three split words.
            sched_words = txl.alloc_local((4,), "uint64")
            load_scheduler_meta(sched_words)
            sched_i32 = sched_words.view("int32")
            return [sched_i32[i] for i in range(word_count)]

        def batch_block_range(
            batch_idx, sched_begin_req, sched_end_req, sched_begin_block, sched_end_block
        ):
            # kernel.cuh:89-118.  The padded top-k this batch spans and the
            # [start_block, end_block) slice of it this partition owns.  All
            # three roles walk the schedule with exactly this arithmetic.
            topk_len = txl.local_scalar("int32", init=topk)
            with txl.if_(have_topk_length), txl.then_():
                txl.ptx.ld.global_.nc.s32(topk_len, topk_length.ptr_to([batch_idx]))
            orig_topk_padded = txl.max(((topk_len + B_TOPK - 1) // B_TOPK) * B_TOPK, B_TOPK)
            extra_topk_len = txl.local_scalar("int32", init=extra_topk)
            with txl.if_(have_extra_topk_length), txl.then_():
                txl.ptx.ld.global_.nc.s32(extra_topk_len, extra_topk_length.ptr_to([batch_idx]))
            total_topk_padded = (
                orig_topk_padded + ((extra_topk_len + B_TOPK - 1) // B_TOPK) * B_TOPK
            )
            start_block = txl.if_then_else(batch_idx == sched_begin_req, sched_begin_block, 0)
            end_block = txl.if_then_else(
                batch_idx == sched_end_req, sched_end_block, total_topk_padded // B_TOPK
            )
            return topk_len, extra_topk_len, orig_topk_padded, start_block, end_block

        def dequant_st128(smem_addr, raw, scale_bits):
            scale = txl.reinterpret(scale_bits, ty="bfloat16")
            packed = txl.alloc_local((4,), "uint32")
            with txl.unroll(4) as pair_i:
                raw_pair = txl.cast(txl.shift_right(raw, txl.cast(pair_i * 16, "uint64")), "uint16")
                rounded_bits = txl.local_scalar("uint32")
                txl.ptx.cvt.rn.bf16x2.e4m3x2(rounded_bits, raw_pair)
                rounded = txl.reinterpret(rounded_bits, ty="bfloat16x2")
                scaled_lo = txl.Shuffle([rounded], [0]) * scale
                scaled_hi = txl.Shuffle([rounded], [1]) * scale
                txl.ptx.mov.b32(
                    packed[pair_i],
                    txl.reinterpret(txl.Shuffle([scaled_lo, scaled_hi], [0, 1]), ty="uint32"),
                )
            # One 128-bit store: the four packed words are read through a b128 view.
            txl.ptx.st.weak.shared__cta.b128(smem_addr, packed.view("uint128")[0])

        def initialize_protocol():
            # kernel.cuh:35-67.  Each copy site requests the lowering's ordinary
            # descriptor prefetch.  tma_explicit deduplicates the two normal KV
            # descriptors and intentionally does not prefetch src_selector
            # candidates, matching the source's normal-only KV prefetch.
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    txl.ptx.mbarrier.init.shared.b64(
                        bar_last_store_done.ptr_to([0]), txl.uint32(128)
                    )
                    txl.ptx.mbarrier.init.shared.b64(bar_q_tma.ptr_to([0]), txl.uint32(1))
                    txl.ptx.mbarrier.init.shared.b64(bar_q_utccp.ptr_to([0]), txl.uint32(1))
                    with txl.unroll(NUM_BUFS) as stage:
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_rope_ready.ptr_to([stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_nope_ready.ptr_to([stage]), txl.uint32(128)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_raw_ready.ptr_to([stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_raw_free.ptr_to([stage]), txl.uint32(128)
                        )
                        txl.ptx.mbarrier.init.shared.b64(bar_qk_done.ptr_to([stage]), txl.uint32(1))
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_so_ready.ptr_to([stage]), txl.uint32(128)
                        )
                        txl.ptx.mbarrier.init.shared.b64(bar_sv_done.ptr_to([stage]), txl.uint32(1))
                    with txl.unroll(NUM_INDEX_BUFS) as index_stage:
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_valid_ready.ptr_to([index_stage]), txl.uint32(32)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_valid_free.ptr_to([index_stage]), txl.uint32(258)
                        )
                    txl.ptx.fence.mbarrier_init.release.cluster()
                txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                    txl.address_of(tmem_start_addr[0]), txl.uint32(512)
                )
                allocated_tmem_start = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(allocated_tmem_start, tmem_start_addr.ptr_to([0]))
                txl.cuda.trap_when_assert_failed(allocated_tmem_start == txl.uint32(0))
                txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.cuda.cta_sync()

        initialize_protocol()

        # The rings' pre-completed first phases (records/flashmla_sparse_decode_head64/plan.md): a first use takes no K bytes from them; the raw stages
        # keep only V32 stage 1's tail on their ring; the index stages start free.
        for stage in range(NUM_BUFS):
            mk.give(raw_free_l, stage, at=(stage, 1), owns=raw_rest(stage), completion="init")
            mk.give(sv_done_l, stage, at=(stage, 1), owns=(), completion="init")
            if is_v32:
                mk.give(qk_done_l, stage, at=(stage, 1), owns=(), completion="init")
        for stage in range(NUM_INDEX_BUFS):
            mk.give(valid_free_l, stage, at=(stage, 1), owns=index_stage(stage), completion="init")

        def scale_exp_output():
            # kernel.cuh:134-150.  Scale/exp warpgroup and its 224-register
            # allocation.  The output and S register/shared layouts match the
            # fixed dual-GEMM TMEM datapath used by the CUDA source.
            rs_buf = txl.PipelineState(NUM_BUFS, phase=0)
            rs_index = txl.PipelineState(NUM_INDEX_BUFS, phase=0)
            scale_pair = txl.cuda.make_float2(sm_scale_div_log2, sm_scale_div_log2)
            attn_sink_log2 = txl.local_scalar("float32", init=txl.float32(-float("inf")))
            with txl.if_(have_attn_sink), txl.then_():
                attn_sink_val = txl.local_scalar("float32")
                txl.ptx.ld.global_.nc.f32(attn_sink_val, attn_sink.ptr_to([idx_in_warpgroup % B_H]))
                txl.assign(attn_sink_log2, attn_sink_val * LOG_2_E)

            # kernel.cuh:77-118 expanded at the role call site to avoid the
            # register spilling explicitly called out by the CUDA source.
            (
                sched_begin_req,
                sched_end_req,
                sched_begin_block,
                sched_end_block,
                sched_begin_split,
                sched_first_split,
                sched_last_split,
            ) = unpack_scheduler_meta(7)
            # The CUDA return exits only the local run_main_loop lambda.  Guard
            # its body so inactive partitions still reach WG0's TMEM dealloc.
            with txl.if_(sched_begin_req < b), txl.then_():
                with txl.serial(sched_begin_req, sched_end_req + 1, unroll=False) as batch_idx:
                    _, _, _, start_block, end_block = batch_block_range(
                        batch_idx,
                        sched_begin_req,
                        sched_end_req,
                        sched_begin_block,
                        sched_end_block,
                    )
                    is_split = txl.cast(
                        txl.if_then_else(
                            batch_idx == sched_begin_req,
                            sched_first_split,
                            txl.if_then_else(batch_idx == sched_end_req, sched_last_split, 0),
                        ),
                        "bool",
                    )
                    is_no_split = txl.Not(is_split)
                    # Both LSE and O epilogues address their split row with
                    # this index; keep the num_splits fetch off the store's
                    # dependence chain by loading it once here.
                    batch_num_splits = txl.local_scalar("int32")
                    txl.ptx.ld.global_.nc.s32(batch_num_splits, num_splits.ptr_to([batch_idx]))
                    n_split_idx = txl.local_scalar(
                        "int32",
                        init=(
                            txl.if_then_else(
                                batch_idx == sched_begin_req,
                                batch_num_splits + sched_begin_split,
                                batch_num_splits,
                            )
                        ),
                    )
                    is_last_batch = batch_idx == sched_end_req

                    with mk.task("softmax", 0):
                        # The first request takes the output staging, S, the P exchange, the row cells and O from the launch.
                        with txl.if_(batch_idx == sched_begin_req), txl.then_():
                            mk.take(launcher, 0, owns=(piece(o_lo, o_hi), s_arena()) + p_gaps() + (W(rowwise_buf[0:128]),)
                                    + tm(0, 256, warp=warp_idx))
                        # kernel.cuh:151-159.  Retire prior TMA stores before the
                        # aliased Q/O shared region is reused for this batch.
                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                        mk.give(last_store_done_l, 0, at=(0,), owns=out_pieces())
                    mi = txl.local_scalar("float32", init=MAX_INIT_VAL)
                    li = txl.local_scalar("float32", init=0.0)
                    real_mi = txl.local_scalar("float32", init=txl.float32(-float("inf")))

                    # kernel.cuh:160-299.  P load, dual-warp exchange, mask,
                    # online softmax, S staging, and conditional O rescale.
                    with txl.serial(start_block, end_block, unroll=False) as block_idx:
                        with mk.task("softmax", 0):
                            txl.ptx.bar.sync(txl.uint32(BAR_WG0_SYNC), 128)
                            mk.take(valid_ready_l, rs_index.stage, at=(rs_index.stage, rs_index.phase),
                                    owns=valid_bits(rs_index.stage))
                            # P; from the request's second block, O and S of the previous PV, which this commit completed.
                            later = block_idx != start_block
                            mk.take(qk_done_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase),
                                    owns=tm(400, 64, warp=warp_idx) + tm(0, txl.if_then_else(later, 256, 0), warp=warp_idx)
                                    + (piece(s_lo, s_hi, later),))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            # A later QK commit is ordered after the preceding SxV
                            # operation from this TCGEN issuer.  Its completion thus
                            # retires the prior async read of s_smem_gemm; bridge that
                            # read before p_exchange overwrites the aliased union.
                            txl.ptx.fence.proxy.async_.shared__cta()

                            p = txl.alloc_local((B_TOPK // 2,), "float32")
                            p_peer = txl.alloc_local((B_TOPK // 2,), "float32")
                            with txl.if_(warp_idx < 2):
                                with txl.then_():
                                    _tmem_load(p, txl.uint32(400), B_TOPK // 2)
                                    _tmem_load(
                                        p_peer,
                                        txl.cuda.get_tmem_addr(txl.uint32(400), 0, B_TOPK // 2),
                                        B_TOPK // 2,
                                    )
                                with txl.else_():
                                    _tmem_load(p_peer, txl.uint32(400), B_TOPK // 2)
                                    _tmem_load(
                                        p,
                                        txl.cuda.get_tmem_addr(txl.uint32(400), 0, B_TOPK // 2),
                                        B_TOPK // 2,
                                    )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()

                            with txl.unroll((B_TOPK // 2) // 4) as exchange_i:
                                exchange_offset = exchange_i * 32 * 4 + lane_idx * 4
                                p_peer_words = p_peer.view("uint32")
                                peer_word = exchange_i * 4
                                txl.ptx.st.shared.v4.u32(
                                    p_exchange.view("uint32").ptr_to([warp_idx ^ 2, exchange_offset]),
                                    p_peer_words[peer_word],
                                    p_peer_words[peer_word + 1],
                                    p_peer_words[peer_word + 2],
                                    p_peer_words[peer_word + 3],
                                )
                            txl.ptx.bar.sync(
                                txl.uint32(BAR_WG0_WARP02 + txl.bitwise_and(warp_idx, txl.int32(1))), 64
                            )
                            with txl.unroll((B_TOPK // 2) // 4) as exchange_i:
                                exchange_offset = exchange_i * 32 * 4 + lane_idx * 4
                                peer_tmp = txl.alloc_local((4,), "float32")
                                peer_tmp_words = peer_tmp.view("uint32")
                                txl.ptx.ld.shared.v4.u32(
                                    peer_tmp_words[0],
                                    peer_tmp_words[1],
                                    peer_tmp_words[2],
                                    peer_tmp_words[3],
                                    p_exchange.view("uint32").ptr_to([warp_idx, exchange_offset]),
                                )
                                pair0 = txl.local_scalar("uint64")
                                pair1 = txl.local_scalar("uint64")
                                txl.ptx.add.f32x2(
                                    pair0,
                                    txl.cuda.make_float2(p[exchange_i * 4], p[exchange_i * 4 + 1]),
                                    txl.cuda.make_float2(peer_tmp[0], peer_tmp[1]),
                                )
                                txl.ptx.add.f32x2(
                                    pair1,
                                    txl.cuda.make_float2(p[exchange_i * 4 + 2], p[exchange_i * 4 + 3]),
                                    txl.cuda.make_float2(peer_tmp[2], peer_tmp[3]),
                                )
                                txl.ptx.mov.b32(p[exchange_i * 4], txl.cuda.float2_x(pair0))
                                txl.ptx.mov.b32(p[exchange_i * 4 + 1], txl.cuda.float2_y(pair0))
                                txl.ptx.mov.b32(p[exchange_i * 4 + 2], txl.cuda.float2_x(pair1))
                                txl.ptx.mov.b32(p[exchange_i * 4 + 3], txl.cuda.float2_y(pair1))

                            valid_word = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.u32(
                                valid_word,
                                is_token_valid.view("uint32").ptr_to(
                                    [rs_index.stage, txl.if_then_else(idx_in_warpgroup >= 64, 1, 0)]
                                ),
                            )
                            with txl.unroll(B_TOPK // 2) as p_i:
                                with (
                                    txl.if_(
                                        txl.bitwise_and(
                                            txl.shift_right(valid_word, txl.cast(p_i, "uint32")),
                                            txl.uint32(1),
                                        )
                                        == txl.uint32(0)
                                    ),
                                    txl.then_(),
                                ):
                                    txl.ptx.mov.b32(p[p_i], txl.float32(-float("inf")))

                            cur_pi_max = txl.local_scalar("float32", init=txl.float32(-float("inf")))
                            with txl.unroll(B_TOPK // 2) as p_i:
                                txl.assign(cur_pi_max, txl.max(cur_pi_max, p[p_i]))
                            txl.assign(cur_pi_max, cur_pi_max * sm_scale_div_log2)
                            txl.ptx.st.shared.f32(rowwise_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
                            txl.ptx.bar.sync(txl.uint32(BAR_WG0_SYNC), 128)
                            mk.give(valid_free_l, rs_index.stage, at=(rs_index.stage,), owns=valid_bits(rs_index.stage))
                            peer_pi_max = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                peer_pi_max, rowwise_buf.ptr_to([idx_in_warpgroup ^ 64])
                            )
                            txl.assign(cur_pi_max, txl.max(cur_pi_max, peer_pi_max))
                            txl.assign(real_mi, txl.max(real_mi, cur_pi_max))
                            should_scale_o = txl.local_scalar("uint32")
                            txl.ptx.vote_sync.any.pred(
                                should_scale_o,
                                cur_pi_max - mi > txl.float32(6.0),
                                txl.uint32(0xFFFFFFFF),
                            )
                            new_max = txl.local_scalar("float32")
                            scale_for_old = txl.local_scalar("float32")
                            with txl.if_(should_scale_o == txl.uint32(0)):
                                with txl.then_():
                                    txl.assign(scale_for_old, 1.0)
                                    txl.assign(new_max, mi)
                                with txl.else_():
                                    txl.assign(new_max, txl.max(cur_pi_max, mi))
                                    txl.ptx.ex2.approx.ftz.f32(scale_for_old, mi - new_max)
                            txl.assign(mi, new_max)

                            s_frag = txl.alloc_local((B_TOPK // 2,), "bfloat16")
                            s_pack = s_frag.view("uint32")
                            cur_sum_pair = txl.local_scalar(
                                "uint64", init=txl.cuda.make_float2(0.0, 0.0)
                            )
                            neg_max_pair = txl.cuda.make_float2(-new_max, -new_max)
                            with txl.unroll((B_TOPK // 2) // 2) as s_i:
                                p_pair = txl.cuda.make_float2(p[s_i * 2], p[s_i * 2 + 1])
                                soft_pair = txl.local_scalar("uint64")
                                txl.ptx.fma.rn.f32x2(soft_pair, p_pair, scale_pair, neg_max_pair)
                                sx = txl.local_scalar("float32")
                                sy = txl.local_scalar("float32")
                                txl.ptx.ex2.approx.ftz.f32(sx, txl.cuda.float2_x(soft_pair))
                                txl.ptx.ex2.approx.ftz.f32(sy, txl.cuda.float2_y(soft_pair))
                                txl.ptx.add.f32x2(
                                    cur_sum_pair, cur_sum_pair, txl.cuda.make_float2(sx, sy)
                                )
                                txl.ptx.mov.b32(s_pack[s_i], txl.cuda.float22bfloat162_rn(sx, sy))
                            cur_sum = txl.cuda.float2_x(cur_sum_pair) + txl.cuda.float2_y(cur_sum_pair)
                            li_next = txl.local_scalar("float32")
                            txl.ptx.fma.rn.f32(li_next, li, scale_for_old, cur_sum)
                            txl.assign(li, li_next)

                            s_base = idx_in_warpgroup // 64 * 2048 + idx_in_warpgroup % 64 * 8
                            s_words = s_frag.view("uint32")
                            with txl.unroll(4) as s_store_i:
                                s_ptr = txl.ptr_byte_offset(
                                    s_smem_gemm.ptr_to([0, 0]),
                                    (s_base + s_store_i * 512) * BF16_BYTES,
                                    ty=txl.Ptr("bfloat16", (s_smem_gemm.ptr_to([0, 0])).ty.scope),
                                )
                                s_word = s_store_i * 4
                                txl.ptx.st.shared.v4.u32(
                                    s_ptr,
                                    s_words[s_word],
                                    s_words[s_word + 1],
                                    s_words[s_word + 2],
                                    s_words[s_word + 3],
                                )
                            with (
                                txl.if_(
                                    txl.And(block_idx != start_block, should_scale_o != txl.uint32(0))
                                ),
                                txl.then_(),
                            ):
                                scale_for_old_pair = txl.cuda.make_float2(scale_for_old, scale_for_old)
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                o_rescale = txl.alloc_local((64,), "float32")
                                with txl.unroll((D_V // 2) // 64) as o_chunk:
                                    _load_scaled_tmem_chunk(
                                        o_rescale,
                                        txl.cuda.get_tmem_addr(txl.uint32(0), 0, o_chunk * 64),
                                        scale_for_old_pair,
                                    )
                                    _tmem_store(
                                        o_rescale,
                                        txl.cuda.get_tmem_addr(txl.uint32(0), 0, o_chunk * 64),
                                    )
                                    txl.ptx.tcgen05.wait__st.sync.aligned()
                                txl.ptx.tcgen05.fence__before_thread_sync()

                            txl.ptx.fence.proxy.async_.shared__cta()
                            mk.give(so_ready_l, rs_buf.stage, at=(rs_buf.stage,),
                                    owns=tm(400, 64, warp=warp_idx) + tm(0, 256, warp=warp_idx) + (s_arena(),))
                            with txl.if_(block_idx != end_block - 1), txl.then_():
                                rs_buf.advance()
                                rs_index.advance()

                    with mk.task("softmax", 0):
                        # kernel.cuh:301-333.  Empty-row repair, li exchange, LSE
                        # store, final SV wait, and ring advance.
                        with txl.if_(real_mi == txl.float32(-float("inf"))), txl.then_():
                            txl.assign(li, 0.0)
                            txl.assign(mi, txl.float32(-float("inf")))
                        # Every WG0 warp read its peer's per-block maximum from this
                        # allocation above.  Do not let a faster warp reuse the same
                        # locations for ``li`` until all of those reads have retired.
                        txl.ptx.bar.sync(txl.uint32(BAR_WG0_SYNC), 128)
                        txl.ptx.st.shared.f32(rowwise_buf.ptr_to([idx_in_warpgroup]), li)
                        txl.ptx.bar.sync(txl.uint32(BAR_WG0_SYNC), 128)
                        peer_li = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(peer_li, rowwise_buf.ptr_to([idx_in_warpgroup ^ 64]))
                        txl.assign(li, li + peer_li)
                        with txl.if_(idx_in_warpgroup < B_H), txl.then_():
                            with txl.if_(is_no_split):
                                with txl.then_():
                                    lse_cell = batch_idx * stride_lse_b + s_q_idx * stride_lse_s_q + idx_in_warpgroup
                                    mk.take(launcher, idx_in_warpgroup, owns=W(lse[lse_cell:lse_cell + 1]))
                                    cur_lse = txl.local_scalar("float32")
                                    txl.ptx.fma.rn.f32(cur_lse, mi, txl.float32(LN_2), txl.log(li))
                                    txl.ptx.st.global_.f32(
                                        lse.ptr_to(
                                            [
                                                batch_idx * stride_lse_b
                                                + s_q_idx * stride_lse_s_q
                                                + idx_in_warpgroup
                                            ]
                                        ),
                                        txl.if_then_else(
                                            cur_lse == txl.float32(-float("inf")),
                                            txl.float32(float("inf")),
                                            cur_lse,
                                        ),
                                    )
                                    mk.give(launcher, idx_in_warpgroup, owns=W(lse[lse_cell:lse_cell + 1]))
                                with txl.else_():
                                    lse_accum_cell = n_split_idx * stride_lse_accum_split + s_q_idx * stride_lse_accum_s_q + idx_in_warpgroup
                                    mk.take(launcher, idx_in_warpgroup, owns=W(lse_accum[lse_accum_cell:lse_accum_cell + 1]))
                                    txl.ptx.st.global_.f32(
                                        lse_accum.ptr_to(
                                            [
                                                n_split_idx * stride_lse_accum_split
                                                + s_q_idx * stride_lse_accum_s_q
                                                + idx_in_warpgroup
                                            ]
                                        ),
                                        txl.log2(li) + mi,
                                    )
                                    mk.give(launcher, idx_in_warpgroup, owns=W(lse_accum[lse_accum_cell:lse_accum_cell + 1]))
                        mk.take(sv_done_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase),
                                owns=tm(0, 256, warp=warp_idx) + (s_arena(),) + out_pieces())
                        rs_buf.advance()
                        rs_index.advance()
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(txl.And(use_pdl, is_last_batch)), txl.then_():
                            txl.ptx.griddepcontrol.launch_dependents()

                        # kernel.cuh:335-421.  Keep no-split TMA output and split
                        # fp32 bulk output as distinct epilogues; attn_sink is only
                        # applied here for no-split and is deferred to combine for
                        # split output exactly as in the CUDA source.
                        with txl.if_(is_no_split):
                            with txl.then_():
                                sink_exp = txl.local_scalar("float32")
                                txl.ptx.ex2.approx.ftz.f32(sink_exp, attn_sink_log2 - mi)
                                output_scale = txl.local_scalar(
                                    "float32",
                                    init=txl.if_then_else(
                                        li == 0.0, 0.0, txl.cuda.fdividef(1.0, li + sink_exp)
                                    ),
                                )
                                output_scale_pair = txl.local_scalar(
                                    "uint64", init=txl.cuda.make_float2(output_scale, output_scale)
                                )
                                o_epi = txl.alloc_local((64,), "float32")
                                o_epi_bf16 = txl.alloc_local((64,), "bfloat16")

                                def out_box(column):
                                    return W((out_tensormap, (column, column + 64), (0, B_H), (s_q_idx, s_q_idx + 1),
                                              (batch_idx, batch_idx + 1)))

                                def emit_no_split_epilogue(epi_i: txl.constexpr):
                                    _load_scaled_tmem_chunk(
                                        o_epi,
                                        txl.cuda.get_tmem_addr(txl.uint32(0), 0, epi_i * 64),
                                        output_scale_pair,
                                    )
                                    o_epi_words = o_epi_bf16.view("uint32")
                                    with txl.unroll(64 // 2) as cast_i:
                                        txl.ptx.cvt.rn.bf16x2.f32(
                                            o_epi_words[cast_i],
                                            o_epi[cast_i * 2 + 1],
                                            o_epi[cast_i * 2],
                                        )
                                    col_base = (D_V // 2 if epi_i * 64 >= D_V // 4 else 0) + (
                                        epi_i * 64
                                    ) % (D_V // 4)
                                    with txl.unroll(8) as o_store_i:
                                        o_smem_offset = (
                                            col_base * B_H
                                            + idx_in_warpgroup // 64 * 8192
                                            + idx_in_warpgroup % 64 * 64
                                            + txl.bitwise_xor(
                                                o_store_i * 8,
                                                txl.shift_left(
                                                    txl.bitwise_and(
                                                        idx_in_warpgroup // 64 * 128
                                                        + idx_in_warpgroup % 64,
                                                        7,
                                                    ),
                                                    3,
                                                ),
                                            )
                                        )
                                        o_smem_ptr = txl.ptr_byte_offset(
                                            o_smem.ptr_to([0, 0]),
                                            o_smem_offset * BF16_BYTES,
                                            ty=txl.Ptr("bfloat16", (o_smem.ptr_to([0, 0])).ty.scope),
                                        )
                                        o_word = o_store_i * 4
                                        txl.ptx.st.shared.v4.u32(
                                            o_smem_ptr,
                                            o_epi_words[o_word],
                                            o_epi_words[o_word + 1],
                                            o_epi_words[o_word + 2],
                                            o_epi_words[o_word + 3],
                                        )
                                    txl.ptx.fence.proxy.async_.shared__cta()
                                    txl.ptx.bar.sync(txl.uint32(BAR_WG0_SYNC), 128)
                                    with txl.if_(warp_idx == 0), txl.then_():
                                        with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                                            mk.take(launcher, epi_i, owns=out_box(col_base))
                                            txl.ptx[_TMA_S2G_4D](
                                                txl.address_of(out_tensormap),
                                                txl.int32(col_base),
                                                txl.int32(0),
                                                txl.cast(s_q_idx, "int32"),
                                                txl.cast(batch_idx, "int32"),
                                                txl.cuda.cvta_generic_to_shared(
                                                    txl.ptr_byte_offset(
                                                        o_smem.ptr_to([0, 0]),
                                                        col_base * B_H * BF16_BYTES,
                                                        ty=txl.Ptr(
                                                            "bfloat16", (o_smem.ptr_to([0, 0])).ty.scope
                                                        ),
                                                    )
                                                ),
                                            )
                                    warp1_col_base = col_base + D_V // 4
                                    with txl.if_(warp_idx == 1), txl.then_():
                                        with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                                            mk.take(launcher, epi_i, owns=out_box(warp1_col_base))
                                            txl.ptx[_TMA_S2G_4D](
                                                txl.address_of(out_tensormap),
                                                txl.int32(warp1_col_base),
                                                txl.int32(0),
                                                txl.cast(s_q_idx, "int32"),
                                                txl.cast(batch_idx, "int32"),
                                                txl.cuda.cvta_generic_to_shared(
                                                    txl.ptr_byte_offset(
                                                        o_smem.ptr_to([0, 0]),
                                                        warp1_col_base * B_H * BF16_BYTES,
                                                        ty=txl.Ptr(
                                                            "bfloat16", (o_smem.ptr_to([0, 0])).ty.scope
                                                        ),
                                                    )
                                                ),
                                            )

                                emit_no_split_epilogue(0)
                                emit_no_split_epilogue(1)
                                emit_no_split_epilogue(2)
                                emit_no_split_epilogue(3)
                                txl.ptx.cp.async_.bulk.commit_group()
                            with txl.else_():
                                output_scale = txl.local_scalar(
                                    "float32",
                                    init=txl.if_then_else(li == 0.0, 0.0, txl.cuda.fdividef(1.0, li)),
                                )
                                output_scale_pair = txl.local_scalar(
                                    "uint64", init=txl.cuda.make_float2(output_scale, output_scale)
                                )
                                split_local = txl.alloc_local((64,), "float32")
                                with txl.unroll((D_V // 2) // 64) as epi_i:
                                    _load_scaled_tmem_chunk(
                                        split_local,
                                        txl.cuda.get_tmem_addr(txl.uint32(0), 0, epi_i * 64),
                                        output_scale_pair,
                                    )
                                    col_base = (
                                        (idx_in_warpgroup // 64) * 128
                                        + txl.if_then_else(epi_i * 64 >= D_V // 4, D_V // 2, 0)
                                        + (epi_i * 64) % (D_V // 4)
                                    )
                                    split_words = split_local.view("uint32")
                                    with txl.unroll(64 // 4) as j:
                                        split_word = j * 4
                                        txl.ptx.st.shared.v4.u32(
                                            o_accum_storage.ptr_to(
                                                [(idx_in_warpgroup % 64) * (D_V + 8) + col_base + j * 4]
                                            ),
                                            split_words[split_word],
                                            split_words[split_word + 1],
                                            split_words[split_word + 2],
                                            split_words[split_word + 3],
                                        )
                                txl.ptx.fence.proxy.async_.shared__cta()
                                txl.ptx.bar.sync(txl.uint32(BAR_WG0_SYNC), 128)
                                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                                    # One int32 row index per store: handing
                                    # ptr_to the open sum lets the index
                                    # widening distribute over it, so each of
                                    # the 16 stores sign-extends three
                                    # products and adds them in 64 bits.
                                    o_accum_row = txl.local_scalar("int32")
                                    with txl.unroll(B_H // 4) as local_row:
                                        smem_row = local_row * 4 + warp_idx
                                        txl.assign(
                                            o_accum_row,
                                            n_split_idx * stride_o_accum_split
                                            + s_q_idx * stride_o_accum_s_q
                                            + smem_row * stride_o_accum_h_q,
                                        )
                                        mk.take(launcher, local_row, owns=W(o_accum[o_accum_row:o_accum_row + D_V]))
                                        txl.ptx["cp.async.bulk.global.shared::cta.bulk_group"](
                                            o_accum.ptr_to([o_accum_row]),
                                            o_accum_storage.ptr_to([smem_row * (D_V + 8)]),
                                            txl.uint32(D_V * 4),
                                        )
                                    txl.ptx.cp.async_.bulk.commit_group()
                        # Port: the last Tensor Memory loads before the barrier that orders the deallocation (records/flashmla_sparse_decode_head64/plan.md).
                        txl.ptx.tcgen05.fence__before_thread_sync()

                    # kernel.cuh:116 uses the unaligned spelling because the
                    # elected WG1 producer lanes reach this named barrier via
                    # control flow distinct from the empty-role lanes.
                    txl.ptx.barrier.sync(txl.uint32(BAR_EVERYONE_SYNC), txl.uint32(NUM_THREADS))

            with txl.if_(warp_idx == 0), txl.then_():
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                    txl.uint32(0), txl.uint32(512)
                )

        def producer_mma(selected_wg1_role):
            # kernel.cuh:431-746.  Mirror each CUDA run_main_loop(lambda)
            # call as a separate parser-time specialization.  This keeps the
            # scheduler and its registers inside the K-selected warp role.
            def run_wg1_role(role: txl.constexpr):
                rs_buf = txl.PipelineState(NUM_BUFS, phase=0)
                rs_index = txl.PipelineState(NUM_INDEX_BUFS, phase=0)

                qk_nope_desc = txl.SmemDescriptor()
                qk_rope_desc = txl.SmemDescriptor()
                if role == 4:
                    qk_nope_desc.init(k_full.ptr_to([0, 0, 0]), ldo=1024, sdo=64, swizzle=3)
                    if is_v32:
                        qk_rope_desc.init(k_rope.ptr_to([0, 0, D_V]), ldo=0, sdo=32, swizzle=2)

                # kernel.cuh:657-667.  These warp-7 invariants are deliberately
                # materialized before the scheduler traversal.  Pointer bases are
                # held as byte addresses so the per-token paths only add offsets.
                if role == 7:
                    tma_coords_step_per_token = (656 if is_v32 else 576) // tma_k_stride
                    k_scales_ptr_u64 = txl.reinterpret(
                        (
                            kv.ptr_to([d_nope // BF16_BYTES])
                            if is_v32
                            else kv.ptr_to([page_block_size * (tma_k_stride // BF16_BYTES)])
                        ),
                        ty="uint64",
                    )
                    extra_k_scales_ptr_u64 = txl.local_scalar("uint64", init=txl.uint64(0))
                    with txl.if_(have_extra_kv), txl.then_():
                        txl.assign(
                            extra_k_scales_ptr_u64,
                            txl.reinterpret(
                                (
                                    extra_kv.ptr_to([d_nope // BF16_BYTES])
                                    if is_v32
                                    else extra_kv.ptr_to(
                                        [extra_page_block_size * (tma_k_stride // BF16_BYTES)]
                                    )
                                ),
                                ty="uint64",
                            ),
                        )
                # kernel.cuh:77-118, expanded once for all WG1 threads.  Non-elected
                # lanes still execute the empty role and participate in the 384-way
                # per-batch named barrier, matching the CUDA else branch at 744.
                (sched_begin_req, sched_end_req, sched_begin_block, sched_end_block) = (
                    unpack_scheduler_meta(4)
                )
                batch_epoch = txl.PipelineState(1, phase=0)

                # The CUDA return exits only this role's run_main_loop lambda.
                with txl.if_(sched_begin_req < b), txl.then_():
                    with txl.serial(sched_begin_req, sched_end_req + 1, unroll=False) as batch_idx:
                        (topk_len, extra_topk_len, orig_topk_padded, start_block, end_block) = (
                            batch_block_range(
                                batch_idx,
                                sched_begin_req,
                                sched_end_req,
                                sched_begin_block,
                                sched_end_block,
                            )
                        )
                        num_orig_blocks = orig_topk_padded // B_TOPK

                        if role == 4:
                            # kernel.cuh:431-527.  Warp 4 issues both Q TMAs, then
                            # the same SW128/SW64 UTCCP deposits at TMEM Q=256.
                            with mk.task("load_query", batch_idx):
                                mk.take(launcher, 0, owns=q_arena() + q_boxes(batch_idx))
                                txl.cuda.trap_when_assert_failed(start_block < end_block)
                                # SmemLayoutQ_SW128 is tile_to_shape of a 64x64
                                # atom.  CuTe therefore partitions the 64x512 Q
                                # copy into eight source-order TMA boxes instead of
                                # issuing one monolithic 64 KiB transaction.
                                with txl.unroll(512 // 64) as q_tile:
                                    txl.ptx[_TMA_G2S_4D_CACHE](
                                        txl.ptr_byte_offset(
                                            q_sw128.ptr_to([0, 0]),
                                            q_tile * B_H * 64 * BF16_BYTES,
                                            ty=txl.Ptr("bfloat16", (q_sw128.ptr_to([0, 0])).ty.scope),
                                        ),
                                        txl.address_of(q_strided_tensormap),
                                        txl.cast(q_tile * 64, "int32"),
                                        txl.int32(0),
                                        txl.cast(s_q_idx, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        txl.cuda.cvta_generic_to_shared(bar_q_tma.ptr_to([0])),
                                        _Q_TMA_CACHE_HINT,
                                    )
                                if is_v32:
                                    txl.ptx[_TMA_G2S_5D_CACHE](
                                        q_sw64.ptr_to([0, 0]),
                                        txl.address_of(q_tail_tensormap),
                                        txl.int32(0),
                                        txl.int32(0),
                                        txl.int32(16),
                                        txl.cast(s_q_idx, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        txl.cuda.cvta_generic_to_shared(bar_q_tma.ptr_to([0])),
                                        _Q_TMA_CACHE_HINT,
                                    )
                                mk.give(q_tma_l, 0, at=(0,), owns=q_arena(), completion="target")
                            # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                            # belong to different Tile occurrences).
                            with mk.task("copy_query_arrive", batch_idx):
                                mk.give(q_tma_l, 0, at=(0,), owns=(), completion="target", tx=B_H * d_qk * BF16_BYTES)
                            with mk.task("copy_query", batch_idx):
                                mk.take(launcher, 0, owns=q_tmem())
                                mk.take(q_tma_l, 0, at=(0, batch_epoch.phase), owns=q_arena())
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                q_main_cp_view = q_sw128.view(B_H, 4, 2, 64)
                                with txl.unroll(16) as q_main_flat:
                                    q_main_src = txl.ptr_byte_offset(
                                        q_main_cp_view.ptr_to([0, 0, 0, 0]),
                                        (q_main_flat % 4 * 1024 + q_main_flat // 4 % 4 * 2) * 16,
                                        ty=txl.Ptr(
                                            "bfloat16", (q_main_cp_view.ptr_to([0, 0, 0, 0])).ty.scope
                                        ),
                                    )
                                    txl.ptx[_TCGEN_CP_128X256](
                                        txl.cast(
                                            256 + q_main_flat % 4 * 32 + q_main_flat // 4 % 4 * 8,
                                            "uint32",
                                        ),
                                        _replace_smem_desc_addr(q_main_cp_desc, q_main_src),
                                    )
                                if is_v32:
                                    with txl.unroll(2) as q_tail_flat:
                                        q_tail_src = txl.ptr_byte_offset(
                                            q_sw64.ptr_to([0, 0]),
                                            q_tail_flat % 2 * 2 * 16,
                                            ty=txl.Ptr("bfloat16", (q_sw64.ptr_to([0, 0])).ty.scope),
                                        )
                                        txl.ptx[_TCGEN_CP_128X256](
                                            txl.cast(384 + q_tail_flat % 2 * 8, "uint32"),
                                            _replace_smem_desc_addr(q_tail_cp_desc, q_tail_src),
                                        )
                                mk.give(q_utccp_l, 0, at=(0,), owns=q_arena() + q_tmem(), completion="tcgen05")
                            with mk.task("qk_pv", 0):
                                mk.take(q_utccp_l, 0, at=(0, batch_epoch.phase), owns=q_tmem())
                                with txl.if_(batch_idx == sched_begin_req), txl.then_():
                                    mk.take(launcher, 0, owns=tm(400, 64))
                                txl.ptx.tcgen05.fence__after_thread_sync()

                            # kernel.cuh:529-584.  MODEL_TYPE only selects how the
                            # shared K latent is interpreted; both instances issue
                            # the same dual-head P and SxV pipelines.
                            with txl.serial(start_block, end_block, unroll=False) as block_idx:
                                with mk.task("qk_pv", 0):
                                    later = block_idx != start_block
                                    last = block_idx + 2 >= end_block
                                    final = block_idx == end_block - 1
                                    unused = final & (end_block - start_block == 1)

                                    def take_rope():
                                        mk.take(rope_ready_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase),
                                                owns=(kr(rs_buf.stage), kr(1 - rs_buf.stage, unused)))

                                    def take_nope():
                                        mk.take(nope_ready_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase),
                                                owns=(kn(rs_buf.stage), kn(1 - rs_buf.stage, unused), raw_out(rs_buf.stage, last),
                                                      raw_out(1 - rs_buf.stage, unused)))

                                    k_stage_elems = B_TOPK * (D_V + 64) if is_v32 else B_TOPK * D_V
                                    if is_v32:
                                        take_rope()
                                        txl.ptx.tcgen05.fence__after_thread_sync()
                                        with txl.unroll(2) as qk_rope_ki:
                                            qk_rope_offset = (
                                                rs_buf.stage * k_stage_elems + qk_rope_ki * 16
                                            ) // 8
                                            txl.ptx[_MMA_WS_F16](
                                                txl.uint32(400),
                                                txl.cast(384 + qk_rope_ki * 8, "uint32"),
                                                _desc_add_16B_offset(qk_rope_desc.desc, qk_rope_offset),
                                                txl.uint32(69207184),
                                                txl.ptx.pred(txl.cast(qk_rope_ki != 0, "bool")),
                                                txl.uint64(0),
                                            )
                                        take_nope()
                                        txl.ptx.tcgen05.fence__after_thread_sync()
                                    else:
                                        take_rope()
                                        take_nope()
                                        txl.ptx.tcgen05.fence__after_thread_sync()

                                    with txl.unroll(16) as qk_nope_ki:
                                        qk_nope_offset = (
                                            qk_nope_ki // 2048 * k_stage_elems
                                            + rs_buf.stage * k_stage_elems
                                            + qk_nope_ki % 16 // 4 * 8192
                                            + qk_nope_ki % 2048 // 16 * 64
                                            + qk_nope_ki % 4 * 16
                                        ) // 8
                                        txl.ptx[_MMA_WS_F16](
                                            txl.uint32(400),
                                            txl.cast(256 + qk_nope_ki * 8, "uint32"),
                                            _desc_add_16B_offset(qk_nope_desc.desc, qk_nope_offset),
                                            txl.uint32(69207184),
                                            txl.ptx.pred(
                                                txl.cast(
                                                    txl.Or(
                                                        qk_nope_ki != 0,
                                                        txl.cast(
                                                            txl.uint32(1 if is_v32 else 0), "bool"
                                                        ),
                                                    ),
                                                    "bool",
                                                )
                                            ),
                                            txl.uint64(0),
                                        )
                                    mk.give(qk_done_l, rs_buf.stage, at=(rs_buf.stage,),
                                            owns=tm(400, 64) + tm(0, txl.if_then_else(later, 256, 0)) + (piece(s_lo, s_hi, later),)
                                            + ((kr(rs_buf.stage, txl.Not(last)),) if is_v32 else ()),
                                            completion="tcgen05")

                                    mk.take(so_ready_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase),
                                            owns=tm(400, 64) + tm(0, 256) + (s_arena(),))
                                    txl.ptx.tcgen05.fence__after_thread_sync()
                                    mma_o_accum = txl.if_then_else(
                                        block_idx == start_block, txl.uint32(0), txl.uint32(1)
                                    )
                                    with txl.unroll(4) as pv_ki:
                                        pv_a_offset = (pv_ki % 4 * 1024 + pv_ki // 4 * 8) // 8
                                        pv_b_lo_offset = (
                                            (pv_ki * 16) // 64 * k_stage_elems
                                            + rs_buf.stage * k_stage_elems
                                            + (pv_ki * 16) % 64 * 64
                                        ) // 8
                                        txl.ptx[_MMA_WS_F16](
                                            txl.uint32(0),
                                            _desc_add_16B_offset(pv_a_lo_desc.desc, pv_a_offset),
                                            _desc_add_16B_offset(pv_b_lo_desc.desc, pv_b_lo_offset),
                                            txl.uint32(71369872),
                                            txl.ptx.pred(
                                                txl.cast(
                                                    txl.Or(pv_ki != 0, txl.cast(mma_o_accum, "bool")),
                                                    "bool",
                                                )
                                            ),
                                            txl.uint64(0),
                                        )
                                    with txl.unroll(4) as pv_ki:
                                        pv_a_offset = (pv_ki % 4 * 1024 + pv_ki // 4 * 8) // 8
                                        pv_b_hi_offset = (
                                            (pv_ki * 16) // 64 * k_stage_elems
                                            + rs_buf.stage * k_stage_elems
                                            + (pv_ki * 16) % 64 * 64
                                            + 16384
                                        ) // 8
                                        txl.ptx[_MMA_WS_F16](
                                            txl.uint32(128),
                                            _desc_add_16B_offset(pv_a_hi_desc.desc, pv_a_offset),
                                            _desc_add_16B_offset(pv_b_hi_desc.desc, pv_b_hi_offset),
                                            txl.uint32(71369872),
                                            txl.ptx.pred(
                                                txl.cast(
                                                    txl.Or(pv_ki != 0, txl.cast(mma_o_accum, "bool")),
                                                    "bool",
                                                )
                                            ),
                                            txl.uint64(0),
                                        )
                                    mk.give(sv_done_l, rs_buf.stage, at=(rs_buf.stage,),
                                            owns=(kn(rs_buf.stage, txl.Not(last)),)
                                            + ((kr(rs_buf.stage, txl.Not(last)),) if not is_v32 else ())
                                            + tm(0, txl.if_then_else(final, 256, 0)) + (piece(s_lo, s_hi, final),) + out_pieces(final)
                                            + (kn(0, final), kr(0, final))
                                            + tm(256, txl.if_then_else(final, 144 if is_v32 else 128, 0)),
                                            completion="tcgen05")
                                    rs_buf.advance()
                                    rs_index.advance()
                            with mk.task("pv_drain", 0):
                                # Port: the last PV's completion, before the next request's Q TMA overwrites K stage 0
                                # (records/flashmla_sparse_decode_head64/plan.md). The source orders them by WG0's wait and the request barrier only. K stage 0
                                # and Q's Tensor Memory come with the last commit and go back to the launch for the next
                                # request's Q copy.
                                last_stage = 1 - rs_buf.stage
                                last_phase = txl.if_then_else(rs_buf.stage == 0, rs_buf.phase ^ 1, rs_buf.phase)
                                mk.take(sv_done_l, last_stage, at=(last_stage, last_phase), owns=q_arena() + q_tmem())
                                mk.give(launcher, 0, owns=q_arena() + q_tmem())
                        elif role == 5:
                            # kernel.cuh:586-615.  One gather4 producer loads raw
                            # fp8 NoPE as int64, retaining the two-stage raw ring.
                            with mk.task("gather_raw", 0):
                                mk.take(q_utccp_l, 0, at=(0, batch_epoch.phase), owns=())
                                mk.take(last_store_done_l, 0, at=(0, batch_epoch.phase),
                                        owns=(raw_out(0), raw_out(1), kn(1)))
                            with txl.serial(start_block, end_block, unroll=False) as block_idx:
                                with mk.task("gather_raw", 0):
                                    first = block_idx < start_block + 2
                                    final = block_idx == end_block - 1
                                    unused = final & (end_block - start_block == 1)
                                    extra_block = block_idx >= num_orig_blocks
                                    mk.take(valid_ready_l, rs_index.stage, at=(rs_index.stage, rs_index.phase),
                                            owns=R(tma_coord[rs_index.stage, 0:B_TOPK]))
                                    mk.take(raw_free_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase ^ 1),
                                            owns=(raw_out(rs_buf.stage, txl.Not(first)), raw_rest(rs_buf.stage)))
                                    cur_indices = txl.alloc_local((4,), "int32")
                                    next_indices = txl.alloc_local((4,), "int32")
                                    cur_index_words = cur_indices.view("uint32")
                                    txl.ptx.ld.shared.v4.u32(
                                        cur_index_words[0],
                                        cur_index_words[1],
                                        cur_index_words[2],
                                        cur_index_words[3],
                                        tma_coord.view("uint32").ptr_to([rs_index.stage, 0]),
                                    )
                                    with txl.unroll(B_TOPK // 4) as row4:
                                        row = row4 * 4
                                        with txl.if_(row + 4 < B_TOPK), txl.then_():
                                            next_index_words = next_indices.view("uint32")
                                            txl.ptx.ld.shared.v4.u32(
                                                next_index_words[0],
                                                next_index_words[1],
                                                next_index_words[2],
                                                next_index_words[3],
                                                tma_coord.view("uint32").ptr_to(
                                                    [rs_index.stage, row + 4]
                                                ),
                                            )
                                        selected_nope_tensormap = txl.local_scalar(
                                            "uint64",
                                            init=txl.reinterpret(
                                                txl.address_of(kv_nope_tensormap), ty="uint64"
                                            ),
                                        )
                                        with txl.if_(have_extra_kv), txl.then_():
                                            txl.assign(
                                                selected_nope_tensormap,
                                                (
                                                    txl.if_then_else(
                                                        block_idx >= num_orig_blocks,
                                                        txl.reinterpret(
                                                            txl.address_of(extra_kv_nope_tensormap),
                                                            ty="uint64",
                                                        ),
                                                        txl.reinterpret(
                                                            txl.address_of(kv_nope_tensormap),
                                                            ty="uint64",
                                                        ),
                                                    )
                                                ),
                                            )
                                        mk.take(launcher, row4, owns=gather_sources(
                                            kv_nope_tensormap, extra_kv_nope_tensormap, extra_num_blocks * tma_coords_step_per_extra_block,
                                            (0, d_nope // 8), [cur_indices[x] for x in range(4)], extra_block))
                                        txl.ptx[_TMA_GATHER4_2D_CACHE](
                                            raw_nope.ptr_to([rs_buf.stage, row, 0]),
                                            txl.reinterpret(
                                                selected_nope_tensormap, ty=txl.handle().ty
                                            ),
                                            txl.int32(0),
                                            cur_indices[0],
                                            cur_indices[1],
                                            cur_indices[2],
                                            cur_indices[3],
                                            txl.cuda.cvta_generic_to_shared(
                                                bar_raw_ready.ptr_to([rs_buf.stage])
                                            ),
                                            _KV_TMA_CACHE_HINT,
                                        )
                                        txl.ptx.mov.b32(cur_indices[0], next_indices[0])
                                        txl.ptx.mov.b32(cur_indices[1], next_indices[1])
                                        txl.ptx.mov.b32(cur_indices[2], next_indices[2])
                                        txl.ptx.mov.b32(cur_indices[3], next_indices[3])
                                    # The raw stage; on the request's first block, K stage 1's NoPE for the dequant warps, and the
                                    # other raw stage's output part when the request has one block (records/flashmla_sparse_decode_head64/plan.md).
                                    mk.give(raw_ready_l, rs_buf.stage, at=(rs_buf.stage,),
                                            owns=raw_all(rs_buf.stage) + (kn(1, block_idx == start_block),
                                                                         raw_out(1 - rs_buf.stage, unused)),
                                            completion="target", tx=B_TOPK * d_nope)
                                    mk.give(valid_free_l, rs_index.stage, at=(rs_index.stage,), owns=R(tma_coord[rs_index.stage, 0:B_TOPK]))
                                    rs_buf.advance()
                                    rs_index.advance()
                        elif role == 6:
                            # kernel.cuh:616-652.  RoPE remains bf16 and uses the
                            # model-specific SW64 (two 32-col gathers) or SW128
                            # (one 64-col gather) destination.
                            with mk.task("gather_rope", 0):
                                mk.take(q_utccp_l, 0, at=(0, batch_epoch.phase), owns=kr(0))
                                mk.take(last_store_done_l, 0, at=(0, batch_epoch.phase), owns=kr(1))
                            with txl.serial(start_block, end_block, unroll=False) as block_idx:
                                with mk.task("gather_rope", 0):
                                    first = block_idx < start_block + 2
                                    final = block_idx == end_block - 1
                                    unused = final & (end_block - start_block == 1)
                                    extra_block = block_idx >= num_orig_blocks
                                    mk.take(valid_ready_l, rs_index.stage, at=(rs_index.stage, rs_index.phase),
                                            owns=R(tma_coord[rs_index.stage, 0:B_TOPK]))
                                    if is_v32:
                                        mk.take(qk_done_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase ^ 1),
                                                owns=kr(rs_buf.stage, txl.Not(first)))
                                    else:
                                        mk.take(sv_done_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase ^ 1),
                                                owns=kr(rs_buf.stage, txl.Not(first)))
                                    cur_indices = txl.alloc_local((4,), "int32")
                                    next_indices = txl.alloc_local((4,), "int32")
                                    cur_index_words = cur_indices.view("uint32")
                                    txl.ptx.ld.shared.v4.u32(
                                        cur_index_words[0],
                                        cur_index_words[1],
                                        cur_index_words[2],
                                        cur_index_words[3],
                                        tma_coord.view("uint32").ptr_to([rs_index.stage, 0]),
                                    )
                                    with txl.unroll(B_TOPK // 4) as row4:
                                        row = row4 * 4
                                        with txl.if_(row + 4 < B_TOPK), txl.then_():
                                            next_index_words = next_indices.view("uint32")
                                            txl.ptx.ld.shared.v4.u32(
                                                next_index_words[0],
                                                next_index_words[1],
                                                next_index_words[2],
                                                next_index_words[3],
                                                tma_coord.view("uint32").ptr_to(
                                                    [rs_index.stage, row + 4]
                                                ),
                                            )
                                        with txl.unroll(64 // rope_tile) as rope_part:
                                            if is_v32:
                                                rope_tma_dst = txl.ptr_byte_offset(
                                                    k_union.ptr_to([0, 0, 0]),
                                                    (
                                                        rs_buf.stage * B_TOPK * (D_V + 64)
                                                        + (D_V + rope_part * rope_tile) * B_TOPK
                                                        + row * rope_tile
                                                    )
                                                    * BF16_BYTES,
                                                    ty=txl.Ptr(
                                                        "bfloat16", (k_union.ptr_to([0, 0, 0])).ty.scope
                                                    ),
                                                )
                                            else:
                                                rope_tma_dst = txl.ptr_byte_offset(
                                                    k_full.ptr_to([0, 0, 0]),
                                                    (
                                                        rs_buf.stage * B_TOPK * D_V
                                                        + d_nope * B_TOPK
                                                        + row * 64
                                                    )
                                                    * BF16_BYTES,
                                                    ty=txl.Ptr(
                                                        "bfloat16", (k_full.ptr_to([0, 0, 0])).ty.scope
                                                    ),
                                                )
                                            selected_rope_tensormap = txl.local_scalar(
                                                "uint64",
                                                init=(
                                                    txl.reinterpret(
                                                        txl.address_of(kv_rope_tensormap), ty="uint64"
                                                    )
                                                ),
                                            )
                                            with txl.if_(have_extra_kv), txl.then_():
                                                txl.assign(
                                                    selected_rope_tensormap,
                                                    txl.if_then_else(
                                                        block_idx >= num_orig_blocks,
                                                        txl.reinterpret(
                                                            txl.address_of(extra_kv_rope_tensormap),
                                                            ty="uint64",
                                                        ),
                                                        txl.reinterpret(
                                                            txl.address_of(kv_rope_tensormap),
                                                            ty="uint64",
                                                        ),
                                                    ),
                                                )
                                            mk.take(launcher, row4, owns=gather_sources(
                                                kv_rope_tensormap, extra_kv_rope_tensormap, extra_num_blocks * tma_coords_step_per_extra_block,
                                                (rope_part * rope_tile, rope_part * rope_tile + rope_tile),
                                                [cur_indices[x] for x in range(4)], extra_block))
                                            txl.ptx[_TMA_GATHER4_2D_CACHE](
                                                rope_tma_dst,
                                                txl.reinterpret(
                                                    selected_rope_tensormap, ty=txl.handle().ty
                                                ),
                                                txl.cast(rope_part * rope_tile, "int32"),
                                                cur_indices[0],
                                                cur_indices[1],
                                                cur_indices[2],
                                                cur_indices[3],
                                                txl.cuda.cvta_generic_to_shared(
                                                    bar_rope_ready.ptr_to([rs_buf.stage])
                                                ),
                                                _KV_TMA_CACHE_HINT,
                                            )
                                        txl.ptx.mov.b32(cur_indices[0], next_indices[0])
                                        txl.ptx.mov.b32(cur_indices[1], next_indices[1])
                                        txl.ptx.mov.b32(cur_indices[2], next_indices[2])
                                        txl.ptx.mov.b32(cur_indices[3], next_indices[3])
                                    mk.give(rope_ready_l, rs_buf.stage, at=(rs_buf.stage,),
                                            owns=(kr(rs_buf.stage), kr(1 - rs_buf.stage, unused)),
                                            completion="target", tx=B_TOPK * 64 * BF16_BYTES)
                                    mk.give(valid_free_l, rs_index.stage, at=(rs_index.stage,), owns=R(tma_coord[rs_index.stage, 0:B_TOPK]))
                                    rs_buf.advance()
                                    rs_index.advance()
                        elif role == 7:
                            # kernel.cuh:653-743.  All 32 lanes transform exactly
                            # two indices, form TMA coordinates, load/convert the
                            # model-specific scales, and construct each 8-bit mask.
                            indices_base = (
                                batch_idx * stride_indices_b + s_q_idx * stride_indices_s_q
                            )
                            extra_indices_base = (
                                batch_idx * stride_extra_indices_b
                                + s_q_idx * stride_extra_indices_s_q
                            )

                            def process_index_block(cur_block, is_extra: txl.constexpr):
                                with mk.task("prepare_indices", lane_idx):
                                    def lane_pieces():
                                        # This lane's coordinates, scale words and (every fourth lane) validity byte of the index stage.
                                        st = rs_index.stage
                                        vbyte = lane_idx // 4
                                        return (W(tma_coord[st, lane_idx * 2:lane_idx * 2 + 2]),
                                                W(scales_e8m0[st, lane_idx * 2 * num_scales:(lane_idx * 2 + 2) * num_scales]),
                                                W(is_token_valid[st, vbyte:vbyte + txl.if_then_else(lane_idx % 4 == 0, 1, 0)]))

                                    def scale_source(byte_offset):
                                        # The token's scale bytes in the KV cache (V32: 16 bytes after the NoPE bytes; MODEL1: 8 bytes in
                                        # the block's scale area).
                                        cache = extra_kv if is_extra else kv
                                        if is_v32:
                                            lo = d_nope // BF16_BYTES + txl.cast(byte_offset, "int64") // BF16_BYTES
                                            return R(cache[lo:lo + 16 // BF16_BYTES])
                                        pages = extra_page_block_size if is_extra else page_block_size
                                        lo = txl.cast(pages * (tma_k_stride // BF16_BYTES), "int64") + txl.cast(byte_offset, "int64") // BF16_BYTES
                                        return R(cache[lo:lo + 8 // BF16_BYTES])

                                    abs_pos = txl.if_then_else(
                                        is_extra,
                                        (cur_block - num_orig_blocks) * B_TOPK + lane_idx * 2,
                                        cur_block * B_TOPK + lane_idx * 2,
                                    )
                                    cur_page_size = txl.if_then_else(
                                        is_extra, extra_page_block_size, page_block_size
                                    )
                                    cur_block_stride = txl.if_then_else(
                                        is_extra, stride_extra_kv_block, stride_kv_block
                                    )
                                    cur_row_stride = txl.if_then_else(
                                        is_extra, stride_extra_kv_row, stride_kv_row
                                    )
                                    cur_length = txl.if_then_else(is_extra, extra_topk_len, topk_len)
                                    cur_k_scales_ptr_u64 = txl.if_then_else(
                                        is_extra, extra_k_scales_ptr_u64, k_scales_ptr_u64
                                    )
                                    cur_tma_coords_step_per_block = txl.if_then_else(
                                        is_extra,
                                        tma_coords_step_per_extra_block,
                                        tma_coords_step_per_block,
                                    )

                                    pair_indices = txl.alloc_local((2,), "int32")
                                    pair_index_words = pair_indices.view("uint32")
                                    with txl.if_(is_extra):
                                        with txl.then_():
                                            mk.take(launcher, lane_idx, owns=R(extra_indices[extra_indices_base + abs_pos:extra_indices_base + abs_pos + 2]))
                                            txl.ptx.ld.global_.nc.v2.u32(
                                                pair_index_words[0],
                                                pair_index_words[1],
                                                extra_indices.view("uint32").ptr_to(
                                                    [extra_indices_base + abs_pos]
                                                ),
                                            )
                                            mk.give(launcher, lane_idx, owns=R(extra_indices[extra_indices_base + abs_pos:extra_indices_base + abs_pos + 2]))
                                        with txl.else_():
                                            mk.take(launcher, lane_idx, owns=R(indices[indices_base + abs_pos:indices_base + abs_pos + 2]))
                                            txl.ptx.ld.global_.nc.v2.u32(
                                                pair_index_words[0],
                                                pair_index_words[1],
                                                indices.view("uint32").ptr_to([indices_base + abs_pos]),
                                            )
                                            mk.give(launcher, lane_idx, owns=R(indices[indices_base + abs_pos:indices_base + abs_pos + 2]))
                                    mk.take(valid_free_l, rs_index.stage, at=(rs_index.stage, rs_index.phase ^ 1), owns=lane_pieces())
                                    coords = txl.alloc_local((2,), "int32")
                                    cache_blocks = txl.alloc_local((2,), "uint32")
                                    indices_in_block = txl.alloc_local((2,), "uint32")
                                    scale_words = txl.alloc_local((2,), "uint64")
                                    pair_token_valid = txl.alloc_local((2,), "uint32")
                                    scale_f32 = txl.alloc_local((2, 4), "float32")
                                    scale_byte_offsets = txl.alloc_local((2,), "uint64")

                                    def load_token_scales(
                                        pair_i: txl.constexpr,
                                        token_valid,
                                        cache_block,
                                        index_in_block,
                                        block_stride,
                                        row_stride,
                                        scales_ptr_u64,
                                        byte_offsets,
                                        words,
                                        values,
                                    ):
                                        if is_v32:
                                            # Invalid V32 entries still issue token-0's
                                            # float4 load, then zero the converted word.
                                            txl.ptx.mov.b64(
                                                byte_offsets[pair_i],
                                                (
                                                    txl.if_then_else(
                                                        txl.cast(token_valid, "bool"),
                                                        txl.cast(cache_block, "uint64")
                                                        * txl.cast(block_stride, "int64")
                                                        + txl.cast(index_in_block, "uint64")
                                                        * txl.cast(row_stride, "int64"),
                                                        txl.uint64(0),
                                                    )
                                                ),
                                            )
                                            mk.take(launcher, lane_idx * 2 + pair_i, owns=scale_source(byte_offsets[pair_i]))
                                            txl.ptx.ld.global_.nc.v4.f32(
                                                values[pair_i, 0],
                                                values[pair_i, 1],
                                                values[pair_i, 2],
                                                values[pair_i, 3],
                                                txl.reinterpret(
                                                    scales_ptr_u64 + byte_offsets[pair_i],
                                                    ty=PtrType(PrimType("float32")),
                                                ),
                                            )
                                            mk.give(launcher, lane_idx * 2 + pair_i, owns=scale_source(byte_offsets[pair_i]))
                                        else:
                                            txl.ptx.mov.b64(
                                                byte_offsets[pair_i],
                                                (
                                                    txl.cast(cache_block, "uint64")
                                                    * txl.cast(block_stride, "int64")
                                                    + txl.cast(index_in_block, "uint64") * 8
                                                ),
                                            )
                                            # The offset is unguarded here (unlike the
                                            # V32 arm, which zeroes it), so the load stays
                                            # inside the validity branch.
                                            with txl.if_(txl.cast(token_valid, "bool")):
                                                with txl.then_():
                                                    mk.take(launcher, lane_idx * 2 + pair_i, owns=scale_source(byte_offsets[pair_i]))
                                                    txl.ptx.ld.global_.nc.u64(
                                                        words[pair_i],
                                                        txl.reinterpret(
                                                            scales_ptr_u64 + byte_offsets[pair_i],
                                                            ty=PtrType(PrimType("uint64")),
                                                        ),
                                                    )
                                                    mk.give(launcher, lane_idx * 2 + pair_i, owns=scale_source(byte_offsets[pair_i]))
                                                with txl.else_():
                                                    txl.ptx.mov.b64(words[pair_i], txl.uint64(0))

                                    valid_mask = txl.local_scalar("int8", init=txl.int8(0))
                                    with txl.unroll(2) as pair_i:
                                        index_u32 = txl.cast(pair_indices[pair_i], "uint32")
                                        txl.ptx.mov.b32(
                                            cache_blocks[pair_i],
                                            (index_u32 // txl.cast(cur_page_size, "uint32")),
                                        )
                                        txl.ptx.mov.b32(
                                            indices_in_block[pair_i],
                                            (index_u32 % txl.cast(cur_page_size, "uint32")),
                                        )
                                        token_valid = txl.And(
                                            pair_indices[pair_i] != -1, abs_pos + pair_i < cur_length
                                        )
                                        txl.ptx.mov.pred(
                                            pair_token_valid[pair_i], txl.cast(token_valid, "bool")
                                        )
                                        txl.assign(
                                            valid_mask,
                                            txl.cast(
                                                txl.bitwise_or(
                                                    txl.cast(valid_mask, "int32"),
                                                    txl.shift_left(
                                                        txl.cast(token_valid, "int32"),
                                                        txl.cast(pair_i, "int32"),
                                                    ),
                                                ),
                                                "int8",
                                            ),
                                        )
                                        txl.ptx.mov.b32(
                                            coords[pair_i],
                                            txl.if_then_else(
                                                txl.cast(pair_token_valid[pair_i], "bool"),
                                                txl.cast(cache_blocks[pair_i], "int32")
                                                * cur_tma_coords_step_per_block
                                                + txl.cast(indices_in_block[pair_i], "int32")
                                                * tma_coords_step_per_token,
                                                -1,
                                            ),
                                        )
                                        # The source-unrolled loop issues both random
                                        # scale loads before either V32 conversion.
                                        load_token_scales(
                                            pair_i,
                                            pair_token_valid[pair_i],
                                            cache_blocks[pair_i],
                                            indices_in_block[pair_i],
                                            cur_block_stride,
                                            cur_row_stride,
                                            cur_k_scales_ptr_u64,
                                            scale_byte_offsets,
                                            scale_words,
                                            scale_f32,
                                        )

                                    if is_v32:
                                        with txl.unroll(2) as pair_i:
                                            lo = txl.local_scalar("uint16")
                                            txl.ptx.cvt.rz.ue8m0x2.f32(
                                                lo, scale_f32[pair_i, 1], scale_f32[pair_i, 0]
                                            )
                                            hi = txl.local_scalar("uint16")
                                            txl.ptx.cvt.rz.ue8m0x2.f32(
                                                hi, scale_f32[pair_i, 3], scale_f32[pair_i, 2]
                                            )
                                            packed_scale = txl.bitwise_or(
                                                txl.cast(lo, "uint32"),
                                                txl.shift_left(txl.cast(hi, "uint32"), txl.uint32(16)),
                                            )
                                            txl.ptx.mov.b64(
                                                scale_words[pair_i],
                                                (
                                                    txl.if_then_else(
                                                        txl.cast(pair_token_valid[pair_i], "bool"),
                                                        txl.cast(packed_scale, "uint64"),
                                                        txl.uint64(0),
                                                    )
                                                ),
                                            )

                                    txl.assign(
                                        valid_mask,
                                        txl.cast(
                                            txl.shift_left(
                                                txl.cast(valid_mask, "int32"),
                                                txl.cast((lane_idx % 4) * 2, "int32"),
                                            ),
                                            "int8",
                                        ),
                                    )
                                    peer_valid_mask = txl.local_scalar("int32")
                                    txl.ptx.shfl_sync.bfly.b32(
                                        peer_valid_mask,
                                        txl.cast(valid_mask, "int32"),
                                        txl.uint32(1),
                                        txl.uint32(0x1F),
                                        txl.uint32(0xFFFFFFFF),
                                    )
                                    txl.assign(
                                        valid_mask,
                                        txl.cast(
                                            txl.bitwise_or(
                                                txl.cast(valid_mask, "int32"), peer_valid_mask
                                            ),
                                            "int8",
                                        ),
                                    )
                                    peer_valid_mask = txl.local_scalar("int32")
                                    txl.ptx.shfl_sync.bfly.b32(
                                        peer_valid_mask,
                                        txl.cast(valid_mask, "int32"),
                                        txl.uint32(2),
                                        txl.uint32(0x1F),
                                        txl.uint32(0xFFFFFFFF),
                                    )
                                    txl.assign(
                                        valid_mask,
                                        txl.cast(
                                            txl.bitwise_or(
                                                txl.cast(valid_mask, "int32"), peer_valid_mask
                                            ),
                                            "int8",
                                        ),
                                    )
                                    if is_v32:
                                        txl.ptx.st.shared.u64(
                                            scales_e8m0.view("uint64").ptr_to(
                                                [rs_index.stage, lane_idx]
                                            ),
                                            txl.bitwise_or(
                                                scale_words[0],
                                                txl.shift_left(scale_words[1], txl.uint64(32)),
                                            ),
                                        )
                                    else:
                                        scale_word_bits = scale_words.view("uint32")
                                        txl.ptx.st.shared.v4.u32(
                                            scales_e8m0.view("uint32").ptr_to(
                                                [rs_index.stage, lane_idx * 4]
                                            ),
                                            scale_word_bits[0],
                                            scale_word_bits[1],
                                            scale_word_bits[2],
                                            scale_word_bits[3],
                                        )
                                    coord_words = coords.view("uint32")
                                    txl.ptx.st.shared.v2.u32(
                                        tma_coord.view("uint32").ptr_to([rs_index.stage, lane_idx * 2]),
                                        coord_words[0],
                                        coord_words[1],
                                    )
                                    with txl.if_(lane_idx % 4 == 0), txl.then_():
                                        txl.ptx.st.shared.b8(
                                            is_token_valid.ptr_to([rs_index.stage, lane_idx // 4]),
                                            txl.reinterpret(valid_mask, ty="uint8"),
                                        )
                                    mk.give(valid_ready_l, rs_index.stage, at=(rs_index.stage,), owns=lane_pieces())
                                    rs_buf.advance()
                                    rs_index.advance()

                            with txl.serial(
                                start_block, txl.min(num_orig_blocks, end_block), unroll=False
                            ) as block_idx:
                                process_index_block(block_idx, False)
                            with txl.if_(txl.And(have_extra_kv, have_extra_indices)), txl.then_():
                                with txl.serial(
                                    txl.max(start_block, num_orig_blocks), end_block, unroll=False
                                ) as block_idx:
                                    process_index_block(block_idx, True)

                        txl.ptx.barrier.sync(txl.uint32(BAR_EVERYONE_SYNC), txl.uint32(NUM_THREADS))
                        batch_epoch.advance()

            with txl.if_(selected_wg1_role == 4):
                with txl.then_():
                    run_wg1_role(4)
                with txl.else_():
                    with txl.if_(selected_wg1_role == 5):
                        with txl.then_():
                            run_wg1_role(5)
                        with txl.else_():
                            with txl.if_(selected_wg1_role == 6):
                                with txl.then_():
                                    run_wg1_role(6)
                                with txl.else_():
                                    with txl.if_(selected_wg1_role == 7):
                                        with txl.then_():
                                            run_wg1_role(7)
                                        with txl.else_():
                                            run_wg1_role(-1)

        def dequant():
            def scale_rows(stage):
                # The scale words of this thread's four K rows.
                return tuple(R(scales_e8m0[stage, (r * 16 + idx_in_warpgroup // 8) * num_scales:
                                           (r * 16 + idx_in_warpgroup // 8 + 1) * num_scales])
                             for r in range(rows_per_group))

            # kernel.cuh:747-759.  The dequant warpgroup keeps 208 registers
            # and assigns exactly eight threads per token group.
            rs_buf = txl.PipelineState(NUM_BUFS, phase=0)
            rs_index = txl.PipelineState(NUM_INDEX_BUFS, phase=0)
            group_idx = idx_in_warpgroup // 8
            idx_in_group = idx_in_warpgroup % 8

            # kernel.cuh:751-758.  Keep both dequant-stage and raw-stage
            # per-thread bases live across the scheduler loop.  The source
            # selects one pointer from each pair once per block.
            nope0_base_u64 = txl.reinterpret(
                k_full.ptr_to([0, group_idx, idx_in_group * 8]), ty="uint64"
            )
            nope1_base_u64 = txl.reinterpret(
                k_full.ptr_to([1, group_idx, idx_in_group * 8]), ty="uint64"
            )
            raw_nope0_base_u64 = txl.reinterpret(
                raw_nope.ptr_to([0, group_idx, idx_in_group]), ty="uint64"
            )
            raw_nope1_base_u64 = txl.reinterpret(
                raw_nope.ptr_to([1, group_idx, idx_in_group]), ty="uint64"
            )

            # kernel.cuh:77-118 expanded for WG2, preserving scheduler loads
            # in this specialization to avoid cross-role register pressure.
            (sched_begin_req, sched_end_req, sched_begin_block, sched_end_block) = (
                unpack_scheduler_meta(4)
            )
            batch_epoch = txl.PipelineState(1, phase=0)

            # The CUDA return exits only this role's run_main_loop lambda.
            with txl.if_(sched_begin_req < b), txl.then_():
                with txl.serial(sched_begin_req, sched_end_req + 1, unroll=False) as batch_idx:
                    _, _, _, start_block, end_block = batch_block_range(
                        batch_idx,
                        sched_begin_req,
                        sched_end_req,
                        sched_begin_block,
                        sched_end_block,
                    )

                    # kernel.cuh:760-840.  Wait on Q, raw fp8 and the previous
                    # SxV use, then convert each fp8x8 with the exact ue8m0
                    # scale and weak shared b128 store from the source.
                    with mk.task("dequantize", 0):
                        mk.take(q_utccp_l, 0, at=(0, batch_epoch.phase), owns=kn(0))
                    with txl.serial(start_block, end_block, unroll=False) as block_idx:
                        with mk.task("dequantize", 0):
                            first = block_idx < start_block + 2
                            last = block_idx + 2 >= end_block
                            unused = (block_idx == end_block - 1) & (end_block - start_block == 1)
                            mk.take(valid_ready_l, rs_index.stage, at=(rs_index.stage, rs_index.phase),
                                    owns=scale_rows(rs_index.stage))
                            mk.take(raw_ready_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase),
                                    owns=raw_all(rs_buf.stage) + (kn(1, block_idx == start_block),
                                                                 raw_out(1 - rs_buf.stage, unused)))
                            mk.take(sv_done_l, rs_buf.stage, at=(rs_buf.stage, rs_buf.phase ^ 1),
                                    owns=kn(rs_buf.stage, txl.Not(first)))
                            # On the first block, bridge the completed UTCCP read of
                            # q_sw128 before generic stores reuse its k_full alias.  On
                            # later ring turns, bridge the completed SxV read of this
                            # stage before the same generic stores overwrite it.
                            txl.ptx.fence.proxy.async_.shared__cta()
                            cur_nope_base_u64 = txl.if_then_else(
                                rs_buf.stage == 0, nope0_base_u64, nope1_base_u64
                            )
                            cur_raw_nope_base_u64 = txl.if_then_else(
                                rs_buf.stage == 0, raw_nope0_base_u64, raw_nope1_base_u64
                            )
                            cur_nope_base_uint_addr = txl.cuda.cvta_generic_to_shared(
                                txl.reinterpret(cur_nope_base_u64, ty=PtrType(PrimType("bfloat16")))
                            )
                            cur_raw_nope_base_uint_addr = txl.cuda.cvta_generic_to_shared(
                                txl.reinterpret(cur_raw_nope_base_u64, ty=PtrType(PrimType("uint64")))
                            )
                            with txl.unroll(rows_per_group) as local_row:
                                row_idx = local_row * (128 // 8) + group_idx
                                scales_bf16_bits = txl.alloc_local((num_scales,), "uint16")
                                if is_v32:
                                    packed_scales = txl.local_scalar("uint32")
                                    txl.ptx.ld.shared.u32(
                                        packed_scales,
                                        scales_e8m0.view("uint32").ptr_to([rs_index.stage, row_idx]),
                                    )
                                    with txl.unroll(2) as scale_pair_idx:
                                        converted_pair = txl.local_scalar("uint32")
                                        txl.ptx.cvt.rn.bf16x2.ue8m0x2(
                                            converted_pair,
                                            txl.cast(
                                                txl.shift_right(
                                                    packed_scales,
                                                    txl.cast(scale_pair_idx * 16, "uint32"),
                                                ),
                                                "uint16",
                                            ),
                                        )
                                        txl.ptx.mov.b16(
                                            scales_bf16_bits[scale_pair_idx * 2],
                                            txl.cast(converted_pair, "uint16"),
                                        )
                                        txl.ptx.mov.b16(
                                            scales_bf16_bits[scale_pair_idx * 2 + 1],
                                            txl.cast(
                                                txl.shift_right(converted_pair, txl.uint32(16)),
                                                "uint16",
                                            ),
                                        )
                                else:
                                    packed_scales = txl.local_scalar("uint64")
                                    txl.ptx.ld.shared.u64(
                                        packed_scales,
                                        scales_e8m0.view("uint64").ptr_to([rs_index.stage, row_idx]),
                                    )
                                    with txl.unroll(4) as scale_pair_idx:
                                        converted_pair = txl.local_scalar("uint32")
                                        txl.ptx.cvt.rn.bf16x2.ue8m0x2(
                                            converted_pair,
                                            txl.cast(
                                                txl.shift_right(
                                                    packed_scales,
                                                    txl.cast(scale_pair_idx * 16, "uint64"),
                                                ),
                                                "uint16",
                                            ),
                                        )
                                        txl.ptx.mov.b16(
                                            scales_bf16_bits[scale_pair_idx * 2],
                                            txl.cast(converted_pair, "uint16"),
                                        )
                                        txl.ptx.mov.b16(
                                            scales_bf16_bits[scale_pair_idx * 2 + 1],
                                            txl.cast(
                                                txl.shift_right(converted_pair, txl.uint32(16)),
                                                "uint16",
                                            ),
                                        )

                                cur_raw_fp8x8 = txl.local_scalar("uint64")
                                txl.ptx.ld.shared.u64(
                                    cur_raw_fp8x8,
                                    cur_raw_nope_base_uint_addr
                                    + txl.cast(local_row * (128 // 8) * d_nope, "uint32"),
                                )
                                with txl.unroll(cols_per_group) as local_col:
                                    raw_fp8x8 = txl.local_scalar("uint64")
                                    txl.ptx.mov.b64(raw_fp8x8, cur_raw_fp8x8)
                                    with txl.if_(local_col + 1 < cols_per_group), txl.then_():
                                        txl.ptx.ld.shared.u64(
                                            cur_raw_fp8x8,
                                            cur_raw_nope_base_uint_addr
                                            + txl.cast(
                                                local_row * (128 // 8) * d_nope
                                                + (local_col + 1) * (8 * 8),
                                                "uint32",
                                            ),
                                        )
                                    scale_idx = (
                                        local_col // (cols_per_group // 4) if is_v32 else local_col
                                    )
                                    dequant_st128(
                                        cur_nope_base_uint_addr
                                        + txl.cast(
                                            BF16_BYTES
                                            * (local_row * (128 // 8) * 64 + local_col * B_TOPK * 64),
                                            "uint32",
                                        ),
                                        raw_fp8x8,
                                        scales_bf16_bits[scale_idx],
                                    )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            # The stage's NoPE; a raw stage's output part after its last read in the request, and in a one-block
                            # request the other stage's NoPE and raw output part (records/flashmla_sparse_decode_head64/plan.md).
                            mk.give(nope_ready_l, rs_buf.stage, at=(rs_buf.stage,),
                                    owns=(kn(rs_buf.stage), raw_out(rs_buf.stage, last), kn(1 - rs_buf.stage, unused),
                                          raw_out(1 - rs_buf.stage, unused)))
                            mk.give(raw_free_l, rs_buf.stage, at=(rs_buf.stage,),
                                    owns=(raw_out(rs_buf.stage, txl.Not(last)), raw_rest(rs_buf.stage)))
                            mk.give(valid_free_l, rs_index.stage, at=(rs_index.stage,), owns=scale_rows(rs_index.stage))
                            rs_buf.advance()
                            rs_index.advance()

                    txl.ptx.barrier.sync(txl.uint32(BAR_EVERYONE_SYNC), txl.uint32(NUM_THREADS))
                    batch_epoch.advance()

        roles = txl.specialize(chain_dispatch=True)
        scale = roles.role("scale_exp_output", warps=range(0, 4), regs=224)
        producer = roles.warpgroup("producer_mma", warps=range(4, 8), regs=72)
        q_mma = roles.role("q_mma", warps=4, group=producer)
        raw_nope_tma = roles.role("raw_nope_tma", warps=5, group=producer)
        rope_tma = roles.role("rope_tma", warps=6, group=producer)
        index_scale = roles.role("index_scale", warps=7, group=producer)
        convert = roles.role("dequant", warps=range(8, 12), regs=208)
        with scale:
            scale_exp_output()
        with producer:
            # kernel.cuh:431/586/616/653/744.  K owns the four producer warp
            # predicates.  Election remains lane-local: every non-elected lane
            # takes the one shared empty scheduler and still reaches the
            # 384-thread per-batch barrier.
            selected_wg1_role = txl.local_scalar("int32", init=-1)
            with q_mma:
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    txl.assign(selected_wg1_role, 4)
            with raw_nope_tma:
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    txl.assign(selected_wg1_role, 5)
            with rope_tma:
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    txl.assign(selected_wg1_role, 6)
            with index_scale:
                txl.assign(selected_wg1_role, 7)
            producer_mma(selected_wg1_role)
        with convert:
            dequant()

    return sparse_flashmla_decode_head64_main


def make_combine_kernel(max_splits, have_attn_sink, use_pdl=False, *, backend_config=None):
    @txl.kernel()
    def sparse_decode_head64_combine(
        lse: txl.Tensor((txl.int64(),), "float32"),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        lse_accum: txl.Tensor((txl.int64(),), "float32"),
        o_accum: txl.Tensor((txl.int64(),), "float32"),
        num_splits: txl.Tensor((txl.int64(),), "int32"),
        attn_sink: txl.Tensor((txl.int64(),), "float32"),
        stride_lse_b: "int32",
        stride_lse_s_q: "int32",
        stride_o_b: "int32",
        stride_o_s_q: "int32",
        stride_o_h_q: "int32",
        stride_lse_accum_split: "int32",
        stride_lse_accum_s_q: "int32",
        stride_o_accum_split: "int32",
        stride_o_accum_s_q: "int32",
        stride_o_accum_h_q: "int32",
        b: "int32",
        s_q: "int32",
        h_q: "int32",
        d_v: "int32",
        num_sm_parts: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(b * s_q, 1, (h_q + 7) // 8),
                block=8 * 32,
                programmatic_stream_serialization=use_pdl,
            ),
            backend_config=backend_config,
        )

        if use_pdl:
            # Read before griddepcontrol.wait: written only by the host (TIRx-harness tools/docs/megaverify/checker-design.md §3.17).
            mk.launch_available(R(num_splits[0:b + 1]))
        launcher = mk.link()
        smem = txl.smem_pool()
        lse_scales = smem.alloc((8, max_splits), "float32")

        # combine.cu:18-43. One warp per head, eight heads per CTA.
        batch_s_q_idx, _, h_block_idx = (
            txl.cuda.block_idx("x"),
            txl.cuda.block_idx("y"),
            txl.cuda.block_idx("z"),
        )
        thread_idx = txl.thread_id()
        warp_idx = txl.local_scalar("int32", init=thread_idx // 32)
        lane_idx = txl.local_scalar("int32", init=thread_idx % 32)
        batch_idx = txl.local_scalar("int32", init=batch_s_q_idx // s_q)
        query_idx = txl.local_scalar("int32", init=batch_s_q_idx - batch_idx * s_q)
        h_block_base = txl.local_scalar("int32", init=h_block_idx * 8)
        head_idx = txl.local_scalar("int32", init=h_block_base + warp_idx)
        num_valid_heads = txl.local_scalar("int32", init=txl.min(8, h_q - h_block_base))
        with txl.if_(warp_idx >= num_valid_heads), txl.then_():
            txl.return_(txl.int32(0))

        start_split = txl.local_scalar("int32")
        txl.ptx.ld.global_.nc.s32(start_split, num_splits.ptr_to([batch_idx]))
        end_split = txl.local_scalar("int32")
        txl.ptx.ld.global_.nc.s32(end_split, num_splits.ptr_to([batch_idx + 1]))
        my_num_splits = txl.local_scalar("int32", init=end_split - start_split)
        with txl.if_(my_num_splits == 1), txl.then_():
            txl.return_(txl.int32(0))

        txl.cuda.trap_when_assert_failed(my_num_splits <= max_splits)

        # combine.cu:45-54. Preserve the source base views.
        g_lse_accum_offset = txl.local_scalar(
            "int32",
            init=(
                start_split * stride_lse_accum_split
                + query_idx * stride_lse_accum_s_q
                + h_block_base
            ),
        )
        g_lse_offset = txl.local_scalar(
            "int32", init=batch_idx * stride_lse_b + query_idx * stride_lse_s_q + h_block_base
        )
        g_lse_accum = txl.decl_tensor(
            (max_splits * stride_lse_accum_split + 8,),
            "float32",
            data=lse_accum.ptr_to([g_lse_accum_offset]),
            scope="global",
        )
        g_lse = txl.decl_tensor((8,), "float32", data=lse.ptr_to([g_lse_offset]), scope="global")

        # combine.cu:58-69. PDL wait follows both early returns.
        if use_pdl:
            txl.ptx.griddepcontrol.wait()
        oaccum_offset = txl.local_scalar(
            "int32",
            init=(
                start_split * stride_o_accum_split
                + query_idx * stride_o_accum_s_q
                + head_idx * stride_o_accum_h_q
            ),
        )
        oaccum_ptr = txl.decl_tensor(
            (num_sm_parts * stride_o_accum_split + D_V,),
            "float32",
            data=o_accum.ptr_to([oaccum_offset]),
            scope="global",
        )
        with mk.task("combine", head_idx):
            # This lane's pieces: its splits' LSE cells and O slices (R), its output slices and the warp's LSE
            # cell (W, lane 0). Shared by the warp and kept to the end (read after its last synchronization): its
            # weight row (W) and its sink (R).
            lse_cells = tuple(
                R(lse_accum[g_lse_accum_offset + (i * 32 + lane_idx) * stride_lse_accum_split + warp_idx:
                            g_lse_accum_offset + (i * 32 + lane_idx) * stride_lse_accum_split + warp_idx
                            + txl.if_then_else(i * 32 + lane_idx < my_num_splits, 1, 0)])
                for i in range((max_splits + 31) // 32))
            o_slices = mk.permission.each((max_splits, D_V // 128), lambda split, i: R(o_accum[
                oaccum_offset + split * stride_o_accum_split + lane_idx * 4 + i * 128:
                oaccum_offset + split * stride_o_accum_split + lane_idx * 4 + i * 128
                + txl.if_then_else(split < my_num_splits, 4, 0)]))
            out_row = batch_idx * stride_o_b + query_idx * stride_o_s_q + head_idx * stride_o_h_q
            lane_inputs = lse_cells + (o_slices,)
            lane_outputs = tuple(W(out[out_row + lane_idx * 4 + i * 128:out_row + lane_idx * 4 + i * 128 + 4])
                                 for i in range(D_V // 128)) + (
                W(lse[g_lse_offset + warp_idx:g_lse_offset + warp_idx + txl.if_then_else(lane_idx == 0, 1, 0)]),)
            mk.take(launcher, lane_idx, owns=lane_inputs + lane_outputs)
            mk.take(launcher, 32, owns=(W(lse_scales[warp_idx, 0:max_splits]),)
                    + ((R(attn_sink[head_idx:head_idx + 1]),) if have_attn_sink else ()))
            datas = txl.alloc_local((D_V // (32 * 4), 4), "float32")
            data_words = datas.view("uint32")
            with txl.unroll(D_V // (32 * 4)) as elem_i:
                txl.ptx.ld.global_.v4.u32(
                    data_words[elem_i, 0],
                    data_words[elem_i, 1],
                    data_words[elem_i, 2],
                    data_words[elem_i, 3],
                    oaccum_ptr.view("uint32").ptr_to([lane_idx * 4 + elem_i * 128]),
                )

            # combine.cu:71-119. Gather LSE, reduce, and normalize.
            lse_fragments = (max_splits + 31) // 32
            local_lse = txl.alloc_local((lse_fragments,), "float32")
            with txl.unroll(lse_fragments) as lse_i:
                split_idx = txl.local_scalar("int32", init=lse_i * 32 + lane_idx)
                txl.ptx.mov.b32(local_lse[lse_i], txl.float32(-float("inf")))
                with txl.if_(split_idx < my_num_splits), txl.then_():
                    txl.ptx.ld.global_.f32(
                        local_lse[lse_i],
                        g_lse_accum.ptr_to([split_idx * stride_lse_accum_split + warp_idx]),
                    )
            max_lse = txl.alloc_local((1,), "float32")
            txl.assign(max_lse[0], txl.float32(-float("inf")))
            with txl.unroll(lse_fragments) as lse_i:
                txl.assign(max_lse[0], txl.max(max_lse[0], local_lse[lse_i]))
            with txl.unroll(5) as reduce_i:
                xor_offset = txl.local_scalar("int32", init=16 >> reduce_i)
                peer_max_lse = txl.local_scalar("float32")
                txl.ptx.shfl_sync.bfly.b32(
                    peer_max_lse,
                    max_lse[0],
                    txl.cast(xor_offset, "uint32"),
                    txl.uint32(0x1F),
                    txl.uint32(0xFFFFFFFF),
                )
                txl.assign(max_lse[0], txl.max(max_lse[0], peer_max_lse))
            txl.assign(
                max_lse[0],
                txl.if_then_else(
                    max_lse[0] == txl.float32(-float("inf")), txl.float32(0.0), max_lse[0]
                ),
            )
            sum_lse = txl.alloc_local((1,), "float32")
            lse_exp = txl.alloc_local((1,), "float32")
            txl.assign(sum_lse[0], txl.float32(0.0))
            with txl.unroll(lse_fragments) as lse_i:
                txl.ptx.ex2.approx.ftz.f32(lse_exp[0], local_lse[lse_i] - max_lse[0])
                txl.assign(sum_lse[0], sum_lse[0] + lse_exp[0])
            with txl.unroll(5) as reduce_i:
                xor_offset = txl.local_scalar("int32", init=16 >> reduce_i)
                peer_sum_lse = txl.local_scalar("float32")
                txl.ptx.shfl_sync.bfly.b32(
                    peer_sum_lse,
                    sum_lse[0],
                    txl.cast(xor_offset, "uint32"),
                    txl.uint32(0x1F),
                    txl.uint32(0xFFFFFFFF),
                )
                txl.assign(sum_lse[0], sum_lse[0] + peer_sum_lse)
            global_lse = txl.alloc_local((1,), "float32")
            txl.assign(
                global_lse[0],
                txl.if_then_else(
                    txl.Or(sum_lse[0] == 0.0, sum_lse[0] == txl.float32(-float("inf"))),
                    txl.float32(float("inf")),
                    txl.log2(sum_lse[0]) + max_lse[0],
                ),
            )
            with txl.if_(lane_idx == 0), txl.then_():
                txl.ptx.st.global_.f32(g_lse.ptr_to([warp_idx]), global_lse[0] / txl.float32(LOG_2_E))

            if have_attn_sink:
                sink = txl.local_scalar("float32")
                txl.ptx.ld.global_.nc.f32(sink, attn_sink.ptr_to([head_idx]))
                with txl.if_(global_lse[0] != txl.float32(float("inf"))):
                    with txl.then_():
                        sink_lse_exp = txl.alloc_local((1,), "float32")
                        txl.ptx.ex2.approx.ftz.f32(sink_lse_exp[0], sink * LOG_2_E - global_lse[0])
                        txl.assign(global_lse[0], global_lse[0] + txl.log2(1.0 + sink_lse_exp[0]))
                    with txl.else_():
                        txl.assign(
                            global_lse[0],
                            txl.if_then_else(
                                sink == txl.float32(-float("inf")),
                                txl.float32(float("inf")),
                                sink * LOG_2_E,
                            ),
                        )
            lse_scale_value = txl.alloc_local((1,), "float32")
            with txl.unroll(lse_fragments) as lse_i:
                split_idx = txl.local_scalar("int32", init=lse_i * 32 + lane_idx)
                txl.ptx.ex2.approx.ftz.f32(lse_scale_value[0], local_lse[lse_i] - global_lse[0])
                txl.ptx.st.shared.f32(lse_scales.ptr_to([warp_idx, split_idx]), lse_scale_value[0])
            txl.cuda.warp_sync()

            # combine.cu:123-160. Keep the serial traversal and next-split prefetch.
            result = txl.alloc_local((D_V // (32 * 4), 4), "float32")
            with txl.unroll(D_V // (32 * 4)) as elem_i:
                with txl.unroll(4) as vec_i:
                    txl.ptx.mov.b32(result[elem_i, vec_i], txl.float32(0.0))
            lse_scale = txl.alloc_local((1,), "float32")
            with txl.serial(my_num_splits, unroll=False) as split_idx:
                txl.ptx.ld.shared.f32(lse_scale[0], lse_scales.ptr_to([warp_idx, split_idx]))
                with txl.unroll(D_V // (32 * 4)) as elem_i:
                    with txl.unroll(4) as vec_i:
                        txl.ptx.fma.rn.f32(
                            result[elem_i, vec_i],
                            lse_scale[0],
                            datas[elem_i, vec_i],
                            result[elem_i, vec_i],
                        )
                    with txl.if_(split_idx != my_num_splits - 1), txl.then_():
                        txl.ptx.ld.global_.v4.u32(
                            data_words[elem_i, 0],
                            data_words[elem_i, 1],
                            data_words[elem_i, 2],
                            data_words[elem_i, 3],
                            oaccum_ptr.view("uint32").ptr_to(
                                [(split_idx + 1) * stride_o_accum_split + lane_idx * 4 + elem_i * 128]
                            ),
                        )

            out_offset = txl.local_scalar(
                "int32",
                init=batch_idx * stride_o_b + query_idx * stride_o_s_q + head_idx * stride_o_h_q,
            )
            o_ptr = txl.decl_tensor((D_V,), "bfloat16", data=out.ptr_to([out_offset]), scope="global")
            with txl.unroll(D_V // (32 * 4)) as elem_i:
                data_converted = txl.alloc_local((4,), "uint16")
                txl.ptx.cvt.rn.bf16.f32(data_converted[0], result[elem_i, 0])
                txl.ptx.cvt.rn.bf16.f32(data_converted[1], result[elem_i, 1])
                txl.ptx.cvt.rn.bf16.f32(data_converted[2], result[elem_i, 2])
                txl.ptx.cvt.rn.bf16.f32(data_converted[3], result[elem_i, 3])
                txl.ptx.st.global_.u64(
                    o_ptr.view("uint64").ptr_to([(lane_idx * 4 + elem_i * 128) // 4]),
                    data_converted.view("uint64")[0],
                )
            mk.give(launcher, lane_idx, owns=lane_inputs + lane_outputs)

    return sparse_decode_head64_combine


@cache_backend_config(maxsize=64)
def _specialized_main_kernel(
    model_type: ModelType, presence, use_pdl: bool = False, *, backend_config=None
):
    return make_main_kernel(
        model_type, presence, use_pdl, backend_config=backend_config
    ).func.with_attr("global_symbol", KERNEL_META["name"])


@cache_backend_config(maxsize=20)
def _specialized_combine_kernel(
    max_splits: int, have_attn_sink: bool, use_pdl: bool = False, *, backend_config=None
):
    return make_combine_kernel(
        max_splits, have_attn_sink, use_pdl, backend_config=backend_config
    ).func.with_attr("global_symbol", "sparse_flashmla_decode_head64_combine")


def get_kernel(*, backend_config=None, **kwargs: Any):
    cfg = _cfg(**kwargs)
    if not torch.cuda.is_available():
        raise SkipTest("CUDA is required for sparse FlashMLA decode")
    shape = _kernel_shape_params(cfg, kwargs.get("device", "cuda"))
    use_pdl = cfg.b == 2
    return [
        _specialized_main_kernel(
            cfg.normalized_model_type, _main_presence_mask(cfg), use_pdl, backend_config=backend_config
        ),
        _specialized_combine_kernel(shape["max_splits"], cfg.have_attn_sink, use_pdl,
                                    backend_config=backend_config),
    ]
