# This file is a TIRx port of code from FlashMLA
# (https://github.com/deepseek-ai/FlashMLA @ 9241ae3e), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashMLA sparse prefill head64 phase 1 decomposed into Tasks; see records/flashmla_sparse_prefill_head64_phase1/plan.md."""

import math
from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashmla.sparse_prefill_head64_phase1 import (
    BAR_WG0_SYNC,
    BAR_WG0_WARP02,
    BF16_BYTES,
    B_H,
    B_TOPK,
    CP_ASYNC_CG_16B,
    D_V,
    ID_PV,
    ID_QK,
    KERNEL_META,
    KV_TMA_CACHE_HINT,
    LD_INDICES_V8,
    LN_2,
    LOG_2_E,
    MAX_INIT_VAL,
    MMA_WS_F16,
    NUM_BUFS,
    Q_ROPE_DIM,
    Q_TMA_CACHE_HINT,
    TCGEN_COMMIT,
    TCGEN_CP_128X256,
    TMA_G2S_4D_CACHE,
    TMA_GATHER4_2D_CACHE,
    TMA_S2G_2D,
    TMEM_LD_32,
    TMEM_LD_64,
    TMEM_ST_32,
    WG1_NUM_WARPS,
    WG1_ROWS_PER_WARP,
    _add_smem_desc_offset,
    _cfg,
    _ring_mod3,
    _ring_phase_parity,
    pack_valid_mask8,
)

R, W = mk.permission.R, mk.permission.W


def make_kernel(
    s_q,
    s_kv,
    topk,
    d_qk,
    h_q,
    stride_kv_s_kv,
    stride_indices_s_q,
    have_attn_sink,
    have_topk_length,
    sm_scale_div_log2,
    *,
    backend_config=None,
):
    """Trace the kernel for one specialization.

    Every ``txl.constexpr`` / ``txl.meta_var`` of the original is a plain Python
    constant here — the host language is the macro system (design doc §1).
    """
    # orig:469-477.
    max_k_blocks = topk // B_TOPK
    have_rope = d_qk == 576
    # orig:531. The one trace-time axis this kernel has that FA4 does not: for
    # exactly one of the eight repo configs the MMA chains re-encode their
    # descriptors *inside* the k-loop; the other seven hoist to kernel scope.
    # Both arms are reachable and both are ported (NOTES §3).
    local_mma_desc = d_qk > D_V and s_kv == 8192

    def ring_mod3(value):
        """orig:277-287. `max_k_blocks` is 8, so only the nibble path traces."""
        return _ring_mod3(value, max_k_blocks)

    def ring_phase_parity(value):
        """orig:290-302. Same."""
        return _ring_phase_parity(value, max_k_blocks)

    def prepare_host(params):
        q = params["q"]
        kv = params["kv"]
        out = params["out"]

        def encode(data, rank, *shape):
            descriptor = txl.stack_alloca("tensormap", 1)
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled", descriptor, "bfloat16", rank, data, *shape
            )
            return descriptor

        kv_part1 = encode(
            txl.handle_add_byte_offset(kv.data, D_V // 2 * BF16_BYTES),
            2,
            D_V // 2,
            s_kv,
            stride_kv_s_kv * BF16_BYTES,
            64,
            1,
            1,
            1,
            0,
            3,
            3,
            0,
        )
        kv_part0 = encode(
            kv.data, 2, D_V // 2, s_kv, stride_kv_s_kv * BF16_BYTES, 64, 1, 1, 1, 0, 3, 3, 0
        )
        out_part1 = encode(out.data, 2, D_V, s_q * h_q, D_V * BF16_BYTES, 64, B_H, 1, 1, 0, 3, 3, 0)
        out_part0 = encode(out.data, 2, D_V, s_q * h_q, D_V * BF16_BYTES, 64, B_H, 1, 1, 0, 3, 3, 0)
        q_nope = encode(
            q.data,
            4,
            64,
            h_q,
            d_qk // 64,
            s_q,
            d_qk * BF16_BYTES,
            64 * BF16_BYTES,
            h_q * d_qk * BF16_BYTES,
            64,
            B_H,
            D_V // 64,
            1,
            1,
            1,
            1,
            1,
            0,
            3,
            3,
            0,
        )
        q_rope = None
        if have_rope:
            q_rope = encode(
                q.data,
                4,
                32,
                h_q,
                d_qk // 32,
                s_q,
                d_qk * BF16_BYTES,
                32 * BF16_BYTES,
                h_q * d_qk * BF16_BYTES,
                32,
                B_H,
                Q_ROPE_DIM // 32,
                1,
                1,
                1,
                1,
                1,
                0,
                2,
                3,
                0,
            )
        return kv_part1, kv_part0, out_part1, out_part0, q_nope, q_rope

    @txl.kernel()
    def sparse_flashmla_prefill_head64_phase1_kernel(
        q: txl.Tensor((s_q, h_q, d_qk), "bfloat16"),
        kv: txl.Tensor((s_kv * stride_kv_s_kv,), "bfloat16"),
        indices: txl.Tensor((s_q * stride_indices_s_q,), "int32"),
        attn_sink: txl.Tensor((h_q,), "float32"),
        topk_length: txl.Tensor((s_q,), "int32"),
        out: txl.Tensor((s_q, h_q, D_V), "bfloat16"),
        max_logits: txl.Tensor((s_q, h_q), "float32"),
        lse: txl.Tensor((s_q, h_q), "float32"),
    ):
        host = prepare_host(
            {
                "q": q,
                "kv": kv,
                "indices": indices,
                "attn_sink": attn_sink,
                "topk_length": topk_length,
                "out": out,
                "max_logits": max_logits,
                "lse": lse,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=s_q, block=12 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        (
            kv_part1_tensormap,
            kv_part0_tensormap,
            out_part1_tensormap,
            out_part0_tensormap,
            q_nope_tensormap,
            q_rope_tensormap,
        ) = host
        # ---- CTA coordinates — orig:463-468 ------------------------------
        # The original's own spelling. The entry already declares the
        # cta->warp->thread chain; `warpgroup_id`/`warp_id_in_wg` derive from
        # the warp-uniform `warp_id_in_cta` broadcast (which is also what feeds
        # the role dispatch), and `thread_id_in_wg` correctly does not
        # broadcast because it indexes per thread. `warp_idx = warpgroup_idx *
        # 4 + warp_idx_in_wg` (orig:468) folds back to the entry's own warp id,
        # so the port reads that rather than rebuilding it.
        warp_idx = txl.warp_id()
        lane_idx = txl.lane_id()
        idx_in_warpgroup = txl.cuda.thread_in_warpgroup()
        s_q_idx = txl.cta_id()
        topk_len_buf = txl.local_scalar("int32", init=txl.int32(topk))
        launcher = mk.link()
        if have_topk_length:
            with mk.task("query-topk-length", s_q_idx):
                mk.take(launcher, warp_idx*32+lane_idx, owns=R(topk_length[s_q_idx:s_q_idx+1]))
                txl.ptx.ld.global_.nc.s32(topk_len_buf, topk_length.ptr_to([s_q_idx]))
        num_k_blocks_buf = txl.local_scalar("int32", init=(topk_len_buf + B_TOPK - 1) // B_TOPK)

        # ---- descriptor prefetch — orig:478-496 --------------------------
        # Six separate `if warp_idx == 0: if elect_sync():` guards, kept as six
        # rather than merged: a collective keeps the original's branch and loop
        # placement exactly.
        def prefetch(tensor_map):
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    txl.ptx.prefetch.tensormap(txl.address_of(tensor_map))

        if have_rope:
            prefetch(q_rope_tensormap)
        prefetch(q_nope_tensormap)
        prefetch(out_part0_tensormap)
        prefetch(out_part1_tensormap)
        prefetch(kv_part0_tensormap)
        prefetch(kv_part1_tensormap)

        # ---- shared memory — orig:498-571 --------------------------------
        # Use the arena directly for the three union aliases and their explicit
        # high-water marks; swizzled allocations still go through smem.alloc.
        smem = txl.smem_pool()
        pool = smem.pool

        u_base = pool.offset
        k_rope = smem.alloc((B_TOPK, Q_ROPE_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM).buf
        k_nope = smem.alloc((NUM_BUFS, B_TOPK, D_V), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        u_end = pool.offset
        # q_nope aliases the last k_nope stage: Q moves to TMEM before that
        # stage is used.
        pool.move_base_to(u_end - B_H * D_V * BF16_BYTES)
        q_nope = smem.alloc((B_H, D_V), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        # o_smem aliases the front of the region: O is only written in the
        # epilogue.
        pool.move_base_to(u_base)
        o_smem = smem.alloc((B_H, D_V), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        pool.move_base_to(u_end)

        p_exchange_buf = pool.alloc((4, 32 * (B_TOPK // 2)), "float32")
        s_q_rope_base = pool.offset
        q_rope = smem.alloc((B_H, Q_ROPE_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM).buf
        q_rope_end = pool.offset
        # s_smem_gemm aliases q_rope: Q RoPE moves to TMEM before the first S
        # tile is stored.
        pool.move_base_to(s_q_rope_base)
        s_smem_gemm = smem.alloc((B_H, B_TOPK), "bfloat16", align=1024)
        pool.move_base_to(q_rope_end)

        # ---- hoisted matrix descriptors — orig:531-551 -------------------
        # `pv_b_lo`/`pv_b_hi` and `pv_a_lo`/`pv_a_hi` are byte-identical
        # encodes, DELIBERATELY duplicated so each chain owns its own register
        # pair. A port that CSEs them changes register pressure, so both are
        # reproduced (NOTES §3).
        if not local_mma_desc:
            if have_rope:
                qk_rope_desc = txl.SmemDescriptor()
                qk_rope_desc.init(k_rope.ptr_to([0, 0]), ldo=0, sdo=32, swizzle=2)
            pv_b_lo_desc = txl.SmemDescriptor()
            pv_b_lo_desc.init(k_nope.ptr_to([0, 0, 0]), ldo=512, sdo=64, swizzle=3)
            pv_b_hi_desc = txl.SmemDescriptor()
            pv_b_hi_desc.init(k_nope.ptr_to([0, 0, 0]), ldo=512, sdo=64, swizzle=3)
            qk_nope_desc = txl.SmemDescriptor()
            qk_nope_desc.init(k_nope.ptr_to([0, 0, 0]), ldo=1024, sdo=64, swizzle=3)
        if have_rope:
            q_rope_cp_desc = txl.local_scalar("uint64")
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(q_rope_cp_desc), txl.reinterpret(txl.uint64(0), ty=txl.handle().ty), 1, 32, 2
            )
        if not local_mma_desc:
            pv_a_lo_desc = txl.SmemDescriptor()
            pv_a_lo_desc.init(s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0)
            pv_a_hi_desc = txl.SmemDescriptor()
            pv_a_hi_desc.init(s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0)

        is_k_valid = pool.alloc((NUM_BUFS, B_TOPK // 8), "int8")
        bar_prologue_q_nope = txl.TMABar(pool, 1)
        bar_prologue_q_rope = txl.TMABar(pool, 1)
        bar_prologue_utccp_nope = txl.TCGen05Bar(pool, 1)
        bar_prologue_utccp_rope = txl.TCGen05Bar(pool, 1)
        bar_qk_nope_done = txl.TCGen05Bar(pool, NUM_BUFS)
        bar_qk_rope_done = txl.TCGen05Bar(pool, 1)
        bar_sv_done = txl.TCGen05Bar(pool, NUM_BUFS)
        bar_kv_nope_ready_part0 = txl.TMABar(pool, NUM_BUFS)
        bar_kv_nope_ready_part1 = txl.TMABar(pool, NUM_BUFS)
        bar_kv_rope_ready = txl.MBarrier(pool, 1)
        bar_p_free = txl.MBarrier(pool, 1)
        bar_so_ready = txl.MBarrier(pool, 1)
        bar_k_valid_ready = txl.MBarrier(pool, NUM_BUFS)
        bar_k_valid_free = txl.MBarrier(pool, NUM_BUFS)
        tmem_start_addr = pool.alloc((1,), "uint32", align=4)
        rowwise_max_buf = pool.alloc((128,), "float32")
        rowwise_li_buf = pool.alloc((128,), "float32")
        mk_pool_end=pool.offset
        pool.move_base_to(u_base+B_TOPK*Q_ROPE_DIM*BF16_BYTES)
        k_nope_phys=pool.alloc((NUM_BUFS*B_TOPK*D_V,), "bfloat16")
        pool.move_base_to(u_base)
        o_phys=pool.alloc((B_H*D_V,), "bfloat16")
        pool.move_base_to(mk_pool_end)
        smem.commit()

        # orig:573-575. h_kv is fixed to 1, so the row pointer is
        # params.indices + s_q_idx * params.stride_indices_s_q.
        g_indices_base = s_q_idx * stride_indices_s_q

        # ---- TMEM — fixed physical column map ----------------------------
        o_tmem_col = 0
        q_nope_tmem_col = 256
        q_rope_tmem_col = 384
        tmem_p_col = 400
        mma_p_accumulate = txl.local_scalar("uint32", init=txl.uint32(0))
        mma_o_accumulate = txl.local_scalar("uint32", init=txl.uint32(0))

        # Existing barrier rings carry the source's real payload generations.
        qn_full = mk.link(mk.contracts.Mbarrier, bar_prologue_q_nope)
        qr_full = mk.link(mk.contracts.Mbarrier, bar_prologue_q_rope)
        qn_copied = mk.link(mk.contracts.Mbarrier, bar_prologue_utccp_nope)
        qr_copied = mk.link(mk.contracts.Mbarrier, bar_prologue_utccp_rope)
        p_full = mk.link(mk.contracts.Mbarrier, bar_qk_nope_done)
        kr_empty = mk.link(mk.contracts.Mbarrier, bar_qk_rope_done)
        pv_done = mk.link(mk.contracts.Mbarrier, bar_sv_done)
        kn_full = (mk.link(mk.contracts.Mbarrier, bar_kv_nope_ready_part0),
                   mk.link(mk.contracts.Mbarrier, bar_kv_nope_ready_part1))
        kr_full = mk.link(mk.contracts.Mbarrier, bar_kv_rope_ready)
        p_empty = mk.link(mk.contracts.Mbarrier, bar_p_free)
        so_full = mk.link(mk.contracts.Mbarrier, bar_so_ready)
        valid_full = mk.link(mk.contracts.Mbarrier, bar_k_valid_ready)
        valid_empty = mk.link(mk.contracts.Mbarrier, bar_k_valid_free)

        def tm(col, width, own=W, warp=None):
            if warp is None:
                return tuple(own((tmem_start_addr,r,r+32,col,col+width)) for r in range(0,128,32))
            return (own((tmem_start_addr,warp*32,(warp+1)*32,col,col+width)),)

        def k_stage(buf, present=True):
            return W(k_nope_phys[buf*B_TOPK*D_V:buf*B_TOPK*D_V+txl.if_then_else(present,B_TOPK*D_V,0)])
        def stage_half(buf, part):
            lo=buf*B_TOPK*D_V+part*(B_TOPK*D_V//2)
            return W(k_nope_phys[lo:lo+B_TOPK*D_V//2])
        def gathered_rows(buf, part, wg1_warp, keep=True):
            # One loader warp's gather4 boxes of a stage half: 4 rows x 64 columns per row group and column atom
            # (the four loader warps' boxes tile the half). Empty where `keep` is false (marker-only).
            pieces=()
            for row_group in range(WG1_ROWS_PER_WARP):
                for col_atom in range((D_V // 2) // 64):
                    lo=buf*B_TOPK*D_V+(part*(D_V//2)+col_atom*64)*B_TOPK+(wg1_warp*4+row_group*16)*64
                    pieces+=(W(k_nope_phys[lo:lo+txl.if_then_else(keep,4*64,0)]),)
            return pieces
        def skips(kk, wg1_warp):
            """Loader warp wg1_warp skips block kk's copies (should_skip_tma, marker-only from the immutable indices):
            its 16 rows are all invalid, on a block after the first NUM_BUFS. A block past the last is not loaded."""
            block=txl.max(txl.min(kk,num_k_blocks_buf-1),0)
            rows=[indices[g_indices_base+block*B_TOPK+wg1_warp*4+i*16+j] for i in range(4) for j in range(4)]
            lo=rows[0]
            hi=rows[0]
            for row in rows[1:]:
                lo=txl.min(lo,row)
                hi=txl.max(hi,row)
            lo=txl.min(lo,s_kv)
            hi=txl.max(hi,-1)
            return ((lo==s_kv)|(hi==-1))&(kk>=NUM_BUFS)&(kk<num_k_blocks_buf)
        def loaded_rows(buf, kk, parts=(0,1), keep=True):
            # A stage's rows the loader warps copy for block kk: a skipping warp's rows stay with the MMA warp, which
            # read them last (its own earlier wait ordered it after their last copy).
            pieces=()
            for part in parts:
                for wg1_warp in range(WG1_NUM_WARPS):
                    pieces+=gathered_rows(buf,part,wg1_warp,keep=keep&txl.Not(skips(kk,wg1_warp)))
            return pieces
        def staging_over_stage_zero(buf, k):
            # The output staging (o_smem) covers K RoPE and the front of stage 0: stage 0's last use, k with no
            # later load of stage 0, goes to the softmax warps.
            last=(buf==0)&(k+NUM_BUFS>=num_k_blocks_buf)
            return W(k_nope_phys[0:txl.if_then_else(last,B_H*D_V-B_TOPK*Q_ROPE_DIM,0)])
        def s_fragment():
            start=idx_in_warpgroup//64*2048+idx_in_warpgroup%64*8
            return tuple(W(s_smem_gemm.view(B_H*B_TOPK)[start+i*512:start+i*512+8]) for i in range(4))

        def p_exchange_fragment(warp):
            return tuple(W(p_exchange_buf[warp,i*128+lane_idx*4:i*128+lane_idx*4+4]) for i in range(8))

        def out_rows():
            # A thread's eight swizzled 8-element chunks of each (c, k) staging block XOR within one 64-element row:
            # together they are that whole row.
            for ec in range(2):
                for ek in range(2):
                    yield ec*16384+idx_in_warpgroup//64*8192+ek*4096+idx_in_warpgroup%64*64

        def output_alias_fragment(lo,hi,active):
            pieces=()
            for i in out_rows():
                start=txl.min(txl.max(i,lo),hi)
                end=txl.min(txl.max(i+64,lo),hi)
                end=txl.if_then_else(active,end,start)
                pieces+=(W(o_phys[start:end]),)
            return pieces

        def final_rope_fragment(k):
            if not have_rope:
                return ()
            return output_alias_fragment(0,4096,k==num_k_blocks_buf-1)

        def valid_read(stage):
            off=txl.if_then_else(warp_idx>=2,4,0)
            return R(is_k_valid[stage,off:off+4])

        def qr_source():
            return R((q_rope_tensormap,(0,32),(0,B_H),(D_V//32,d_qk//32),(s_q_idx,s_q_idx+1)))

        def qn_source():
            return R((q_nope_tensormap,(0,64),(0,B_H),(0,D_V//64),(s_q_idx,s_q_idx+1)))

        # Initial empties exclude the Q/K stage-two alias until Q copy completes.
        for stage in range(NUM_BUFS):
            mk.give(pv_done,stage-NUM_BUFS,at=(stage,1),owns=W(k_nope_phys[stage*B_TOPK*D_V:stage*B_TOPK*D_V+txl.if_then_else((stage<2)&(num_k_blocks_buf>stage),B_TOPK*D_V,0)]),completion="init")
            mk.give(valid_empty,stage-NUM_BUFS,at=(stage,1),owns=W(is_k_valid[stage,0:8]),completion="init")
        mk.give(p_empty,-1,at=(0,1),owns=tm(tmem_p_col,64),completion="init")
        if have_rope:
            mk.give(kr_empty,-1,at=(0,1),owns=W(k_rope[0:txl.if_then_else(num_k_blocks_buf>0,B_TOPK,0),0:Q_ROPE_DIM]),completion="init")

        # ---- shared closures ---------------------------------------------

        def tmem_load(dst, tmem_col, width):
            """orig:66-68."""
            chain = TMEM_LD_32 if width == 32 else TMEM_LD_64
            txl.ptx[chain](*(dst[i] for i in range(width)), tmem_col)

        def tmem_store(src, tmem_col, width=32):
            """orig:71-73."""
            assert width == 32
            txl.ptx[TMEM_ST_32](tmem_col, *(src[i] for i in range(width)))

        def replace_smem_desc_addr(desc, smem_ptr):
            """orig:83-90. Splice a shared address into an encoded descriptor."""
            start_addr = txl.cast(
                txl.bitwise_and(
                    txl.shift_right(txl.cuda.cvta_generic_to_shared(smem_ptr), txl.uint32(4)),
                    txl.uint32(0x3FFF),
                ),
                "uint64",
            )
            return txl.bitwise_or(txl.bitwise_and(desc, txl.bitwise_not(txl.uint64(0x3FFF))), start_addr)

        def mul_f32x2(values, idx, multiplier):
            """orig:93-100, the `@txl.inline mul_f32x2`, as a kernel-local closure.

            A packed f32x2 operand is ONE 64-bit value, not a two-element float
            window (GDN port notes §3.2).
            """
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            txl.ptx.mov.b64(packed, values[idx], values[idx + 1])
            txl.ptx.mov.b64(rhs, multiplier, multiplier)
            txl.ptx.mul.rz.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(values[idx], values[idx + 1], packed)

        def commit(bar, stage):
            """The matrix engine's arrive on a one-way barrier."""
            txl.ptx[TCGEN_COMMIT](txl.cuda.cvta_generic_to_shared(bar.ptr_to([stage])))

        def wg0_pair_sync():
            """orig:679/739. The 64-thread named barrier pairing warps {0,2} and
            {1,3} — the cross-warp P exchange's rendezvous. No FA4 analogue: it
            exists because the `.ws` M=64 gemm writes two batched 64x64
            lane-half partials that must be summed across the warp pair."""
            txl.ptx.bar.sync(txl.uint32(BAR_WG0_WARP02 + txl.bitwise_and(warp_idx, txl.int32(1))), 64)

        def iket_range(name):
            token = txl.alloc_local([1], "uint32")
            txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        # ---- prologue: warp 0 — orig:597-665 ------------------------------
        # Not a role: warp 0 is a sub-range of the softmax role's warps and a
        # role owns a contiguous *disjoint* range. The original spells this on
        # the raw warp id too.
        with txl.if_(warp_idx == 0), txl.then_():
            prologue_token = iket_range("h64-q-load")
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                bar_prologue_q_nope.init(1)
                bar_prologue_q_rope.init(1)
                txl.ptx.fence.mbarrier_init.release.cluster()

                with mk.task("query-tma", s_q_idx):
                    mk.take(launcher,0,owns=(qn_source(),W(q_nope[0:B_H,0:D_V])))
                    if have_rope:
                        mk.take(launcher,1,owns=(qr_source(),W(q_rope[0:B_H,0:Q_ROPE_DIM])))
                    if have_rope:
                        txl.ptx[TMA_G2S_4D_CACHE](
                            q_rope.ptr_to([0, 0]),
                            txl.address_of(q_rope_tensormap),
                            txl.int32(0),
                            txl.int32(0),
                            txl.int32(D_V // 32),
                            txl.cast(s_q_idx, "int32"),
                            txl.cuda.cvta_generic_to_shared(bar_prologue_q_rope.ptr_to([0])),
                            txl.uint64(Q_TMA_CACHE_HINT),
                        )

                    txl.ptx[TMA_G2S_4D_CACHE](
                        q_nope.ptr_to([0, 0]),
                        txl.address_of(q_nope_tensormap),
                        txl.int32(0),
                        txl.int32(0),
                        txl.int32(0),
                        txl.cast(s_q_idx, "int32"),
                        txl.cuda.cvta_generic_to_shared(bar_prologue_q_nope.ptr_to([0])),
                        txl.uint64(Q_TMA_CACHE_HINT),
                    )
                    mk.give(qn_full,0,at=(0,0),owns=W(q_nope[0:B_H,0:D_V]),completion="target")
                    if have_rope:
                        mk.give(qr_full,0,at=(0,0),owns=W(q_rope[0:B_H,0:Q_ROPE_DIM]),completion="target")
                bar_prologue_utccp_rope.init(1)
                bar_prologue_utccp_nope.init(1)
                # The five NUM_BUFS rings are initialized by hand under one
                # shared leader predicate rather than through five `bar.init()`
                # calls; transcribed as written (orig:634-651).
                with txl.if_(bar_qk_nope_done.leader), txl.then_():
                    for init_stage in range(NUM_BUFS):
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_qk_nope_done.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_sv_done.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_kv_nope_ready_part0.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_kv_nope_ready_part1.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_k_valid_ready.ptr_to([init_stage]), txl.uint32(B_TOPK // 8)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_k_valid_free.ptr_to([init_stage]), txl.uint32(128)
                        )
                bar_p_free.init(128)
                bar_so_ready.init(128)
                bar_qk_rope_done.init(1)
                bar_kv_rope_ready.init(64)
                txl.ptx.fence.mbarrier_init.release.cluster()

            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_start_addr[0]), txl.uint32(512)
            )
            allocated_tmem_start = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(allocated_tmem_start, tmem_start_addr.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(allocated_tmem_start == txl.uint32(0))
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.cuda.iket.range_end(prologue_token[0])

        txl.cuda.cta_sync()

        # ==================================================================
        # Role bodies. Defined as closures so the five `with role:` blocks
        # below stay *back to back* with nothing at CTA scope between them —
        # adjacency is what lets txl.specialize fold them into one else-if
        # chain.
        # ==================================================================

        def softmax_and_epilogue():
            """warps 0-3 — orig:669-1007."""
            # orig:670-673. Scale/exp warpgroup state.
            mi = txl.local_scalar("float32", init=txl.float32(MAX_INIT_VAL))
            li = txl.local_scalar("float32", init=txl.float32(0.0))
            real_mi = txl.local_scalar("float32", init=txl.float32(-float("inf")))

            # orig:675-872. Scale/exp loop: P TMEM read/mask/reduce, row max,
            # S generation, S shared store, conditional O rescale.
            with txl.serial(num_k_blocks_buf, unroll=False) as k:
                with mk.task("softmax", 0):
                    softmax_token = iket_range("h64-softmax-tile")
                    exchange=p_exchange_fragment(warp_idx)
                    peer_index=txl.bitwise_xor(idx_in_warpgroup,64)
                    peer_max=W(rowwise_max_buf[peer_index:peer_index+1])
                    own_max=W(rowwise_max_buf[idx_in_warpgroup:idx_in_warpgroup+1])
                    mk.take(launcher,k,owns=exchange+(peer_max,))
                    # The warp pair's exchanges are barriers inside the softmax Task (records/flashmla_sparse_prefill_head64_phase1/plan.md).
                    txl.ptx.bar.sync(txl.cast(BAR_WG0_WARP02+(warp_idx&1), "uint32"), txl.uint32(64))
                    cur_buf = txl.local_scalar("int32", init=ring_mod3(k))
                    cur_phase = txl.local_scalar("int32", init=ring_phase_parity(k))
                    qk_wait_token = iket_range("h64-qk-wait")
                    initial_s=tuple(W(s_smem_gemm.view(B_H*B_TOPK)[
                        idx_in_warpgroup//64*2048+idx_in_warpgroup%64*8+i*512:
                        idx_in_warpgroup//64*2048+idx_in_warpgroup%64*8+i*512+txl.if_then_else(k==0,8,0)]) for i in range(4))
                    mk.take(p_full,k,at=(cur_buf,cur_phase),owns=tm(tmem_p_col,64,warp=warp_idx)+initial_s+final_rope_fragment(k))
                    txl.cuda.iket.range_end(qk_wait_token[0])
                    mk.take(valid_full,k,at=(cur_buf,cur_phase),owns=valid_read(cur_buf))
                    txl.ptx.tcgen05.fence__after_thread_sync()

                    # orig:688-762, CUDA common_subroutine.h:75-134
                    # retrieve_mask_and_reduce_p.
                    p = txl.alloc_local((B_TOPK // 2,), "float32")
                    p_peer = txl.alloc_local((B_TOPK // 2,), "float32")
                    with txl.if_(warp_idx < 2):
                        with txl.then_():
                            tmem_load(p, txl.uint32(tmem_p_col), B_TOPK // 2)
                            tmem_load(
                                p_peer,
                                txl.cuda.get_tmem_addr(txl.uint32(tmem_p_col), 0, B_TOPK // 2),
                                B_TOPK // 2,
                            )
                        with txl.else_():
                            tmem_load(p_peer, txl.uint32(tmem_p_col), B_TOPK // 2)
                            tmem_load(
                                p,
                                txl.cuda.get_tmem_addr(txl.uint32(tmem_p_col), 0, B_TOPK // 2),
                                B_TOPK // 2,
                            )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_empty,k,at=(0,k&1),owns=tm(tmem_p_col,64,warp=warp_idx))

                    valid_word_offset = txl.local_scalar(
                        "int32", init=txl.if_then_else(warp_idx >= 2, (B_TOPK // 2) // 32, 0)
                    )
                    is_k_valid_u32 = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.u32(
                        is_k_valid_u32, is_k_valid.view("uint32").ptr_to([cur_buf, valid_word_offset])
                    )
                    for p_i in range(B_TOPK // 2):
                        invalid_p_predicate = txl.bitwise_and(
                            txl.shift_right(is_k_valid_u32, txl.uint32(p_i)), txl.uint32(1)
                        ) == txl.uint32(0)
                        txl.ptx.mov.b32(
                            p[p_i],
                            txl.cuda.uint_as_float(
                                txl.if_then_else(
                                    invalid_p_predicate,
                                    txl.uint32(0xFF800000),
                                    txl.cuda.float_as_uint(p[p_i]),
                                )
                            ),
                        )

                    for exchange_i in range((B_TOPK // 2) // 4):
                        # An UNANNOTATED assignment in the original (orig:729), which
                        # is a declared one-element local, not a `txl.let` -- the
                        # call-site census caught this as 16 missing `alignas(64)
                        # int` declarations.
                        exchange_offset = txl.local_scalar(
                            "int32", init=exchange_i * 32 * 4 + lane_idx * 4
                        )
                        p_peer_offset = exchange_i * 4
                        p_peer_u32 = p_peer.view("uint32")
                        txl.ptx.st.shared.v4.u32(
                            p_exchange_buf.ptr_to([txl.bitwise_xor(warp_idx, 2), exchange_offset]),
                            p_peer_u32[p_peer_offset],
                            p_peer_u32[p_peer_offset + 1],
                            p_peer_u32[p_peer_offset + 2],
                            p_peer_u32[p_peer_offset + 3],
                        )
                    txl.ptx.bar.sync(txl.cast(BAR_WG0_WARP02+(warp_idx&1), "uint32"), txl.uint32(64))
                    p_add_pair0 = txl.local_scalar("uint64")
                    p_add_pair1 = txl.local_scalar("uint64")
                    for exchange_i in range((B_TOPK // 2) // 4):
                        # orig:743, unannotated again -- see the note above.
                        exchange_offset = txl.local_scalar(
                            "int32", init=exchange_i * 32 * 4 + lane_idx * 4
                        )
                        p_exchange_tmp = txl.alloc_local((4,), "float32")
                        p_exchange_tmp_u32 = p_exchange_tmp.view("uint32")
                        txl.ptx.ld.shared.v4.u32(
                            p_exchange_tmp_u32[0],
                            p_exchange_tmp_u32[1],
                            p_exchange_tmp_u32[2],
                            p_exchange_tmp_u32[3],
                            p_exchange_buf.ptr_to([warp_idx, exchange_offset]),
                        )
                        p_pair0 = txl.cuda.make_float2(p[exchange_i * 4], p[exchange_i * 4 + 1])
                        peer_pair0 = txl.cuda.make_float2(p_exchange_tmp[0], p_exchange_tmp[1])
                        txl.ptx.add.rn.f32x2(p_add_pair0, p_pair0, peer_pair0)
                        txl.ptx.mov.b32(p[exchange_i * 4], txl.cuda.float2_x(p_add_pair0))
                        txl.ptx.mov.b32(p[exchange_i * 4 + 1], txl.cuda.float2_y(p_add_pair0))
                        p_pair1 = txl.cuda.make_float2(p[exchange_i * 4 + 2], p[exchange_i * 4 + 3])
                        peer_pair1 = txl.cuda.make_float2(p_exchange_tmp[2], p_exchange_tmp[3])
                        txl.ptx.add.rn.f32x2(p_add_pair1, p_pair1, peer_pair1)
                        txl.ptx.mov.b32(p[exchange_i * 4 + 2], txl.cuda.float2_x(p_add_pair1))
                        txl.ptx.mov.b32(p[exchange_i * 4 + 3], txl.cuda.float2_y(p_add_pair1))

                    mk.give(valid_empty,k,at=(cur_buf,cur_phase),owns=valid_read(cur_buf))

                    cur_pi_max = txl.local_scalar("float32", init=txl.float32(-float("inf")))
                    for p_i in range(B_TOPK // 2):
                        txl.assign(cur_pi_max, txl.max(cur_pi_max, p[p_i]))
                    txl.assign(cur_pi_max, cur_pi_max * sm_scale_div_log2)
                    txl.ptx.st.shared.f32(rowwise_max_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
                    txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
                    peer_pi_max = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(
                        peer_pi_max, rowwise_max_buf.ptr_to([txl.bitwise_xor(idx_in_warpgroup, 64)])
                    )
                    txl.assign(cur_pi_max, txl.max(cur_pi_max, peer_pi_max))
                    txl.assign(real_mi, txl.max(real_mi, cur_pi_max))
                    # G3: the warp collective lands in a local *before* the guard
                    # that reads it, which is where the original's typed
                    # declaration puts it too (orig:776-778).
                    should_scale_o = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        should_scale_o, cur_pi_max - mi > txl.float32(6.0), txl.uint32(0xFFFFFFFF)
                    )
                    new_max = txl.local_scalar("float32")
                    scale_for_old = txl.local_scalar("float32")
                    with txl.if_(should_scale_o == txl.uint32(0)):
                        with txl.then_():
                            txl.assign(scale_for_old, txl.float32(1.0))
                            txl.assign(new_max, mi)
                        with txl.else_():
                            txl.assign(new_max, txl.max(cur_pi_max, mi))
                            txl.ptx.ex2.approx.ftz.f32(scale_for_old, mi - new_max)
                    txl.assign(mi, new_max)

                    # Each warpgroup thread owns B_TOPK/2 consecutive bf16 values.
                    s_frag = txl.alloc_local((B_TOPK // 2,), "bfloat16")
                    s_pack = s_frag.view("uint32")
                    cur_sum_pair = txl.local_scalar(
                        "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                    )
                    neg_new_max_pair = txl.cuda.make_float2(-new_max, -new_max)
                    scale_pair = txl.cuda.make_float2(sm_scale_div_log2, sm_scale_div_log2)
                    fma_pair = txl.local_scalar("uint64")
                    for s_i in range((B_TOPK // 2) // 2):
                        p_pair = txl.cuda.make_float2(p[s_i * 2], p[s_i * 2 + 1])
                        txl.ptx.fma.rn.f32x2(fma_pair, p_pair, scale_pair, neg_new_max_pair)
                        s_x = txl.local_scalar("float32")
                        s_y = txl.local_scalar("float32")
                        txl.ptx.ex2.approx.ftz.f32(s_x, txl.cuda.float2_x(fma_pair))
                        txl.ptx.ex2.approx.ftz.f32(s_y, txl.cuda.float2_y(fma_pair))
                        s_pair = txl.cuda.make_float2(s_x, s_y)
                        txl.ptx.add.rn.f32x2(cur_sum_pair, cur_sum_pair, s_pair)
                        txl.ptx.mov.b32(s_pack[s_i], txl.cuda.float22bfloat162_rn(s_x, s_y))
                    cur_sum = txl.cuda.float2_x(cur_sum_pair) + txl.cuda.float2_y(cur_sum_pair)
                    li_tmp = txl.local_scalar("float32")
                    txl.ptx.fma.rn.f32(li_tmp, li, scale_for_old, cur_sum)
                    txl.assign(li, li_tmp)

                    with txl.if_(k > 0), txl.then_():
                        prev_buf = txl.local_scalar("int32", init=ring_mod3(k - 1))
                        prev_phase = txl.local_scalar("int32", init=ring_phase_parity(k - 1))
                        pv_wait_token = iket_range("h64-pv-wait")
                        mk.take(pv_done,k-1,at=(prev_buf,prev_phase),owns=s_fragment()+tm(o_tmem_col,256,warp=warp_idx)+(staging_over_stage_zero(prev_buf,k-1),))
                        txl.cuda.iket.range_end(pv_wait_token[0])

                    with txl.if_(k == 0), txl.then_():
                        mk.take(launcher,k,owns=tm(o_tmem_col,256,warp=warp_idx))

                    # On the first iteration s_smem_gemm aliases q_rope, which was
                    # read by an async TCGEN05 copy. On later iterations it is the
                    # completed SxV MMA stage. Order either async read before the
                    # generic S write below.
                    txl.ptx.fence.proxy.async_.shared__cta()

                    # orig:831-845 S store (vectorized by the reg copy path).
                    s_base = idx_in_warpgroup // 64 * 2048 + idx_in_warpgroup % 64 * 8
                    s_words = s_frag.view("uint32")
                    for s_store_i in range(4):
                        s_ptr = txl.ptr_byte_offset(s_smem_gemm.ptr_to([0, 0]), (s_base + s_store_i * 512) * BF16_BYTES, ty=txl.Ptr("bfloat16", (s_smem_gemm.ptr_to([0, 0])).ty.scope))
                        s_word = s_store_i * 4
                        txl.ptx.st.shared.v4.u32(
                            s_ptr,
                            s_words[s_word],
                            s_words[s_word + 1],
                            s_words[s_word + 2],
                            s_words[s_word + 3],
                        )
                    with txl.if_((k > 0) & (should_scale_o != txl.uint32(0))), txl.then_():
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        # CUDA common_subroutine.h:147-168 rescale_O.
                        o_rescale = txl.alloc_local((32,), "float32")
                        for chunk_idx in range((D_V // 2) // 32):
                            tmem_load(
                                o_rescale,
                                txl.cuda.get_tmem_addr(txl.uint32(o_tmem_col), 0, chunk_idx * 32),
                                32,
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            for scale_i in range(32 // 2):
                                mul_f32x2(o_rescale, scale_i * 2, scale_for_old)
                            tmem_store(
                                o_rescale, txl.cuda.get_tmem_addr(txl.uint32(o_tmem_col), 0, chunk_idx * 32)
                            )
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()

                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(so_full,k,at=(0,k&1),owns=s_fragment()+tm(o_tmem_col,256,warp=warp_idx))
                    mk.give(launcher,k,owns=exchange+(peer_max,)+final_rope_fragment(k))
                    txl.cuda.iket.range_end(softmax_token[0])

            # orig:874-1007. Epilogue scalar exchange, O TMEM readback, output
            # scaling/bf16 staging, and the two elected-warp O TMA stores.
            epilogue_token = iket_range("h64-output")
            with mk.task("softmax", 0):
                li_cell=W(rowwise_li_buf[idx_in_warpgroup:idx_in_warpgroup+1])
                mk.take(launcher,s_q_idx,owns=li_cell)

                with txl.if_(real_mi == txl.float32(-float("inf"))), txl.then_():
                    txl.assign(li, txl.float32(0.0))
                    txl.assign(mi, txl.float32(-float("inf")))

                txl.ptx.st.shared.f32(rowwise_li_buf.ptr_to([idx_in_warpgroup]), li)
                txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
                peer_cell=W(rowwise_li_buf[txl.bitwise_xor(idx_in_warpgroup,64):txl.bitwise_xor(idx_in_warpgroup,64)+1])
                peer_li = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(
                    peer_li, rowwise_li_buf.ptr_to([txl.bitwise_xor(idx_in_warpgroup, 64)])
                )
                txl.assign(li, li + peer_li)

                with txl.if_(idx_in_warpgroup < B_H), txl.then_():
                    scalars=(W(max_logits[s_q_idx,idx_in_warpgroup:idx_in_warpgroup+1]),
                             W(lse[s_q_idx,idx_in_warpgroup:idx_in_warpgroup+1]))
                    mk.take(launcher,s_q_idx,owns=scalars)
                    cur_lse = txl.local_scalar("float32")
                    cur_lse_log = txl.log(li)
                    txl.ptx.fma.rn.f32(cur_lse, mi, txl.float32(LN_2), cur_lse_log)
                    txl.assign(
                        cur_lse,
                        txl.if_then_else(
                            cur_lse == txl.float32(-float("inf")), txl.float32(float("inf")), cur_lse
                        ),
                    )
                    logits_offset = s_q_idx * h_q + idx_in_warpgroup
                    txl.ptx.st.global_.f32(
                        max_logits.ptr_to([logits_offset // h_q, logits_offset % h_q]),
                        real_mi * txl.float32(LN_2),
                    )
                    txl.ptx.st.global_.f32(
                        lse.ptr_to([logits_offset // h_q, logits_offset % h_q]), cur_lse
                    )

                    mk.give(launcher,s_q_idx,owns=scalars)

                last_k = txl.local_scalar("int32", init=txl.int32(num_k_blocks_buf - 1))
                last_buf = txl.local_scalar("int32", init=ring_mod3(last_k))
                last_phase = txl.local_scalar("int32", init=ring_phase_parity(last_k))
                if have_topk_length or topk == 0:
                    with txl.if_(num_k_blocks_buf > 0):
                        with txl.then_():
                            mk.take(pv_done,last_k,at=(last_buf,last_phase),owns=tm(o_tmem_col,256,warp=warp_idx)+s_fragment()+(staging_over_stage_zero(last_buf,last_k),))
                            mk.give(launcher,last_k,owns=s_fragment())
                        with txl.else_():
                            mk.take(qn_copied,0,at=(0,0),owns=tm(q_nope_tmem_col,128,R,warp=warp_idx))
                            mk.give(launcher,0,owns=tm(q_nope_tmem_col,128,R,warp=warp_idx))
                else:
                    mk.take(pv_done,last_k,at=(last_buf,last_phase),owns=tm(o_tmem_col,256,warp=warp_idx)+s_fragment()+(staging_over_stage_zero(last_buf,last_k),))
                    mk.give(launcher,last_k,owns=s_fragment())
                txl.ptx.tcgen05.fence__after_thread_sync()
                # bar_sv_done makes the final TCGEN05 read complete; cross back
                # from the async proxy before o_smem aliases and overwrites its K
                # stage.
                txl.ptx.fence.proxy.async_.shared__cta()

                mk.take(launcher,s_q_idx,owns=output_alias_fragment(0,
                    txl.if_then_else(num_k_blocks_buf>0,4096,B_H*D_V),True))
                if not have_rope:
                    # The unused RoPE arena has no earlier writer in D_QK512.
                    pass
                if have_attn_sink:
                    sink=R(attn_sink[idx_in_warpgroup%B_H:idx_in_warpgroup%B_H+1])
                    mk.take(launcher,warp_idx*32+lane_idx,owns=sink)
                    attn_sink_val = txl.local_scalar("float32")
                    txl.ptx.ld.global_.nc.f32(attn_sink_val, attn_sink.ptr_to([idx_in_warpgroup % B_H]))
                    attn_sink_log2 = attn_sink_val * LOG_2_E
                    # attn_sink is never written: the share stays to the Task's exit. Two warps read each value, and
                    # the instance holds one share of it (C4), so neither returns it.
                else:
                    attn_sink_log2 = txl.float32(-float("inf"))
                sink_exp = txl.local_scalar("float32")
                txl.ptx.ex2.approx.ftz.f32(sink_exp, attn_sink_log2 - mi)
                output_scale = txl.local_scalar(
                    "float32", init=txl.cuda.fdividef(txl.float32(1.0), li + sink_exp)
                )

                o_epi = txl.alloc_local((64,), "float32")
                o_epi_bf16 = txl.alloc_local((64,), "bfloat16")
                # G3 again, and this one is the FA4 §6.5 shape exactly.  The ballot
                # has to execute once for the whole warp, so it is held in a
                # register; left as an expression it would be re-issued at each of
                # the two guards below.
                have_valid_indices = txl.local_scalar("uint32")
                txl.ptx.vote_sync.any.pred(
                    have_valid_indices, txl.Not(li == txl.float32(0.0)), txl.uint32(0xFFFFFFFF)
                )
                with txl.if_(have_valid_indices == txl.uint32(0)), txl.then_():
                    for o_zero_i in range(64):
                        txl.ptx.mov.b32(o_epi[o_zero_i], txl.float32(0.0))
                    txl.assign(output_scale, txl.float32(1.0))
                for epi_c in range(2):
                    for epi_k in range((D_V // 4) // 64):
                        with txl.if_(have_valid_indices != txl.uint32(0)), txl.then_():
                            # orig:927-935, CUDA phase1.cuh:314-317 TMEM O load/fence.
                            tmem_load(
                                o_epi,
                                txl.cuda.get_tmem_addr(txl.uint32(o_tmem_col), 0, epi_c * 128 + epi_k * 64),
                                64,
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                        for scale_i in range(64 // 2):
                            mul_f32x2(o_epi, scale_i * 2, output_scale)
                        o_epi_words = o_epi_bf16.view("uint32")
                        for cast_i in range(64 // 2):
                            txl.ptx.cvt.rn.bf16x2.f32(
                                o_epi_words[cast_i], o_epi[cast_i * 2 + 1], o_epi[cast_i * 2]
                            )
                        for o_store_i in range(8):
                            s_off = (
                                (epi_k // 2 + epi_c) % 2 * 16384
                                + idx_in_warpgroup // 64 * 8192
                                + epi_k % 2 * 4096
                                + idx_in_warpgroup % 64 * 64
                                + txl.bitwise_xor(
                                    o_store_i * 8,
                                    txl.shift_left(
                                        txl.bitwise_and(
                                            (epi_k // 2 + epi_c) % 2 * 256
                                            + idx_in_warpgroup // 64 * 128
                                            + epi_k % 2 * 64
                                            + idx_in_warpgroup % 64,
                                            7,
                                        ),
                                        3,
                                    ),
                                )
                            )
                            s_ptr = txl.ptr_byte_offset(o_smem.ptr_to([0, 0]), s_off * BF16_BYTES, ty=txl.Ptr("bfloat16", (o_smem.ptr_to([0, 0])).ty.scope))
                            o_word = o_store_i * 4
                            txl.ptx.st.shared.v4.u32(
                                s_ptr,
                                o_epi_words[o_word],
                                o_epi_words[o_word + 1],
                                o_epi_words[o_word + 2],
                                o_epi_words[o_word + 3],
                            )
                        if epi_c == 1 and epi_k == (D_V // 4) // 64 - 1:
                            # Port: every lane's last Tensor Memory loads before the deallocation (records/flashmla_sparse_prefill_head64_phase1/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
                        with txl.if_(warp_idx == 0), txl.then_():
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                destination=W((out_part0_tensormap,(epi_c*256+epi_k*64,epi_c*256+epi_k*64+64),(s_q_idx*B_H,(s_q_idx+1)*B_H)))
                                mk.take(launcher,epi_c*2+epi_k,owns=destination)
                                # orig:976-988, CUDA phase1.cuh:335-342 first half.
                                txl.ptx[TMA_S2G_2D](
                                    txl.address_of(out_part0_tensormap),
                                    txl.cast(epi_c * 256 + epi_k * 64, "int32"),
                                    txl.cast(s_q_idx * B_H, "int32"),
                                    txl.ptr_byte_offset(o_smem.ptr_to([0, 0]), (epi_c * 256 + epi_k * 64) * B_H * BF16_BYTES, ty=txl.Ptr("bfloat16", (o_smem.ptr_to([0, 0])).ty.scope)),
                                )
                                txl.ptx.cp.async_.bulk.commit_group()
                        with txl.if_(warp_idx == 1), txl.then_():
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                destination=W((out_part1_tensormap,(epi_c*256+epi_k*64+128,epi_c*256+epi_k*64+192),(s_q_idx*B_H,(s_q_idx+1)*B_H)))
                                mk.take(launcher,epi_c*2+epi_k,owns=destination)
                                # orig:991-1003, CUDA phase1.cuh:343-350 second half.
                                txl.ptx[TMA_S2G_2D](
                                    txl.address_of(out_part1_tensormap),
                                    txl.cast(epi_c * 256 + epi_k * 64 + 128, "int32"),
                                    txl.cast(s_q_idx * B_H, "int32"),
                                    txl.ptr_byte_offset(o_smem.ptr_to([0, 0]), (epi_c * 256 + epi_k * 64 + 128) * B_H * BF16_BYTES, ty=txl.Ptr("bfloat16", (o_smem.ptr_to([0, 0])).ty.scope)),
                                )
                                txl.ptx.cp.async_.bulk.commit_group()
                for store_warp, tensormap, half in ((0, out_part0_tensormap, 0), (1, out_part1_tensormap, 128)):
                    with txl.if_(warp_idx == store_warp), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            # Port: the output stores complete before the output returns to the launch (records/flashmla_sparse_prefill_head64_phase1/plan.md).
                            txl.ptx.cp.async_.bulk.wait_group(0)
                            for epi_c in range(2):
                                for epi_k in range((D_V // 4) // 64):
                                    column = epi_c*256+epi_k*64+half
                                    mk.give(launcher,epi_c*2+epi_k,owns=W((tensormap,(column,column+64),(s_q_idx*B_H,(s_q_idx+1)*B_H))))
                mk.give(launcher,s_q_idx,owns=(peer_cell,)+tm(o_tmem_col,txl.if_then_else(num_k_blocks_buf>0,256,0),warp=warp_idx))
            with txl.if_(warp_idx == 0), txl.then_():
                txl.ptx.tcgen05.fence__after_thread_sync()
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(txl.uint32(0), txl.uint32(512))
            txl.cuda.iket.range_end(epilogue_token[0])

        def kv_nope_producer():
            """warps 4-7 — orig:1009-1110. KV NoPE `tile::gather4` producer."""
            kv_nope_token = iket_range("h64-kv-nope-load")
            wg1_warp_idx = warp_idx - 4
            # This warp's 16 interleaved NoPE rows: split the 64-row dim into
            # (stripe, warp, row) and pick this warp, merging stripe x row.
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                with txl.serial(num_k_blocks_buf, unroll=False) as k:
                    with mk.task("k_load", 0):
                        index_reads=tuple(R(indices[g_indices_base+k*B_TOPK+wg1_warp_idx*4+i*16:g_indices_base+k*B_TOPK+wg1_warp_idx*4+i*16+4]) for i in range(4))
                        mk.take(launcher,k*384+warp_idx*32+lane_idx,owns=index_reads)
                        selected_idx = txl.alloc_local((WG1_ROWS_PER_WARP, 4), "int32")
                        max_indices = txl.local_scalar("int32", init=txl.int32(-1))
                        min_indices = txl.local_scalar("int32", init=txl.int32(s_kv))
                        # This warp's 16 indices from the (local_row, warp, j) split.
                        selected_words = selected_idx.view(16).view("uint32")
                        for selected_load_i in range(4):
                            selected_word = selected_load_i * 4
                            txl.ptx.ld.global_.nc.v4.u32(
                                selected_words[selected_word],
                                selected_words[selected_word + 1],
                                selected_words[selected_word + 2],
                                selected_words[selected_word + 3],
                                indices.ptr_to(
                                    [
                                        g_indices_base
                                        + k * B_TOPK
                                        + wg1_warp_idx * 4
                                        + selected_load_i * 16
                                    ]
                                ),
                            )
                        for local_row in range(WG1_ROWS_PER_WARP):
                            for j in range(4):
                                idx = selected_idx[local_row, j]
                                txl.assign(max_indices, txl.max(max_indices, idx))
                                txl.assign(min_indices, txl.min(min_indices, idx))

                        is_all_rows_invalid = (min_indices == s_kv) | (max_indices == -1)
                        should_skip_tma = is_all_rows_invalid & (k >= NUM_BUFS)

                        with txl.if_(k == 2), txl.then_():
                            mk.take(qn_copied,0,at=(0,0),owns=W(q_nope[0:B_H,0:D_V]))

                        cur_buf = txl.local_scalar("int32", init=ring_mod3(k))
                        cur_phase = txl.local_scalar("int32", init=ring_phase_parity(k))
                        mk.take(pv_done,k-NUM_BUFS,at=(cur_buf,cur_phase^1),owns=loaded_rows(cur_buf,k,keep=k!=2))
                        source=()
                        for rr in range(4):
                            for jj in range(4):
                                row=selected_idx[rr,jj]
                                begin=txl.min(txl.max(row,0),s_kv)
                                end=txl.min(txl.max(row+1,0),s_kv)
                                source+=(R((kv_part0_tensormap,(0,256),(begin,end))),
                                         R((kv_part1_tensormap,(0,256),(begin,end))))
                        mk.take(launcher,k*384+warp_idx*32+lane_idx,owns=source)
                        # Port (records/flashmla_sparse_prefill_head64_phase1/plan.md): the stage's arm, which the source's MMA thread made before its wait, by the
                        # first loader warp before its copies; the MMA only waits (a give and its take belong to
                        # different Tile occurrences).
                        with txl.if_(wg1_warp_idx == 0), txl.then_():
                            for arm_part in range(2):
                                mk.give(kn_full[arm_part],k,at=(cur_buf,cur_phase),owns=(),completion="target",
                                        tx=B_TOPK * (D_V // 2) * BF16_BYTES)

                        with txl.if_(txl.Not(should_skip_tma)):
                            with txl.then_():
                                for row_group in range(WG1_ROWS_PER_WARP):
                                    for col_atom in range((D_V // 2) // 64):
                                        dst_part0_offset = (
                                            cur_buf * B_TOPK * D_V
                                            + col_atom * 64 * B_TOPK
                                            + (wg1_warp_idx * 4 + row_group * 16) * 64
                                        ) * BF16_BYTES
                                        txl.ptx[TMA_GATHER4_2D_CACHE](
                                            txl.ptr_byte_offset(k_nope.ptr_to([0, 0, 0]), dst_part0_offset, ty=txl.Ptr("bfloat16", (k_nope.ptr_to([0, 0, 0])).ty.scope)),
                                            txl.address_of(kv_part0_tensormap),
                                            txl.cast(col_atom * 64, "int32"),
                                            selected_idx[row_group, 0],
                                            selected_idx[row_group, 1],
                                            selected_idx[row_group, 2],
                                            selected_idx[row_group, 3],
                                            txl.cuda.cvta_generic_to_shared(
                                                bar_kv_nope_ready_part0.ptr_to([cur_buf])
                                            ),
                                            txl.uint64(KV_TMA_CACHE_HINT),
                                        )
                                for row_group in range(WG1_ROWS_PER_WARP):
                                    for col_atom in range((D_V // 2) // 64):
                                        dst_part1_offset = (
                                            cur_buf * B_TOPK * D_V
                                            + (D_V // 2 + col_atom * 64) * B_TOPK
                                            + (wg1_warp_idx * 4 + row_group * 16) * 64
                                        ) * BF16_BYTES
                                        txl.ptx[TMA_GATHER4_2D_CACHE](
                                            txl.ptr_byte_offset(k_nope.ptr_to([0, 0, 0]), dst_part1_offset, ty=txl.Ptr("bfloat16", (k_nope.ptr_to([0, 0, 0])).ty.scope)),
                                            txl.address_of(kv_part1_tensormap),
                                            txl.cast(col_atom * 64, "int32"),
                                            selected_idx[row_group, 0],
                                            selected_idx[row_group, 1],
                                            selected_idx[row_group, 2],
                                            selected_idx[row_group, 3],
                                            txl.cuda.cvta_generic_to_shared(
                                                bar_kv_nope_ready_part1.ptr_to([cur_buf])
                                            ),
                                            txl.uint64(KV_TMA_CACHE_HINT),
                                        )
                            with txl.else_():
                                # orig:1103, unannotated: a declared uint local, and
                                # the original re-casts it at both use sites.
                                tx_bytes = txl.local_scalar(
                                    "uint32",
                                    init=txl.uint32(WG1_ROWS_PER_WARP * 4 * (D_V // 2) * BF16_BYTES),
                                )
                                txl.ptx.mbarrier.complete_tx.relaxed.cluster.shared__cluster.b64(
                                    bar_kv_nope_ready_part0.ptr_to([cur_buf]), txl.uint32(tx_bytes)
                                )
                                txl.ptx.mbarrier.complete_tx.relaxed.cluster.shared__cluster.b64(
                                    bar_kv_nope_ready_part1.ptr_to([cur_buf]), txl.uint32(tx_bytes)
                                )
                        mk.give(kn_full[0],k,at=(cur_buf,cur_phase),owns=gathered_rows(cur_buf,0,wg1_warp_idx,keep=txl.Not(should_skip_tma)),completion="target")
                        mk.give(kn_full[1],k,at=(cur_buf,cur_phase),owns=gathered_rows(cur_buf,1,wg1_warp_idx,keep=txl.Not(should_skip_tma)),completion="target")
            txl.cuda.iket.range_end(kv_nope_token[0])

        def mma_issuer():
            """warp 8 — orig:1115-1464. All four `tcgen05.mma.ws` chains.

            The chains are hand-written closures, not `txl.idioms.mma_chain`:
            the ring stage reaches the MMA as a *runtime* 16-byte descriptor
            offset (`+ cur_buf * 32768`), which is the stage-in-offset model
            design-cluster ruling (a) put outside the chain helper's scope.
            """
            mma_token = iket_range("h64-qk-pv-issue")
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                if have_rope:
                    # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                    # belong to different Tile occurrences).
                    with mk.task("copy-q-rope_arrive", s_q_idx):
                        mk.give(qr_full,0,at=(0,0),owns=(),completion="target",tx=B_H*(d_qk-D_V)*BF16_BYTES)
                    with mk.task("copy-q-rope", s_q_idx):
                        mk.take(launcher,0,owns=tm(q_rope_tmem_col,16))
                        mk.take(qr_full,0,at=(0,0),owns=W(q_rope[0:B_H,0:Q_ROPE_DIM]))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        for q_rope_flat in range(2):
                            q_rope_src = txl.ptr_byte_offset(q_rope.ptr_to([0, 0]), q_rope_flat % 2 * 2 * 16, ty=txl.Ptr("bfloat16", (q_rope.ptr_to([0, 0])).ty.scope))
                            txl.ptx[TCGEN_CP_128X256](
                                txl.cast(q_rope_tmem_col + q_rope_flat % 2 * 8, "uint32"),
                                replace_smem_desc_addr(q_rope_cp_desc, q_rope_src),
                            )
                        mk.give(qr_copied,0,at=(0,0),owns=(W(q_rope[0:B_H,0:Q_ROPE_DIM]),)+tm(q_rope_tmem_col,16),completion="tcgen05")

                # The Q NoPE copy is a Tile of its own, as the Q RoPE copy: its takers are the MMA's loop, the
                # softmax and the K loader (a give and its take belong to different Tiles).
                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                # belong to different Tile occurrences).
                with mk.task("copy-q-nope_arrive", s_q_idx):
                    mk.give(qn_full,0,at=(0,0),owns=(),completion="target",tx=B_H*D_V*BF16_BYTES)
                with mk.task("copy-q-nope", s_q_idx):
                    mk.take(launcher,0,owns=tm(q_nope_tmem_col,128))
                    mk.take(qn_full,0,at=(0,0),owns=W(q_nope[0:B_H,0:D_V]))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    q_nope_cp_desc = txl.local_scalar("uint64")
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(q_nope_cp_desc),
                        txl.reinterpret(txl.uint64(0), ty=txl.handle().ty),
                        1,
                        64,
                        3,
                    )
                    for q_nope_flat in range(16):
                        q_nope_src = txl.ptr_byte_offset(q_nope.ptr_to([0, 0]), (q_nope_flat % 4 * 1024 + q_nope_flat // 4 % 4 * 2) * 16, ty=txl.Ptr("bfloat16", (q_nope.ptr_to([0, 0])).ty.scope))
                        txl.ptx[TCGEN_CP_128X256](
                            txl.cast(
                                q_nope_tmem_col + (q_nope_flat % 4 * 32 + q_nope_flat // 4 % 4 * 8),
                                "uint32",
                            ),
                            replace_smem_desc_addr(q_nope_cp_desc, q_nope_src),
                        )
                    mk.give(qn_copied,0,at=(0,0),owns=(W(q_nope[0:B_H,0:D_V]),)+tm(q_nope_tmem_col,128),completion="tcgen05")

                if have_rope:
                    with mk.task("finish-q-rope-copy", s_q_idx):
                        carried=(W(q_rope[0:B_H,0:Q_ROPE_DIM]),)+tm(q_rope_tmem_col,16,R)
                        mk.take(qr_copied,0,at=(0,0),owns=carried)
                        mk.give(launcher,0,owns=carried)

                with txl.serial(num_k_blocks_buf + 1, unroll=False) as k:
                    with txl.if_(k < num_k_blocks_buf), txl.then_():
                        with mk.task("gather_qk_pv", 0):
                            cur_buf = txl.local_scalar("int32", init=ring_mod3(k))
                            cur_phase = txl.local_scalar("int32", init=ring_phase_parity(k))
                            mk.take(p_empty,k-1,at=(0,(k&1)^1),owns=tm(tmem_p_col,64))
                            txl.ptx.tcgen05.fence__after_thread_sync()

                            if have_rope:
                                mk.take(kr_full,k,at=(0,k&1),owns=W(k_rope[0:B_TOPK,0:Q_ROPE_DIM]))
                                # Port: the loaders' cp.async writes before the MMAs read the stage (records/flashmla_sparse_prefill_head64_phase1/plan.md).
                                txl.ptx.fence.proxy.async_.shared__cta()
                                mk.take(launcher,k,owns=tm(q_rope_tmem_col,16,R))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                # orig:1183-1231, CUDA phase1.cuh:489 QRoPE x KRoPE.
                                txl.assign(mma_p_accumulate, txl.uint32(0))
                                if local_mma_desc:
                                    qk_rope_desc_local = txl.SmemDescriptor()
                                    qk_rope_desc_local.init(
                                        k_rope.ptr_to([0, 0]), ldo=0, sdo=32, swizzle=2
                                    )
                                    _qk_rope_chain(qk_rope_desc_local)
                                else:
                                    _qk_rope_chain(qk_rope_desc)
                                # Terminal K RoPE is carried on the later QK
                                # commit to the output writers; no future loader.
                                kr_reused=W(k_rope.view(B_TOPK*Q_ROPE_DIM)[0:txl.if_then_else(k+1<num_k_blocks_buf,B_TOPK*Q_ROPE_DIM,0)])
                                mk.give(kr_empty,k,at=(0,k&1),owns=kr_reused,completion="tcgen05")
                                mk.give(launcher,k,owns=tm(q_rope_tmem_col,16,R))

                            with txl.if_(k == 0), txl.then_():
                                mk.take(qn_copied,0,at=(0,0),owns=tm(q_nope_tmem_col,128,R))
                                mk.take(launcher,0,owns=W(s_smem_gemm[0:B_H,0:B_TOPK]))
                            with txl.if_(k > 0), txl.then_():
                                mk.take(launcher,k,owns=tm(q_nope_tmem_col,128,R))

                            for kv_nope_part_idx in range(2):
                                tx_bytes = B_TOPK * (D_V // 2) * BF16_BYTES
                                mk.take(kn_full[kv_nope_part_idx],k,at=(cur_buf,cur_phase),owns=loaded_rows(cur_buf,k,parts=(kv_nope_part_idx,)))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                # orig:1245-1317, CUDA phase1.cuh:505-506 QNoPE x KNoPE.
                                clear_nope_accum = (not have_rope) and (kv_nope_part_idx == 0)
                                txl.assign(
                                    mma_p_accumulate, txl.uint32(0) if clear_nope_accum else txl.uint32(1)
                                )
                                if local_mma_desc:
                                    qk_nope_desc_local = txl.SmemDescriptor()
                                    qk_nope_desc_local.init(
                                        k_nope.ptr_to([0, 0, 0]), ldo=1024, sdo=64, swizzle=3
                                    )
                                    _qk_nope_chain(qk_nope_desc_local, cur_buf, kv_nope_part_idx)
                                else:
                                    _qk_nope_chain(qk_nope_desc, cur_buf, kv_nope_part_idx)
                            initial_s=W(s_smem_gemm.view(B_H*B_TOPK)[0:txl.if_then_else(k==0,B_H*B_TOPK,0)])
                            terminal_kr=() if not have_rope else (W(k_rope.view(B_TOPK*Q_ROPE_DIM)[0:txl.if_then_else(k+1==num_k_blocks_buf,B_TOPK*Q_ROPE_DIM,0)]),)
                            mk.give(p_full,k,at=(cur_buf,cur_phase),owns=tm(tmem_p_col,64)+(initial_s,)+terminal_kr,completion="tcgen05")
                            mk.give(launcher,k,owns=tm(q_nope_tmem_col,128,R))

                    with txl.if_(k > 0), txl.then_():
                        with mk.task("gather_qk_pv", 0):
                            cur_buf_prev = txl.local_scalar("int32", init=ring_mod3(k - 1))
                            mk.take(so_full,k-1,at=(0,(k-1)&1),owns=(W(s_smem_gemm[0:B_H,0:B_TOPK]),)+tm(o_tmem_col,256))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            # orig:1328-1457, CUDA phase1.cuh:521-523 S(i-1) x V(i-1).
                            txl.assign(mma_o_accumulate, txl.if_then_else(k == 1, txl.uint32(0), txl.uint32(1)))
                            if local_mma_desc:
                                pv_b_lo_desc_local = txl.SmemDescriptor()
                                pv_b_lo_desc_local.init(
                                    k_nope.ptr_to([0, 0, 0]), ldo=512, sdo=64, swizzle=3
                                )
                                pv_a_lo_desc_local = txl.SmemDescriptor()
                                pv_a_lo_desc_local.init(
                                    s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0
                                )
                                _pv_chain(pv_a_lo_desc_local, pv_b_lo_desc_local, cur_buf_prev, half=0)
                                pv_b_hi_desc_local = txl.SmemDescriptor()
                                pv_b_hi_desc_local.init(
                                    k_nope.ptr_to([0, 0, 0]), ldo=512, sdo=64, swizzle=3
                                )
                                pv_a_hi_desc_local = txl.SmemDescriptor()
                                pv_a_hi_desc_local.init(
                                    s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0
                                )
                                _pv_chain(pv_a_hi_desc_local, pv_b_hi_desc_local, cur_buf_prev, half=1)
                            else:
                                _pv_chain(pv_a_lo_desc, pv_b_lo_desc, cur_buf_prev, half=0)
                                _pv_chain(pv_a_hi_desc, pv_b_hi_desc, cur_buf_prev, half=1)
                            txl.assign(mma_o_accumulate, txl.uint32(1))
                            mk.give(pv_done,k-1,at=(cur_buf_prev,ring_phase_parity(k-1)),owns=(W(s_smem_gemm[0:B_H,0:B_TOPK]),)+loaded_rows(cur_buf_prev,k-1+NUM_BUFS)+tm(o_tmem_col,256),completion="tcgen05")
            txl.cuda.iket.range_end(mma_token[0])

        # --- the four MMA chains, as closures (ruling (a)) -----------------
        # Each is exactly the original's triple-nested `txl.unroll` walk with the
        # descriptor operand parameterised, so the local-encode and hoisted
        # arms of `local_mma_desc` issue *the same* instruction sequence and
        # differ only in where the descriptor was encoded.

        def _qk_rope_chain(desc):
            """orig:1190-1226."""
            for mma_mi in range(1):
                for mma_ni in range(1):
                    for mma_ki in range(2):
                        txl.ptx[MMA_WS_F16](
                            txl.cast(tmem_p_col + mma_ni * 64, "uint32"),
                            txl.cast(q_rope_tmem_col + mma_ki * 8, "uint32"),
                            _add_smem_desc_offset(desc.desc, (mma_ni * 4096 + mma_ki * 16) // 8),
                            txl.uint32(ID_QK),
                            True if mma_ki != 0 else txl.cast(mma_p_accumulate, "bool"),
                            txl.uint64(0),
                        )

        def _qk_nope_chain(desc, cur_buf_v, kv_nope_part_idx):
            """orig:1255-1317."""
            for mma_mi in range(1):
                for mma_ni in range(1):
                    for mma_ki in range(8):
                        qk_nope_offset = (
                            mma_ki // 1024 * 32768
                            + mma_ni * 32768
                            + cur_buf_v * 32768
                            + kv_nope_part_idx % 2 * 16384
                            + mma_ki % 8 // 4 * 8192
                            + mma_ki % 1024 // 8 * 64
                            + mma_ki % 4 * 16
                        ) // 8
                        txl.ptx[MMA_WS_F16](
                            txl.cast(tmem_p_col + mma_ni * 64, "uint32"),
                            txl.cast(q_nope_tmem_col + kv_nope_part_idx * 64 + mma_ki * 8, "uint32"),
                            _add_smem_desc_offset(desc.desc, qk_nope_offset),
                            txl.uint32(ID_QK),
                            True if mma_ki != 0 else txl.cast(mma_p_accumulate, "bool"),
                            txl.uint64(0),
                        )

        def _pv_chain(a_desc, b_desc, cur_buf_prev_v, half):
            """orig:1339-1401 (local arm) / orig:1403-1457 (hoisted arm).

            `half` selects the lo (0) / hi (1) 256-column output group: the hi
            chain adds 128 to the tmem column and 16384 to the B operand's byte
            offset, and is otherwise the same walk.
            """
            for mma_mi in range(1):
                for mma_ni in range(1):
                    for mma_ki in range(4):
                        txl.ptx[MMA_WS_F16](
                            txl.cast(o_tmem_col + half * 128 + mma_ni * 128, "uint32"),
                            _add_smem_desc_offset(
                                a_desc.desc,
                                (mma_ki % 4 * 1024 + mma_mi * 512 + mma_ki // 4 * 8) // 8,
                            ),
                            _add_smem_desc_offset(
                                b_desc.desc,
                                (
                                    (mma_ki * 16 + mma_ni) // 64 * 32768
                                    + cur_buf_prev_v * 32768
                                    + (mma_ki * 16 + mma_ni) % 64 * 64
                                    + half * 16384
                                )
                                // 8,
                            ),
                            txl.uint32(ID_PV),
                            True if mma_ki != 0 else txl.cast(mma_o_accumulate, "bool"),
                            txl.uint64(0),
                        )

        def valid_mask_producer():
            """warp 9 — orig:1466-1500, CUDA common_subroutine.h:14-44."""
            valid_mask_token = iket_range("h64-valid-mask")
            with txl.if_(lane_idx < B_TOPK // 8), txl.then_():
                lane_indices = txl.alloc_local((8,), "int32")
                with txl.serial(num_k_blocks_buf, unroll=False) as k:
                    with mk.task("valid-mask-block", k):
                        index_start=g_indices_base+k*B_TOPK+lane_idx*8
                        index_read=R(indices[index_start:index_start+8])
                        mk.take(launcher,k,owns=index_read)
                        abs_pos_start = k * B_TOPK
                        row_base = g_indices_base + k * B_TOPK + lane_idx * 8
                        lane_index_words = lane_indices.view("uint32")
                        txl.ptx[LD_INDICES_V8](
                            lane_index_words[0],
                            lane_index_words[1],
                            lane_index_words[2],
                            lane_index_words[3],
                            lane_index_words[4],
                            lane_index_words[5],
                            lane_index_words[6],
                            lane_index_words[7],
                            indices.ptr_to([row_base]),
                        )
                        is_ks_valid_mask = txl.local_scalar(
                            "int8",
                            init=(
                                pack_valid_mask8(
                                    lane_indices, abs_pos_start, lane_idx, topk_len_buf, s_kv
                                )
                            ),
                        )

                        cur_buf = txl.local_scalar("int32", init=ring_mod3(k))
                        cur_phase = txl.local_scalar("int32", init=ring_phase_parity(k))
                        mk.take(valid_empty,k-NUM_BUFS,at=(cur_buf,cur_phase^1),owns=W(is_k_valid[cur_buf,lane_idx:lane_idx+1]))
                        txl.ptx.st.shared.b8(
                            is_k_valid.ptr_to([cur_buf, lane_idx]),
                            txl.reinterpret(is_ks_valid_mask, ty="uint8"),
                        )
                        mk.give(valid_full,k,at=(cur_buf,cur_phase),owns=W(is_k_valid[cur_buf,lane_idx:lane_idx+1]))
                        mk.give(launcher,k,owns=index_read)
            txl.cuda.iket.range_end(valid_mask_token[0])

        def k_rope_loader():
            """warps 10-11 — orig:1502-1537. Only live when `have_rope`."""
            kv_rope_token = iket_range("h64-k-rope-load")
            if have_rope:
                thread_idx = (warp_idx - 10) * 32 + lane_idx
                group_idx = thread_idx // 8
                idx_in_group = thread_idx % 8
                with txl.serial(num_k_blocks_buf, unroll=False) as k:
                    with mk.task("load-k-rope", k):
                        index_reads=tuple(R(indices[g_indices_base+k*B_TOPK+group_idx+i*8:g_indices_base+k*B_TOPK+group_idx+i*8+1]) for i in range(8))
                        mk.take(launcher,k*384+warp_idx*32+lane_idx,owns=index_reads)
                        rope_indices = txl.alloc_local(((B_TOPK // (64 // 8)),), "int32")
                        for local_row in range(B_TOPK // (64 // 8)):
                            txl.ptx.ld.global_.nc.s32(
                                rope_indices[local_row],
                                indices.ptr_to(
                                    [g_indices_base + k * B_TOPK + group_idx + local_row * (64 // 8)]
                                ),
                            )
                        destination=tuple(W(k_rope[group_idx+i*8,idx_in_group*8:idx_in_group*8+8]) for i in range(8))
                        source=()
                        for i in range(8):
                            row=rope_indices[i]
                            start=txl.min(txl.max(row,0),s_kv-1)*stride_kv_s_kv+D_V+idx_in_group*8
                            source+=(R(kv[start:start+txl.if_then_else((row>=0)&(row<s_kv),8,0)]),)
                        mk.take(kr_empty,k-1,at=(0,(k&1)^1),owns=destination)
                        mk.take(launcher,k*384+warp_idx*32+lane_idx,owns=source)
                        for local_row in range(B_TOPK // (64 // 8)):
                            # orig:1521, unannotated: a declared one-element local.
                            index = txl.local_scalar("int32", init=rope_indices[local_row])
                            is_valid_index = (index >= 0) & (index < s_kv)
                            kv_off = index * stride_kv_s_kv + D_V + idx_in_group * 8
                            txl.ptx[CP_ASYNC_CG_16B](
                                k_rope.ptr_to([group_idx + local_row * (64 // 8), idx_in_group * 8]),
                                kv.ptr_to([kv_off]),
                                txl.int32(16),
                                txl.if_then_else(is_valid_index, txl.uint32(16), txl.uint32(0)),
                            )
                        mk.give(kr_full,k,at=(0,k&1),owns=destination,completion="cp_async")
            txl.cuda.iket.range_end(kv_rope_token[0])

        # ---- roles — orig:669-1537 ---------------------------------------
        # Five roles partitioning warps 0..11, entered back-to-back with
        # nothing at CTA scope between them so txl.specialize's chain_dispatch
        # folds them into one else-if chain. No `regs=` anywhere: the original
        # issues no `setmaxnreg` at all (scout §2), so every role leaves the
        # partition to ptxas exactly as today, and Specialize.finalize accounts
        # the unset roles at `entry_regs`.
        sp = txl.specialize(chain_dispatch=True)
        r_softmax = sp.role("softmax", warps=[0, 1, 2, 3])
        r_kv_nope = sp.role("kv_nope", warps=[4, 5, 6, 7])
        r_mma = sp.role("mma", warps=[8])
        r_valid_mask = sp.role("valid_mask", warps=[9])
        r_k_rope = sp.role("k_rope", warps=[10, 11])

        with r_softmax:
            softmax_and_epilogue()
        with r_kv_nope:
            kv_nope_producer()
        with r_mma:
            mma_issuer()
        with r_valid_mask:
            valid_mask_producer()
        with r_k_rope:
            k_rope_loader()

    return sparse_flashmla_prefill_head64_phase1_kernel


def _make_kernel_for(*, backend_config=None, **kwargs: Any):
    cfg = _cfg(**kwargs)
    stride_kv_s_kv = int(kwargs.get("stride_kv_s_kv", cfg.d_qk * cfg.h_kv))
    stride_indices_s_q = int(kwargs.get("stride_indices_s_q", cfg.topk * cfg.h_kv))
    return make_kernel(
        s_q=cfg.s_q,
        s_kv=cfg.s_kv,
        topk=cfg.topk,
        d_qk=cfg.d_qk,
        h_q=cfg.h_q,
        stride_kv_s_kv=stride_kv_s_kv,
        stride_indices_s_q=stride_indices_s_q,
        have_attn_sink=cfg.have_attn_sink,
        have_topk_length=cfg.have_topk_length,
        sm_scale_div_log2=(1.0 / math.sqrt(cfg.d_qk)) * LOG_2_E,
        backend_config=backend_config,
    )


def get_kernel(*, backend_config=None, **kwargs: Any):
    return _make_kernel_for(**kwargs, backend_config=backend_config).func.with_attr(
        "global_symbol", KERNEL_META["name"]
    )
