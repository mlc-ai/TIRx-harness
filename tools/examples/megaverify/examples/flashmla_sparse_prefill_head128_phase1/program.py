# This file is a TIRx port of code from FlashMLA
# (https://github.com/deepseek-ai/FlashMLA @ 9241ae3e), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashMLA sparse prefill head128 phase 1 decomposed into Tasks; see records/flashmla_sparse_prefill_head128_phase1/plan.md."""

import math
from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.contracts import try_wait
from tirx_kernels.ported.flashmla.sparse_prefill_head128_phase1 import (
    _KV_TMA_CACHE_HINT,
    _Q_TMA_CACHE_HINT,
    _TCGEN_CP_64X128,
    _TMA_G2S_4D_CACHE,
    _TMA_GATHER4_2D_CACHE,
    _TMA_S2G_3D,
    BAR_WG0_SYNC,
    BF16_BYTES,
    B_EPI,
    B_H,
    B_TOPK,
    D_TQ,
    D_V,
    KERNEL_META,
    LN_2,
    LOG_2_E,
    MAX_INIT_VAL,
    NUM_BUFS,
    P_TMEM_COLS,
    WG1_NUM_WARPS,
    WG1_ROWS_PER_WARP,
    WG2_ROWS_PER_PART,
    _add_smem_desc_offset,
    _cfg,
    _mma_f16,
    _recompute_smem_desc,
    _replace_smem_desc_addr,
    _tmem_load,
    _tmem_store,
    leader_mbar,
    mul_f32x2,
    pack_valid_mask8,
)

R, W = mk.permission.R, mk.permission.W
# The softmax warpgroup's join before the deallocation handshake (records/flashmla_sparse_prefill_head128_phase1/plan.md change 4); the source uses only 0.
BAR_TMEM_FIN = 1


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
    d_sq = d_qk - D_TQ
    num_sq_tiles = (d_qk - D_TQ) // 64
    num_qk_tiles = d_qk // 64
    mma_smem_desc = (
        "recompute"
        if (d_qk == 512 and s_kv == 8192)
        else "local_hoist"
        if (d_qk == 576 and s_kv != 65536)
        else "hoist"
        if ((d_qk == 512 and s_kv == 32768) or (d_qk == 576 and s_kv == 65536))
        else "encode"
    )

    # This kernel pipelines barrier generations while reusing one physical K,
    # V, and S tile.  Derive a barrier coordinate from the algorithmic tile at
    # each ownership handoff: a moving cursor would obscure the intentional
    # k/current-QK versus k-1/PV overlap and extend its lifetime across the MMA
    # body.  Keep stage and phase as separate primitives because producer roles
    # only own the stage selected for their TMA completion barrier.
    def ring_stage(tile):
        return tile % NUM_BUFS

    def ring_phase(tile):
        return (tile // NUM_BUFS) & 1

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

        kv_v_part1 = encode(
            kv.data, 2, d_qk, s_kv, stride_kv_s_kv * BF16_BYTES, 64, 1, 1, 1, 0, 3, 3, 0
        )
        kv_v_part0 = encode(
            kv.data, 2, d_qk, s_kv, stride_kv_s_kv * BF16_BYTES, 64, 1, 1, 1, 0, 3, 3, 0
        )
        kv_k_part1 = encode(
            kv.data, 2, d_qk, s_kv, stride_kv_s_kv * BF16_BYTES, 64, 1, 1, 1, 0, 3, 3, 0
        )
        kv_k_part0 = encode(
            kv.data, 2, d_qk, s_kv, stride_kv_s_kv * BF16_BYTES, 64, 1, 1, 1, 0, 3, 3, 0
        )
        out_part1 = encode(
            out.data,
            3,
            D_V,
            h_q,
            s_q,
            D_V * BF16_BYTES,
            h_q * D_V * BF16_BYTES,
            B_EPI,
            B_H // 2,
            1,
            1,
            1,
            1,
            0,
            3,
            3,
            0,
        )
        out_part0 = encode(
            out.data,
            3,
            D_V,
            h_q,
            s_q,
            D_V * BF16_BYTES,
            h_q * D_V * BF16_BYTES,
            B_EPI,
            B_H // 2,
            1,
            1,
            1,
            1,
            0,
            3,
            3,
            0,
        )
        q_tensormap = encode(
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
            B_H // 2,
            d_qk // 64,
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
        return (kv_v_part1, kv_v_part0, kv_k_part1, kv_k_part0, out_part1, out_part0, q_tensormap)

    def sparse_flashmla_prefill_head128_phase1_kernel(
        q, kv, indices, attn_sink, topk_length, out, max_logits, lse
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
            launch=txl.cuda.LaunchConfig(
                block=16 * 32, grid=2 * s_q, cluster=[2], preferred_cluster=[2]
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        (
            kv_v_part1_tensormap,
            kv_v_part0_tensormap,
            kv_k_part1_tensormap,
            kv_k_part0_tensormap,
            out_part1_tensormap,
            out_part0_tensormap,
            q_tensormap,
        ) = host
        block_idx = txl.cta_id()
        cta_idx = block_idx % 2
        s_q_idx = block_idx // 2
        warp_idx = txl.warp_id()
        lane_idx = txl.lane_id()
        idx_in_warpgroup = txl.cuda.thread_in_warpgroup()

        def iket_range(name):
            token = txl.alloc_local((1,), "uint32")
            txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        launcher = mk.link()
        reader_id = warp_idx * 32 + lane_idx
        if have_topk_length:
            topk_len = txl.local_scalar("int32")
            with mk.task("query-topk-length", s_q_idx):
                mk.take(launcher, reader_id, owns=R(topk_length[s_q_idx:s_q_idx + 1]))
                # Every thread reads the same cell: the read share stays with the task to the launch's end.
                txl.ptx.ld.global_.nc.s32(topk_len, topk_length.ptr_to([s_q_idx]))
        else:
            topk_len = txl.int32(topk)
        num_k_blocks = txl.max((topk_len + B_TOPK - 1) // B_TOPK, 1)

        def prefetch(tensor_map):
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    txl.ptx.prefetch.tensormap(txl.address_of(tensor_map))

        prefetch(q_tensormap)
        prefetch(out_part0_tensormap)
        prefetch(out_part1_tensormap)
        prefetch(kv_k_part0_tensormap)
        prefetch(kv_k_part1_tensormap)
        prefetch(kv_v_part0_tensormap)
        prefetch(kv_v_part1_tensormap)

        smem = txl.smem_pool()
        pool = smem.pool
        u_base = pool.offset
        q_full = smem.alloc((B_H // 2, d_qk), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        q_cp_desc = txl.local_scalar("uint64")
        txl.cuda.tcgen05.encode_matrix_descriptor(
            txl.address_of(q_cp_desc), txl.reinterpret(txl.uint64(0), ty=txl.handle().ty), 0, 64, 3
        )
        pool.move_base_to(u_base + (B_H // 2) * d_sq * BF16_BYTES)
        v_smem = smem.alloc((D_V // 2, B_TOPK), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        k_smem = smem.alloc((B_TOPK // 2, d_qk), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        u_end = pool.offset
        pool.move_base_to(u_base)
        o_smem = smem.alloc((B_H // 2, D_V), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        pool.move_base_to(u_end)
        s_smem_gemm = smem.alloc((B_H // 2, B_TOPK), "bfloat16", align=1024)
        is_k_valid = pool.alloc((NUM_BUFS, B_TOPK // 8), "int8")
        bar_prologue_q = txl.TMABar(pool, 1)
        bar_prologue_utccp = txl.TCGen05Bar(pool, 1)
        bar_qk_part_done = txl.TCGen05Bar(pool, NUM_BUFS)
        bar_qk_done = txl.TCGen05Bar(pool, NUM_BUFS)
        bar_sv_part_done = txl.TCGen05Bar(pool, NUM_BUFS)
        bar_sv_done = txl.TCGen05Bar(pool, NUM_BUFS)
        bar_k_part0_ready = txl.TMABar(pool, NUM_BUFS)
        bar_k_part1_ready = txl.TMABar(pool, NUM_BUFS)
        bar_v_part0_ready = txl.TMABar(pool, NUM_BUFS)
        bar_v_part1_ready = txl.TMABar(pool, NUM_BUFS)
        bar_p_free = txl.MBarrier(pool, NUM_BUFS)
        bar_so_ready = txl.MBarrier(pool, NUM_BUFS)
        bar_k_valid_ready = txl.MBarrier(pool, NUM_BUFS)
        bar_k_valid_free = txl.MBarrier(pool, NUM_BUFS)
        bar_tmem_fin = txl.MBarrier(pool, 1)
        tmem_start_addr = pool.alloc((1,), "uint32", align=4)
        rowwise_max_buf = pool.alloc((128,), "float32")
        rowwise_li_buf = pool.alloc((128,), "float32")
        # Physical byte views of the union region (records/flashmla_sparse_prefill_head128_phase1/plan.md): Q, V and K at their raw offsets, the output staging
        # over the front.
        mk_pool_end = pool.offset
        pool.move_base_to(u_base)
        q_phys = pool.alloc(((B_H // 2) * d_qk,), "bfloat16")
        pool.move_base_to(u_base + (B_H // 2) * d_sq * BF16_BYTES)
        v_phys = pool.alloc(((D_V // 2) * B_TOPK,), "bfloat16")
        pool.move_base_to(u_base + (B_H // 2) * d_sq * BF16_BYTES + (D_V // 2) * B_TOPK * BF16_BYTES)
        k_phys = pool.alloc(((B_TOPK // 2) * d_qk,), "bfloat16")
        pool.move_base_to(u_base)
        o_phys = pool.alloc(((B_H // 2) * D_V,), "bfloat16")
        pool.move_base_to(mk_pool_end)
        g_indices_base = s_q_idx * stride_indices_s_q
        mma_p_accumulate = txl.local_scalar("uint32")
        mma_o_accumulate = txl.local_scalar("uint32")
        txl.assign(mma_p_accumulate, txl.uint32(0))
        txl.assign(mma_o_accumulate, txl.uint32(0))

        # ---- links (records/flashmla_sparse_prefill_head128_phase1/plan.md) -------------------------------------------------------------------------------------
        prologue_q_l = mk.link(mk.contracts.Mbarrier, bar_prologue_q, domain="cluster")
        prologue_utccp_l = mk.link(mk.contracts.Mbarrier, bar_prologue_utccp, cta_group=2, cta_mask=3)
        qk_part_done_l = mk.link(mk.contracts.Mbarrier, bar_qk_part_done, cta_group=2, cta_mask=3)
        qk_done_l = mk.link(mk.contracts.Mbarrier, bar_qk_done, cta_group=2, cta_mask=3)
        sv_part_done_l = mk.link(mk.contracts.Mbarrier, bar_sv_part_done, cta_group=2, cta_mask=3)
        sv_done_l = mk.link(mk.contracts.Mbarrier, bar_sv_done, cta_group=2, cta_mask=3)
        k_part0_ready_l = mk.link(mk.contracts.Mbarrier, bar_k_part0_ready, domain="cluster")
        k_part1_ready_l = mk.link(mk.contracts.Mbarrier, bar_k_part1_ready, domain="cluster")
        v_part0_ready_l = mk.link(mk.contracts.Mbarrier, bar_v_part0_ready, domain="cluster")
        v_part1_ready_l = mk.link(mk.contracts.Mbarrier, bar_v_part1_ready, domain="cluster")
        p_free_l = mk.link(mk.contracts.Mbarrier, bar_p_free, remote=0)
        so_ready_l = mk.link(mk.contracts.Mbarrier, bar_so_ready, remote=0)
        k_valid_ready_l = mk.link(mk.contracts.Mbarrier, bar_k_valid_ready)
        k_valid_free_l = mk.link(mk.contracts.Mbarrier, bar_k_valid_free)

        def sized(count, active):
            return count if active is True else txl.if_then_else(active, count, 0)

        def tm(col, width, own=W, warp=None, group=False, active=True):
            rows = range(0, 128, 32) if warp is None else (warp * 32,)
            ctas = (0, 2) if group else None
            return tuple(own((tmem_start_addr, r, r + 32, col, col + sized(width, active)), ctas=ctas) for r in rows)

        def q_front(group=False, active=True):
            return W(q_phys[0:sized((B_H // 2) * d_sq, active)], ctas=(0, 2) if group else None)

        def q_tail(group=False):
            return W(q_phys[(B_H // 2) * d_sq:(B_H // 2) * d_qk], ctas=(0, 2) if group else None)

        def k_part(part, group=False):
            lo, hi = (0, (B_TOPK // 2) * d_sq) if part == 0 else ((B_TOPK // 2) * d_sq, (B_TOPK // 2) * d_qk)
            return W(k_phys[lo:hi], ctas=(0, 2) if group else None)

        def k_piece(part, producer, active=True, ctas=None):
            # One loader warp's gather4 boxes of a part: 4 rows x 64 columns per row group and column tile
            # (the four loader warps' boxes tile the part).
            tiles = range(num_sq_tiles) if part == 0 else range(num_sq_tiles, num_qk_tiles)
            return tuple(W(k_phys[t * 4096 + (producer * 4 + rg * 16) * 64:
                                  t * 4096 + (producer * 4 + rg * 16) * 64 + sized(256, active)], ctas=ctas)
                         for t in tiles for rg in range(WG1_ROWS_PER_WARP))

        def skips(kk, producer, cta):
            """K loader warp `producer` of CTA `cta` skips block kk's copies (should_skip_tma, marker-only from the
            immutable indices): its 16 rows are all invalid, on a block after the first NUM_BUFS. A block past the
            last is not loaded."""
            block = txl.max(txl.min(kk, num_k_blocks - 1), 0)
            base = g_indices_base + block * B_TOPK + cta * (B_TOPK // 2) + producer * 4
            rows = [indices[base + i * 16 + j] for i in range(4) for j in range(4)]
            lo = rows[0]
            hi = rows[0]
            for row in rows[1:]:
                lo = txl.min(lo, row)
                hi = txl.max(hi, row)
            lo = txl.min(lo, s_kv)
            hi = txl.max(hi, -1)
            return ((lo == s_kv) | (hi == -1)) & (kk >= NUM_BUFS) & (kk < num_k_blocks)

        def k_loaded(part, kk):
            # Both CTAs' K rows the loader warps copy for block kk: a skipping warp's rows stay with the MMA warp,
            # which read them last (its own earlier wait ordered it after their last copy).
            return tuple(piece for cta in range(2) for producer in range(WG1_NUM_WARPS)
                         for piece in k_piece(part, producer, active=txl.Not(skips(kk, producer, cta)),
                                              ctas=(cta, cta + 1)))

        def v_part(part, group=False, active=True):
            return tuple(W(v_phys[a * 8192 + part * 4096:a * 8192 + part * 4096 + sized(4096, active)],
                           ctas=(0, 2) if group else None) for a in range(4))

        def v_piece(part, producer, lo=0, hi=(D_V // 2) * B_TOPK):
            # One loader warp's gather4 boxes of a part, clipped to [lo, hi).
            pieces = ()
            for a in range(4):
                for rg in range(WG2_ROWS_PER_PART):
                    pos = a * 8192 + part * 4096 + (producer * 4 + rg * 16) * 64
                    start, end = txl.min(txl.max(pos, lo), hi), txl.min(txl.max(pos + 256, lo), hi)
                    pieces += (W(v_phys[start:end]),)
            return pieces

        def s_fragment(active=True):
            base = idx_in_warpgroup // 64 * 4096 + idx_in_warpgroup % 64 * 8
            return tuple(W(s_smem_gemm.view((B_H // 2) * B_TOPK)[base + i * 512:base + i * 512 + sized(8, active)])
                         for i in range(8))

        def s_all():
            return W(s_smem_gemm[0:B_H // 2, 0:B_TOPK], ctas=(0, 2))

        def o_row(epi_k):
            # A thread's eight XOR-swizzled 16-byte stores of one epilogue step fill one 128-byte row.
            base = idx_in_warpgroup // 64 * 16384 + epi_k * 4096 + idx_in_warpgroup % 64 * 64
            return W(o_phys[base:base + 64])

        def output_box(part, epi_k):
            tensormap = out_part1_tensormap if part else out_part0_tensormap
            column = part * (D_V // 2) + epi_k * B_EPI
            return W((tensormap, (column, column + B_EPI), (cta_idx * (B_H // 2), cta_idx * (B_H // 2) + B_H // 2),
                      (s_q_idx, s_q_idx + 1)))

        def o_block(part, epi_k, active):
            base = part * 16384 + epi_k * 4096
            return W(o_phys[base:base + sized(4096, active)])

        def valid_read(stage):
            lo = txl.if_then_else(idx_in_warpgroup >= 64, 8, 0)
            return R(is_k_valid[stage, lo:lo + 8])

        def gather_source(tensormap, rows, col_lo, col_hi):
            pieces = ()
            for r in range(4):
                for j in range(4):
                    row = rows[r, j]
                    lo = txl.min(txl.max(row, 0), s_kv)
                    hi = txl.if_then_else((row >= 0) & (row < s_kv), lo + 1, lo)
                    pieces += (R((tensormap, (col_lo, col_hi), (lo, hi))),)
            return pieces

        # The launch's gives of the valid-mask ring's pre-completed first phases.
        for stage in range(NUM_BUFS):
            mk.give(k_valid_free_l, stage - NUM_BUFS, at=(stage, 1), owns=W(is_k_valid[stage, 0:B_TOPK // 8]),
                    completion="init")

        def initialize_and_load_q():
            # CUDA phase1.cuh:87-146.  Warp 0 owns barrier init, Q TMA launch,
            # and the cta_group::2 TMEM allocation.
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    bar_prologue_q.init(1)
                    bar_prologue_utccp.init(1)
                    with txl.unroll(NUM_BUFS) as init_stage:
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_qk_part_done.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_qk_done.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_sv_part_done.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_sv_done.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_k_part0_ready.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_k_part1_ready.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_v_part0_ready.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_v_part1_ready.ptr_to([init_stage]), txl.uint32(1)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_p_free.ptr_to([init_stage]), txl.uint32(128 * 2)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_so_ready.ptr_to([init_stage]), txl.uint32(128 * 2)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_k_valid_ready.ptr_to([init_stage]), txl.uint32(16)
                        )
                        txl.ptx.mbarrier.init.shared.b64(
                            bar_k_valid_free.ptr_to([init_stage]), txl.uint32(128)
                        )
                    txl.ptx.mbarrier.init.shared.b64(bar_tmem_fin.ptr_to([0]), txl.uint32(1))
                    txl.ptx.fence.mbarrier_init.release.cluster()

            txl.cuda.cluster_sync()

            with txl.if_(warp_idx == 0), txl.then_():
                prologue_token = iket_range("h128-q-load")
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    with mk.task("query-tma", s_q_idx):
                        q_source = R((q_tensormap, (0, 64), (cta_idx * (B_H // 2), cta_idx * (B_H // 2) + B_H // 2),
                                      (0, d_qk // 64), (s_q_idx, s_q_idx + 1)))
                        mk.take(launcher, 0, owns=(q_source, W(q_phys[0:(B_H // 2) * d_qk])))
                        txl.ptx[_TMA_G2S_4D_CACHE](
                            q_full.ptr_to([0, 0]),
                            txl.address_of(q_tensormap),
                            txl.int32(0),
                            txl.cast(cta_idx * (B_H // 2), "int32"),
                            txl.int32(0),
                            txl.cast(s_q_idx, "int32"),
                            txl.cuda.cvta_generic_to_shared(leader_mbar(bar_prologue_q.ptr_to([0]))),
                            _Q_TMA_CACHE_HINT,
                        )
                        mk.give(prologue_q_l, 0, at=(0,), owns=W(q_phys[0:(B_H // 2) * d_qk]), completion="target")

                txl.ptx.tcgen05.alloc.cta_group__2.sync.aligned.shared__cta.b32(
                    txl.address_of(tmem_start_addr[0]), txl.uint32(512)
                )
                allocated_tmem_start = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(allocated_tmem_start, tmem_start_addr.ptr_to([0]))
                txl.cuda.trap_when_assert_failed(allocated_tmem_start == txl.uint32(0))
                txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__2.sync.aligned()
                txl.cuda.iket.range_end(prologue_token[0])

            txl.cuda.cta_sync()

        initialize_and_load_q()

        o_tmem_col = 0
        tmem_p_col = 256
        q_tmem_col = 320

        if mma_smem_desc == "hoist":
            qk_k_part0_desc = txl.SmemDescriptor()
            qk_k_part0_desc.init(k_smem.ptr_to([0, 0]), ldo=512, sdo=64, swizzle=3)
            qk_k_part1_desc = txl.SmemDescriptor()
            qk_k_part1_desc.init(k_smem.ptr_to([0, 0]), ldo=512, sdo=64, swizzle=3)
            pv_a_part0_lo_desc = txl.SmemDescriptor()
            pv_a_part0_lo_desc.init(s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0)
            pv_a_part0_hi_desc = txl.SmemDescriptor()
            pv_a_part0_hi_desc.init(s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0)
            pv_a_part1_lo_desc = txl.SmemDescriptor()
            pv_a_part1_lo_desc.init(s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0)
            pv_a_part1_hi_desc = txl.SmemDescriptor()
            pv_a_part1_hi_desc.init(s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0)
            pv_b_part0_lo_desc = txl.SmemDescriptor()
            pv_b_part0_lo_desc.init(v_smem.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)
            pv_b_part0_hi_desc = txl.SmemDescriptor()
            pv_b_part0_hi_desc.init(v_smem.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)
            pv_b_part1_lo_desc = txl.SmemDescriptor()
            pv_b_part1_lo_desc.init(v_smem.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)
            pv_b_part1_hi_desc = txl.SmemDescriptor()
            pv_b_part1_hi_desc.init(v_smem.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)

        def issue_pv_mma(dest_offset, s_offset, v_offset, hoisted_a, hoisted_b):
            if mma_smem_desc == "local_hoist":
                pv_a_local = txl.SmemDescriptor()
                pv_a_local.init(s_smem_gemm.ptr_to([0, 0]), ldo=64, sdo=8, swizzle=0)
                pv_b_local = txl.SmemDescriptor()
                pv_b_local.init(v_smem.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)
            with txl.unroll(1) as mma_mi:
                with txl.unroll(1) as mma_ni:
                    with txl.unroll(4) as mma_ki:
                        pv_a_offset = mma_ki % 4 * 1024 + mma_mi * 512 + mma_ki // 4 * 8 + s_offset
                        pv_b_offset = mma_ki * 1024 + mma_ni * 64 + v_offset
                        if mma_smem_desc == "recompute":
                            pv_a_ptr = txl.ptr_byte_offset(
                                s_smem_gemm.ptr_to([0, 0]),
                                pv_a_offset // 8 * 16,
                                ty=txl.Ptr("bfloat16", (s_smem_gemm.ptr_to([0, 0])).ty.scope),
                            )
                            pv_b_ptr = txl.ptr_byte_offset(
                                v_smem.ptr_to([0, 0]),
                                pv_b_offset // 8 * 16,
                                ty=txl.Ptr("bfloat16", (v_smem.ptr_to([0, 0])).ty.scope),
                            )
                            _mma_f16(
                                txl.cast(o_tmem_col + dest_offset + mma_ni * 128, "uint32"),
                                _recompute_smem_desc(pv_a_ptr, 0x00004008, 0x00400000),
                                _recompute_smem_desc(pv_b_ptr, 0x40004040, 0x04000000),
                                txl.uint32(0x08410490),
                                txl.Or(mma_ki != 0, txl.cast(mma_o_accumulate, "bool")),
                            )
                        elif mma_smem_desc == "encode":
                            pv_a_encode = txl.SmemDescriptor()
                            pv_a_encode.init(
                                txl.ptr_byte_offset(
                                    s_smem_gemm.ptr_to([0, 0]),
                                    pv_a_offset // 8 * 16,
                                    ty=txl.Ptr("bfloat16", (s_smem_gemm.ptr_to([0, 0])).ty.scope),
                                ),
                                ldo=64,
                                sdo=8,
                                swizzle=0,
                            )
                            pv_b_encode = txl.SmemDescriptor()
                            pv_b_encode.init(
                                txl.ptr_byte_offset(
                                    v_smem.ptr_to([0, 0]),
                                    pv_b_offset // 8 * 16,
                                    ty=txl.Ptr("bfloat16", (v_smem.ptr_to([0, 0])).ty.scope),
                                ),
                                ldo=1024,
                                sdo=64,
                                swizzle=3,
                            )
                            _mma_f16(
                                txl.cast(o_tmem_col + dest_offset + mma_ni * 128, "uint32"),
                                pv_a_encode.desc,
                                pv_b_encode.desc,
                                txl.uint32(0x08410490),
                                txl.Or(mma_ki != 0, txl.cast(mma_o_accumulate, "bool")),
                            )
                        elif mma_smem_desc == "local_hoist":
                            _mma_f16(
                                txl.cast(o_tmem_col + dest_offset + mma_ni * 128, "uint32"),
                                pv_a_local.add_16B_offset(pv_a_offset // 8),
                                pv_b_local.add_16B_offset(pv_b_offset // 8),
                                txl.uint32(0x08410490),
                                txl.Or(mma_ki != 0, txl.cast(mma_o_accumulate, "bool")),
                            )
                        else:
                            _mma_f16(
                                txl.cast(o_tmem_col + dest_offset + mma_ni * 128, "uint32"),
                                _add_smem_desc_offset(hoisted_a, pv_a_offset // 8),
                                _add_smem_desc_offset(hoisted_b, pv_b_offset // 8),
                                txl.uint32(0x08410490),
                                txl.Or(mma_ki != 0, txl.cast(mma_o_accumulate, "bool")),
                            )

        def softmax_and_epilogue():
            # CUDA phase1.cuh:150-386.  Scale/exp warpgroup and epilogue.
            mi = txl.local_scalar("float32", init=MAX_INIT_VAL)
            li = txl.local_scalar("float32", init=0.0)
            real_mi = txl.local_scalar("float32", init=txl.float32(-float("inf")))
            scale_pair = txl.cuda.make_float2(sm_scale_div_log2, sm_scale_div_log2)

            with txl.serial(0, num_k_blocks, unroll=False) as k:
                with mk.task("softmax", 0):
                    softmax_token = iket_range("h128-softmax-tile")
                    peer_max = W(rowwise_max_buf[idx_in_warpgroup ^ 64:(idx_in_warpgroup ^ 64) + 1])
                    own_max = W(rowwise_max_buf[idx_in_warpgroup:idx_in_warpgroup + 1])
                    mk.take(launcher, k, owns=peer_max)
                    softmax_stage = ring_stage(k)
                    softmax_phase = ring_phase(k)
                    qk_wait_token = iket_range("h128-qk-wait")
                    mk.take(qk_done_l, k, at=(softmax_stage, softmax_phase), owns=tm(tmem_p_col, 64, warp=warp_idx))
                    txl.cuda.iket.range_end(qk_wait_token[0])
                    txl.ptx.tcgen05.fence__after_thread_sync()

                    p = txl.alloc_local((P_TMEM_COLS,), "uint32")
                    _tmem_load(p, txl.uint32(tmem_p_col), P_TMEM_COLS)
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_free_l, k, at=(softmax_stage,), owns=tm(tmem_p_col, 64, warp=warp_idx))

                    mk.take(k_valid_ready_l, k, at=(softmax_stage, softmax_phase), owns=valid_read(softmax_stage))
                    valid_word_offset = txl.if_then_else(
                        idx_in_warpgroup >= 64, B_TOPK // 8 // 2 // 4, 0
                    )
                    is_k_valid_lo = txl.local_scalar("uint32")
                    is_k_valid_hi = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.u32(
                        is_k_valid_lo,
                        is_k_valid.view("uint32").ptr_to([softmax_stage, valid_word_offset]),
                    )
                    txl.ptx.ld.shared.u32(
                        is_k_valid_hi,
                        is_k_valid.view("uint32").ptr_to([softmax_stage, valid_word_offset + 1]),
                    )

                    def mask_p_half(valid_word, base):
                        with txl.unroll(P_TMEM_COLS // 2) as p_i:
                            invalid_p_predicate = txl.bitwise_and(
                                txl.shift_right(valid_word, txl.uint32(p_i)), txl.uint32(1)
                            ) == txl.uint32(0)
                            txl.ptx.mov.b32(
                                p[base + p_i],
                                txl.if_then_else(
                                    invalid_p_predicate, txl.uint32(0xFF800000), p[base + p_i]
                                ),
                            )

                    mask_p_half(is_k_valid_lo, 0)
                    mask_p_half(is_k_valid_hi, P_TMEM_COLS // 2)

                    cur_pi_max = txl.local_scalar("float32", init=txl.float32(-float("inf")))
                    with txl.unroll(P_TMEM_COLS) as p_i:
                        txl.assign(cur_pi_max, txl.max(cur_pi_max, txl.cuda.uint_as_float(p[p_i])))
                    txl.assign(cur_pi_max, cur_pi_max * sm_scale_div_log2)
                    mk.give(k_valid_free_l, k, at=(softmax_stage,), owns=valid_read(softmax_stage))

                    txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
                    txl.ptx.st.shared.f32(rowwise_max_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
                    txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
                    peer_pi_max = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(peer_pi_max, rowwise_max_buf.ptr_to([idx_in_warpgroup ^ 64]))
                    txl.assign(cur_pi_max, txl.max(cur_pi_max, peer_pi_max))
                    txl.assign(real_mi, txl.max(real_mi, cur_pi_max))
                    should_scale_o = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        should_scale_o, cur_pi_max - mi > txl.float32(6.0), txl.uint32(0xFFFFFFFF)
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
                    txl.assign(li, li * scale_for_old)

                    # Each warpgroup thread owns B_TOPK/2 consecutive bf16 values.
                    s_frag = txl.alloc_local((B_TOPK // 2,), "bfloat16")
                    s_pack = s_frag.view("uint32")
                    neg_new_max_pair = txl.cuda.make_float2(-new_max, -new_max)
                    fma_pair = txl.local_scalar("uint64")
                    with txl.unroll(P_TMEM_COLS // 2) as s_i:
                        p_pair = txl.cuda.make_float2(
                            txl.cuda.uint_as_float(p[s_i * 2]), txl.cuda.uint_as_float(p[s_i * 2 + 1])
                        )
                        txl.ptx.fma.rn.f32x2(fma_pair, p_pair, scale_pair, neg_new_max_pair)
                        s_x = txl.local_scalar("float32")
                        s_y = txl.local_scalar("float32")
                        txl.ptx.ex2.approx.ftz.f32(s_x, txl.cuda.float2_x(fma_pair))
                        txl.ptx.ex2.approx.ftz.f32(s_y, txl.cuda.float2_y(fma_pair))
                        txl.assign(li, li + s_x + s_y)
                        txl.ptx.mov.b32(s_pack[s_i], txl.cuda.float22bfloat162_rn(s_x, s_y))

                    with txl.if_(k > 0), txl.then_():
                        pv_stage = ring_stage(k - 1)
                        pv_phase = ring_phase(k - 1)
                        pv_wait_token = iket_range("h128-pv-wait")
                        mk.take(sv_done_l, k - 1, at=(pv_stage, pv_phase),
                                owns=s_fragment() + tm(o_tmem_col, 256, warp=warp_idx))
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.cuda.iket.range_end(pv_wait_token[0])
                    # The first block's S and O: nobody wrote them before.
                    mk.take(launcher, reader_id, owns=s_fragment(active=k == 0))
                    mk.take(launcher, 0, owns=tm(o_tmem_col, 256, warp=warp_idx, active=k == 0))

                    s_base = idx_in_warpgroup // 64 * 4096 + idx_in_warpgroup % 64 * 8
                    s_words = s_frag.view("uint32")
                    with txl.unroll(8) as s_store_i:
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

                    with txl.if_((k > 0) & (should_scale_o != txl.uint32(0))), txl.then_():
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        o_rescale = txl.alloc_local((32,), "float32")
                        with txl.unroll((D_V // 2) // 32) as chunk_idx:
                            _tmem_load(
                                o_rescale,
                                txl.cuda.get_tmem_addr(txl.uint32(o_tmem_col), 0, chunk_idx * 32),
                                32,
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            with txl.unroll(32 // 2) as scale_i:
                                mul_f32x2(o_rescale, scale_i * 2, scale_for_old)
                            _tmem_store(
                                o_rescale,
                                txl.cuda.get_tmem_addr(txl.uint32(o_tmem_col), 0, chunk_idx * 32),
                            )
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()

                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(so_ready_l, k, at=(softmax_stage,), owns=s_fragment() + tm(o_tmem_col, 256, warp=warp_idx))
                    mk.give(launcher, k, owns=peer_max)
                    txl.cuda.iket.range_end(softmax_token[0])

            epilogue_token = iket_range("h128-output")
            with mk.task("softmax", 0):
                with txl.if_(real_mi == txl.float32(-float("inf"))), txl.then_():
                    txl.assign(li, 0.0)
                    txl.assign(mi, txl.float32(-float("inf")))

                li_cell = W(rowwise_li_buf[idx_in_warpgroup:idx_in_warpgroup + 1])
                peer_li_cell = W(rowwise_li_buf[idx_in_warpgroup ^ 64:(idx_in_warpgroup ^ 64) + 1])
                mk.take(launcher, reader_id, owns=li_cell)
                txl.ptx.st.shared.f32(rowwise_li_buf.ptr_to([idx_in_warpgroup]), li)
                txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
                peer_li = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(peer_li, rowwise_li_buf.ptr_to([idx_in_warpgroup ^ 64]))
                txl.assign(li, li + peer_li)

                with txl.if_(idx_in_warpgroup < B_H // 2), txl.then_():
                    global_head = cta_idx * (B_H // 2) + idx_in_warpgroup
                    scalars = (W(max_logits[s_q_idx, global_head:global_head + 1]),
                               W(lse[s_q_idx, global_head:global_head + 1]))
                    mk.take(launcher, reader_id, owns=scalars)
                    cur_lse = txl.local_scalar("float32")
                    cur_lse_log = txl.log(li)
                    txl.ptx.fma.rn.f32(cur_lse, mi, LN_2, cur_lse_log)
                    txl.assign(
                        cur_lse,
                        txl.if_then_else(
                            cur_lse == txl.float32(-float("inf")), txl.float32(float("inf")), cur_lse
                        ),
                    )
                    txl.ptx.st.global_.f32(
                        max_logits.ptr_to(
                            [(s_q_idx * h_q + global_head) // h_q, (s_q_idx * h_q + global_head) % h_q]
                        ),
                        real_mi * LN_2,
                    )
                    txl.ptx.st.global_.f32(
                        lse.ptr_to(
                            [(s_q_idx * h_q + global_head) // h_q, (s_q_idx * h_q + global_head) % h_q]
                        ),
                        cur_lse,
                    )
                    mk.give(launcher, reader_id, owns=scalars)

                last_k = num_k_blocks - 1
                final_pv_stage = ring_stage(last_k)
                final_pv_phase = ring_phase(last_k)
                # The last PV gives O, S, and the output staging over the Q front and V (records/flashmla_sparse_prefill_head128_phase1/plan.md).
                mk.take(sv_done_l, last_k, at=(final_pv_stage, final_pv_phase),
                        owns=tm(o_tmem_col, 256, warp=warp_idx) + s_fragment() + tuple(o_row(e) for e in range(4)))
                mk.give(launcher, reader_id, owns=s_fragment())
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.tcgen05.fence__after_thread_sync()

                if have_attn_sink:
                    sink_head = cta_idx * (B_H // 2) + (idx_in_warpgroup % 64)
                    sink = R(attn_sink[sink_head:sink_head + 1])
                    mk.take(launcher, reader_id, owns=sink)
                    attn_sink_val = txl.local_scalar("float32")
                    txl.ptx.ld.global_.nc.f32(
                        attn_sink_val,
                        attn_sink.ptr_to([cta_idx * (B_H // 2) + (idx_in_warpgroup % 64)]),
                    )
                    # attn_sink is never written: the share stays to the Task's exit. Two warps read each value, and
                    # the instance holds one share of it (C4), so neither returns it.
                    attn_sink_log2 = attn_sink_val * LOG_2_E
                else:
                    attn_sink_log2 = txl.float32(-float("inf"))
                sink_exp = txl.local_scalar("float32")
                txl.ptx.ex2.approx.ftz.f32(sink_exp, attn_sink_log2 - mi)
                output_scale = txl.local_scalar(
                    "float32", init=txl.cuda.fdividef(txl.float32(1.0), li + sink_exp)
                )
                o_epi = txl.alloc_local((B_EPI,), "float32")
                have_valid_indices = txl.local_scalar("uint32")
                txl.ptx.vote_sync.any.pred(
                    have_valid_indices, txl.Not(li == txl.float32(0.0)), txl.uint32(0xFFFFFFFF)
                )
                with txl.if_(have_valid_indices == txl.uint32(0)), txl.then_():
                    with txl.unroll(B_EPI) as o_zero_i:
                        txl.ptx.mov.b32(o_epi[o_zero_i], txl.float32(0.0))
                    txl.assign(output_scale, 1.0)
                o_epi_bf16 = txl.alloc_local((B_EPI,), "bfloat16")
                with txl.unroll((D_V // 2) // B_EPI) as epi_k:
                    with txl.if_(have_valid_indices != txl.uint32(0)), txl.then_():
                        _tmem_load(
                            o_epi,
                            txl.cuda.get_tmem_addr(txl.uint32(o_tmem_col), 0, epi_k * B_EPI),
                            B_EPI,
                        )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                    with txl.unroll(B_EPI // 2) as scale_i:
                        mul_f32x2(o_epi, scale_i * 2, output_scale)
                    o_epi_words = o_epi_bf16.view("uint32")
                    with txl.unroll(B_EPI // 2) as cast_i:
                        txl.ptx.cvt.rn.bf16x2.f32(
                            o_epi_words[cast_i], o_epi[cast_i * 2 + 1], o_epi[cast_i * 2]
                        )
                    with txl.unroll(8) as o_store_i:
                        s_off = (
                            idx_in_warpgroup // 64 * 16384
                            + epi_k * 4096
                            + idx_in_warpgroup % 64 * 64
                            + txl.bitwise_xor(
                                o_store_i * 8,
                                txl.shift_left(
                                    txl.bitwise_and(
                                        idx_in_warpgroup // 64 * 256
                                        + epi_k * 64
                                        + idx_in_warpgroup % 64,
                                        7,
                                    ),
                                    3,
                                ),
                            )
                        )
                        s_ptr = txl.ptr_byte_offset(
                            o_smem.ptr_to([0, 0]),
                            s_off * BF16_BYTES,
                            ty=txl.Ptr("bfloat16", (o_smem.ptr_to([0, 0])).ty.scope),
                        )
                        o_word = o_store_i * 4
                        txl.ptx.st.shared.v4.u32(
                            s_ptr,
                            o_epi_words[o_word],
                            o_epi_words[o_word + 1],
                            o_epi_words[o_word + 2],
                            o_epi_words[o_word + 3],
                        )

                    txl.ptx.fence.proxy.async_.shared__cta()
                    # The storing lanes of warps 0 and 1 take the step's staging block of their half.
                    txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
                    with txl.if_(warp_idx == 0), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.take(launcher, epi_k, owns=output_box(0, epi_k))
                            o_part0_offset = epi_k * B_EPI * (B_H // 2) * BF16_BYTES
                            txl.ptx[_TMA_S2G_3D](
                                txl.address_of(out_part0_tensormap),
                                txl.cast(epi_k * B_EPI, "int32"),
                                txl.cast(cta_idx * (B_H // 2), "int32"),
                                txl.cast(s_q_idx, "int32"),
                                txl.ptr_byte_offset(
                                    o_smem.ptr_to([0, 0]),
                                    o_part0_offset,
                                    ty=txl.Ptr("bfloat16", (o_smem.ptr_to([0, 0])).ty.scope),
                                ),
                            )
                            # Port: each store is a bulk async-group (records/flashmla_sparse_prefill_head128_phase1/plan.md change 2).
                            txl.ptx.cp.async_.bulk.commit_group()
                    with txl.if_(warp_idx == 1), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.take(launcher, epi_k, owns=output_box(1, epi_k))
                            o_part1_offset = (epi_k * B_EPI + D_V // 2) * (B_H // 2) * BF16_BYTES
                            txl.ptx[_TMA_S2G_3D](
                                txl.address_of(out_part1_tensormap),
                                txl.cast(epi_k * B_EPI + D_V // 2, "int32"),
                                txl.cast(cta_idx * (B_H // 2), "int32"),
                                txl.cast(s_q_idx, "int32"),
                                txl.ptr_byte_offset(
                                    o_smem.ptr_to([0, 0]),
                                    o_part1_offset,
                                    ty=txl.Ptr("bfloat16", (o_smem.ptr_to([0, 0])).ty.scope),
                                ),
                            )
                            # Port: each store is a bulk async-group (records/flashmla_sparse_prefill_head128_phase1/plan.md change 2).
                            txl.ptx.cp.async_.bulk.commit_group()

                # Port: every lane's last Tensor Memory loads before the pair synchronization (records/flashmla_sparse_prefill_head128_phase1/plan.md change 3).
                txl.ptx.tcgen05.fence__before_thread_sync()
                for store_warp in range(2):
                    with txl.if_(warp_idx == store_warp), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            # Port: the output stores complete before the output returns to the launch (records/flashmla_sparse_prefill_head128_phase1/plan.md
                            # change 2).
                            txl.ptx.cp.async_.bulk.wait_group(0)
                            for e in range(4):
                                mk.give(launcher, e, owns=(output_box(store_warp, e), o_block(store_warp, e, True)))
                mk.give(launcher, reader_id, owns=peer_li_cell)
                mk.give(launcher, 0, owns=tm(o_tmem_col, 256, warp=warp_idx))
            # Port (records/flashmla_sparse_prefill_head128_phase1/plan.md change 4): the pair's Tensor Memory accesses before the collective deallocation. The
            # warpgroup joins at a fresh named barrier, then warp 0 hands both CTAs' loads to the peer's warp 0
            # (relaxed at cluster scope between the tcgen05 fences, M-tcgen) and deallocates after the peer's.
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM_FIN), 128)
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    peer_fin = txl.local_scalar("uint32")
                    txl.ptx.mapa.shared__cluster.u32(
                        peer_fin, txl.cuda.cvta_generic_to_shared(bar_tmem_fin.ptr_to([0])), txl.uint32(1) - cta_idx
                    )
                    txl.ptx["mbarrier.arrive.relaxed.cluster.shared::cluster.b64"](peer_fin)
                try_wait(bar_tmem_fin.ptr_to([0]), 0, scope="cluster", sem="relaxed")
                txl.ptx.tcgen05.dealloc.cta_group__2.sync.aligned.b32(
                    txl.uint32(0), txl.uint32(512)
                )
            txl.cuda.iket.range_end(epilogue_token[0])

        def k_loader():
            # CUDA phase1.cuh:387-446.  K producer warpgroup.
            k_gather_token = iket_range("h128-k-load")
            wg1_warp_idx = warp_idx - 4
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                with txl.serial(0, num_k_blocks, unroll=False) as k:
                    with mk.task("k_load", 0):
                        index_base = g_indices_base + k * B_TOPK + cta_idx * (B_TOPK // 2) + wg1_warp_idx * 4
                        index_reads = tuple(R(indices[index_base + i * 16:index_base + i * 16 + 4]) for i in range(4))
                        mk.take(launcher, k * 512 + reader_id, owns=index_reads)
                        # The first block's rows: nobody wrote them before.
                        mk.take(launcher, reader_id, owns=k_piece(0, wg1_warp_idx, active=k == 0) + k_piece(1, wg1_warp_idx, active=k == 0))
                        indices_int4 = txl.alloc_local((WG1_ROWS_PER_WARP, 4), "int32")
                        max_indices = txl.local_scalar("int32", init=-1)
                        min_indices = txl.local_scalar("int32", init=s_kv)

                        # This CTA's topk half (cta_idx), split (local_row, warp, j): one
                        # strided nc copy (auto-vectorizes to 4x v4 ld.global.nc), like head64.
                        indices_words = indices_int4.view(16).view("uint32")
                        with txl.unroll(4) as indices_load_i:
                            indices_word = indices_load_i * 4
                            txl.ptx.ld.global_.nc.v4.u32(
                                indices_words[indices_word],
                                indices_words[indices_word + 1],
                                indices_words[indices_word + 2],
                                indices_words[indices_word + 3],
                                indices.ptr_to(
                                    [
                                        g_indices_base
                                        + k * B_TOPK
                                        + cta_idx * (B_TOPK // 2)
                                        + wg1_warp_idx * 4
                                        + indices_load_i * 16
                                    ]
                                ),
                            )
                        with txl.unroll(WG1_ROWS_PER_WARP) as local_row:
                            with txl.unroll(4) as j:
                                idx = indices_int4[local_row, j]
                                txl.assign(max_indices, txl.max(max_indices, idx))
                                txl.assign(min_indices, txl.min(min_indices, idx))

                        is_all_rows_invalid = (min_indices == s_kv) | (max_indices == -1)
                        should_skip_tma = is_all_rows_invalid & (k >= NUM_BUFS)
                        k_stage = ring_stage(k)
                        # The gathered rows' source windows stay with this lane (it never observes the copies).
                        mk.take(launcher, k * 512 + reader_id,
                                owns=gather_source(kv_k_part0_tensormap, indices_int4, 0, d_sq)
                                + gather_source(kv_k_part1_tensormap, indices_int4, d_sq, d_qk))

                        def gather_k_part(col_start, col_count, tx_dim, bar, tensormap):
                            with txl.if_(txl.Not(should_skip_tma)):
                                with txl.then_():
                                    with txl.unroll(WG1_ROWS_PER_WARP) as row_group:
                                        with txl.unroll(col_count) as col_atom:
                                            k_gather_offset = (
                                                (col_start + col_atom) * 64 * (B_TOPK // 2)
                                                + (wg1_warp_idx * 4 + row_group * 16) * 64
                                            ) * BF16_BYTES
                                            txl.ptx[_TMA_GATHER4_2D_CACHE](
                                                txl.ptr_byte_offset(
                                                    k_smem.ptr_to([0, 0]),
                                                    k_gather_offset,
                                                    ty=txl.Ptr(
                                                        "bfloat16", (k_smem.ptr_to([0, 0])).ty.scope
                                                    ),
                                                ),
                                                txl.address_of(tensormap),
                                                txl.cast((col_start + col_atom) * 64, "int32"),
                                                indices_int4[row_group, 0],
                                                indices_int4[row_group, 1],
                                                indices_int4[row_group, 2],
                                                indices_int4[row_group, 3],
                                                txl.cuda.cvta_generic_to_shared(
                                                    leader_mbar(bar.ptr_to([k_stage]))
                                                ),
                                                _KV_TMA_CACHE_HINT,
                                            )
                                with txl.else_():
                                    _rem1 = txl.local_scalar("uint64")
                                    txl.ptx.mapa.shared__cluster.u64(
                                        _rem1, bar.ptr_to([k_stage]), txl.uint32(0)
                                    )
                                    txl.ptx.mbarrier.complete_tx.relaxed.cluster.b64(
                                        _rem1,
                                        txl.uint32(WG1_ROWS_PER_WARP * 4 * tx_dim * BF16_BYTES),
                                        pred=txl.uint32(1),
                                    )

                        with txl.if_(k > 0), txl.then_():
                            prior_qk_part_stage = ring_stage(k - 1)
                            prior_qk_part_phase = ring_phase(k - 1)
                            mk.take(qk_part_done_l, k - 1, at=(prior_qk_part_stage, prior_qk_part_phase),
                                    owns=k_piece(0, wg1_warp_idx, active=txl.Not(should_skip_tma)))
                        gather_k_part(0, num_sq_tiles, d_sq, bar_k_part0_ready, kv_k_part0_tensormap)
                        mk.give(k_part0_ready_l, k, at=(k_stage,), owns=k_piece(0, wg1_warp_idx, active=txl.Not(should_skip_tma)),
                                completion="target")

                        with txl.if_(k > 0), txl.then_():
                            prior_qk_stage = ring_stage(k - 1)
                            prior_qk_phase = ring_phase(k - 1)
                            mk.take(qk_done_l, k - 1, at=(prior_qk_stage, prior_qk_phase),
                                    owns=k_piece(1, wg1_warp_idx, active=txl.Not(should_skip_tma)))
                        # Port (records/flashmla_sparse_prefill_head128_phase1/plan.md): the arm the source's MMA thread made before its wait, by the leader's first loader warp
                        # before its copies; the MMA only waits (a give and its take belong to different Tile occurrences).
                        with txl.if_(txl.And(cta_idx == 0, wg1_warp_idx == 0)), txl.then_():
                            mk.give(k_part1_ready_l, k, at=(k_stage,), owns=(), completion="target",
                                    tx=B_TOPK * (d_qk - d_sq) * BF16_BYTES)
                        gather_k_part(
                            num_sq_tiles,
                            num_qk_tiles - num_sq_tiles,
                            D_TQ,
                            bar_k_part1_ready,
                            kv_k_part1_tensormap,
                        )
                        mk.give(k_part1_ready_l, k, at=(k_stage,), owns=k_piece(1, wg1_warp_idx, active=txl.Not(should_skip_tma)),
                                completion="target")
                        mk.give(launcher, k * 512 + reader_id, owns=index_reads)
            txl.cuda.iket.range_end(k_gather_token[0])

        def v_loader():
            # CUDA phase1.cuh:447-489.  V producer warpgroup.
            v_gather_token = iket_range("h128-v-load")
            wg2_warp_idx = warp_idx - 8
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                with mk.task("v_load", 0):
                    # The V rows over the Q tail come from the copy's commit, the rest from the launch.
                    mk.take(prologue_utccp_l, 0, at=(0, 0),
                            owns=v_piece(0, wg2_warp_idx, hi=(B_H // 2) * D_TQ) + v_piece(1, wg2_warp_idx, hi=(B_H // 2) * D_TQ))
                    mk.take(launcher, reader_id,
                            owns=v_piece(0, wg2_warp_idx, lo=(B_H // 2) * D_TQ) + v_piece(1, wg2_warp_idx, lo=(B_H // 2) * D_TQ))
                with txl.serial(0, num_k_blocks, unroll=False) as k:
                    with mk.task("v_load", 0):
                        v_stage = ring_stage(k)
                        with txl.if_(k > 0), txl.then_():
                            prior_pv_part_stage = ring_stage(k - 1)
                            prior_pv_part_phase = ring_phase(k - 1)
                            mk.take(sv_part_done_l, k - 1, at=(prior_pv_part_stage, prior_pv_part_phase),
                                    owns=v_piece(0, wg2_warp_idx))

                        def gather_v_part(row_offset, part, token_buf, bar, tensormap):
                            # V loads all 128 tokens; the two parts map to an extent-2
                            # axis indexed by part. One strided nc copy, like head64.
                            index_base = g_indices_base + k * B_TOPK + part * (B_TOPK // 2) + wg2_warp_idx * 4
                            index_reads = tuple(R(indices[index_base + i * 16:index_base + i * 16 + 4]) for i in range(4))
                            mk.take(launcher, (k * 2 + part) * 512 + reader_id, owns=index_reads)
                            token_words = token_buf.view(16).view("uint32")
                            with txl.unroll(4) as token_load_i:
                                token_word = token_load_i * 4
                                txl.ptx.ld.global_.nc.v4.u32(
                                    token_words[token_word],
                                    token_words[token_word + 1],
                                    token_words[token_word + 2],
                                    token_words[token_word + 3],
                                    indices.ptr_to(
                                        [
                                            g_indices_base
                                            + k * B_TOPK
                                            + part * (B_TOPK // 2)
                                            + wg2_warp_idx * 4
                                            + token_load_i * 16
                                        ]
                                    ),
                                )
                            src0 = cta_idx * 256
                            # The gathered rows' source windows stay with this lane (it never observes the copies).
                            mk.take(launcher, (k * 2 + part) * 512 + reader_id,
                                    owns=gather_source(tensormap, token_buf, src0, src0 + D_V // 2))
                            with txl.unroll(WG2_ROWS_PER_PART) as row_group:
                                with txl.unroll((D_V // 2) // 64) as col_atom:
                                    v_gather_offset = (
                                        part * (B_TOPK // 2) * 64
                                        + col_atom * 64 * B_TOPK
                                        + (wg2_warp_idx * 4 + row_group * 16) * 64
                                    ) * BF16_BYTES
                                    txl.ptx[_TMA_GATHER4_2D_CACHE](
                                        txl.ptr_byte_offset(
                                            v_smem.ptr_to([0, 0]),
                                            v_gather_offset,
                                            ty=txl.Ptr("bfloat16", (v_smem.ptr_to([0, 0])).ty.scope),
                                        ),
                                        txl.address_of(tensormap),
                                        txl.cast(src0 + col_atom * 64, "int32"),
                                        token_buf[row_group, 0],
                                        token_buf[row_group, 1],
                                        token_buf[row_group, 2],
                                        token_buf[row_group, 3],
                                        txl.cuda.cvta_generic_to_shared(
                                            leader_mbar(bar.ptr_to([v_stage]))
                                        ),
                                        _KV_TMA_CACHE_HINT,
                                    )
                            mk.give(launcher, (k * 2 + part) * 512 + reader_id, owns=index_reads)

                        token_idxs_part0 = txl.alloc_local((WG2_ROWS_PER_PART, 4), "int32")
                        # Port (records/flashmla_sparse_prefill_head128_phase1/plan.md): the arm the source's MMA thread made before its wait, by the leader's first loader warp
                        # before its copies; the MMA only waits (a give and its take belong to different Tile occurrences).
                        with txl.if_(txl.And(cta_idx == 0, wg2_warp_idx == 0)), txl.then_():
                            mk.give(v_part0_ready_l, k, at=(v_stage,), owns=(), completion="target",
                                    tx=(B_TOPK // 2) * D_V * BF16_BYTES)
                        gather_v_part(0, 0, token_idxs_part0, bar_v_part0_ready, kv_v_part0_tensormap)
                        mk.give(v_part0_ready_l, k, at=(v_stage,), owns=v_piece(0, wg2_warp_idx), completion="target")

                        with txl.if_(k > 0), txl.then_():
                            prior_pv_stage = ring_stage(k - 1)
                            prior_pv_phase = ring_phase(k - 1)
                            mk.take(sv_done_l, k - 1, at=(prior_pv_stage, prior_pv_phase), owns=v_piece(1, wg2_warp_idx))
                        token_idxs_part1 = txl.alloc_local((WG2_ROWS_PER_PART, 4), "int32")
                        with txl.if_(txl.And(cta_idx == 0, wg2_warp_idx == 0)), txl.then_():
                            mk.give(v_part1_ready_l, k, at=(v_stage,), owns=(), completion="target",
                                    tx=(B_TOPK // 2) * D_V * BF16_BYTES)
                        gather_v_part(
                            WG2_ROWS_PER_PART,
                            1,
                            token_idxs_part1,
                            bar_v_part1_ready,
                            kv_v_part1_tensormap,
                        )
                        mk.give(v_part1_ready_l, k, at=(v_stage,), owns=v_piece(1, wg2_warp_idx), completion="target")
            txl.cuda.iket.range_end(v_gather_token[0])

        def run_wg3_role(do_mma: txl.constexpr):
            # CUDA phase1.cuh:490-606.  The constexpr selects one of the two
            # independently declared K roles without adding a runtime branch.
            with txl.if_(do_mma):
                with txl.then_():
                    mma_token = iket_range("h128-qk-pv-issue")
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                        # belong to different Tile occurrences).
                        with mk.task("copy-q_arrive", s_q_idx):
                            mk.give(prologue_q_l, 0, at=(0,), owns=(), completion="target", tx=B_H * d_qk * BF16_BYTES)
                        with mk.task("copy-q", s_q_idx):
                            mk.take(launcher, 0, owns=tm(q_tmem_col, D_TQ // 2, group=True))
                            mk.take(prologue_q_l, 0, at=(0, 0), owns=W(q_phys[0:(B_H // 2) * d_qk], ctas=(0, 2)))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            with txl.unroll(48) as q_copy_flat:
                                q_copy_src = txl.ptr_byte_offset(
                                    q_full.ptr_to([0, 0]),
                                    (d_sq * 8 + q_copy_flat % 6 * 512 + q_copy_flat // 6 % 8) * 16,
                                    ty=txl.Ptr("bfloat16", (q_full.ptr_to([0, 0])).ty.scope),
                                )
                                txl.ptx[_TCGEN_CP_64X128](
                                    txl.cast(
                                        q_tmem_col + q_copy_flat % 6 * 32 + q_copy_flat // 6 % 8 * 4,
                                        "uint32",
                                    ),
                                    _replace_smem_desc_addr(q_cp_desc, q_copy_src),
                                )
                            # The Q tail goes to the V loaders; the Q front and the copied Q to the MMA task.
                            mk.give(prologue_utccp_l, 0, at=(0,),
                                    owns=(q_tail(group=True), q_front(group=True)) + tm(q_tmem_col, D_TQ // 2, group=True),
                                    completion="tcgen05")
                        with mk.task("mma", 0):
                            # Port (records/flashmla_sparse_prefill_head128_phase1/plan.md change 5): the copies complete before the MMAs read the copied Q.
                            mk.take(prologue_utccp_l, 0, at=(0, 0),
                                    owns=(q_front(group=True),) + tm(q_tmem_col, D_TQ // 2, group=True))

                        with txl.serial(0, num_k_blocks + 1, unroll=False) as k:
                            with txl.if_(k < num_k_blocks), txl.then_():
                                # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                                # belong to different Tile occurrences).
                                qk_stage = ring_stage(k)
                                qk_phase = ring_phase(k)
                                with mk.task("mma_arrive", 0):
                                    mk.give(k_part0_ready_l, k, at=(qk_stage,), owns=(), completion="target",
                                            tx=B_TOPK * d_sq * BF16_BYTES)
                                with mk.task("mma", 0):

                                    # The first block's P: nobody wrote it before.
                                    mk.take(launcher, 1, owns=tm(tmem_p_col, 64, group=True, active=k == 0))
                                    mk.take(k_part0_ready_l, k, at=(qk_stage, qk_phase), owns=k_loaded(0, k))
                                    with txl.if_(k > 0), txl.then_():
                                        prior_p_stage = ring_stage(k - 1)
                                        prior_p_phase = ring_phase(k - 1)
                                        mk.take(p_free_l, k - 1, at=(prior_p_stage, prior_p_phase), owns=tm(tmem_p_col, 64, group=True))
                                    txl.ptx.tcgen05.fence__after_thread_sync()

                                    txl.assign(mma_p_accumulate, txl.uint32(0))
                                    with txl.if_(d_sq > 0), txl.then_():
                                        if mma_smem_desc == "local_hoist":
                                            qk_part0_a_local = txl.SmemDescriptor()
                                            qk_part0_a_local.init(
                                                q_full.ptr_to([0, 0]), ldo=512, sdo=64, swizzle=3
                                            )
                                            qk_part0_b_local = txl.SmemDescriptor()
                                            qk_part0_b_local.init(
                                                k_smem.ptr_to([0, 0]), ldo=512, sdo=64, swizzle=3
                                            )
                                        if mma_smem_desc == "hoist":
                                            qk_part0_a_hoist = txl.SmemDescriptor()
                                            qk_part0_a_hoist.init(
                                                q_full.ptr_to([0, 0]), ldo=512, sdo=64, swizzle=3
                                            )
                                        with txl.unroll(1) as mma_mi:
                                            with txl.unroll(1) as mma_ni:
                                                with txl.unroll(d_sq // 16) as mma_ki:
                                                    qk_part0_offset = (
                                                        mma_ki % (d_sq // 16) // 4 * 4096
                                                        + mma_mi * 4096
                                                        + mma_ki // (d_sq // 16) * 64
                                                        + mma_ki % 4 * 16
                                                    )
                                                    if mma_smem_desc == "recompute":
                                                        qk_part0_a_ptr = txl.ptr_byte_offset(
                                                            q_full.ptr_to([0, 0]),
                                                            qk_part0_offset // 8 * 16,
                                                            ty=txl.Ptr(
                                                                "bfloat16",
                                                                (q_full.ptr_to([0, 0])).ty.scope,
                                                            ),
                                                        )
                                                        qk_part0_b_ptr = txl.ptr_byte_offset(
                                                            k_smem.ptr_to([0, 0]),
                                                            qk_part0_offset // 8 * 16,
                                                            ty=txl.Ptr(
                                                                "bfloat16",
                                                                (k_smem.ptr_to([0, 0])).ty.scope,
                                                            ),
                                                        )
                                                        _mma_f16(
                                                            txl.cast(
                                                                tmem_p_col + mma_ni * 64, "uint32"
                                                            ),
                                                            _recompute_smem_desc(
                                                                qk_part0_a_ptr, 0x40004040, 0x02000000
                                                            ),
                                                            _recompute_smem_desc(
                                                                qk_part0_b_ptr, 0x40004040, 0x02000000
                                                            ),
                                                            txl.uint32(0x08200490),
                                                            txl.Or(
                                                                mma_ki != 0,
                                                                txl.cast(mma_p_accumulate, "bool"),
                                                            ),
                                                        )
                                                    elif mma_smem_desc == "encode":
                                                        qk_part0_a_encode = txl.SmemDescriptor()
                                                        qk_part0_a_encode.init(
                                                            txl.ptr_byte_offset(
                                                                q_full.ptr_to([0, 0]),
                                                                qk_part0_offset // 8 * 16,
                                                                ty=txl.Ptr(
                                                                    "bfloat16",
                                                                    (q_full.ptr_to([0, 0])).ty.scope,
                                                                ),
                                                            ),
                                                            ldo=512,
                                                            sdo=64,
                                                            swizzle=3,
                                                        )
                                                        qk_part0_b_encode = txl.SmemDescriptor()
                                                        qk_part0_b_encode.init(
                                                            txl.ptr_byte_offset(
                                                                k_smem.ptr_to([0, 0]),
                                                                qk_part0_offset // 8 * 16,
                                                                ty=txl.Ptr(
                                                                    "bfloat16",
                                                                    (k_smem.ptr_to([0, 0])).ty.scope,
                                                                ),
                                                            ),
                                                            ldo=512,
                                                            sdo=64,
                                                            swizzle=3,
                                                        )
                                                        _mma_f16(
                                                            txl.cast(
                                                                tmem_p_col + mma_ni * 64, "uint32"
                                                            ),
                                                            qk_part0_a_encode.desc,
                                                            qk_part0_b_encode.desc,
                                                            txl.uint32(0x08200490),
                                                            txl.Or(
                                                                mma_ki != 0,
                                                                txl.cast(mma_p_accumulate, "bool"),
                                                            ),
                                                        )
                                                    elif mma_smem_desc == "local_hoist":
                                                        _mma_f16(
                                                            txl.cast(
                                                                tmem_p_col + mma_ni * 64, "uint32"
                                                            ),
                                                            qk_part0_a_local.add_16B_offset(
                                                                qk_part0_offset // 8
                                                            ),
                                                            qk_part0_b_local.add_16B_offset(
                                                                qk_part0_offset // 8
                                                            ),
                                                            txl.uint32(0x08200490),
                                                            txl.Or(
                                                                mma_ki != 0,
                                                                txl.cast(mma_p_accumulate, "bool"),
                                                            ),
                                                        )
                                                    else:
                                                        _mma_f16(
                                                            txl.cast(
                                                                tmem_p_col + mma_ni * 64, "uint32"
                                                            ),
                                                            qk_part0_a_hoist.add_16B_offset(
                                                                qk_part0_offset // 8
                                                            ),
                                                            qk_k_part0_desc.add_16B_offset(
                                                                qk_part0_offset // 8
                                                            ),
                                                            txl.uint32(0x08200490),
                                                            txl.Or(
                                                                mma_ki != 0,
                                                                txl.cast(mma_p_accumulate, "bool"),
                                                            ),
                                                        )
                                        txl.assign(mma_p_accumulate, txl.uint32(1))
                                    mk.give(qk_part_done_l, k, at=(qk_stage,), owns=k_loaded(0, k + 1), completion="tcgen05")

                                    mk.take(k_part1_ready_l, k, at=(qk_stage, qk_phase), owns=k_loaded(1, k))
                                    txl.ptx.tcgen05.fence__after_thread_sync()

                                    if mma_smem_desc == "local_hoist":
                                        qk_part1_b_local = txl.SmemDescriptor()
                                        qk_part1_b_local.init(
                                            k_smem.ptr_to([0, 0]), ldo=512, sdo=64, swizzle=3
                                        )
                                    with txl.unroll(1) as mma_mi:
                                        with txl.unroll(1) as mma_ni:
                                            with txl.unroll(D_TQ // 16) as mma_ki:
                                                qk_part1_offset = (
                                                    mma_ki % (D_TQ // 16) // 4 * 4096
                                                    + mma_ni * 4096
                                                    + mma_ki // (D_TQ // 16) * 64
                                                    + mma_ki % 4 * 16
                                                    + d_sq // 64 * 4096
                                                )
                                                if mma_smem_desc == "recompute":
                                                    qk_part1_b_ptr = txl.ptr_byte_offset(
                                                        k_smem.ptr_to([0, 0]),
                                                        qk_part1_offset // 8 * 16,
                                                        ty=txl.Ptr(
                                                            "bfloat16", (k_smem.ptr_to([0, 0])).ty.scope
                                                        ),
                                                    )
                                                    _mma_f16(
                                                        txl.cast(tmem_p_col + mma_ni * 64, "uint32"),
                                                        txl.cast(q_tmem_col + mma_ki * 8, "uint32"),
                                                        _recompute_smem_desc(
                                                            qk_part1_b_ptr, 0x40004040, 0x02000000
                                                        ),
                                                        txl.uint32(0x08200490),
                                                        txl.Or(
                                                            mma_ki != 0,
                                                            txl.cast(mma_p_accumulate, "bool"),
                                                        ),
                                                    )
                                                elif mma_smem_desc == "encode":
                                                    qk_part1_b_encode = txl.SmemDescriptor()
                                                    qk_part1_b_encode.init(
                                                        txl.ptr_byte_offset(
                                                            k_smem.ptr_to([0, 0]),
                                                            qk_part1_offset // 8 * 16,
                                                            ty=txl.Ptr(
                                                                "bfloat16",
                                                                (k_smem.ptr_to([0, 0])).ty.scope,
                                                            ),
                                                        ),
                                                        ldo=512,
                                                        sdo=64,
                                                        swizzle=3,
                                                    )
                                                    _mma_f16(
                                                        txl.cast(tmem_p_col + mma_ni * 64, "uint32"),
                                                        txl.cast(q_tmem_col + mma_ki * 8, "uint32"),
                                                        qk_part1_b_encode.desc,
                                                        txl.uint32(0x08200490),
                                                        txl.Or(
                                                            mma_ki != 0,
                                                            txl.cast(mma_p_accumulate, "bool"),
                                                        ),
                                                    )
                                                elif mma_smem_desc == "local_hoist":
                                                    _mma_f16(
                                                        txl.cast(tmem_p_col + mma_ni * 64, "uint32"),
                                                        txl.cast(q_tmem_col + mma_ki * 8, "uint32"),
                                                        qk_part1_b_local.add_16B_offset(
                                                            qk_part1_offset // 8
                                                        ),
                                                        txl.uint32(0x08200490),
                                                        txl.Or(
                                                            mma_ki != 0,
                                                            txl.cast(mma_p_accumulate, "bool"),
                                                        ),
                                                    )
                                                else:
                                                    _mma_f16(
                                                        txl.cast(tmem_p_col + mma_ni * 64, "uint32"),
                                                        txl.cast(q_tmem_col + mma_ki * 8, "uint32"),
                                                        qk_k_part1_desc.add_16B_offset(
                                                            qk_part1_offset // 8
                                                        ),
                                                        txl.uint32(0x08200490),
                                                        txl.Or(
                                                            mma_ki != 0,
                                                            txl.cast(mma_p_accumulate, "bool"),
                                                        ),
                                                    )
                                    txl.assign(mma_p_accumulate, txl.uint32(1))
                                    mk.give(qk_done_l, k, at=(qk_stage,), owns=tm(tmem_p_col, 64, group=True) + k_loaded(1, k + 1),
                                            completion="tcgen05")

                            with txl.if_(k > 0), txl.then_():
                                with mk.task("mma", 0):
                                    pv_stage = ring_stage(k - 1)
                                    pv_phase = ring_phase(k - 1)
                                    mk.take(so_ready_l, k - 1, at=(pv_stage, pv_phase), owns=(s_all(),) + tm(o_tmem_col, 256, group=True))

                                    mk.take(v_part0_ready_l, k - 1, at=(pv_stage, pv_phase), owns=v_part(0, group=True))
                                    txl.ptx.tcgen05.fence__after_thread_sync()
                                    txl.assign(
                                        mma_o_accumulate,
                                        txl.if_then_else(k == 1, txl.uint32(0), txl.uint32(1)),
                                    )
                                    if mma_smem_desc == "hoist":
                                        issue_pv_mma(
                                            0, 0, 0, pv_a_part0_lo_desc.desc, pv_b_part0_lo_desc.desc
                                        )
                                        issue_pv_mma(
                                            128,
                                            0,
                                            16384,
                                            pv_a_part0_hi_desc.desc,
                                            pv_b_part0_hi_desc.desc,
                                        )
                                    else:
                                        issue_pv_mma(0, 0, 0, txl.uint64(0), txl.uint64(0))
                                        issue_pv_mma(128, 0, 16384, txl.uint64(0), txl.uint64(0))
                                    txl.assign(mma_o_accumulate, txl.uint32(1))
                                    # The last block's V part 0 travels with the last sv_done (the output staging over it, records/flashmla_sparse_prefill_head128_phase1/plan.md).
                                    mk.give(sv_part_done_l, k - 1, at=(pv_stage,), owns=v_part(0, group=True, active=k < num_k_blocks),
                                            completion="tcgen05")

                                    mk.take(v_part1_ready_l, k - 1, at=(pv_stage, pv_phase), owns=v_part(1, group=True))
                                    txl.ptx.tcgen05.fence__after_thread_sync()
                                    if mma_smem_desc == "hoist":
                                        issue_pv_mma(
                                            0,
                                            4096,
                                            4096,
                                            pv_a_part1_lo_desc.desc,
                                            pv_b_part1_lo_desc.desc,
                                        )
                                        issue_pv_mma(
                                            128,
                                            4096,
                                            20480,
                                            pv_a_part1_hi_desc.desc,
                                            pv_b_part1_hi_desc.desc,
                                        )
                                    else:
                                        issue_pv_mma(0, 4096, 4096, txl.uint64(0), txl.uint64(0))
                                        issue_pv_mma(128, 4096, 20480, txl.uint64(0), txl.uint64(0))
                                    txl.assign(mma_o_accumulate, txl.uint32(1))
                                    last = k == num_k_blocks
                                    mk.give(sv_done_l, k - 1, at=(pv_stage,),
                                            owns=v_part(1, group=True) + v_part(0, group=True, active=last) + (s_all(),)
                                            + tm(o_tmem_col, 256, group=True) + (q_front(group=True, active=last),)
                                            + tm(q_tmem_col, D_TQ // 2, group=True, active=last),
                                            completion="tcgen05")
                    txl.cuda.iket.range_end(mma_token[0])

                with txl.else_():
                    valid_mask_token = iket_range("h128-valid-mask")
                    with txl.if_(lane_idx < B_TOPK // 8), txl.then_():
                        lane_indices = txl.alloc_local((8,), "int32")
                        with txl.serial(0, num_k_blocks, unroll=False) as k:
                            with mk.task("valid-mask-block", k):
                                row_base = g_indices_base + k * B_TOPK + lane_idx * 8
                                index_read = R(indices[row_base:row_base + 8])
                                mk.take(launcher, k, owns=index_read)
                                lane_index_words = lane_indices.view("uint32")
                                txl.ptx[
                                    "ld.global.nc.L1::evict_normal.L2::evict_normal.L2::256B.v8.u32"
                                ](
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
                                abs_pos_start = k * B_TOPK
                                is_ks_valid_mask = pack_valid_mask8(
                                    lane_indices, abs_pos_start, lane_idx, topk_len, s_kv
                                )
                                valid_stage = ring_stage(k)
                                valid_phase = ring_phase(k)
                                mask_byte = W(is_k_valid[valid_stage, lane_idx:lane_idx + 1])
                                mk.take(k_valid_free_l, k - NUM_BUFS, at=(valid_stage, valid_phase ^ 1), owns=mask_byte)
                                txl.ptx.st.shared.b8(
                                    is_k_valid.ptr_to([valid_stage, lane_idx]),
                                    txl.reinterpret(is_ks_valid_mask, ty="uint8"),
                                )
                                mk.give(k_valid_ready_l, k, at=(valid_stage,), owns=mask_byte)
                                mk.give(launcher, k, owns=index_read)
                    txl.cuda.iket.range_end(valid_mask_token[0])

        roles = txl.specialize(chain_dispatch=True)
        softmax = roles.role("softmax", warps=range(0, 4), regs=144)
        k_load = roles.role("k_loader", warps=range(4, 8), regs=96)
        v_load = roles.role("v_loader", warps=range(8, 12), regs=96)
        wg3 = roles.warpgroup("wg3", warps=range(12, 16), regs=168)
        mma = roles.role("mma", warps=[12], when=cta_idx == 0, group=wg3)
        valid = roles.role("valid", warps=[13], group=wg3)
        roles.role("idle", warps=range(14, 16), group=wg3)
        with softmax:
            softmax_and_epilogue()
        with k_load:
            k_loader()
        with v_load:
            v_loader()
        with wg3:
            with mma:
                run_wg3_role(True)
            with valid:
                run_wg3_role(False)


    sparse_flashmla_prefill_head128_phase1_kernel.__annotations__ = {
        "q": txl.Tensor((s_q, h_q, d_qk), "bfloat16"),
        "kv": txl.Tensor((s_kv * stride_kv_s_kv,), "bfloat16"),
        "indices": txl.Tensor((s_q * stride_indices_s_q,), "int32"),
        "attn_sink": txl.Tensor((h_q,), "float32"),
        "topk_length": txl.Tensor((s_q,), "int32"),
        "out": txl.Tensor((s_q, h_q, D_V), "bfloat16"),
        "max_logits": txl.Tensor((s_q, h_q), "float32"),
        "lse": txl.Tensor((s_q, h_q), "float32"),
    }
    return txl.kernel()(sparse_flashmla_prefill_head128_phase1_kernel)


def get_kernel(*, backend_config=None, **kwargs: Any):
    cfg = _cfg(**kwargs)
    stride_kv_s_kv = int(kwargs.get("stride_kv_s_kv", cfg.d_qk * cfg.h_kv))
    stride_indices_s_q = int(kwargs.get("stride_indices_s_q", cfg.topk * cfg.h_kv))
    specialization = {
        "s_q": cfg.s_q,
        "s_kv": cfg.s_kv,
        "topk": cfg.topk,
        "d_qk": cfg.d_qk,
        "h_q": cfg.h_q,
        "stride_kv_s_kv": stride_kv_s_kv,
        "stride_indices_s_q": stride_indices_s_q,
        "have_attn_sink": cfg.have_attn_sink,
        "have_topk_length": cfg.have_topk_length,
        "sm_scale_div_log2": (1.0 / math.sqrt(cfg.d_qk)) * LOG_2_E,
    }
    return make_kernel(**specialization, backend_config=backend_config).func.with_attr(
        "global_symbol", KERNEL_META["name"]
    )
