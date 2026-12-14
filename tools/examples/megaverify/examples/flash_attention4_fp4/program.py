# This file is a TIRx port of code from flash-attention-fp4
# (https://github.com/hao-ai-lab/flash-attention-fp4 @ 5aa37a9680f7b76a11799b5f4846100ed5a3e6d8),
# Copyright (c) 2022, the respective contributors, as shown by
# licenses/AUTHORS.flash-attention.txt
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Block-scaled FP4/MXFP8 FlashAttention-4 forward (SM103) with MK markers
(examples/flash_attention4_fp4/plan.md). The kernel body is original.py's ``make_kernel``; the host side is
original.py's."""

import inspect
import math

import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tirx_kernels.runner import resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashattention.flash_attention4_fp4 import (
    BLK_M,
    BLK_N,
    BUFFER_ALIGN,
    EMPTY_WARP,
    EPI_STAGE,
    EPILOGUE_WARP,
    EXPECTED_KV_STAGE,
    IDESC_BLOCK32_BASE,
    IDESC_NVFP4,
    IDESC_PV_BF16,
    IDESC_PV_FP8,
    KV_L2_PREFETCH_DISTANCE,
    KV_L2_PREFETCH_MAX_STAGES,
    LOAD_WARP,
    MMA_F8F6F4,
    MMA_F16,
    MMA_MXF4NVF4_4X,
    MMA_MXF8F6F4_1X,
    MMA_WARP,
    NEG_INF,
    NUM_WARPS,
    Q_STAGE,
    TCGEN05_CP,
    TMA_G2S_4D,
    TMA_G2S_5D,
    TMA_PREFETCH_4D,
    TMA_S2G_4D,
    TMEM_ALLOC,
    TMEM_COLS,
    TMEM_DEALLOC,
    TMEM_LD_RED_X32,
    TMEM_LD_X16,
    TMEM_RELINQUISH,
    TMEM_ST_X16,
    Spec,
    _check_shape,
    _l2_swizzle,
    _select_reg_level,
    ceildiv,
)

R, W = mk.permission.R, mk.permission.W


def make_kernel(
    spec: Spec,
    batch_size,
    seq_len_q,
    seq_len_kv,
    num_qo_heads,
    num_kv_heads,
    num_sms,
    *,
    backend_config=None,
):
    """Trace the kernel for one specialization."""
    import inspect

    D, DV = spec.head_dim, spec.head_dim_v
    gqa = spec.qhead_per_kvhead
    heads = num_qo_heads  # unpacked GQA: one Q head per tile
    num_m_blocks = ceildiv(seq_len_q, Q_STAGE * BLK_M)
    num_tiles = batch_size * heads * num_m_blocks
    grid = min(num_sms, num_tiles) if spec.is_persistent else num_tiles
    is_causal = spec.is_causal
    quant_pv = spec.quant_pv
    pv_format, qk_format = spec.pv_format, spec.qk_format
    kv_stage = spec.kv_stage
    assert kv_stage == EXPECTED_KV_STAGE[(qk_format, pv_format, D)], (
        kv_stage,
        qk_format,
        pv_format,
        D,
    )
    QK_KT, PV_KT = spec.qk_k_tiles, spec.pv_k_tiles
    SF_TILE_K = D // (4 * spec.sf_vec_size)
    SF_TILE_K_PV = BLK_N // (4 * spec.sf_vec_size_pv) if quant_pv else 0
    P_COLS = BLK_N * spec.p_width // 32
    P_REP = spec.p_store_rep
    P_CHUNKS = spec.p_store_chunks
    P_SPLIT = spec.p_store_split
    PV_SPLIT = spec.p_split
    max_offset = {"nvfp4": math.log2(6.0), "mxfp8": math.log2(448.0)}.get(pv_format, 0.0)
    rescale_threshold = 0.0 if quant_pv else 8.0
    q_stage_bytes, k_stage_bytes, v_stage_bytes = (
        spec.q_stage_bytes,
        spec.k_stage_bytes,
        spec.v_stage_bytes,
    )
    kv_slot_bytes = (
        max(k_stage_bytes, v_stage_bytes) if (spec.k_aliases_v or spec.v_aliases_k) else None
    )
    o_stage_bytes = spec.o_stage_bytes
    sfq_chunk_bytes = 512 * SF_TILE_K
    kv_prefetch = KV_L2_PREFETCH_DISTANCE if kv_stage <= KV_L2_PREFETCH_MAX_STAGES else 0
    sfv_chunk_bytes = 512 * SF_TILE_K_PV
    # smem descriptor fields (16 B units); hi words match the export: 0x80004020 / 0xC0004010 / 0x40004040.
    qk_row_bytes = D * spec.q_width // 8
    QK_SWIZZLE = {32: 1, 64: 2, 128: 3}[qk_row_bytes]
    QK_SBO = 8 * qk_row_bytes // 16
    if pv_format in ("bf16", "fp8"):  # MN-major V: rows of min(DV, 64 bf16 | DV e4m3) elements
        v_row_bytes = min(DV, 64) * 2 if pv_format == "bf16" else DV
        v_k_step16 = (
            spec.pv_mma_k * v_row_bytes // 16
        )  # +0x80 (bf16), +0x100 / +0x80 (e4m3 d128 / d64)
        # LBO (export `or.b32 lo, 1024 << 16` for bf16 d128): the 16 KB stride between the two 64-column
        # swizzle-atom halves along N; a single-atom V (e4m3, or DV = 64) carries 0.
        V_LBO = 1024 if (pv_format == "bf16" and DV == 128) else 0
    else:  # K-major V: rows of 128 keys
        v_row_bytes = BLK_N * spec.v_width // 8
        v_k_step16 = 2  # 32 B per K tile
        V_LBO = 1  # K-major swizzled: unused, written as 1 like Q/K (export `or.b32 lo, 65536`)
    V_SWIZZLE = {32: 1, 64: 2, 128: 3}[v_row_bytes]
    V_SBO = 8 * v_row_bytes // 16
    v_half_bytes = 128 * 128 if pv_format == "bf16" else 0  # bf16 V: 64-column halves
    # TMEM columns (:243-258, :1594-1700), allocation base asserted 0.
    TMEM_S = spec.tmem_s_offset
    TMEM_O = spec.tmem_o_offset
    TMEM_P = spec.tmem_p_offset
    TMEM_SFQ = [TMEM_S[1], TMEM_S[0]]
    TMEM_SFK = [TMEM_S[1] + 4 * QK_KT, TMEM_S[0] + 4 * QK_KT]
    TMEM_SFP = [TMEM_S[0], TMEM_S[1]]
    TMEM_SFV = [TMEM_S[0] + 4 * SF_TILE_K_PV, TMEM_S[1] + 4 * SF_TILE_K_PV]
    l2_swizzle = _l2_swizzle(seq_len_kv, D, DV, max(spec.k_width // 8, 1))
    n_block_max_all = ceildiv(seq_len_kv, BLK_N)

    params = [
        ("tmap_q", txl.Ptr(txl.TensorMap)),
        ("tmap_k", txl.Ptr(txl.TensorMap)),
        ("tmap_v", txl.Ptr(txl.TensorMap)),
        ("tmap_o", txl.Ptr(txl.TensorMap)),
        ("tmap_sfq", txl.Ptr(txl.TensorMap)),
        ("tmap_sfk", txl.Ptr(txl.TensorMap)),
    ]
    if quant_pv:
        params.append(("tmap_sfv", txl.Ptr(txl.TensorMap)))
    params.append(("softmax_scale_log2", "float32"))
    names = tuple(n for n, _ in params)

    def body(tmap_q, tmap_k, tmap_v, tmap_o, tmap_sfq, tmap_sfk, tmap_sfv, softmax_scale_log2):
        warp = txl.warp_id()
        tid = txl.thread_id()
        tidx = tid & 127  # row within the warpgroup
        warp_in_wg = warp & 3
        lane_base = warp_in_wg * 32  # TMEM lane quarter of this warp

        # ---- SharedStorage (:1139-1192), declaration order -----------------------------------
        smem = txl.smem_pool()
        q_load = txl.Pipeline(smem, Q_STAGE, full="tma", empty="tcgen05")
        kv_load = txl.Pipeline(smem, kv_stage, full="tma", empty="tcgen05")
        P_full_O_rescaled = txl.MBarrier(smem, 2)
        P_full_O_rescaled.init(256)
        S_full = txl.TCGen05Bar(smem, 2)
        S_full.init(1)
        O_full = txl.TCGen05Bar(smem, 2)
        O_full.init(1)
        softmax_corr = txl.Pipeline(
            smem, 2, full="mbar", empty="mbar", init_full=128, init_empty=128
        )
        corr_epi = txl.Pipeline(smem, 2, full="mbar", empty="mbar", init_full=128, init_empty=32)
        tmem_dealloc = txl.MBarrier(smem, 1)
        tmem_dealloc.init(384)
        P_full_2 = txl.MBarrier(smem, 2)
        P_full_2.init(128)
        sfqk_load = txl.MBarrier(smem, 2)
        sfqk_load.init(128)
        tmem_holding = smem.alloc((1,), "uint32")
        sScale = smem.alloc((Q_STAGE * BLK_M * 2,), "float32", align=BUFFER_ALIGN)
        sO = smem.alloc((EPI_STAGE * o_stage_bytes,), "uint8", align=BUFFER_ALIGN)
        sQ = smem.alloc((Q_STAGE * q_stage_bytes,), "uint8", align=BUFFER_ALIGN)
        if kv_slot_bytes is not None:
            sKV = smem.alloc((kv_stage * kv_slot_bytes,), "uint8", align=BUFFER_ALIGN)
            sK = sV = sKV
        else:
            sK = smem.alloc((kv_stage * k_stage_bytes,), "uint8", align=BUFFER_ALIGN)
            sV = smem.alloc((kv_stage * v_stage_bytes,), "uint8", align=BUFFER_ALIGN)
        sSFQ = smem.alloc((Q_STAGE * sfq_chunk_bytes,), "uint8", align=BUFFER_ALIGN)
        sSFK = smem.alloc((kv_stage * sfq_chunk_bytes,), "uint8", align=BUFFER_ALIGN)
        if quant_pv:
            sSFP = smem.alloc((Q_STAGE * sfv_chunk_bytes,), "uint8", align=BUFFER_ALIGN)
            sSFV = smem.alloc((kv_stage * sfv_chunk_bytes,), "uint8", align=BUFFER_ALIGN)

        def k_slot_off(slot):
            return slot * (kv_slot_bytes if kv_slot_bytes is not None else k_stage_bytes)

        def v_slot_off(slot):
            return slot * (kv_slot_bytes if kv_slot_bytes is not None else v_stage_bytes)

        # ---- prologue (:1392-1514) -------------------------------------------------------------
        with txl.if_(warp == 0), txl.then_():
            for tm in (tmap_q, tmap_k, tmap_v, tmap_o, tmap_sfq, tmap_sfk) + (
                (tmap_sfv,) if quant_pv else ()
            ):
                txl.ptx.prefetch.tensormap(txl.address_of(tm))
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        # ---- links and regions (records/flash_attention4_fp4/plan.md) -------------------------------------------------------
        launcher = mk.link()
        q_full = mk.link(mk.contracts.Mbarrier, q_load.full)
        q_empty = mk.link(mk.contracts.Mbarrier, q_load.empty)
        kv_full = mk.link(mk.contracts.Mbarrier, kv_load.full)
        kv_empty = mk.link(mk.contracts.Mbarrier, kv_load.empty)
        score_full = mk.link(mk.contracts.Mbarrier, S_full)
        output_full = mk.link(mk.contracts.Mbarrier, O_full)
        p_first = mk.link(mk.contracts.Mbarrier, P_full_O_rescaled)
        p_last = mk.link(mk.contracts.Mbarrier, P_full_2)
        scale_free = mk.link(mk.contracts.Mbarrier, sfqk_load)
        stats_full = mk.link(mk.contracts.Mbarrier, softmax_corr.full)
        stats_free = mk.link(mk.contracts.Mbarrier, softmax_corr.empty)
        stage_full = mk.link(mk.contracts.Mbarrier, corr_epi.full)
        stage_empty = mk.link(mk.contracts.Mbarrier, corr_epi.empty)

        # SL[s]: the low columns of S[s], holding the Q/K scales of stage 1 - s and the P/V scales of stage s.
        SL_COLS = max(4 * QK_KT + 4 * SF_TILE_K, 8 * SF_TILE_K_PV if quant_pv else 0)
        P_FIRST = P_SPLIT * P_REP  # P[s]'s first publication

        def tm(first, last, warp=None):
            """Tensor Memory columns [first, last) of every lane quarter, or of one warp's quarter."""
            if warp is None:
                return tuple(W((tmem_holding, r, r + 32, first, last)) for r in range(0, 128, 32))
            return (W((tmem_holding, warp * 32, warp * 32 + 32, first, last)),)

        def score(stage, **kw):
            """S[stage] with P[stage] in its upper half and the scale copies in its low columns."""
            return tm(stage * BLK_N, (stage + 1) * BLK_N, **kw)

        def scale_cols(stage, width=SL_COLS, **kw):
            """SL[stage], or its first ``width`` columns."""
            return tm(stage * BLK_N, stage * BLK_N + width, **kw)

        def mma_columns():
            """What the MMA warp holds between tiles: both score regions (with the scale copies) and the P scales."""
            return score(0) + score(1) + p_scales(0) + p_scales(1)

        def p_part1(stage, **kw):
            return tm(stage * BLK_N + BLK_N // 2, stage * BLK_N + BLK_N // 2 + P_FIRST, **kw)

        def score_rest(stage, **kw):
            """S[stage] but SL[stage] and P[stage]'s first part: what the second P publication returns."""
            return (tm(stage * BLK_N + SL_COLS, stage * BLK_N + BLK_N // 2, **kw)
                    + tm(stage * BLK_N + BLK_N // 2 + P_FIRST, (stage + 1) * BLK_N, **kw))

        def output(stage, **kw):
            return tm(TMEM_O[0] + stage * DV, TMEM_O[0] + (stage + 1) * DV, **kw)  # TMEM_O[s] = TMEM_O[0] + DV s

        def q_stage(stage):
            return (W(sQ[stage * q_stage_bytes:(stage + 1) * q_stage_bytes]),
                    W(sSFQ[stage * sfq_chunk_bytes:(stage + 1) * sfq_chunk_bytes]))

        def kv_slot(slot):
            """A whole K/V ring slot: which operand a load writes alternates in one ring."""
            if kv_slot_bytes is not None:
                parts = (W(sKV[slot * kv_slot_bytes:(slot + 1) * kv_slot_bytes]),)
            else:
                parts = (W(sK[slot * k_stage_bytes:(slot + 1) * k_stage_bytes]),
                         W(sV[slot * v_stage_bytes:(slot + 1) * v_stage_bytes]))
            parts += (W(sSFK[slot * sfq_chunk_bytes:(slot + 1) * sfq_chunk_bytes]),)
            if quant_pv:
                parts += (W(sSFV[slot * sfv_chunk_bytes:(slot + 1) * sfv_chunk_bytes]),)
            return parts

        def p_scales(stage):
            """The P scales of ``stage`` (quantized V), written by its whole softmax warpgroup."""
            if not quant_pv:
                return ()
            return (W(sSFP[stage * sfv_chunk_bytes:(stage + 1) * sfv_chunk_bytes]),)

        def staged_output(stage):
            return (W(sO[stage * o_stage_bytes:(stage + 1) * o_stage_bytes]),)

        def stats_cell(stage):
            """The sScale cell of this thread's row of Q stage ``stage`` (rescale factor, then row sum)."""
            return W(sScale[stage * BLK_M + tidx:stage * BLK_M + tidx + 1])

        def tile_of(sched):
            return (sched.batch_idx * heads + sched.head_idx) * num_m_blocks + sched.m_block_idx

        # Launch handoff ids: tile * 8 + k per tile (Q stages 0-1, O boxes 2-3, the MMA's columns 4), then the
        # seeds, then the K/V boxes.
        def kv_round(tile, n, is_v):
            return num_tiles * 8 + 8 + (tile * n_block_max_all + n) * 2 + is_v

        def rows(first, count, extent):
            return (txl.min(first, extent), txl.min(first + count, extent))

        def sf_box(tm_, block, blocks, head, batch):
            """The 5-D scale-factor box of 128-row block ``block`` (clipped to the tensor's ``blocks``)."""
            if SF_TILE_K == 2:
                return R((tm_, (0, 256), (0, 2), rows(block, 1, blocks), (head, head + 1), (batch, batch + 1)))
            return R((tm_, (0, 256), rows(block, 1, blocks), (0, 1), (head, head + 1), (batch, batch + 1)))

        # The empty rings' and the statistics cells' first phase is the barrier's initial one (the waits start at
        # parity 1): the launch gives each stage.
        for stage in range(Q_STAGE):
            mk.give(q_empty, stage, at=(stage, 0), owns=q_stage(stage), completion="init")
            mk.give(stats_free, stage, at=(stage, 0), owns=W(sScale[stage * BLK_M:(stage + 1) * BLK_M]),
                    completion="init")
        for stage in range(EPI_STAGE):
            mk.give(stage_empty, stage, at=(stage, 0), owns=staged_output(stage), completion="init")
        for slot in range(kv_stage):
            mk.give(kv_empty, slot, at=(slot, 0), owns=kv_slot(slot), completion="init")

        # ---- shared helpers --------------------------------------------------------------------
        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def tmem(lane, col):
            return txl.cuda.get_tmem_addr(txl.uint32(0), lane, col)

        def smem_u32(ptr):
            return txl.cuda.cvta_generic_to_shared(ptr)

        def n_block_max_of(m_block):
            if not is_causal:
                return n_block_max_all
            n_idx = (m_block + 1) * (Q_STAGE * BLK_M) + (seq_len_kv - seq_len_q)
            return txl.min(n_block_max_all, ceildiv(n_idx, BLK_N))

        def n_block_min_causal_of(m_block):
            n_idx = m_block * (Q_STAGE * BLK_M) + (seq_len_kv - seq_len_q)
            return txl.max(0, n_idx // BLK_N)

        def make_scheduler(prefix):
            if is_causal:
                return txl.FlashAttentionLPTScheduler(
                    prefix,
                    num_batches=batch_size,
                    num_heads=heads,
                    num_m_blocks=num_m_blocks,
                    l2_swizzle=l2_swizzle,
                )
            return txl.FlashAttentionLinearScheduler(
                prefix,
                num_batches=batch_size,
                num_heads=heads,
                num_m_blocks=num_m_blocks,
                num_ctas=grid,
            )

        def fma_f32x2(vals, idx, mul_lo, mul_hi, add_lo, add_hi):
            """(vals[idx], vals[idx+1]) = fma.rn.f32x2((..), (mul), (add))."""
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            addend = txl.local_scalar("uint64")
            txl.ptx.mov.b64(packed, vals[idx], vals[idx + 1])
            txl.ptx.mov.b64(rhs, mul_lo, mul_hi)
            txl.ptx.mov.b64(addend, add_lo, add_hi)
            txl.ptx.fma.rn.f32x2(packed, packed, rhs, addend)
            txl.ptx.mov.b64(vals[idx], vals[idx + 1], packed)

        def mul_f32x2(vals, idx, m):
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            txl.ptx.mov.b64(packed, vals[idx], vals[idx + 1])
            txl.ptx.mov.b64(rhs, m, m)
            txl.ptx.mul.rn.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(vals[idx], vals[idx + 1], packed)

        def reduce_max(vals, base, n, init=None):
            """utils.py:410-432 (3-input max tree over vals[base:base+n])."""
            l = txl.alloc_local([4], "float32")
            if init is None:
                txl.ptx.max.f32(l[0], vals[base], vals[base + 1])
            else:
                txl.ptx.max.f32(l[0], init, vals[base], vals[base + 1])
            for j in range(1, 4):
                txl.ptx.max.f32(l[j], vals[base + 2 * j], vals[base + 2 * j + 1])
            for i in range(8, n, 8):
                for j in range(4):
                    txl.ptx.max.f32(l[j], l[j], vals[base + i + 2 * j], vals[base + i + 2 * j + 1])
            out = txl.local_scalar("float32")
            txl.ptx.max.f32(l[0], l[0], l[1])
            txl.ptx.max.f32(out, l[0], l[2], l[3])
            return out

        def reduce_sum(vals, base, n, init=None):
            """utils.py:455-473 (packed add.rn.f32x2 tree over vals[base:base+n])."""
            acc = txl.alloc_local([8], "float32")
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            for j in range(4):
                txl.assign(acc[2 * j], vals[base + 2 * j])
                txl.assign(acc[2 * j + 1], vals[base + 2 * j + 1])
            if init is not None:
                txl.ptx.mov.b64(packed, init, txl.float32(0.0))
                txl.ptx.mov.b64(rhs, vals[base], vals[base + 1])
                txl.ptx.add.rn.f32x2(packed, packed, rhs)
                txl.ptx.mov.b64(acc[0], acc[1], packed)
            for i in range(8, n, 8):
                for j in range(4):
                    txl.ptx.mov.b64(packed, acc[2 * j], acc[2 * j + 1])
                    txl.ptx.mov.b64(rhs, vals[base + i + 2 * j], vals[base + i + 2 * j + 1])
                    txl.ptx.add.rn.f32x2(packed, packed, rhs)
                    txl.ptx.mov.b64(acc[2 * j], acc[2 * j + 1], packed)
            for lo, hi in ((0, 2), (4, 6), (0, 4)):
                txl.ptx.mov.b64(packed, acc[lo], acc[lo + 1])
                txl.ptx.mov.b64(rhs, acc[hi], acc[hi + 1])
                txl.ptx.add.rn.f32x2(packed, packed, rhs)
                txl.ptx.mov.b64(acc[lo], acc[lo + 1], packed)
            out = txl.local_scalar("float32")
            txl.ptx.add.f32(out, acc[0], acc[1])
            return out

        def pack_e4m3x4(word, f0, f1, f2, f3):
            lo = txl.local_scalar("uint16")
            hi = txl.local_scalar("uint16")
            txl.ptx.cvt.rn.satfinite.e4m3x2.f32(lo, f1, f0)
            txl.ptx.cvt.rn.satfinite.e4m3x2.f32(hi, f3, f2)
            txl.ptx.mov.b32(word, lo, hi)

        def pack_ue8m0x4(word, f0, f1, f2, f3):
            lo = txl.local_scalar("uint16")
            hi = txl.local_scalar("uint16")
            txl.ptx.cvt.rz.satfinite.ue8m0x2.f32(lo, f1, f0)
            txl.ptx.cvt.rz.satfinite.ue8m0x2.f32(hi, f3, f2)
            txl.ptx.mov.b32(word, lo, hi)

        def pack_e2m1x8(word, vals, base):
            bytes_ = txl.alloc_local([4], "uint8")
            for j in range(4):
                txl.ptx.cvt.rn.satfinite.e2m1x2.f32(
                    bytes_[j], vals[base + 2 * j + 1], vals[base + 2 * j]
                )
            txl.assign(
                word,
                txl.bitwise_or(
                    txl.bitwise_or(
                        txl.cast(bytes_[0], "uint32"),
                        txl.shift_left(txl.cast(bytes_[1], "uint32"), txl.uint32(8)),
                    ),
                    txl.bitwise_or(
                        txl.shift_left(txl.cast(bytes_[2], "uint32"), txl.uint32(16)),
                        txl.shift_left(txl.cast(bytes_[3], "uint32"), txl.uint32(24)),
                    ),
                ),
            )

        # ---- roles (:1737-1963) ----------------------------------------------------------------
        sp = txl.specialize(chain_dispatch=True)
        r_softmax = sp.role("softmax", warps=list(range(8)), regs=spec.num_regs_softmax)
        r_correction = sp.role("correction", warps=[8, 9, 10, 11], regs=spec.num_regs_correction)
        wg3 = sp.warpgroup("wg3", warps=range(12, 16), regs=spec.num_regs_other)
        r_mma = sp.role("mma", warps=[MMA_WARP], group=wg3)
        r_epi = sp.role("epilogue", warps=[EPILOGUE_WARP], group=wg3)
        r_load = sp.role("load", warps=[LOAD_WARP], group=wg3)
        r_idle = sp.role("idle", warps=[EMPTY_WARP], group=wg3)

        with wg3:
            with r_idle:
                pass

            # ============================ load warp 14 (:1967-2235) ===========================
            with r_load:
                q_phase = txl.local_scalar("int32", init=1)
                kv = txl.PipelineState(kv_stage, phase=1)
                sched = make_scheduler("sched_load")
                sched.init(txl.cta_id())
                with txl.while_(sched.valid()):
                    m_block = sched.m_block_idx
                    head = sched.head_idx
                    batch = sched.batch_idx
                    kv_head = head // gqa
                    n_max = txl.local_scalar("int32", init=n_block_max_of(m_block))
                    tile = tile_of(sched)

                    def sf_coords(block):
                        # 5-D SF coordinates: the 128-row block index sits on dim 2 when a tile
                        # spans two 512 B chunks and on dim 1 when it spans one (sketch, fact 7).
                        if SF_TILE_K == 2:
                            return (txl.int32(0), txl.int32(0), txl.cast(block, "int32"))
                        return (txl.int32(0), txl.cast(block, "int32"), txl.int32(0))

                    def load_q(stage):
                      block = m_block * 2 + stage
                      with mk.task("load_query", (tile, stage)):
                        mk.take(q_empty, stage, at=(stage, q_phase), owns=q_stage(stage))
                        # The TMA source boxes: the copies read them after the issue, so they stay with this task.
                        mk.take(launcher, tile * 8 + stage,
                                owns=(R((tmap_q, (0, qk_row_bytes), rows(block * BLK_M, BLK_M, seq_len_q),
                                         (head, head + 1), (batch, batch + 1))),
                                      sf_box(tmap_sfq, block, seq_len_q // BLK_M, head, batch)))
                        with txl.if_(elected()), txl.then_():
                            mk.give(q_full, stage, at=(stage,), owns=(), completion="target", tx=spec.tma_bytes_q)
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[TMA_G2S_4D](
                                sQ.ptr_to([stage * q_stage_bytes]),
                                txl.address_of(tmap_q),
                                txl.int32(0),
                                txl.cast(block * BLK_M, "int32"),
                                txl.cast(head, "int32"),
                                txl.cast(batch, "int32"),
                                smem_u32(q_load.full.ptr_to([stage])),
                                txl.uint64(0),
                            )
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[TMA_G2S_5D](
                                sSFQ.ptr_to([stage * sfq_chunk_bytes]),
                                txl.address_of(tmap_sfq),
                                *sf_coords(block),
                                txl.cast(head, "int32"),
                                txl.cast(batch, "int32"),
                                smem_u32(q_load.full.ptr_to([stage])),
                                txl.uint64(0),
                            )
                            mk.give(q_full, stage, at=(stage,), owns=q_stage(stage), completion="target")

                    def prefetch_kv(n):
                        """L2 prefetch of K/V block n (no smem): covers cold-L2 latency the ring cannot."""
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[TMA_PREFETCH_4D](
                                txl.address_of(tmap_k),
                                txl.int32(0),
                                txl.cast(n * BLK_N, "int32"),
                                txl.cast(kv_head, "int32"),
                                txl.cast(batch, "int32"),
                            )
                            if pv_format == "bf16":
                                for half in range(DV // 64):
                                    txl.ptx[TMA_PREFETCH_4D](
                                        txl.address_of(tmap_v),
                                        txl.int32(64 * half),
                                        txl.cast(n * BLK_N, "int32"),
                                        txl.cast(kv_head, "int32"),
                                        txl.cast(batch, "int32"),
                                    )
                            elif pv_format == "fp8":
                                txl.ptx[TMA_PREFETCH_4D](
                                    txl.address_of(tmap_v),
                                    txl.int32(0),
                                    txl.cast(n * BLK_N, "int32"),
                                    txl.cast(kv_head, "int32"),
                                    txl.cast(batch, "int32"),
                                )
                            else:
                                key_units = BLK_N // 2 if pv_format == "nvfp4" else BLK_N
                                txl.ptx[TMA_PREFETCH_4D](
                                    txl.address_of(tmap_v),
                                    txl.cast(n * key_units, "int32"),
                                    txl.int32(0),
                                    txl.cast(kv_head, "int32"),
                                    txl.cast(batch, "int32"),
                                )

                    def load_k(n):
                      slot = kv.stage
                      with mk.task("load_key_value", (tile, n, 0)):
                        mk.take(kv_empty, slot, at=(slot, kv.phase), owns=kv_slot(slot))
                        mk.take(launcher, kv_round(tile, n, 0),
                                owns=(R((tmap_k, (0, qk_row_bytes), (n * BLK_N, n * BLK_N + BLK_N),
                                         (kv_head, kv_head + 1), (batch, batch + 1))),
                                      sf_box(tmap_sfk, n, seq_len_kv // BLK_N, kv_head, batch)))
                        with txl.if_(elected()), txl.then_():
                            mk.give(kv_full, slot, at=(slot,), owns=(), completion="target", tx=spec.tma_bytes_k)
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[TMA_G2S_4D](
                                sK.ptr_to([k_slot_off(slot)]),
                                txl.address_of(tmap_k),
                                txl.int32(0),
                                txl.cast(n * BLK_N, "int32"),
                                txl.cast(kv_head, "int32"),
                                txl.cast(batch, "int32"),
                                smem_u32(kv_load.full.ptr_to([slot])),
                                txl.uint64(0),
                            )
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[TMA_G2S_5D](
                                sSFK.ptr_to([slot * sfq_chunk_bytes]),
                                txl.address_of(tmap_sfk),
                                *sf_coords(n),
                                txl.cast(kv_head, "int32"),
                                txl.cast(batch, "int32"),
                                smem_u32(kv_load.full.ptr_to([slot])),
                                txl.uint64(0),
                            )
                            mk.give(kv_full, slot, at=(slot,), owns=kv_slot(slot), completion="target")
                      kv.advance()

                    def v_source(n):
                        """The V (and V scale) boxes a load of block ``n`` reads."""
                        heads_ = ((kv_head, kv_head + 1), (batch, batch + 1))
                        if pv_format in ("bf16", "fp8"):
                            return (R((tmap_v, (0, DV), (n * BLK_N, n * BLK_N + BLK_N), *heads_)),)
                        units = BLK_N // 2 if pv_format == "nvfp4" else BLK_N
                        if pv_format == "nvfp4":
                            sfv = ((0, 256), (n * 2, n * 2 + 2), (0, 1))
                        else:
                            sfv = ((0, 256), (0, 1), (n, n + 1))
                        return (R((tmap_v, (n * units, n * units + units), (0, DV), *heads_)),
                                R((tmap_sfv, *sfv, *heads_)))

                    def load_v(n):
                      slot = kv.stage
                      with mk.task("load_key_value", (tile, n, 1)):
                        mk.take(kv_empty, slot, at=(slot, kv.phase), owns=kv_slot(slot))
                        mk.take(launcher, kv_round(tile, n, 1), owns=v_source(n))
                        with txl.if_(elected()), txl.then_():
                            mk.give(kv_full, slot, at=(slot,), owns=(), completion="target", tx=spec.tma_bytes_v)
                        if pv_format == "bf16":
                            for half in range(DV // 64):
                                with txl.if_(elected()), txl.then_():
                                    txl.ptx[TMA_G2S_4D](
                                        sV.ptr_to([v_slot_off(slot) + half * v_half_bytes]),
                                        txl.address_of(tmap_v),
                                        txl.int32(64 * half),
                                        txl.cast(n * BLK_N, "int32"),
                                        txl.cast(kv_head, "int32"),
                                        txl.cast(batch, "int32"),
                                        smem_u32(kv_load.full.ptr_to([slot])),
                                        txl.uint64(0),
                                    )
                                    if half == DV // 64 - 1:
                                        mk.give(kv_full, slot, at=(slot,), owns=kv_slot(slot), completion="target")
                        elif pv_format == "fp8":
                            with txl.if_(elected()), txl.then_():
                                txl.ptx[TMA_G2S_4D](
                                    sV.ptr_to([v_slot_off(slot)]),
                                    txl.address_of(tmap_v),
                                    txl.int32(0),
                                    txl.cast(n * BLK_N, "int32"),
                                    txl.cast(kv_head, "int32"),
                                    txl.cast(batch, "int32"),
                                    smem_u32(kv_load.full.ptr_to([slot])),
                                    txl.uint64(0),
                                )
                                mk.give(kv_full, slot, at=(slot,), owns=kv_slot(slot), completion="target")
                        else:  # K-major V: the key block is the innermost coordinate (bytes for FP4)
                            key_units = BLK_N // 2 if pv_format == "nvfp4" else BLK_N
                            with txl.if_(elected()), txl.then_():
                                txl.ptx[TMA_G2S_4D](
                                    sV.ptr_to([v_slot_off(slot)]),
                                    txl.address_of(tmap_v),
                                    txl.cast(n * key_units, "int32"),
                                    txl.int32(0),
                                    txl.cast(kv_head, "int32"),
                                    txl.cast(batch, "int32"),
                                    smem_u32(kv_load.full.ptr_to([slot])),
                                    txl.uint64(0),
                                )
                            if pv_format == "nvfp4":
                                sfv_coords = (txl.int32(0), txl.cast(n * 2, "int32"), txl.int32(0))
                            else:
                                sfv_coords = (txl.int32(0), txl.int32(0), txl.cast(n, "int32"))
                            with txl.if_(elected()), txl.then_():
                                txl.ptx[TMA_G2S_5D](
                                    sSFV.ptr_to([slot * sfv_chunk_bytes]),
                                    txl.address_of(tmap_sfv),
                                    *sfv_coords,
                                    txl.cast(kv_head, "int32"),
                                    txl.cast(batch, "int32"),
                                    smem_u32(kv_load.full.ptr_to([slot])),
                                    txl.uint64(0),
                                )
                                mk.give(kv_full, slot, at=(slot,), owns=kv_slot(slot), completion="target")
                      kv.advance()

                    if kv_prefetch:
                        for d in range(1, kv_prefetch + 1):
                            with txl.if_(n_max - d >= 0), txl.then_():
                                prefetch_kv(n_max - d)
                    load_q(0)
                    load_k(n_max - 1)
                    load_q(1)
                    txl.assign(q_phase, q_phase ^ 1)
                    load_v(n_max - 1)
                    with txl.serial(n_max - 1, unroll=False) as i:
                        n = n_max - 2 - i
                        if kv_prefetch:
                            with txl.if_(n - kv_prefetch >= 0), txl.then_():
                                prefetch_kv(n - kv_prefetch)
                        load_k(n)
                        load_v(n)
                    sched.next_tile()

            # ============================ MMA warp 12 (:1787-1843, :2238-2722) ================
            with r_mma:
                txl.ptx[TMEM_ALLOC](txl.address_of(tmem_holding[0]), txl.uint32(TMEM_COLS))
                txl.cuda.warp_sync()
                tmem_base = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(tmem_base, tmem_holding.ptr_to([0]))
                txl.cuda.trap_when_assert_failed(tmem_base == txl.uint32(0))

                # hoisted, lo-uniform descriptors for stage/slot 0 (bh:1224-1554)
                def make_desc(ptr, ldo, sdo, swizzle, uniform_lo=True):
                    desc = txl.SmemDescriptor()
                    desc.init(ptr, ldo=ldo, sdo=sdo, swizzle=swizzle)
                    if uniform_lo:
                        desc.make_lo_uniform()
                    return desc

                desc_q = make_desc(sQ.ptr_to([0]), 1, QK_SBO, QK_SWIZZLE)
                desc_k = make_desc(sK.ptr_to([0]), 1, QK_SBO, QK_SWIZZLE)
                desc_v = make_desc(sV.ptr_to([0]), V_LBO, V_SBO, V_SWIZZLE)
                desc_sfq = make_desc(sSFQ.ptr_to([0]), 0, 8, 0, uniform_lo=False)
                desc_sfk = make_desc(sSFK.ptr_to([0]), 0, 8, 0, uniform_lo=False)
                if quant_pv:
                    desc_sfp = make_desc(sSFP.ptr_to([0]), 0, 8, 0, uniform_lo=False)
                    desc_sfv = make_desc(sSFV.ptr_to([0]), 0, 8, 0, uniform_lo=False)

                def desc_at(desc, off16):
                    return desc.add_16B_offset(off16)

                def cp_sf_chunks(desc, stride_bytes, slot, chunks, col_base):
                    for c in range(chunks):
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[TCGEN05_CP](
                                txl.uint32(col_base + 4 * c),
                                desc_at(desc, slot * (stride_bytes // 16) + 32 * c),
                            )

                def gemm_qk(stage, slot):
                    a_base = stage * (q_stage_bytes // 16)
                    b_base = slot * (k_slot_off(1) // 16)
                    for kt in range(QK_KT):
                        with txl.if_(elected()), txl.then_():
                            if qk_format == "nvfp4":
                                txl.ptx[MMA_MXF4NVF4_4X](
                                    txl.uint32(TMEM_S[stage]),
                                    desc_at(desc_q, a_base + 2 * kt),
                                    desc_at(desc_k, b_base + 2 * kt),
                                    txl.uint32(IDESC_NVFP4),
                                    txl.uint32(TMEM_SFQ[stage] + 4 * kt),
                                    txl.uint32(TMEM_SFK[stage] + 4 * kt),
                                    kt != 0,
                                )
                            else:  # bh:1191-1220: per-K sf_id in the idesc and the SF address top bits
                                txl.ptx[MMA_MXF8F6F4_1X](
                                    txl.uint32(TMEM_S[stage]),
                                    desc_at(desc_q, a_base + 2 * kt),
                                    desc_at(desc_k, b_base + 2 * kt),
                                    txl.uint32(IDESC_BLOCK32_BASE | (kt << 29) | (kt << 4)),
                                    txl.uint32(TMEM_SFQ[stage] | (kt << 30)),
                                    txl.uint32(TMEM_SFK[stage] | (kt << 30)),
                                    kt != 0,
                                )

                def gemm_pv(stage, slot, acc, p_phase):
                    b_base = slot * (v_slot_off(1) // 16)

                    def issue(kt):
                        enable = True if kt != 0 else txl.cast(acc, "bool")
                        a_tmem = txl.uint32(TMEM_P[stage] + 8 * kt)
                        b_desc = desc_at(desc_v, b_base + v_k_step16 * kt)
                        if pv_format == "bf16":
                            txl.ptx[MMA_F16](
                                txl.uint32(TMEM_O[stage]),
                                a_tmem,
                                b_desc,
                                txl.uint32(IDESC_PV_BF16[DV]),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                enable,
                            )
                        elif pv_format == "fp8":
                            txl.ptx[MMA_F8F6F4](
                                txl.uint32(TMEM_O[stage]),
                                a_tmem,
                                b_desc,
                                txl.uint32(IDESC_PV_FP8[DV]),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                enable,
                            )
                        elif pv_format == "nvfp4":
                            txl.ptx[MMA_MXF4NVF4_4X](
                                txl.uint32(TMEM_O[stage]),
                                a_tmem,
                                b_desc,
                                txl.uint32(IDESC_NVFP4),
                                txl.uint32(TMEM_SFP[stage] + 4 * kt),
                                txl.uint32(TMEM_SFV[stage] + 4 * kt),
                                enable,
                            )
                        else:  # mxfp8 PV (bh:1409-1554): static SF operands, sf_id = kt in the idesc
                            txl.ptx[MMA_MXF8F6F4_1X](
                                txl.uint32(TMEM_O[stage]),
                                a_tmem,
                                b_desc,
                                txl.uint32(IDESC_BLOCK32_BASE | (kt << 29) | (kt << 4)),
                                txl.uint32(TMEM_SFP[stage]),
                                txl.uint32(TMEM_SFV[stage]),
                                enable,
                            )

                    for kt in range(PV_KT):
                        if kt == PV_SPLIT:
                            mk.take(p_last, stage, at=(stage, p_phase), owns=score_rest(stage))
                            # Port: the P stores before the PV reads them (records/flash_attention4_fp4/plan.md).
                            txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(elected()), txl.then_():
                            issue(kt)

                def cp_sfqk(stage, slot):
                    cp_sf_chunks(desc_sfq, sfq_chunk_bytes, stage, SF_TILE_K, TMEM_SFQ[stage])
                    cp_sf_chunks(desc_sfk, sfq_chunk_bytes, slot, SF_TILE_K, TMEM_SFK[stage])

                def cp_sfpv(stage, slot):
                    if quant_pv:
                        cp_sf_chunks(
                            desc_sfp, sfv_chunk_bytes, stage, SF_TILE_K_PV, TMEM_SFP[stage]
                        )
                        cp_sf_chunks(desc_sfv, sfv_chunk_bytes, slot, SF_TILE_K_PV, TMEM_SFV[stage])

                q_phase = txl.local_scalar("int32", init=0)
                p_phase = txl.local_scalar("int32", init=0)
                sfqk_phase = txl.local_scalar("int32", init=0)
                kv = txl.PipelineState(kv_stage, phase=0)
                acc = txl.local_scalar("int32", init=0)
                sched = make_scheduler("sched_mma")
                sched.init(txl.cta_id())
                # One instance a CTA: the score columns, with the scale copies in them, and the P scales stay with
                # this warp from tile to tile (deepgemm_sm100_fp4_mqa_logits's scale columns; records/flash_attention4_fp4/plan.md).
                with mk.task("attention_mma", txl.cta_id()):
                    mk.take(launcher, num_tiles * 8 + 3, owns=mma_columns())
                with txl.while_(sched.valid()):
                  m_block = sched.m_block_idx
                  with mk.task("attention_mma", txl.cta_id()):
                    n_blocks = txl.local_scalar("int32", init=n_block_max_of(m_block))
                    txl.assign(acc, 0)
                    # QK0, QK1 on the newest block (:2423-2489)
                    for stage in range(Q_STAGE):
                        mk.take(q_full, stage, at=(stage, q_phase), owns=q_stage(stage))
                        if stage == 0:
                            mk.take(kv_full, kv.stage, at=(kv.stage, kv.phase), owns=kv_slot(kv.stage))
                        # The tile's first QK0 takes nothing: SL[1] came back from the launch (records/flash_attention4_fp4/plan.md).
                        mk.take(scale_free, stage, at=(stage, sfqk_phase), owns=scale_cols(0) if stage == 1 else ())
                        # Port: moved after the scale-column wait (records/flash_attention4_fp4/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        cp_sfqk(stage, kv.stage)
                        gemm_qk(stage, kv.stage)
                        with txl.if_(elected()), txl.then_():
                            mk.give(score_full, stage, at=(stage,), owns=score(stage) + p_scales(stage),
                                    completion="tcgen05")
                    txl.assign(q_phase, q_phase ^ 1)
                    txl.assign(sfqk_phase, sfqk_phase ^ 1)
                    with txl.if_(elected()), txl.then_():
                        mk.give(kv_empty, kv.stage, at=(kv.stage,), owns=kv_slot(kv.stage), completion="tcgen05")
                    kv.advance()
                    # steady loop (:2494-2637)
                    with txl.serial(n_blocks - 1, unroll=False) as _i:
                        mk.take(kv_full, kv.stage, at=(kv.stage, kv.phase), owns=kv_slot(kv.stage))  # V_i
                        v_slot = txl.local_scalar("int32", init=kv.stage)
                        for stage in range(Q_STAGE):
                            mk.take(p_first, stage, at=(stage, p_phase),
                                    owns=p_part1(stage) + output(stage) + p_scales(stage))
                            # Port: the P stores and the O rescale before the scale copy and the PV (records/flash_attention4_fp4/plan.md).
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            cp_sfpv(stage, v_slot)
                            gemm_pv(stage, v_slot, acc, p_phase)
                            if stage == 1:
                                with txl.if_(elected()), txl.then_():
                                    mk.give(kv_empty, v_slot, at=(v_slot,), owns=kv_slot(v_slot),
                                            completion="tcgen05")
                            if stage == 0:
                                kv.advance()
                                mk.take(kv_full, kv.stage, at=(kv.stage, kv.phase), owns=kv_slot(kv.stage))  # K_i
                            mk.take(scale_free, stage, at=(stage, sfqk_phase), owns=scale_cols(1 - stage))
                            # Port: moved after the scale-column wait (records/flash_attention4_fp4/plan.md).
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            cp_sfqk(stage, kv.stage)
                            gemm_qk(stage, kv.stage)
                            with txl.if_(elected()), txl.then_():
                                # The commit also covers the PV before it: O travels with S (records/flash_attention4_fp4/plan.md).
                                mk.give(score_full, stage, at=(stage,),
                                        owns=score(stage) + output(stage) + p_scales(stage), completion="tcgen05")
                        with txl.if_(elected()), txl.then_():
                            mk.give(kv_empty, kv.stage, at=(kv.stage,), owns=kv_slot(kv.stage), completion="tcgen05")
                        kv.advance()
                        txl.assign(p_phase, p_phase ^ 1)
                        txl.assign(sfqk_phase, sfqk_phase ^ 1)
                        txl.assign(acc, 1)
                    with txl.if_(elected()), txl.then_():
                        for stage in range(Q_STAGE):
                            mk.give(q_empty, stage, at=(stage,), owns=q_stage(stage), completion="tcgen05")
                    # tail PV (:2645-2716)
                    mk.take(kv_full, kv.stage, at=(kv.stage, kv.phase), owns=kv_slot(kv.stage))
                    for stage in range(Q_STAGE):
                        # Stage 1's last P publication also returns SL[1], which this PV's scale copy writes.
                        mk.take(p_first, stage, at=(stage, p_phase),
                                owns=p_part1(stage) + output(stage) + p_scales(stage)
                                + (scale_cols(1) if stage == 1 else ()))
                        # Port: the P stores and the O rescale before the scale copy and the PV (records/flash_attention4_fp4/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        cp_sfpv(stage, kv.stage)
                        gemm_pv(stage, kv.stage, acc, p_phase)
                        with txl.if_(elected()), txl.then_():
                            mk.give(output_full, stage, at=(stage,), owns=output(stage), completion="tcgen05")
                    txl.assign(p_phase, p_phase ^ 1)
                    with txl.if_(elected()), txl.then_():
                        mk.give(kv_empty, kv.stage, at=(kv.stage,), owns=kv_slot(kv.stage), completion="tcgen05")
                    kv.advance()
                  sched.next_tile()
                txl.ptx[TMEM_RELINQUISH]()
                tmem_dealloc.wait(0, 0)
                dealloc = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(dealloc, tmem_holding.ptr_to([0]))
                txl.ptx[TMEM_DEALLOC](dealloc, txl.uint32(TMEM_COLS))

            # ============================ epilogue warp 13 (:4405-4510) =======================
            with r_epi:
                phase = txl.local_scalar("int32", init=0)
                sched = make_scheduler("sched_epi")
                sched.init(txl.cta_id())
                with txl.while_(sched.valid()):
                  m_block = sched.m_block_idx
                  head = sched.head_idx
                  batch = sched.batch_idx
                  tile = tile_of(sched)
                  with mk.task("store_output", tile):
                    for stage in range(EPI_STAGE):
                        mk.take(stage_full, stage, at=(stage, phase), owns=staged_output(stage))
                        # The O boxes stay with this task: only read waits follow the stores (records/flash_attention4_fp4/plan.md).
                        mk.take(launcher, tile * 8 + 2 + stage, owns=tuple(
                            W((tmap_o, (64 * half, 64 * half + 64),
                               rows((m_block * 2 + stage) * BLK_M, BLK_M, seq_len_q),
                               (head, head + 1), (batch, batch + 1)))
                            for half in range(DV // 64)))
                        for half in range(DV // 64):
                            txl.ptx[TMA_S2G_4D](
                                txl.address_of(tmap_o),
                                txl.int32(64 * half),
                                txl.cast((m_block * 2 + stage) * BLK_M, "int32"),
                                txl.cast(head, "int32"),
                                txl.cast(batch, "int32"),
                                sO.ptr_to([stage * o_stage_bytes + half * 16384]),
                                txl.uint64(0),
                                pred=txl.cast(elected(), "bool"),
                            )
                        txl.ptx.cp.async_.bulk.commit_group()
                    txl.ptx.cp.async_.bulk.wait_group.read(1)
                    mk.give(stage_empty, 0, at=(0,), owns=staged_output(0))
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                    mk.give(stage_empty, 1, at=(1,), owns=staged_output(1))
                    txl.assign(phase, phase ^ 1)
                  sched.next_tile()

        # ============================ softmax warpgroups 0..7 (:2727-3063, :3559-3883) ========
        with r_softmax:
            stage = txl.uniform(warp >> 2)  # runtime stage: one body for both warpgroups
            si_phase = txl.local_scalar("int32", init=0)
            corr_phase = txl.local_scalar("int32", init=1)
            row_max = txl.local_scalar("float32")
            row_sum = txl.local_scalar("float32")
            with txl.if_(stage == 1), txl.then_():
                with mk.task("seed_scale_columns", 0):
                    # The source's first arrival: the first QK0 takes SL[1] from the launch (records/flash_attention4_fp4/plan.md).
                    mk.give(scale_free, 0, at=(0,), owns=())
            s_col = stage * BLK_N  # S[stage] base column (128 * stage)
            p_col = s_col + spec.tmem_s_to_p_offset
            sched = make_scheduler("sched_softmax")
            sched.init(txl.cta_id())

            def softmax_step(n, first, mask_seqlen, mask_causal, unmasked):
                m_block = sched.m_block_idx
                mk.take(score_full, stage, at=(stage, si_phase),
                        owns=score(stage, warp=warp_in_wg) + (() if first else output(stage, warp=warp_in_wg))
                        + p_scales(stage))
                # Port: the QK (and PV) commit before the score loads (records/flash_attention4_fp4/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                # Stage 1's last block hands SL[1] to the tail PV; its scale-reuse arrival carries nothing (records/flash_attention4_fp4/plan.md).
                tail = tvm_tirx.tirx.all(stage == 1, n == 0)

                def if_tail(then, otherwise):
                    return txl.Select(tail, then, otherwise)
                s = txl.alloc_local([BLK_N], "float32")
                tile_max = txl.alloc_local([4], "float32")
                for j in range(4):
                    txl.ptx[TMEM_LD_RED_X32](
                        *[s[32 * j + i] for i in range(32)],
                        tile_max[j],
                        tmem(lane_base, s_col + 32 * j),
                    )
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # Port: the score loads before the next scale copy overwrites SL[stage] (records/flash_attention4_fp4/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(scale_free, 1 - stage, at=(1 - stage,),
                        owns=scale_cols(stage, if_tail(0, SL_COLS), warp=warp_in_wg))
                if mask_seqlen or mask_causal:
                    seqlen_limit = seq_len_kv - txl.max(n, 0) * BLK_N
                    if mask_causal:
                        row = tidx + (m_block * 2 + stage) * BLK_M
                        limit = row + (seq_len_kv - n * BLK_N - seq_len_q) + 1
                        if mask_seqlen:
                            limit = txl.min(limit, seqlen_limit)
                    else:
                        limit = seqlen_limit
                    lim = txl.local_scalar("int32", init=limit)
                    for c in range(4):
                        bits = txl.local_scalar("uint32")
                        txl.ptx.shr.u32(
                            bits,
                            txl.uint32(0xFFFFFFFF),
                            txl.cast(txl.max((c + 1) * 32 - lim, 0), "uint32"),
                        )
                        for i in range(32):
                            keep = txl.bitwise_and(bits, txl.uint32(1 << i)) != txl.uint32(0)
                            txl.ptx.mov.b32(
                                s[32 * c + i], txl.Select(keep, s[32 * c + i], txl.float32(NEG_INF))
                            )
                new_max = txl.local_scalar("float32")
                if unmasked:
                    hw = txl.local_scalar("float32")
                    txl.ptx.max.f32(hw, tile_max[0], tile_max[1])
                    txl.ptx.max.f32(hw, hw, tile_max[2])
                    txl.ptx.max.f32(hw, hw, tile_max[3])
                    txl.ptx.max.f32(new_max, hw, row_max)
                else:
                    txl.assign(new_max, reduce_max(s, 0, BLK_N, init=None if first else row_max))
                safe = txl.local_scalar(
                    "float32",
                    init=txl.Select(new_max != txl.float32(NEG_INF), new_max, txl.float32(0.0)),
                )
                acc_scale = txl.local_scalar("float32")
                if not first:
                    acc_scale_ = txl.local_scalar("float32")
                    txl.ptx.sub.f32(acc_scale_, row_max, safe)
                    txl.ptx.mul.f32(acc_scale_, acc_scale_, softmax_scale_log2)
                    txl.ptx.ex2.approx.ftz.f32(acc_scale, acc_scale_)
                    if rescale_threshold > 0.0:
                        keep_max = acc_scale_ >= txl.float32(-rescale_threshold)
                        txl.assign(new_max, txl.Select(keep_max, row_max, new_max))
                        txl.assign(safe, txl.Select(keep_max, row_max, safe))
                        txl.assign(acc_scale, txl.Select(keep_max, txl.float32(1.0), acc_scale))
                    txl.ptx.st.shared.f32(sScale.ptr_to([tidx + stage * BLK_M]), acc_scale)
                txl.assign(row_max, new_max)
                # It also relays O, which the score commit covered.
                mk.give(stats_full, stage, at=(stage,),
                        owns=(stats_cell(stage),) + (() if first else output(stage, warp=warp_in_wg)))
                # scale_subtract_rowmax (sm:271-285)
                bias = txl.local_scalar("float32")
                txl.ptx.mul.f32(bias, safe, softmax_scale_log2)
                txl.ptx.sub.f32(bias, txl.float32(max_offset), bias)
                for i in range(0, BLK_N, 2):
                    fma_f32x2(s, i, softmax_scale_log2, softmax_scale_log2, bias, bias)
                p_words = txl.alloc_local([P_COLS], "uint32")
                if pv_format == "bf16":
                    for frag in range(4):
                        for i in range(32):
                            txl.ptx.ex2.approx.ftz.f32(s[32 * frag + i], s[32 * frag + i])
                        for i in range(16):
                            txl.ptx.cvt.rn.bf16x2.f32(
                                p_words[16 * frag + i],
                                s[32 * frag + 2 * i + 1],
                                s[32 * frag + 2 * i],
                            )
                elif pv_format == "fp8":
                    for i in range(BLK_N):
                        txl.ptx.ex2.approx.ftz.f32(s[i], s[i])
                    for i in range(32):
                        pack_e4m3x4(p_words[i], s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3])
                else:  # _fused_log2_group_quant (:3171-3295)
                    gsize = spec.sf_vec_size_pv
                    ngroups = BLK_N // gsize
                    sf = txl.alloc_local([ngroups], "float32")
                    row_acc = txl.local_scalar("float32")
                    for g in range(ngroups):
                        m = txl.local_scalar("float32")
                        if unmasked and gsize == 32:
                            txl.ptx.fma.rn.f32(m, tile_max[g], softmax_scale_log2, bias)
                        else:
                            txl.assign(m, reduce_max(s, g * gsize, gsize))
                        b = txl.local_scalar("float32")
                        txl.ptx.max.f32(b, m, txl.float32(-100.0))
                        txl.ptx.add.f32(b, b, txl.float32(-max_offset))
                        if spec.sf_pv_e8m0:
                            txl.ptx.cvt.rpi.f32.f32(b, b)
                        nb = txl.local_scalar("float32")
                        txl.ptx.neg.f32(nb, b)
                        for i in range(0, gsize, 2):
                            fma_f32x2(s, g * gsize + i, txl.float32(1.0), txl.float32(1.0), nb, nb)
                        for i in range(gsize):
                            txl.ptx.ex2.approx.ftz.f32(s[g * gsize + i], s[g * gsize + i])
                        txl.ptx.ex2.approx.ftz.f32(sf[g], b)
                        gs = reduce_sum(s, g * gsize, gsize)
                        txl.ptx.fma.rn.f32(
                            row_acc, sf[g], gs, txl.float32(0.0) if g == 0 else row_acc
                        )
                        if pv_format == "nvfp4":
                            for w in range(gsize // 8):
                                pack_e2m1x8(p_words[g * (gsize // 8) + w], s, g * gsize + 8 * w)
                        else:
                            for w in range(gsize // 4):
                                base = g * gsize + 4 * w
                                pack_e4m3x4(
                                    p_words[g * (gsize // 4) + w],
                                    s[base],
                                    s[base + 1],
                                    s[base + 2],
                                    s[base + 3],
                                )
                    if first:
                        txl.assign(row_sum, row_acc)
                    else:
                        txl.ptx.fma.rn.f32(row_sum, row_sum, acc_scale, row_acc)
                    for w in range(max(1, ngroups // 4)):
                        sf_word = txl.local_scalar("uint32")
                        if spec.sf_pv_e8m0:
                            pack_ue8m0x4(
                                sf_word, sf[4 * w], sf[4 * w + 1], sf[4 * w + 2], sf[4 * w + 3]
                            )
                        else:
                            pack_e4m3x4(
                                sf_word, sf[4 * w], sf[4 * w + 1], sf[4 * w + 2], sf[4 * w + 3]
                            )
                        txl.ptx.st.shared.b32(
                            sSFP.ptr_to(
                                [
                                    stage * sfv_chunk_bytes
                                    + txl.lane_id() * 16
                                    + warp_in_wg * 4
                                    + 512 * w
                                ]
                            ),
                            sf_word,
                        )
                    # The MMA warp reads sSFP through the async proxy (tcgen05.cp) after the P_full
                    # arrive below. The upstream kernel issues no proxy fence here and is measurably
                    # nondeterministic on multi-tile persistent shapes (its own back-to-back launches
                    # differ); one fence per step orders the generic-proxy stores before that read.
                    txl.ptx.fence.proxy.async_.shared__cta()
                # P -> TMEM with the split handoff (:3861-3870)
                st = f"tcgen05.st.sync.aligned.32x32b.x{P_REP}.b32"
                for c in range(P_SPLIT):
                    txl.ptx[st](
                        tmem(lane_base, p_col + c * P_REP),
                        *[p_words[c * P_REP + i] for i in range(P_REP)],
                    )
                txl.ptx.tcgen05.wait__st.sync.aligned()
                # Port: the lanes' P stores before the MMA warp reads them (records/flash_attention4_fp4/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_first, stage, at=(stage,),
                        owns=p_part1(stage, warp=warp_in_wg) + p_scales(stage)
                        + scale_cols(stage, if_tail(SL_COLS, 0), warp=warp_in_wg))
                for c in range(P_SPLIT, P_CHUNKS):
                    txl.ptx[st](
                        tmem(lane_base, p_col + c * P_REP),
                        *[p_words[c * P_REP + i] for i in range(P_REP)],
                    )
                txl.ptx.tcgen05.wait__st.sync.aligned()
                # Port: the lanes' P stores before the MMA warp reads them (records/flash_attention4_fp4/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_last, stage, at=(stage,), owns=score_rest(stage, warp=warp_in_wg))
                mk.take(stats_free, stage, at=(stage, corr_phase), owns=stats_cell(stage))
                if not quant_pv:
                    if first:
                        txl.assign(row_sum, reduce_sum(s, 0, BLK_N))
                    else:
                        init = txl.local_scalar("float32")
                        txl.ptx.mul.f32(init, row_sum, acc_scale)
                        txl.assign(row_sum, reduce_sum(s, 0, BLK_N, init=init))
                txl.assign(si_phase, si_phase ^ 1)
                txl.assign(corr_phase, corr_phase ^ 1)

            with txl.while_(sched.valid()):
              m_block = sched.m_block_idx
              with mk.task("softmax", (tile_of(sched), stage)):
                n_max = txl.local_scalar("int32", init=n_block_max_of(m_block))
                txl.assign(row_max, txl.float32(NEG_INF))
                txl.assign(row_sum, txl.float32(0.0))
                mk.take(stats_free, stage, at=(stage, corr_phase), owns=stats_cell(stage))
                txl.assign(corr_phase, corr_phase ^ 1)
                softmax_step(
                    n_max - 1, first=True, mask_seqlen=True, mask_causal=is_causal, unmasked=False
                )
                if is_causal:
                    n_min_causal = txl.local_scalar("int32", init=n_block_min_causal_of(m_block))
                    with txl.serial(txl.max(n_max - 1 - n_min_causal, 0), unroll=False) as i:
                        softmax_step(
                            n_max - 2 - i,
                            first=False,
                            mask_seqlen=False,
                            mask_causal=True,
                            unmasked=False,
                        )
                    with txl.serial(txl.min(n_max - 1, n_min_causal), unroll=False) as i:
                        softmax_step(
                            txl.min(n_max - 1, n_min_causal) - 1 - i,
                            first=False,
                            mask_seqlen=False,
                            mask_causal=True,
                            unmasked=False,
                        )
                else:
                    with txl.serial(n_max - 1, unroll=False) as i:
                        softmax_step(
                            n_max - 2 - i,
                            first=False,
                            mask_seqlen=False,
                            mask_causal=False,
                            unmasked=True,
                        )
                txl.ptx.st.shared.f32(sScale.ptr_to([tidx + stage * BLK_M]), row_sum)
                mk.give(stats_full, stage, at=(stage,), owns=stats_cell(stage))
              sched.next_tile()
            tmem_dealloc.arrive(0)

        # ============================ correction warpgroup 8..11 (:3885-4360) =================
        with r_correction:
            with mk.task("seed_output", warp_in_wg):
                for stage in range(Q_STAGE):
                    mk.take(launcher, num_tiles * 8 + stage, owns=output(stage, warp=warp_in_wg))
                    mk.give(p_first, stage, at=(stage,), owns=output(stage, warp=warp_in_wg))
            sc_phase = txl.local_scalar("int32", init=0)
            o_phase = txl.local_scalar("int32", init=0)
            ce_phase = txl.local_scalar("int32", init=1)
            sched = make_scheduler("sched_corr")
            sched.init(txl.cta_id())
            with txl.while_(sched.valid()):
              m_block = sched.m_block_idx
              with mk.task("correction", tile_of(sched)):
                n_blocks = txl.local_scalar("int32", init=n_block_max_of(m_block))
                mk.take(stats_full, 0, at=(0, sc_phase), owns=stats_cell(0))
                mk.give(stats_free, 0, at=(0,), owns=stats_cell(0))
                mk.take(stats_full, 1, at=(1, sc_phase), owns=stats_cell(1))
                txl.assign(sc_phase, sc_phase ^ 1)
                with txl.serial(n_blocks - 1, unroll=False) as _i:
                    for stage in range(Q_STAGE):
                        mk.take(stats_full, stage, at=(stage, sc_phase),
                                owns=(stats_cell(stage),) + output(stage, warp=warp_in_wg))
                        scale = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(scale, sScale.ptr_to([tidx + stage * BLK_M]))
                        ballot = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(
                            ballot, txl.ptx.pred(scale < txl.float32(1.0)), txl.uint32(0xFFFFFFFF)
                        )
                        with txl.if_(ballot != txl.uint32(0)), txl.then_():
                            # Port: O's PV, relayed by softmax on the statistics barrier, before these accesses
                            # (records/flash_attention4_fp4/plan.md).
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            o = txl.alloc_local([16], "float32")
                            for t in range(DV // 16):
                                addr = tmem(lane_base, TMEM_O[stage] + 16 * t)
                                txl.ptx[TMEM_LD_X16](*[o[i] for i in range(16)], addr)
                                for j in range(0, 16, 2):
                                    mul_f32x2(o, j, scale)
                                txl.ptx[TMEM_ST_X16](addr, *[o[i] for i in range(16)])
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                        # Port: the lanes' O accesses before the next PV (records/flash_attention4_fp4/plan.md).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(p_first, stage, at=(stage,), owns=output(stage, warp=warp_in_wg))
                        mk.give(stats_free, 1 - stage, at=(1 - stage,), owns=stats_cell(1 - stage))
                    txl.assign(sc_phase, sc_phase ^ 1)
                mk.give(stats_free, 1, at=(1,), owns=stats_cell(1))
                for stage in range(Q_STAGE):
                    mk.take(stats_full, stage, at=(stage, sc_phase), owns=stats_cell(stage))
                    rs = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(rs, sScale.ptr_to([tidx + stage * BLK_M]))
                    mk.give(stats_free, stage, at=(stage,), owns=stats_cell(stage))
                    inv = txl.local_scalar("float32")
                    txl.ptx.rcp.approx.ftz.f32(
                        inv, txl.Select(rs != txl.float32(0.0), rs, txl.float32(1.0))
                    )
                    mk.take(output_full, stage, at=(stage, o_phase), owns=output(stage, warp=warp_in_wg))
                    # Port: the last PV before the O loads (records/flash_attention4_fp4/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.take(stage_empty, stage, at=(stage, ce_phase), owns=staged_output(stage))
                    o = txl.alloc_local([16], "float32")
                    h = txl.alloc_local([8], "uint32")
                    row = tidx
                    for t in range(DV // 16):
                        txl.ptx[TMEM_LD_X16](
                            *[o[i] for i in range(16)], tmem(lane_base, TMEM_O[stage] + 16 * t)
                        )
                        for j in range(0, 16, 2):
                            mul_f32x2(o, j, inv)
                        for j in range(8):
                            txl.ptx.cvt.rn.bf16x2.f32(h[j], o[2 * j + 1], o[2 * j])
                        for half in range(2):
                            c = 16 * t + 8 * half
                            off = (
                                stage * o_stage_bytes
                                + (c // 64) * 16384
                                + (row // 8) * 1024
                                + (row % 8) * 128
                                + txl.cast(
                                    txl.bitwise_xor(
                                        txl.cast((c % 64) // 8, "uint32"),
                                        txl.cast(row % 8, "uint32"),
                                    ),
                                    "int32",
                                )
                                * 16
                                + (c % 8) * 2
                            )
                            txl.ptx.st.shared.v4.b32(
                                sO.ptr_to([off]),
                                h[4 * half],
                                h[4 * half + 1],
                                h[4 * half + 2],
                                h[4 * half + 3],
                            )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(stage_full, stage, at=(stage,), owns=staged_output(stage))
                    # Port: the O loads complete, and are ordered, before the next tile's first PV and the
                    # deallocation (records/flash_attention4_fp4/plan.md).
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_first, stage, at=(stage,), owns=output(stage, warp=warp_in_wg))
                txl.assign(o_phase, o_phase ^ 1)
                txl.assign(sc_phase, sc_phase ^ 1)
                txl.assign(ce_phase, ce_phase ^ 1)
              sched.next_tile()
            tmem_dealloc.arrive(0)

    def entry(*args):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(block=NUM_WARPS * 32, grid=grid),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        values = dict(zip(names, args, strict=True))
        body(
            values["tmap_q"],
            values["tmap_k"],
            values["tmap_v"],
            values["tmap_o"],
            values["tmap_sfq"],
            values["tmap_sfk"],
            values.get("tmap_sfv"),
            values["softmax_scale_log2"],
        )

    entry.__name__ = "flash_attention4_fp4"
    entry.__signature__ = inspect.Signature(
        [
            inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=a)
            for n, a in params
        ]
    )
    return txl.kernel()(entry)


def get_kernel(
    qk_format,
    pv_format,
    batch_size,
    seq_len_q,
    seq_len_kv,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    is_causal=False,
    *,
    backend_config=None,
    **kwargs,
):
    from tirx_kernels.runner import hardware_num_sms

    _check_shape(seq_len_q, seq_len_kv, num_qo_heads, num_kv_heads)
    spec = Spec(qk_format, pv_format, head_dim, is_causal, num_qo_heads, num_kv_heads)
    num_sms = hardware_num_sms()
    num_tiles = batch_size * num_qo_heads * ceildiv(seq_len_q, Q_STAGE * BLK_M)
    backend_config = resolve_backend_config(
        backend_config,
        defaults={
            "cuda": {
                "ptxas": [
                    "-v",
                    "--warn-on-local-memory-usage",
                    "--register-usage-level="
                    + str(
                        int(
                            _select_reg_level(qk_format, pv_format, is_causal, num_tiles <= num_sms)
                        )
                    ),
                ]
            }
        },
    )
    return make_kernel(
        spec,
        batch_size,
        seq_len_q,
        seq_len_kv,
        num_qo_heads,
        num_kv_heads,
        num_sms,
        backend_config=backend_config,
    ).func
