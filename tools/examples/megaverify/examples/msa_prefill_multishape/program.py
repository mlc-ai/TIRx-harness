# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MSA sparse-attention prefill (union route; prep, main and combine of the reverse route) with task and link
markers; see records/msa_prefill_multishape/plan.md.

The device code is the pinned original's five kernel factories (``make_combine_kernel_legacy`` is not reachable
from ``setup``); constants and helpers come from ``original.py``.
"""
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import contextlib

from tirx_harness import megaverify as mk
import tirx_kernels.tirx_lite as txl
import tvm_tirx

from tirx_kernels.msa.msa_prefill_multishape import (
    BATCH,
    BLK_M,
    BLK_N,
    EMU_PAIRS,
    EMU_PER_8,
    EMU_START,
    EPI_CONV,
    ESLOTS,
    F16_BYTES,
    HEAD_DIM,
    ID_PV,
    ID_QK,
    K_SPLIT,
    LOG2E,
    M_B,
    M_BIDX,
    M_BLK,
    M_EDGE,
    M_H,
    M_KVS,
    M_KVUSE,
    M_NEWKV,
    M_NVALID,
    M_POSOFF,
    M_Q0,
    M_RELKV,
    MAX3_F32,
    MAX_CHAINS,
    META_FIELDS,
    MMA_F16,
    MMA_K,
    MMA_N,
    N_COLS_TMEM,
    N_SUM_ACC,
    N_TILES,
    NEG_INF,
    P_SPLIT_Q,
    PREP_THREADS,
    RESCALE_THRESHOLD,
    SKIP_EXP,
    SKIP_STORES,
    STATS_SLOTS,
    TCGEN05_COMMIT,
    TMA_G2S_2D_H,
    TMA_G2S_3D,
    TMA_G2S_3D_H,
    TMA_G2S_4D,
    TMA_G2S_4D_H,
    TMA_G2S_5D,
    TMA_G2S_5D_H,
    TMA_S2G_4D,
    TMEM_ALLOC,
    TMEM_DEALLOC,
    TMEM_LD_16,
    TMEM_LD_32,
    TMEM_RELINQUISH,
    TMEM_ST_16,
    U_META_FIELDS,
    USE_PDL,
    ceildiv,
)

R, W, ADD, APPEND = mk.permission.R, mk.permission.W, mk.permission.ADD, mk.permission.APPEND
tensor_map = mk.permission.tensor_map


def make_union_kernel(
    *,
    total_q,
    hq,
    hkv,
    topk,
    mask_words,
    paged,
    max_pages,
    kv_fp8,
    num_ctas,
    kv_depth,
    backend_config=None,
):
    assert hq % hkv == 0
    GQA = hq // hkv
    assert GQA in (4, 8, 16), GQA
    assert topk % 4 == 0 and topk >= 4
    TOK_PER_TILE = BLK_M // GQA
    TOK_PER_CTA = TOK_PER_TILE * N_TILES
    MASK_WORDS = mask_words
    MAX_BLOCKS = MASK_WORDS * 32
    HQ, HKV, TOPK, TOTAL_Q = hq, hkv, topk, total_q
    KV_DEPTH = kv_depth
    STG_DEPTH = 2
    Q_TILE_BYTES = BLK_M * HEAD_DIM * F16_BYTES
    KV_TILE_BYTES = BLK_N * HEAD_DIM * F16_BYTES
    STG_TILE_BYTES = BLK_N * HEAD_DIM
    TOK_ROUNDS = ceildiv(TOK_PER_CTA, 32)
    LIST_ROUNDS = ceildiv(MAX_BLOCKS, 32)
    SOFTMAX_REGS = 200 if kv_fp8 else 216
    XFORM_REGS = 64 if kv_fp8 else 32

    @txl.kernel()
    def msa_prefill_union(
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        o_map: txl.Ptr(txl.TensorMap),
        out: txl.Tensor((txl.int64(),), "int32"),
        q2k: txl.Tensor((txl.int64(),), "int32"),
        cu_q: txl.Tensor((txl.int64(),), "int32"),
        cu_k: txl.Tensor((txl.int64(),), "int32"),
        page_table: txl.Tensor((txl.int64(),), "int32"),
        seqused: txl.Tensor((txl.int64(),), "int32"),
        sched: txl.Tensor((txl.int64(),), "int32"),
        scale_log2: "float32",
        num_seqs: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_ctas, block=16 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        warp_cta = txl.warp_id()
        wg_id = warp_cta >> 2
        warp_id = warp_cta & 3
        tid_in_wg = txl.thread_id() & 127
        lane = txl.lane_id()

        smem = txl.smem_pool()
        q_smem = smem.alloc((N_TILES, BLK_M, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        kv_base = N_TILES * Q_TILE_BYTES
        k_smem = smem.alloc((KV_DEPTH, BLK_N, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        smem.pool.move_base_to(kv_base)
        v_smem = smem.alloc((KV_DEPTH, BLK_N, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        smem.pool.move_base_to(kv_base + KV_DEPTH * KV_TILE_BYTES)
        if kv_fp8:
            stg_smem = smem.alloc((STG_DEPTH, BLK_N, HEAD_DIM), "float8_e4m3fn", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        # One tile is enough because WG0/WG1 hand the buffer to the store warp
        # in a fixed order.  This preserves the four-deep BF16 K/V ring.
        o_smem = smem.alloc((BLK_M, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)

        def stage16(tile):
            return tile.rows * tile.cols * tile.bits // 8 // 16

        Q_STAGE16 = stage16(q_smem)
        KV_STAGE16 = stage16(k_smem)

        def lo_uniform(desc):
            desc_lo = txl.alloc_local((1,), "uint32")
            desc_hi = txl.alloc_local((1,), "uint32")
            txl.assign(desc_lo[0], txl.uniform(txl.cast(desc.value, "uint32")))
            txl.assign(desc_hi[0], txl.cast(txl.shift_right(desc.value, txl.uint64(32)), "uint32"))
            return desc_lo, desc_hi

        def desc_at(desc, off16):
            lo, hi = desc
            packed = txl.alloc_local((1,), "uint64")
            low = (
                lo[0]
                if isinstance(off16, int) and off16 == 0
                else lo[0] + txl.cast(off16, "uint32")
            )
            txl.assign(
                packed[0],
                txl.bitwise_or(
                    txl.shift_left(txl.cast(hi[0], "uint64"), txl.uint64(32)),
                    txl.cast(low, "uint64"),
                ),
            )
            return packed[0]

        def encode(view, major="k"):
            desc, off16 = view.encode(major=major, mma_k=MMA_K)
            return lo_uniform(desc), off16

        q_desc, qoff = encode(q_smem[0])
        k_desc, koff = encode(k_smem[0])
        v_desc, mnoff = encode(v_smem[0], major="mn")

        tmem_addr = smem.alloc((1,), "uint32")
        union_list = smem.alloc((2 * MAX_BLOCKS,), "int32")
        union_meta = smem.alloc((2 * U_META_FIELDS,), "int32")
        token_masks = smem.alloc((2 * TOK_PER_CTA * MASK_WORDS,), "uint32")
        output_lane_masks = smem.alloc((2, MAX_BLOCKS, N_TILES, 4), "uint32")

        kv_pipe = txl.PipelineState(KV_DEPTH, phase=0)
        score_epoch = txl.PipelineState(1, phase=0)
        tmem_epoch = txl.PipelineState(1, phase=0)
        q_epoch = txl.PipelineState(1, phase=0)

        q_load = txl.Pipeline(smem, N_TILES, full="tma", empty="tcgen05", empty_phase_offset=1)
        if kv_fp8:
            kv_load = txl.Pipeline(
                smem, KV_DEPTH, full="mbar", empty="tcgen05", init_full=128, empty_phase_offset=1
            )
            stg_load = txl.Pipeline(
                smem, STG_DEPTH, full="tma", empty="mbar", init_empty=128, empty_phase_offset=1
            )
            stg_pipe = txl.PipelineState(STG_DEPTH, phase=0)
        else:
            kv_load = txl.Pipeline(
                smem, KV_DEPTH, full="tma", empty="tcgen05", empty_phase_offset=1
            )
        p_o_rescale = txl.MBarrier(smem, 2)
        p_o_rescale.init(128)
        s_ready = txl.TCGen05Bar(smem, 2)
        s_ready.init(1)
        o_ready = txl.TCGen05Bar(smem, 2)
        o_ready.init(1)
        p_ready_2 = txl.MBarrier(smem, 2)
        p_ready_2.init(128)
        s_consumed = txl.MBarrier(smem, 2)
        s_consumed.init(128)
        xu_turn = txl.MBarrier(smem, 2)
        xu_turn.init(128)
        pv_done = txl.TCGen05Bar(smem, 2)
        pv_done.init(1)
        o_free = txl.MBarrier(smem, 2)
        o_free.init(128)
        o_staged = txl.MBarrier(smem, 1)
        o_staged.init(128)
        o_smem_free = txl.MBarrier(smem, 1)
        o_smem_free.init(1)
        union_ready = txl.MBarrier(smem, 2)
        union_ready.init(32)
        union_free = txl.MBarrier(smem, 2)
        # Port: with fp8 K/V the expanding warps 8-11 arrive too (records/msa_prefill_multishape/plan.md, difference 4).
        union_free.init(256 + 32 + 32 + (128 if kv_fp8 else 0))

        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        # Tasks (records/msa_prefill_multishape/plan.md): "load" (warp 13, per task), "xform" (warps 8-11, fp8, per task), "mma" (warp 12),
        # "store" (warp 14) and "softmax" (per softmax warp), one per CTA each. Every handoff is a link: the metadata
        # slots, the Q, K/V and staging rings (ids are their stages), and the roles' Tensor Memory and output
        # staging (ids are rounds: block round g of tile i is g * N_TILES + i).
        Mbarrier = mk.contracts.Mbarrier
        launcher = mk.link()
        union_ready_l = mk.link(Mbarrier, union_ready)
        union_free_l = mk.link(Mbarrier, union_free)
        q_full_l = mk.link(Mbarrier, q_load.full)
        q_empty_l = mk.link(Mbarrier, q_load.empty)
        kv_full_l = mk.link(Mbarrier, kv_load.full)
        kv_empty_l = mk.link(Mbarrier, kv_load.empty)
        if kv_fp8:
            stg_full_l = mk.link(Mbarrier, stg_load.full)
            stg_empty_l = mk.link(Mbarrier, stg_load.empty)
        s_full_l = mk.link(Mbarrier, s_ready)
        s_free_l = mk.link(Mbarrier, s_consumed)
        p_head_l = mk.link(Mbarrier, p_o_rescale)
        p_tail_l = mk.link(Mbarrier, p_ready_2)
        pv_full_l = mk.link(Mbarrier, pv_done)
        o_full_l = mk.link(Mbarrier, o_ready)
        o_empty_l = mk.link(Mbarrier, o_free)
        # The exponent turn between the warpgroups: round g of warpgroup w's barrier is id 2 * g + w.
        xu_next_l = mk.link(Mbarrier, xu_turn)
        # The output staging tile: a warpgroup's staged tile `seq` to the store warp (and, count-only, to the other
        # warpgroup, which stages the next one), the store's read back to the next warpgroup.
        staged_l = mk.link(Mbarrier, o_staged)
        staging_free_l = mk.link(Mbarrier, o_smem_free)
        cta_item = txl.cast(txl.cta_id(), "int32")

        def tcols(col, width, rows=(0, 128)):
            """Tensor Memory columns [col, col + width) of lanes `rows`."""
            return W((tmem_addr, rows[0], rows[1], col, col + width))

        def staging_rows(warp):
            """The output staging rows of softmax warp `warp` of its warpgroup."""
            return W(o_smem.buf[warp * 32 : warp * 32 + 32, 0:HEAD_DIM])

        def meta_slot(slot, own):
            """Metadata slot ``slot``: the task's fields, its tokens' selection masks, its block list and the MMA's
            per-block output lane masks."""
            return (
                own(union_meta[slot * U_META_FIELDS : (slot + 1) * U_META_FIELDS]),
                own(token_masks[slot * TOK_PER_CTA * MASK_WORDS : (slot + 1) * TOK_PER_CTA * MASK_WORDS]),
                own(union_list[slot * MAX_BLOCKS : (slot + 1) * MAX_BLOCKS]),
                own(output_lane_masks[slot : slot + 1, :, :, :]),
            )

        # The launch's gives: every metadata slot and ring stage starts free.
        for s_ in range(2):
            mk.give(union_free_l, s_, at=(s_, 1), completion="init", owns=meta_slot(s_, W))
        for s_ in range(N_TILES):
            mk.give(q_empty_l, s_, at=(s_, 1), completion="init", owns=W(q_smem[s_]))
        for s_ in range(KV_DEPTH):
            mk.give(kv_empty_l, s_, at=(s_, 1), completion="init", owns=W(k_smem[s_]))
        if kv_fp8:
            for s_ in range(STG_DEPTH):
                mk.give(stg_empty_l, s_, at=(s_, 1), completion="init", owns=W(stg_smem[s_]))
        for i_q in range(N_TILES):
            mk.give(pv_full_l, i_q - N_TILES, at=(i_q, 1), completion="init", owns=())
            mk.give(o_empty_l, i_q - N_TILES, at=(i_q, 1), completion="init", owns=tcols((N_TILES + i_q) * MMA_N, MMA_N))
        mk.give(staged_l, -1, at=(0, 1), completion="init", owns=())
        mk.give(staging_free_l, -1, at=(0, 1), completion="init", owns=W(o_smem))

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def commit(bar, stage):
            txl.ptx[TCGEN05_COMMIT](bar.ptr_to([stage]))

        def tmem(col):
            return txl.cuda.get_tmem_addr(txl.uint32(0), 0, col)

        def tmem_load(dst, dst_offset, tmem_col, width):
            chain = TMEM_LD_16 if width == 16 else TMEM_LD_32
            txl.ptx[chain](*(dst[dst_offset + i] for i in range(width)), tmem_col)

        def tmem_store(src, src_offset, tmem_col):
            txl.ptx[TMEM_ST_16](tmem_col, *(src[src_offset + i] for i in range(16)))

        def ld_shared_i32(ptr):
            value = txl.local_scalar("int32")
            txl.ptx.ld.shared.b32(value, ptr)
            return value

        def ld_shared_u32(ptr):
            value = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(value, ptr)
            return value

        def ldg_i32(ptr):
            value = txl.local_scalar("int32")
            txl.ptx.ld.global_.nc.b32(value, ptr)
            return value

        def meta_ptr(slot, field):
            return union_meta.ptr_to([slot * U_META_FIELDS + field])

        def iket_range(name, *, leader_only=False):
            token = txl.alloc_local([1], "uint32")
            if leader_only:
                txl.assign(token[0], txl.cuda.iket.sentinel_token(name))
                with txl.if_(warp_id == 0), txl.then_():
                    txl.assign(token[0], txl.cuda.iket.range_start(name))
            else:
                txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        def cast_f32x2_bf16x2(dst_u32, src, offset):
            txl.ptx.cvt.rn.bf16x2.f32(dst_u32[offset // 2], src[offset + 1], src[offset])

        def mul_f32x2(values, idx, multiplier):
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            txl.ptx.mov.b64(packed, values[idx], values[idx + 1])
            txl.ptx.mov.b64(rhs, multiplier, multiplier)
            txl.ptx.mul.rz.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(values[idx], values[idx + 1], packed)

        def reduce_max_128(out_, values, accum=False):
            C = MAX_CHAINS
            temp = txl.alloc_local([C], "float32")
            for i in range(C):
                if accum and i == 0:
                    txl.ptx[MAX3_F32](temp[i], values[2 * i], values[2 * i + 1], out_[0])
                else:
                    txl.ptx.mov.b32(temp[i], txl.max(values[2 * i], values[2 * i + 1]))
            for g in range(1, BLK_N // (2 * C)):
                for i in range(C):
                    txl.ptx[MAX3_F32](
                        temp[i], temp[i], values[2 * C * g + 2 * i], values[2 * C * g + 2 * i + 1]
                    )
            txl.ptx[MAX3_F32](temp[0], temp[0], temp[1], temp[2])
            txl.ptx[MAX3_F32](temp[3], temp[3], temp[4], temp[5])
            txl.ptx[MAX3_F32](out_[0], temp[6], temp[7], temp[0])
            txl.assign(out_[0], txl.max(out_[0], temp[3]))

        def shl_u32_clamp(val, shift):
            result = txl.local_scalar("uint32")
            txl.ptx.shl.b32(result, val, shift)
            return result

        def combine_int_frac_ex2(x_rounded, frac_ex2):
            x_rounded_i = txl.local_scalar("int32")
            frac_ex_i = txl.local_scalar("int32")
            x_rounded_e = txl.local_scalar("int32")
            out_i = txl.local_scalar("int32")
            out_f = txl.local_scalar("float32")
            txl.ptx.mov.b32(x_rounded_i, x_rounded)
            txl.ptx.mov.b32(frac_ex_i, frac_ex2)
            txl.ptx.shl.b32(x_rounded_e, x_rounded_i, txl.uint32(23))
            txl.ptx.add.s32(out_i, x_rounded_e, frac_ex_i)
            txl.ptx.mov.b32(out_f, out_i)
            return out_f

        # FlashAttention-4's minimax cubic on the fractional part in [0, 1).
        # Keep the coefficients and fma.rn.ftz form aligned with that kernel:
        # this path exists to move work off the MUFU pipe without accepting the
        # old linear approximation's ~3% relative error.
        POLY_EX2_DEG3 = (1.0, 0.6951461434364319, 0.22756439447402954, 0.07711908966302872)
        FP32_ROUND_INT = float(2**23 + 2**22)

        def ex2_emulation_2(out_, idx, x, y):
            xy_clamped = txl.alloc_local([2], "float32")
            txl.ptx.mov.b32(xy_clamped[0], txl.max(x, -126.0))
            txl.ptx.mov.b32(xy_clamped[1], txl.max(y, -126.0))
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            addend = txl.local_scalar("uint64")
            xy_rounded = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xy_clamped[0], xy_clamped[1])
            txl.ptx.mov.b64(rhs, txl.float32(FP32_ROUND_INT), txl.float32(FP32_ROUND_INT))
            txl.ptx.add.rm.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(xy_rounded[0], xy_rounded[1], packed)
            xy_rounded_back = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xy_rounded[0], xy_rounded[1])
            txl.ptx.mov.b64(rhs, txl.float32(FP32_ROUND_INT), txl.float32(FP32_ROUND_INT))
            txl.ptx.sub.rn.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(xy_rounded_back[0], xy_rounded_back[1], packed)
            xy_frac = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xy_clamped[0], xy_clamped[1])
            txl.ptx.mov.b64(rhs, xy_rounded_back[0], xy_rounded_back[1])
            txl.ptx.sub.rn.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(xy_frac[0], xy_frac[1], packed)
            xy_frac_ex2 = txl.alloc_local([2], "float32")
            txl.ptx.mov.b32(xy_frac_ex2[0], txl.float32(POLY_EX2_DEG3[3]))
            txl.ptx.mov.b32(xy_frac_ex2[1], txl.float32(POLY_EX2_DEG3[3]))
            for coeff in (POLY_EX2_DEG3[2], POLY_EX2_DEG3[1], POLY_EX2_DEG3[0]):
                txl.ptx.mov.b64(rhs, xy_frac[0], xy_frac[1])
                txl.ptx.mov.b64(packed, xy_frac_ex2[0], xy_frac_ex2[1])
                txl.ptx.mov.b64(addend, txl.float32(coeff), txl.float32(coeff))
                txl.ptx.fma.rn.ftz.f32x2(packed, packed, rhs, addend)
                txl.ptx.mov.b64(xy_frac_ex2[0], xy_frac_ex2[1], packed)
            txl.ptx.mov.b32(out_[idx], combine_int_frac_ex2(xy_rounded[0], xy_frac_ex2[0]))
            txl.ptx.mov.b32(out_[idx + 1], combine_int_frac_ex2(xy_rounded[1], xy_frac_ex2[1]))

        def bits_le(x):
            """uint32 mask of bit positions <= x (x may be negative or >= 32)."""
            shift = txl.cast(txl.min(txl.max(x + 1, 0), 32), "uint32")
            full = shl_u32_clamp(txl.uint32(0xFFFFFFFF), shift)
            return txl.Select(x >= 31, txl.uint32(0xFFFFFFFF), txl.bitwise_not(full))

        def bits_lt(x):
            """uint32 mask of bit positions < x."""
            return bits_le(x - 1)

        def popc(x):
            r = txl.local_scalar("uint32")
            txl.ptx.popc.b32(r, x)
            return r

        sp = txl.specialize(chain_dispatch=True)
        r_softmax = sp.role("softmax", warps=[0, 1, 2, 3, 4, 5, 6, 7], regs=SOFTMAX_REGS)
        r_xform = sp.role("xform", warps=[8, 9, 10, 11], regs=XFORM_REGS)
        wg3 = sp.warpgroup("wg3", warps=range(12, 16), regs=48)
        r_mma = sp.role("mma", warps=[12], group=wg3)
        r_load = sp.role("load", warps=[13], group=wg3)
        r_store = sp.role("store", warps=[14], group=wg3)
        r_idle = sp.role("idle", warps=[15], group=wg3)

        with txl.if_(warp_cta == 12), txl.then_():
            txl.ptx[TMEM_ALLOC](txl.address_of(tmem_addr[0]), txl.uint32(N_COLS_TMEM))
            txl.cuda.warp_sync()
        with txl.if_(tvm_tirx.tirx.all(wg_id == 3, warp_id == 0)), txl.then_():
            allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(allocated, tmem_addr.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(allocated == txl.uint32(0))

        with wg3:
            with r_load:
                lane_groups = txl.local_scalar("int32", init=0)
                bb = txl.local_scalar("int32", init=txl.cast(lane, "int32"))
                with txl.while_(bb < num_seqs):
                    qa = ldg_i32(cu_q.ptr_to([bb]))
                    qb = ldg_i32(cu_q.ptr_to([bb + 1]))
                    ng = (qb - qa + (TOK_PER_CTA - 1)) // TOK_PER_CTA
                    txl.assign(lane_groups, txl.max(lane_groups, ng))
                    txl.assign(bb, bb + 32)
                max_groups = txl.local_scalar("int32")
                txl.ptx.redux_sync.max.s32(max_groups, lane_groups, txl.uint32(0xFFFFFFFF))
                num_tasks = txl.local_scalar("int32", init=max_groups * num_seqs * HKV)

                it = txl.local_scalar("int32", init=0)
                running = txl.local_scalar("int32", init=1)
                with txl.while_(running != 0):
                    slot = it & 1
                    grabbed = txl.local_scalar("int32", init=0)
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.atom.relaxed.gpu.global_.add.s32(
                            grabbed, sched.ptr_to([0]), txl.int32(1)
                        )
                    task = txl.local_scalar("int32", init=txl.uniform(grabbed))
                    # A "load" Task per task of the schedule; the batch counter's atomic is outside it.
                    with mk.task("load", it):
                        # The bounds and the selections, read-only.
                        mk.take(launcher, 0, owns=(R(cu_q[:]), R(q2k[:]),
                                                   *((R(seqused[:]), R(page_table[:])) if paged else (R(cu_k[:]),))))
                        with txl.if_(task >= num_tasks):
                            with txl.then_():
                                mk.take(union_free_l, slot, at=(slot, ((it >> 1) + 1) & 1), owns=meta_slot(slot, W))
                                with txl.if_(lane == 0), txl.then_():
                                    txl.ptx.st.shared.b32(meta_ptr(slot, 0), txl.int32(-1))
                                mk.give(union_ready_l, slot, at=(slot,), owns=meta_slot(slot, W))
                                txl.assign(running, 0)
                            with txl.else_():
                                kv_head = txl.local_scalar("int32", init=task % HKV)
                                item = task // HKV
                                g_rev = txl.local_scalar("int32", init=item // num_seqs)
                                bidx = txl.local_scalar("int32", init=item - g_rev * num_seqs)
                                q0 = ldg_i32(cu_q.ptr_to([bidx]))
                                q1 = ldg_i32(cu_q.ptr_to([bidx + 1]))
                                q_len = txl.local_scalar("int32", init=q1 - q0)
                                n_groups = txl.local_scalar(
                                    "int32", init=(q_len + (TOK_PER_CTA - 1)) // TOK_PER_CTA
                                )
                                with txl.if_(g_rev < n_groups), txl.then_():
                                    mk.take(union_free_l, slot, at=(slot, ((it >> 1) + 1) & 1), owns=meta_slot(slot, W))
                                    union_token = iket_range("union-build")
                                    g = txl.local_scalar("int32", init=n_groups - 1 - g_rev)
                                    q_start = txl.local_scalar("int32", init=q0 + g * TOK_PER_CTA)
                                    q_valid = txl.local_scalar(
                                        "int32", init=txl.min(TOK_PER_CTA, q_len - g * TOK_PER_CTA)
                                    )
                                    if paged:
                                        kv_len = txl.local_scalar(
                                            "int32", init=ldg_i32(seqused.ptr_to([bidx]))
                                        )
                                        kv_start = txl.local_scalar("int32", init=0)
                                    else:
                                        k0 = ldg_i32(cu_k.ptr_to([bidx]))
                                        k1 = ldg_i32(cu_k.ptr_to([bidx + 1]))
                                        kv_len = txl.local_scalar("int32", init=k1 - k0)
                                        kv_start = txl.local_scalar("int32", init=k0)
                                    pos_base = txl.local_scalar(
                                        "int32", init=kv_len - q_len + g * TOK_PER_CTA
                                    )
                                    n_blocks_seq = (kv_len + (BLK_N - 1)) // BLK_N

                                    union = [
                                        txl.local_scalar("uint32", init=txl.uint32(0))
                                        for _ in range(MASK_WORDS)
                                    ]
                                    for rnd in range(TOK_ROUNDS):
                                        tok = rnd * 32 + txl.cast(lane, "int32")
                                        words = [
                                            txl.local_scalar("uint32", init=txl.uint32(0))
                                            for _ in range(MASK_WORDS)
                                        ]
                                        with txl.if_(tok < q_valid), txl.then_():
                                            idxs = txl.alloc_local([TOPK], "int32")
                                            q2k_base = (kv_head * TOTAL_Q + q_start + tok) * TOPK
                                            for vec in range(TOPK // 4):
                                                txl.ptx.ld.global_.nc.v4.b32(
                                                    idxs[vec * 4],
                                                    idxs[vec * 4 + 1],
                                                    idxs[vec * 4 + 2],
                                                    idxs[vec * 4 + 3],
                                                    q2k.ptr_to([q2k_base + vec * 4]),
                                                )
                                            for s in range(TOPK):
                                                idx = idxs[s]
                                                bitpos = txl.cast(txl.bitwise_and(idx, 31), "uint32")
                                                for w in range(MASK_WORDS):
                                                    hit = txl.And(idx >= w * 32, idx < (w + 1) * 32)
                                                    txl.assign(
                                                        words[w],
                                                        txl.bitwise_or(
                                                            words[w],
                                                            txl.Select(
                                                                hit,
                                                                txl.shift_left(txl.uint32(1), bitpos),
                                                                txl.uint32(0),
                                                            ),
                                                        ),
                                                    )
                                            vis_hi = (pos_base + tok) // BLK_N
                                            for w in range(MASK_WORDS):
                                                txl.assign(
                                                    words[w],
                                                    txl.bitwise_and(words[w], bits_le(vis_hi - w * 32)),
                                                )
                                        if rnd * 32 + 32 <= TOK_PER_CTA:
                                            for w in range(MASK_WORDS):
                                                txl.ptx.st.shared.b32(
                                                    token_masks.ptr_to(
                                                        [(slot * TOK_PER_CTA + tok) * MASK_WORDS + w]
                                                    ),
                                                    words[w],
                                                )
                                        else:
                                            with txl.if_(tok < TOK_PER_CTA), txl.then_():
                                                for w in range(MASK_WORDS):
                                                    txl.ptx.st.shared.b32(
                                                        token_masks.ptr_to(
                                                            [
                                                                (slot * TOK_PER_CTA + tok) * MASK_WORDS
                                                                + w
                                                            ]
                                                        ),
                                                        words[w],
                                                    )
                                        for w in range(MASK_WORDS):
                                            red = txl.local_scalar("uint32")
                                            txl.ptx.redux_sync.or_.b32(
                                                red, words[w], txl.uint32(0xFFFFFFFF)
                                            )
                                            txl.assign(union[w], txl.bitwise_or(union[w], red))
                                    b_max = txl.min((pos_base + q_valid - 1) // BLK_N, n_blocks_seq - 1)
                                    b_min = pos_base // BLK_N
                                    for w in range(MASK_WORDS):
                                        txl.assign(
                                            union[w], txl.bitwise_and(union[w], bits_le(b_max - w * 32))
                                        )
                                    count = txl.local_scalar("int32", init=0)
                                    n_masked = txl.local_scalar("int32", init=0)
                                    for w in range(MASK_WORDS):
                                        txl.assign(count, count + txl.cast(popc(union[w]), "int32"))
                                        txl.assign(
                                            n_masked,
                                            n_masked
                                            + txl.cast(
                                                popc(
                                                    txl.bitwise_and(
                                                        union[w],
                                                        txl.bitwise_not(bits_lt(b_min - w * 32)),
                                                    )
                                                ),
                                                "int32",
                                            ),
                                        )
                                    with txl.if_(count == 0), txl.then_():
                                        txl.assign(union[0], txl.uint32(1))
                                        txl.assign(count, 1)
                                        txl.assign(n_masked, 1)
                                    with txl.if_(lane == 0), txl.then_():
                                        txl.ptx.st.shared.b32(meta_ptr(slot, 0), count)
                                        txl.ptx.st.shared.b32(meta_ptr(slot, 1), n_masked)
                                        txl.ptx.st.shared.b32(meta_ptr(slot, 2), q_start)
                                        txl.ptx.st.shared.b32(meta_ptr(slot, 3), kv_head)
                                        txl.ptx.st.shared.b32(meta_ptr(slot, 4), q_valid)
                                        txl.ptx.st.shared.b32(meta_ptr(slot, 5), pos_base)
                                        txl.ptx.st.shared.b32(meta_ptr(slot, 6), kv_start)
                                        txl.ptx.st.shared.b32(meta_ptr(slot, 7), bidx)
                                    txl.cuda.warp_sync()

                                    for rnd in range(LIST_ROUNDS):
                                        n = rnd * 32 + txl.cast(lane, "int32")
                                        with txl.if_(n < count), txl.then_():
                                            rem = txl.local_scalar("int32", init=n)
                                            found = txl.local_scalar("int32", init=0)
                                            blk = txl.local_scalar("int32", init=0)
                                            for w in reversed(range(MASK_WORDS)):
                                                c = txl.cast(popc(union[w]), "int32")
                                                with txl.if_(found == 0), txl.then_():
                                                    with txl.if_(rem < c):
                                                        with txl.then_():
                                                            pos = txl.local_scalar("uint32")
                                                            txl.ptx.fns.b32(
                                                                pos,
                                                                union[w],
                                                                txl.uint32(31),
                                                                -rem - txl.int32(1),
                                                            )
                                                            txl.assign(
                                                                blk, w * 32 + txl.cast(pos, "int32")
                                                            )
                                                            txl.assign(found, 1)
                                                        with txl.else_():
                                                            txl.assign(rem, rem - c)
                                            txl.ptx.st.shared.b32(
                                                union_list.ptr_to([slot * MAX_BLOCKS + n]), blk
                                            )
                                            wsel = blk >> 5
                                            bsel = txl.cast(txl.bitwise_and(blk, 31), "uint32")
                                            lane_words = [
                                                [
                                                    txl.local_scalar("uint32", init=txl.uint32(0))
                                                    for _ in range(4)
                                                ]
                                                for _ in range(N_TILES)
                                            ]
                                            for tok in range(TOK_PER_CTA):
                                                tm = ld_shared_u32(
                                                    token_masks.ptr_to(
                                                        [(slot * TOK_PER_CTA + tok) * MASK_WORDS + wsel]
                                                    )
                                                )
                                                unselected = txl.bitwise_and(
                                                    txl.shift_right(tm, bsel), txl.uint32(1)
                                                ) == txl.uint32(0)
                                                i_q = tok // TOK_PER_TILE
                                                row0 = (tok % TOK_PER_TILE) * GQA
                                                word = row0 // 32
                                                shift = row0 % 32
                                                txl.assign(
                                                    lane_words[i_q][word],
                                                    txl.bitwise_or(
                                                        lane_words[i_q][word],
                                                        txl.Select(
                                                            unselected,
                                                            txl.uint32(((1 << GQA) - 1) << shift),
                                                            txl.uint32(0),
                                                        ),
                                                    ),
                                                )
                                            for i_q in range(N_TILES):
                                                for word in range(4):
                                                    txl.ptx.st.shared.b32(
                                                        output_lane_masks.ptr_to([slot, n, i_q, word]),
                                                        lane_words[i_q][word],
                                                    )
                                    mk.give(union_ready_l, slot, at=(slot,), owns=meta_slot(slot, W))
                                    txl.cuda.iket.range_end(union_token[0])

                                    for i_q in range(N_TILES):
                                        mk.take(q_empty_l, i_q, at=(i_q, q_epoch.phase), owns=W(q_smem[i_q]))
                                        tma_q_token = iket_range("issue-tma-q")
                                        with txl.if_(elected()), txl.then_():
                                            # The Q tile's box, read by the copy until the launch ends.
                                            q_row0 = q_start + i_q * TOK_PER_TILE
                                            mk.take(launcher, i_q, owns=R(tensor_map(
                                                txl.address_of(q_map), (0, HEAD_DIM // 2), (kv_head * GQA, kv_head * GQA + GQA),
                                                (q_row0, q_row0 + TOK_PER_TILE), (0, 2))))
                                            txl.ptx[TMA_G2S_4D](
                                                q_smem[i_q].ptr_to(0, 0),
                                                txl.address_of(q_map),
                                                txl.int32(0),
                                                txl.cast(kv_head * GQA, "int32"),
                                                txl.cast(q_start + i_q * TOK_PER_TILE, "int32"),
                                                txl.int32(0),
                                                txl.cuda.cvta_generic_to_shared(
                                                    q_load.full.ptr_to([i_q])
                                                ),
                                            )
                                            mk.give(q_full_l, i_q, at=(i_q,), completion="target", tx=Q_TILE_BYTES,
                                                    owns=W(q_smem[i_q]))
                                        txl.cuda.iket.range_end(tma_q_token[0])
                                    q_epoch.advance()

                                    def block_page(blk):
                                        page = txl.local_scalar("int32")
                                        txl.assign(
                                            page, ldg_i32(page_table.ptr_to([bidx * max_pages + blk]))
                                        )
                                        return txl.max(page, 0)

                                    def issue_kv_tma(blk, tensor_map, dst_ptr, mbar_ptr):
                                        if kv_fp8:
                                            if paged:
                                                txl.ptx[TMA_G2S_4D](
                                                    dst_ptr,
                                                    txl.address_of(tensor_map),
                                                    txl.int32(0),
                                                    txl.int32(0),
                                                    txl.cast(kv_head, "int32"),
                                                    txl.cast(block_page(blk), "int32"),
                                                    mbar_ptr,
                                                )
                                            else:
                                                txl.ptx[TMA_G2S_3D](
                                                    dst_ptr,
                                                    txl.address_of(tensor_map),
                                                    txl.int32(0),
                                                    txl.cast(kv_start + blk * BLK_N, "int32"),
                                                    txl.cast(kv_head, "int32"),
                                                    mbar_ptr,
                                                )
                                        else:
                                            if paged:
                                                txl.ptx[TMA_G2S_5D](
                                                    dst_ptr,
                                                    txl.address_of(tensor_map),
                                                    txl.int32(0),
                                                    txl.int32(0),
                                                    txl.int32(0),
                                                    txl.cast(kv_head, "int32"),
                                                    txl.cast(block_page(blk), "int32"),
                                                    mbar_ptr,
                                                )
                                            else:
                                                txl.ptx[TMA_G2S_3D](
                                                    dst_ptr,
                                                    txl.address_of(tensor_map),
                                                    txl.int32(0),
                                                    txl.cast(kv_start + blk * BLK_N, "int32"),
                                                    txl.cast(kv_head * 2, "int32"),
                                                    mbar_ptr,
                                                )

                                    def kv_box(blk, tensor_map_handle):
                                        """The box ``issue_kv_tma`` copies for block ``blk``."""
                                        handle = txl.address_of(tensor_map_handle)
                                        if paged:
                                            page = txl.max(page_table[bidx * max_pages + blk], 0)
                                            if kv_fp8:
                                                return R(tensor_map(handle, (0, HEAD_DIM), (0, BLK_N), (kv_head, kv_head + 1),
                                                                    (page, page + 1)))
                                            return R(tensor_map(handle, (0, HEAD_DIM // 2), (0, BLK_N), (0, 2),
                                                                (kv_head, kv_head + 1), (page, page + 1)))
                                        row = kv_start + blk * BLK_N
                                        if kv_fp8:
                                            return R(tensor_map(handle, (0, HEAD_DIM), (row, row + BLK_N), (kv_head, kv_head + 1)))
                                        return R(tensor_map(handle, (0, HEAD_DIM // 2), (row, row + BLK_N),
                                                            (kv_head * 2, kv_head * 2 + 2)))

                                    def load_kv(blk, tensor_map, is_v):
                                        tma_kv_token = iket_range(
                                            "issue-tma-v" if is_v else "issue-tma-k"
                                        )
                                        if kv_fp8:
                                            mk.take(stg_empty_l, stg_pipe.stage, at=(stg_pipe.stage, stg_pipe.phase),
                                                    owns=W(stg_smem[stg_pipe.stage]))
                                            with txl.if_(elected()), txl.then_():
                                                mk.take(launcher, blk, owns=kv_box(blk, tensor_map))
                                                issue_kv_tma(
                                                    blk,
                                                    tensor_map,
                                                    stg_smem[stg_pipe.stage].ptr_to(0, 0),
                                                    txl.cuda.cvta_generic_to_shared(
                                                        stg_load.full.ptr_to([stg_pipe.stage])
                                                    ),
                                                )
                                                mk.give(stg_full_l, stg_pipe.stage, at=(stg_pipe.stage,), completion="target",
                                                        tx=STG_TILE_BYTES, owns=W(stg_smem[stg_pipe.stage]))
                                            stg_pipe.advance()
                                        else:
                                            mk.take(kv_empty_l, kv_pipe.stage, at=(kv_pipe.stage, kv_pipe.phase),
                                                    owns=W(k_smem[kv_pipe.stage]))
                                            with txl.if_(elected()), txl.then_():
                                                mk.take(launcher, blk, owns=kv_box(blk, tensor_map))
                                                issue_kv_tma(
                                                    blk,
                                                    tensor_map,
                                                    (v_smem if is_v else k_smem)[kv_pipe.stage].ptr_to(
                                                        0, 0
                                                    ),
                                                    txl.cuda.cvta_generic_to_shared(
                                                        kv_load.full.ptr_to([kv_pipe.stage])
                                                    ),
                                                )
                                                mk.give(kv_full_l, kv_pipe.stage, at=(kv_pipe.stage,), completion="target",
                                                        tx=KV_TILE_BYTES, owns=W(k_smem[kv_pipe.stage]))
                                            kv_pipe.advance()
                                        txl.cuda.iket.range_end(tma_kv_token[0])

                                    rest = [
                                        txl.local_scalar("uint32", init=union[w])
                                        for w in range(MASK_WORDS)
                                    ]

                                    def pop_highest():
                                        blk = txl.local_scalar("int32", init=-1)
                                        for w in reversed(range(MASK_WORDS)):
                                            with (
                                                txl.if_(txl.And(blk < 0, rest[w] != txl.uint32(0))),
                                                txl.then_(),
                                            ):
                                                lz = txl.local_scalar("uint32")
                                                txl.ptx.clz.b32(lz, rest[w])
                                                pos = txl.uint32(31) - lz
                                                txl.assign(blk, w * 32 + txl.cast(pos, "int32"))
                                                txl.assign(
                                                    rest[w],
                                                    txl.bitwise_xor(
                                                        rest[w], txl.shift_left(txl.uint32(1), pos)
                                                    ),
                                                )
                                        return blk

                                    blk_cur = txl.local_scalar("int32", init=pop_highest())
                                    load_kv(blk_cur, k_map, False)
                                    with txl.serial(count - 1, unroll=False) as _k:
                                        blk_nxt = txl.local_scalar("int32", init=pop_highest())
                                        load_kv(blk_nxt, k_map, False)
                                        load_kv(blk_cur, v_map, True)
                                        txl.assign(blk_cur, blk_nxt)
                                    load_kv(blk_cur, v_map, True)
                                    txl.assign(it, it + 1)

            with r_mma:
                it_m = txl.local_scalar("int32", init=0)
                gstep_m = txl.local_scalar("int32", init=0)

                tb_raw = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(tb_raw, tmem_addr.ptr_to([0]))
                tmem_base = txl.local_scalar("uint32", init=txl.uniform(tb_raw))

                def load_output_lane_mask(slot, list_idx, q_stage):
                    disabled = txl.alloc_local([4], "uint32")
                    for word in range(4):
                        txl.ptx.ld.shared.u32(
                            disabled[word],
                            output_lane_masks.ptr_to([slot, list_idx, q_stage, word]),
                        )
                    return disabled

                def gemm_qk(q_stage, kv_stage, disabled, rnd):
                    qk_token = iket_range("mma-qk")
                    for ki in range(HEAD_DIM // MMA_K):
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[MMA_F16](
                                tmem_base + txl.uint32(q_stage * MMA_N),
                                desc_at(q_desc, q_stage * Q_STAGE16 + qoff(ki)),
                                desc_at(k_desc, kv_stage * KV_STAGE16 + koff(ki)),
                                txl.uint32(ID_QK),
                                disabled[0],
                                disabled[1],
                                disabled[2],
                                disabled[3],
                                ki != 0,
                            )
                    with txl.if_(elected()), txl.then_():
                        mk.give(s_full_l, rnd * N_TILES + q_stage, at=(q_stage,), owns=tcols(q_stage * MMA_N, MMA_N),
                                completion="tcgen05")
                    txl.cuda.iket.range_end(qk_token[0])

                def gemm_pv_part1(i_q, kv_stage, should_accumulate, disabled):
                    for ki in range(K_SPLIT // MMA_K):
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[MMA_F16](
                                tmem_base + txl.uint32((N_TILES + i_q) * MMA_N),
                                tmem_base
                                + txl.uint32((1 - i_q) * MMA_N + MMA_N // 2 + ki * (MMA_K // 2)),
                                desc_at(v_desc, kv_stage * KV_STAGE16 + mnoff(ki)),
                                txl.uint32(ID_PV),
                                disabled[0],
                                disabled[1],
                                disabled[2],
                                disabled[3],
                                True if ki != 0 else txl.cast(should_accumulate, "bool"),
                            )

                def gemm_pv_part2(i_q, kv_stage, disabled):
                    mk.take(p_tail_l, gstep_m * N_TILES + i_q, at=(i_q, tmem_epoch.phase),
                            owns=tcols((1 - i_q) * MMA_N + MMA_N // 2 + K_SPLIT // 2, (BLK_N - K_SPLIT) // 2))
                    # Port: the rest of P came from the softmax's tcgen05.st (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    for ki in range((BLK_N - K_SPLIT) // MMA_K):
                        with txl.if_(elected()), txl.then_():
                            txl.ptx[MMA_F16](
                                tmem_base + txl.uint32((N_TILES + i_q) * MMA_N),
                                tmem_base
                                + txl.uint32(
                                    (1 - i_q) * MMA_N
                                    + MMA_N // 2
                                    + K_SPLIT // 2
                                    + ki * (MMA_K // 2)
                                ),
                                desc_at(
                                    v_desc, kv_stage * KV_STAGE16 + mnoff(K_SPLIT // MMA_K + ki)
                                ),
                                txl.uint32(ID_PV),
                                disabled[0],
                                disabled[1],
                                disabled[2],
                                disabled[3],
                                True,
                            )

                def gemm_pv(i_q, kv_stage, should_accumulate, selected_disabled, n, n_blocks_):
                    pv_token = iket_range("mma-pv")
                    disabled = txl.alloc_local([4], "uint32")
                    for word in range(4):
                        txl.assign(
                            disabled[word],
                            txl.Select(
                                should_accumulate != 0, selected_disabled[word], txl.uint32(0)
                            ),
                        )
                    gemm_pv_part1(i_q, kv_stage, should_accumulate, disabled)
                    gemm_pv_part2(i_q, kv_stage, disabled)
                    with txl.if_(elected()), txl.then_():
                        # O to its softmax warpgroup for the next block's rescale; on warpgroup 1's last block also
                        # the P region its PV read.
                        mk.give(pv_full_l, gstep_m * N_TILES + i_q, at=(i_q,), completion="tcgen05", owns=(
                            tcols((N_TILES + i_q) * MMA_N, txl.Select(n + 1 < n_blocks_, MMA_N, 0)),
                            tcols((1 - i_q) * MMA_N + MMA_N // 2,
                               txl.Select(txl.And(i_q == 1, n + 2 == n_blocks_), MMA_N // 2, 0)),
                        ))
                    txl.cuda.iket.range_end(pv_token[0])

                running_m = txl.local_scalar("int32", init=1)
                mma_task = mk.task("mma", cta_item)
                mma_task.__enter__()
                # S0 and S1 (O comes from o_empty).
                mk.take(launcher, 0, owns=tcols(0, N_TILES * MMA_N))
                with txl.while_(running_m != 0):
                    slot_m = it_m & 1
                    mk.take(union_ready_l, slot_m, at=(slot_m, (it_m >> 1) & 1), owns=meta_slot(slot_m, R))
                    n_blocks = ld_shared_i32(meta_ptr(slot_m, 0))
                    with txl.if_(n_blocks < 0), txl.then_():
                        txl.assign(running_m, 0)
                    with txl.if_(n_blocks > 0), txl.then_():
                        acc = txl.local_scalar("int32", init=0)
                        for i_q in range(N_TILES):
                            mk.take(q_full_l, i_q, at=(i_q, q_epoch.phase), owns=W(q_smem[i_q]))
                            if i_q == 0:
                                mk.take(kv_full_l, kv_pipe.stage, at=(kv_pipe.stage, kv_pipe.phase),
                                        owns=W(k_smem[kv_pipe.stage]))
                            first_disabled = txl.alloc_local([4], "uint32")
                            for word in range(4):
                                txl.assign(first_disabled[word], txl.uint32(0))
                            gemm_qk(i_q, kv_pipe.stage, first_disabled, gstep_m)
                            if i_q == N_TILES - 1:
                                with txl.if_(elected()), txl.then_():
                                    mk.give(kv_empty_l, kv_pipe.stage, at=(kv_pipe.stage,), completion="tcgen05",
                                            owns=W(k_smem[kv_pipe.stage]))
                        kv_pipe.advance()
                        with txl.if_(n_blocks == 1), txl.then_():
                            for i_q in range(N_TILES):
                                with txl.if_(elected()), txl.then_():
                                    mk.give(q_empty_l, i_q, at=(i_q,), completion="tcgen05", owns=W(q_smem[i_q]))
                        with txl.serial(n_blocks, unroll=False) as n:
                            has_next = n + 1 < n_blocks
                            k_stage = txl.local_scalar("int32", init=kv_pipe.stage)
                            k_phase = txl.local_scalar("int32", init=kv_pipe.phase)
                            with txl.if_(has_next), txl.then_():
                                kv_pipe.advance()
                            v_stage = txl.local_scalar("int32", init=kv_pipe.stage)
                            v_phase = txl.local_scalar("int32", init=kv_pipe.phase)
                            kv_pipe.advance()
                            for i_q in range(N_TILES):
                                current_disabled = load_output_lane_mask(slot_m, n, i_q)
                                with txl.if_(has_next), txl.then_():
                                    if i_q == 0:
                                        mk.take(kv_full_l, k_stage, at=(k_stage, k_phase), owns=W(k_smem[k_stage]))
                                    # S lower half for the next QK (on tile 0's first block the upper half too;
                                    # later the P that PV read).
                                    mk.take(s_free_l, gstep_m * N_TILES + i_q, at=(i_q, gstep_m & 1), owns=tcols(
                                        i_q * MMA_N, txl.Select(txl.And(i_q == 0, n == 0), MMA_N, MMA_N // 2)))
                                    # Port: S is free once the softmax's tcgen05.ld completed (records/msa_prefill_multishape/plan.md).
                                    txl.ptx.tcgen05.fence__after_thread_sync()
                                    next_disabled = load_output_lane_mask(slot_m, n + 1, i_q)
                                    gemm_qk(i_q, k_stage, next_disabled, gstep_m + 1)
                                    with txl.if_(n == n_blocks - 2), txl.then_():
                                        with txl.if_(elected()), txl.then_():
                                            mk.give(q_empty_l, i_q, at=(i_q,), completion="tcgen05",
                                                    owns=W(q_smem[i_q]))
                                    if i_q == N_TILES - 1:
                                        with txl.if_(elected()), txl.then_():
                                            mk.give(kv_empty_l, k_stage, at=(k_stage,), completion="tcgen05",
                                                    owns=W(k_smem[k_stage]))
                                if i_q == 0:
                                    mk.take(kv_full_l, v_stage, at=(v_stage, v_phase), owns=W(k_smem[v_stage]))
                                with txl.if_(n == 0), txl.then_():
                                    mk.take(o_empty_l, (it_m - 1) * N_TILES + i_q, at=(i_q, (it_m + 1) & 1),
                                            owns=tcols((N_TILES + i_q) * MMA_N, MMA_N))
                                # P's head; O back from the rescale after the first block; S lower half on the last
                                # block.
                                mk.take(p_head_l, gstep_m * N_TILES + i_q, at=(i_q, tmem_epoch.phase), owns=(
                                    tcols((1 - i_q) * MMA_N + MMA_N // 2, K_SPLIT // 2),
                                    tcols((N_TILES + i_q) * MMA_N, txl.Select(n == 0, 0, MMA_N)),
                                    tcols(i_q * MMA_N, txl.Select(n + 1 == n_blocks, MMA_N // 2, 0)),
                                ))
                                # Port: P's head and the rescaled (or freed) O came from the softmax (records/msa_prefill_multishape/plan.md).
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                gemm_pv(i_q, v_stage, acc, current_disabled, n, n_blocks)
                                if i_q == N_TILES - 1:
                                    with txl.if_(elected()), txl.then_():
                                        mk.give(kv_empty_l, v_stage, at=(v_stage,), completion="tcgen05",
                                                owns=W(k_smem[v_stage]))
                                with txl.if_(n == n_blocks - 1), txl.then_():
                                    with txl.if_(elected()), txl.then_():
                                        mk.give(o_full_l, it_m * N_TILES + i_q, at=(i_q,),
                                                owns=tcols((N_TILES + i_q) * MMA_N, MMA_N), completion="tcgen05")
                            txl.assign(acc, 1)
                            tmem_epoch.advance()
                            txl.assign(gstep_m, gstep_m + 1)
                        q_epoch.advance()
                        mk.give(union_free_l, slot_m, at=(slot_m,), owns=meta_slot(slot_m, R))
                    txl.assign(it_m, it_m + 1)
                mma_task.__exit__(None, None, None)

            with r_store:
                it_s = txl.local_scalar("int32", init=0)
                running_s = txl.local_scalar("int32", init=1)
                store_task = mk.task("store", cta_item)
                store_task.__enter__()
                with txl.while_(running_s != 0):
                    slot_s = it_s & 1
                    mk.take(union_ready_l, slot_s, at=(slot_s, (it_s >> 1) & 1), owns=meta_slot(slot_s, R))
                    n_blocks_st = ld_shared_i32(meta_ptr(slot_s, 0))
                    with txl.if_(n_blocks_st < 0), txl.then_():
                        txl.assign(running_s, 0)
                    with txl.if_(n_blocks_st > 0), txl.then_():
                        q_start_st = ld_shared_i32(meta_ptr(slot_s, 2))
                        kv_head_st = ld_shared_i32(meta_ptr(slot_s, 3))
                        q_valid_st = ld_shared_i32(meta_ptr(slot_s, 4))
                        # Release the metadata slot after all three consumers
                        # have captured it; output staging has its own lifetime.
                        mk.give(union_free_l, slot_s, at=(slot_s,), owns=meta_slot(slot_s, R))
                        store_token = iket_range("tma-store")
                        for i_q in range(N_TILES):
                            seq_s = it_s * N_TILES + i_q
                            mk.take(staged_l, seq_s, at=(0, seq_s & 1), owns=W(o_smem))
                            tile_full = q_valid_st >= (i_q + 1) * TOK_PER_TILE
                            with txl.if_(txl.And(tile_full, elected())), txl.then_():
                                # The tile's output rows, written by the store until the launch ends.
                                o_row0 = q_start_st + i_q * TOK_PER_TILE
                                mk.take(launcher, seq_s, owns=W(tensor_map(
                                    txl.address_of(o_map), (0, HEAD_DIM // 2), (kv_head_st * GQA, kv_head_st * GQA + GQA),
                                    (o_row0, o_row0 + TOK_PER_TILE), (0, 2))))
                                txl.ptx[TMA_S2G_4D](
                                    txl.address_of(o_map),
                                    txl.int32(0),
                                    txl.cast(kv_head_st * GQA, "int32"),
                                    txl.cast(q_start_st + i_q * TOK_PER_TILE, "int32"),
                                    txl.int32(0),
                                    o_smem.ptr_to(0, 0),
                                )
                                txl.ptx.cp.async_.bulk.commit_group()
                            with txl.if_(tile_full), txl.then_():
                                # Source-read completion is sufficient before
                                # the epilogue reuses this shared-memory tile.
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                            with txl.if_(elected()), txl.then_():
                                mk.give(staging_free_l, seq_s, at=(0,), owns=W(o_smem))
                        txl.cuda.iket.range_end(store_token[0])
                    txl.assign(it_s, it_s + 1)
                store_task.__exit__(None, None, None)

            with r_idle:
                pass

        with r_xform:
            if kv_fp8:
                it_t = txl.local_scalar("int32", init=0)
                running_t = txl.local_scalar("int32", init=1)
                row = tid_in_wg
                with txl.while_(running_t != 0):
                    # An "xform" Task per task of the schedule.
                    with mk.task("xform", it_t):
                        slot_t = it_t & 1
                        # The task's block count.
                        block_count = R(union_meta[slot_t * U_META_FIELDS : slot_t * U_META_FIELDS + 1])
                        mk.take(union_ready_l, slot_t, at=(slot_t, (it_t >> 1) & 1), owns=block_count)
                        n_blocks_t = ld_shared_i32(meta_ptr(slot_t, 0))
                        with txl.if_(n_blocks_t < 0), txl.then_():
                            txl.assign(running_t, 0)
                        with txl.if_(n_blocks_t > 0), txl.then_():
                            # Port: the block count back to the slot's reuse (records/msa_prefill_multishape/plan.md, difference 4).
                            mk.give(union_free_l, slot_t, at=(slot_t,), owns=block_count)
                            with txl.serial(2 * n_blocks_t, unroll=False) as _j:
                                mk.take(stg_full_l, stg_pipe.stage, at=(stg_pipe.stage, stg_pipe.phase),
                                        owns=W(stg_smem[stg_pipe.stage]))
                                mk.take(kv_empty_l, kv_pipe.stage, at=(kv_pipe.stage, kv_pipe.phase),
                                        owns=W(k_smem[kv_pipe.stage]))
                                xf_token = iket_range("xform", leader_only=True)
                                src_words = txl.alloc_local([4], "uint32")
                                out_words = txl.alloc_local([8], "uint32")
                                for c in range(HEAD_DIM // 16):
                                    txl.ptx.ld.shared.v4.b32(
                                        src_words[0],
                                        src_words[1],
                                        src_words[2],
                                        src_words[3],
                                        stg_smem[stg_pipe.stage].ptr_to(row, c * 16),
                                    )
                                    for w in range(4):
                                        txl.ptx.cvt.rn.bf16x2.e4m3x2(
                                            out_words[2 * w], txl.cast(src_words[w], "uint16")
                                        )
                                        txl.ptx.cvt.rn.bf16x2.e4m3x2(
                                            out_words[2 * w + 1],
                                            txl.cast(
                                                txl.shift_right(src_words[w], txl.uint32(16)), "uint16"
                                            ),
                                        )
                                    for half in range(2):
                                        txl.ptx.st.shared.v4.b32(
                                            k_smem[kv_pipe.stage].ptr_to(row, c * 16 + half * 8),
                                            out_words[half * 4],
                                            out_words[half * 4 + 1],
                                            out_words[half * 4 + 2],
                                            out_words[half * 4 + 3],
                                        )
                                txl.ptx.fence.proxy.async_.shared__cta()
                                mk.give(kv_full_l, kv_pipe.stage, at=(kv_pipe.stage,), owns=W(k_smem[kv_pipe.stage]))
                                mk.give(stg_empty_l, stg_pipe.stage, at=(stg_pipe.stage,), owns=W(stg_smem[stg_pipe.stage]))
                                txl.cuda.iket.range_end(xf_token[0])
                                stg_pipe.advance()
                                kv_pipe.advance()
                        txl.assign(it_t, it_t + 1)
            else:
                pass

        with r_softmax:
            it_x = txl.local_scalar("int32", init=0)
            gstep_x = txl.local_scalar("int32", init=0)
            with txl.if_(wg_id == 1), txl.then_():
                with mk.task("xu_turn_first", warp_cta):
                    mk.give(xu_next_l, 0, at=(0,), owns=())
            softmax_task = mk.task("softmax", warp_cta)
            softmax_task.__enter__()
            rows = (warp_id * 32, warp_id * 32 + 32)
            other = 1 - wg_id
            p_cols = other * MMA_N + MMA_N // 2  # this warpgroup's P, over the other S's upper half
            o_cols = (N_TILES + wg_id) * MMA_N
            tok_local = tid_in_wg // GQA
            head_local = tid_in_wg % GQA
            row_max = txl.local_scalar("float32")
            row_sum = txl.alloc_local([1], "float32")
            q_pos = txl.local_scalar("int32")
            mask_base = txl.local_scalar("int32")

            def mask_r2p(s_chunk, col_limit, ncol):
                CHUNK_SIZE = 32
                for s_ in range(ceildiv(ncol, CHUNK_SIZE)):
                    k_keep = txl.max(col_limit - s_ * CHUNK_SIZE, 0)
                    mask_inv = txl.local_scalar("uint32")
                    txl.assign(
                        mask_inv, shl_u32_clamp(txl.uint32(0xFFFFFFFF), txl.cast(k_keep, "uint32"))
                    )
                    for i in range(CHUNK_SIZE):
                        if i < ncol - s_ * CHUNK_SIZE:
                            c = s_ * CHUNK_SIZE + i
                            in_bound = txl.bitwise_and(
                                txl.bitwise_not(mask_inv),
                                txl.shift_left(txl.uint32(1), txl.uint32(i)),
                            )
                            txl.ptx.mov.b32(
                                s_chunk[c],
                                txl.Select(
                                    txl.cast(in_bound, "bool"), s_chunk[c], txl.float32(NEG_INF)
                                ),
                            )

            def apply_causal_mask(s_chunk, blk):
                col_limit_right = q_pos - blk * BLK_N + 1
                mask_r2p(s_chunk, col_limit_right, BLK_N)

            def rescale_o_rows(scale):
                RESCALE_TILE = 16
                o_row = txl.alloc_local([RESCALE_TILE], "float32")
                for d_tile in range(HEAD_DIM // RESCALE_TILE):
                    d_start = d_tile * RESCALE_TILE
                    addr = tmem((N_TILES + wg_id) * MMA_N + d_start)
                    tmem_load(o_row, 0, addr, RESCALE_TILE)
                    # Make the asynchronous TMEM read complete before the
                    # other softmax warp group can reuse overlapping columns.
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    for i in range(RESCALE_TILE // 2):
                        mul_f32x2(o_row, 2 * i, scale)
                    tmem_store(o_row, 0, addr)
                txl.ptx.tcgen05.wait__st.sync.aligned()

            def softmax_step(blk, other_par, n, n_blocks_, other_round, apply_mask=False, is_first=False):
                last = n + 1 == n_blocks_
                # Warpgroup 1's P on its last block (of several) goes over S0's upper half as the MMA warp returns it
                # after its PV, not as warpgroup 0 frees it.
                last_p_reuse = txl.And(wg_id == 1, txl.And(n_blocks_ > 1, last))
                s_chunk = txl.alloc_local([BLK_N], "float32")
                p_chunk = txl.alloc_local([BLK_N // 2], "uint32")
                sel_word = ld_shared_u32(token_masks.ptr_to([mask_base + (blk >> 5)]))
                selected = txl.local_scalar(
                    "int32",
                    init=txl.cast(
                        txl.bitwise_and(
                            txl.shift_right(sel_word, txl.cast(txl.bitwise_and(blk, 31), "uint32")),
                            txl.uint32(1),
                        ),
                        "int32",
                    ),
                )
                mk.take(s_full_l, gstep_x * N_TILES + wg_id, at=(wg_id, score_epoch.phase),
                        owns=tcols(wg_id * MMA_N, MMA_N, rows))
                # Port: S was written by the QK the commit tracks (records/msa_prefill_multishape/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                with txl.if_(warp_id == 0), txl.then_():
                    txl.cuda.iket.mark("softmax-phase-0")
                softmax_max_token = iket_range("softmax-max", leader_only=True)
                tile_max = txl.alloc_local([1], "float32")
                for chunk_idx in range(BLK_N // 32):
                    tmem_load(s_chunk, chunk_idx * 32, tmem(wg_id * MMA_N + chunk_idx * 32), 32)
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                if apply_mask:
                    apply_causal_mask(s_chunk, blk)
                row_max_old = txl.local_scalar("float32")
                if is_first:
                    reduce_max_128(tile_max, s_chunk)
                    txl.assign(
                        tile_max[0], txl.Select(selected != 0, tile_max[0], txl.float32(NEG_INF))
                    )
                else:
                    txl.assign(row_max_old, row_max)
                    txl.assign(tile_max[0], row_max_old)
                    reduce_max_128(tile_max, s_chunk, accum=True)
                    txl.assign(tile_max[0], txl.Select(selected != 0, tile_max[0], row_max_old))
                # Port: the S loads are ordered before S is freed (records/msa_prefill_multishape/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                # Lower half to the MMA warp (before the item's last block), upper half to the MMA warp or the other
                # warpgroup's P.
                mk.give(s_free_l, gstep_x * N_TILES + wg_id, at=(wg_id,), owns=(
                    tcols(wg_id * MMA_N, txl.Select(last, 0, MMA_N // 2), rows),
                    tcols(wg_id * MMA_N + MMA_N // 2, MMA_N // 2, rows),
                ))
                row_max_new = txl.local_scalar("float32")
                acc_scale = txl.local_scalar("float32", init=txl.float32(1.0))
                acc_scale_ = txl.local_scalar("float32")
                row_max_safe = txl.local_scalar("float32")
                txl.assign(row_max_new, tile_max[0])
                txl.assign(
                    row_max_safe,
                    txl.if_then_else(
                        tile_max[0] == txl.float32(NEG_INF), txl.float32(0.0), tile_max[0]
                    ),
                )
                if not is_first:
                    txl.assign(acc_scale_, (row_max_old - row_max_safe) * scale_log2)
                    with txl.if_(acc_scale_ >= -RESCALE_THRESHOLD):
                        with txl.then_():
                            txl.assign(row_max_new, row_max_old)
                            txl.assign(row_max_safe, row_max_old)
                        with txl.else_():
                            with txl.if_(row_max_old != txl.float32(NEG_INF)), txl.then_():
                                txl.ptx.ex2.approx.ftz.f32(acc_scale, acc_scale_)
                txl.assign(row_max, row_max_new)
                row_max_scaled = row_max_safe * scale_log2
                txl.cuda.iket.range_end(softmax_max_token[0])
                if not is_first:
                    should_rescale = txl.local_scalar(
                        "int32", init=txl.Select(acc_scale < txl.float32(1.0), 1, 0)
                    )
                    any_needs_rescale = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        any_needs_rescale, txl.ptx.pred(should_rescale), txl.uint32(0xFFFFFFFF)
                    )
                    with txl.if_(any_needs_rescale != 0), txl.then_():
                        rescale_token = iket_range("rescale", leader_only=True)
                        mk.take(pv_full_l, (gstep_x - 1) * N_TILES + wg_id, at=(wg_id, (gstep_x + 1) & 1),
                                owns=tcols(o_cols, MMA_N, rows))
                        # Port: O was written by the PV the commit tracks (records/msa_prefill_multishape/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        rescale_o_rows(acc_scale)
                        txl.cuda.iket.range_end(rescale_token[0])
                turn_token = iket_range("xu-turn-wait", leader_only=True)
                mk.take(xu_next_l, 2 * gstep_x + wg_id, at=(wg_id, gstep_x & 1), owns=())
                txl.cuda.iket.range_end(turn_token[0])
                softmax_exp2_token = iket_range("softmax-exp2", leader_only=True)
                bias = txl.local_scalar("float32")
                txl.assign(
                    bias,
                    txl.Select(
                        selected != 0, txl.float32(0.0) - row_max_scaled, txl.float32(NEG_INF)
                    ),
                )
                scale_pair = txl.local_scalar("uint64")
                bias_pair = txl.local_scalar("uint64")
                txl.ptx.mov.b64(
                    scale_pair, txl.float32(1.0) * scale_log2, txl.float32(1.0) * scale_log2
                )
                txl.ptx.mov.b64(bias_pair, bias, bias)
                sum_acc = [txl.local_scalar("uint64") for _ in range(N_SUM_ACC)]
                for a in sum_acc:
                    txl.ptx.mov.b64(a, txl.float32(0.0), txl.float32(0.0))
                pair_tmp = txl.local_scalar("uint64")
                for frag_idx in range(4):
                    for i in range(BLK_N // 4 // 2):
                        idx = frag_idx * BLK_N // 4 + 2 * i
                        txl.ptx.mov.b64(pair_tmp, s_chunk[idx], s_chunk[idx + 1])
                        txl.ptx.fma.rz.ftz.f32x2(pair_tmp, pair_tmp, scale_pair, bias_pair)
                        txl.ptx.mov.b64(s_chunk[idx], s_chunk[idx + 1], pair_tmp)
                        if (
                            i * 2 % 16 < 16 - 2 * EMU_PAIRS
                            or frag_idx >= 4 - 1
                            or frag_idx < EMU_START
                            or apply_mask
                        ):
                            txl.ptx.ex2.approx.ftz.f32(s_chunk[idx], s_chunk[idx])
                            txl.ptx.ex2.approx.ftz.f32(s_chunk[idx + 1], s_chunk[idx + 1])
                        else:
                            ex2_emulation_2(s_chunk, idx, s_chunk[idx], s_chunk[idx + 1])
                txl.cuda.warp_sync()
                mk.give(xu_next_l, 2 * (gstep_x + wg_id) + 1 - wg_id, at=(1 - wg_id,), owns=())
                txl.cuda.warp_sync()
                for frag_idx in range(4):
                    for i in range(BLK_N // 4 // 2):
                        idx = frag_idx * BLK_N // 4 + 2 * i
                        txl.ptx.mov.b64(pair_tmp, s_chunk[idx], s_chunk[idx + 1])
                        acc_k = sum_acc[(frag_idx * (BLK_N // 8) + i) % N_SUM_ACC]
                        txl.ptx.add.rn.ftz.f32x2(acc_k, acc_k, pair_tmp)
                        cast_f32x2_bf16x2(p_chunk, s_chunk, idx)
                    if frag_idx == P_SPLIT_Q - 1:
                        # O (unless the rescale took it) and the P region: the last PV's, the other warpgroup's
                        # S upper half.
                        mk.take(pv_full_l, (gstep_x - 1) * N_TILES + wg_id, at=(wg_id, (gstep_x + 1) & 1), owns=(
                            tcols(o_cols, 0 if is_first else txl.Select(any_needs_rescale != 0, 0, MMA_N), rows),
                            tcols(p_cols, txl.Select(last_p_reuse, MMA_N // 2, 0), rows),
                        ))
                        mk.take(s_free_l, other_round * N_TILES + other, at=(other, other_par),
                                owns=tcols(p_cols, txl.Select(last_p_reuse, 0, MMA_N // 2), rows))
                        # Port: P overwrites columns the last PV and the other warpgroup's S loads read (records/msa_prefill_multishape/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        for i in range(P_SPLIT_Q):
                            tmem_store(
                                p_chunk,
                                i * BLK_N // 4 // 2,
                                tmem(((1 - wg_id) * 2 * MMA_N + MMA_N + i * BLK_N // 4) // 2),
                            )
                    if frag_idx == P_SPLIT_Q:
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        # Port: P's head and the rescaled O are ordered before they are published (records/msa_prefill_multishape/plan.md).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(p_head_l, gstep_x * N_TILES + wg_id, at=(wg_id,), owns=(
                            tcols(p_cols, K_SPLIT // 2, rows),
                            tcols(o_cols, 0 if is_first else MMA_N, rows),
                            tcols(wg_id * MMA_N, txl.Select(last, MMA_N // 2, 0), rows),
                        ))
                txl.cuda.iket.range_end(softmax_exp2_token[0])
                softmax_tmem_st_token = iket_range("softmax-tmem-st", leader_only=True)
                for i in range(4 - P_SPLIT_Q):
                    tmem_store(
                        p_chunk,
                        (P_SPLIT_Q + i) * BLK_N // 4 // 2,
                        tmem(((1 - wg_id) * 2 * MMA_N + MMA_N + (P_SPLIT_Q + i) * BLK_N // 4) // 2),
                    )
                txl.ptx.tcgen05.wait__st.sync.aligned()
                # Port: the rest of P is ordered before it is published (records/msa_prefill_multishape/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_tail_l, gstep_x * N_TILES + wg_id, at=(wg_id,),
                        owns=tcols(p_cols + K_SPLIT // 2, (BLK_N - K_SPLIT) // 2, rows))
                txl.cuda.iket.range_end(softmax_tmem_st_token[0])
                softmax_sum_token = iket_range("softmax-sum", leader_only=True)
                score_epoch.advance()
                for step in (4, 2, 1):
                    for a in range(step):
                        txl.ptx.add.rn.ftz.f32x2(sum_acc[a], sum_acc[a], sum_acc[a + step])
                sum_lo = txl.local_scalar("float32")
                sum_hi = txl.local_scalar("float32")
                txl.ptx.mov.b64(sum_lo, sum_hi, sum_acc[0])
                if is_first:
                    txl.assign(row_sum[0], sum_lo + sum_hi)
                else:
                    txl.assign(row_sum[0], row_sum[0] * acc_scale + (sum_lo + sum_hi))
                txl.cuda.iket.range_end(softmax_sum_token[0])
                txl.assign(gstep_x, gstep_x + 1)

            running_x = txl.local_scalar("int32", init=1)
            with txl.while_(running_x != 0):
                slot_x = it_x & 1
                mk.take(union_ready_l, slot_x, at=(slot_x, (it_x >> 1) & 1), owns=meta_slot(slot_x, R))
                n_blocks_s = ld_shared_i32(meta_ptr(slot_x, 0))
                with txl.if_(n_blocks_s < 0), txl.then_():
                    txl.assign(running_x, 0)
                with txl.if_(n_blocks_s > 0), txl.then_():
                    n_masked_s = ld_shared_i32(meta_ptr(slot_x, 1))
                    q_start_x = ld_shared_i32(meta_ptr(slot_x, 2))
                    kv_head_x = ld_shared_i32(meta_ptr(slot_x, 3))
                    q_valid_x = ld_shared_i32(meta_ptr(slot_x, 4))
                    pos_base_x = ld_shared_i32(meta_ptr(slot_x, 5))
                    my_tok = wg_id * TOK_PER_TILE + tok_local
                    txl.assign(q_pos, pos_base_x + my_tok)
                    txl.assign(mask_base, (slot_x * TOK_PER_CTA + my_tok) * MASK_WORDS)
                    list_base = slot_x * MAX_BLOCKS

                    def other_parity(n):
                        if_wg0 = gstep_x & 1
                        nxt = txl.Select(n + 1 < n_blocks_s, (gstep_x + 1) & 1, gstep_x & 1)
                        return txl.Select(wg_id == 0, if_wg0, nxt)

                    def other_round(n):
                        nxt = txl.Select(n + 1 < n_blocks_s, gstep_x + 1, gstep_x)
                        return txl.Select(wg_id == 0, gstep_x, nxt)

                    def step(blk, n, **kw):
                        softmax_step(blk, other_parity(n), n, n_blocks_s, other_round(n), **kw)

                    blk0 = ld_shared_i32(union_list.ptr_to([list_base]))
                    step(blk0, txl.int32(0), apply_mask=True, is_first=True)
                    n_masked_rest = txl.max(n_masked_s - 1, 0)
                    with txl.serial(n_masked_rest, unroll=False) as i:
                        blk_m = ld_shared_i32(union_list.ptr_to([list_base + 1 + i]))
                        step(blk_m, 1 + i, apply_mask=True)
                    start_plain = txl.max(n_masked_s, 1)
                    with txl.serial(n_blocks_s - start_plain, unroll=False) as i:
                        blk_p = ld_shared_i32(union_list.ptr_to([list_base + start_plain + i]))
                        step(blk_p, start_plain + i, apply_mask=False)
                    mk.give(union_free_l, slot_x, at=(slot_x,), owns=meta_slot(slot_x, R))

                    epi_wait_token = iket_range("epi-wait-o", leader_only=True)
                    mk.take(o_full_l, it_x * N_TILES + wg_id, at=(wg_id, it_x & 1), owns=tcols(o_cols, MMA_N, rows))
                    # Port: O was written by the PV the commit tracks (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    txl.cuda.iket.range_end(epi_wait_token[0])
                    epi_token = iket_range("epi-store", leader_only=True)
                    acc_O_row_is_zero_or_nan = tvm_tirx.tirx.any(
                        row_sum[0] == txl.float32(0.0), row_sum[0] != row_sum[0]
                    )
                    norm_scale = txl.local_scalar("float32")
                    txl.ptx.rcp.approx.ftz.f32(
                        norm_scale,
                        txl.Select(acc_O_row_is_zero_or_nan, txl.float32(1.0), row_sum[0]),
                    )
                    EPI_LD = 32
                    o_row_f32 = txl.alloc_local([HEAD_DIM], "float32")
                    o_row_bf16 = txl.alloc_local([HEAD_DIM // 2], "uint32")
                    for d_tile in range(HEAD_DIM // EPI_LD):
                        tmem_load(
                            o_row_f32,
                            d_tile * EPI_LD,
                            tmem((N_TILES + wg_id) * MMA_N + d_tile * EPI_LD),
                            EPI_LD,
                        )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    # Port: the O loads are ordered before O is freed (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(o_empty_l, it_x * N_TILES + wg_id, at=(wg_id,), owns=tcols(o_cols, MMA_N, rows))
                    seq_x = it_x * N_TILES + wg_id
                    # Repair: the previous tile is staged before this one waits for its store (records/msa_prefill_multishape/plan.md, difference
                    # 5); one parity bit then names one phase of o_smem_free.
                    mk.take(staged_l, seq_x - 1, at=(0, (seq_x + 1) & 1), owns=())
                    mk.take(staging_free_l, seq_x - 1, at=(0, (seq_x + 1) & 1), owns=staging_rows(warp_id))
                    for d_tile in range(HEAD_DIM // EPI_LD):
                        d_start = d_tile * EPI_LD
                        for i in range(EPI_LD // 2):
                            mul_f32x2(o_row_f32, d_start + 2 * i, norm_scale)
                        for i in range(EPI_LD // 2):
                            cast_f32x2_bf16x2(o_row_bf16, o_row_f32, d_start + 2 * i)
                        for i in range(EPI_LD // 8):
                            w0 = d_start // 2 + i * 4
                            txl.ptx.st.shared.v4.u32(
                                o_smem.ptr_to(tid_in_wg, d_start + i * 8),
                                o_row_bf16[w0],
                                o_row_bf16[w0 + 1],
                                o_row_bf16[w0 + 2],
                                o_row_bf16[w0 + 3],
                            )
                    # A partial tile cannot be described by this fixed-size
                    # TMA box without crossing a sequence boundary.  Preserve
                    # the original per-row path only for those tail rows.
                    partial_tile = q_valid_x < (wg_id + 1) * TOK_PER_TILE
                    with txl.if_(txl.And(partial_tile, my_tok < q_valid_x)), txl.then_():
                        out_row = (q_start_x + my_tok) * HQ + kv_head_x * GQA + head_local
                        out_base = out_row * (HEAD_DIM // 2)
                        # This thread's output row, written once in the launch, kept to its end.
                        mk.take(launcher, it_x, owns=W(out[out_base : out_base + HEAD_DIM // 2]))
                        for i in range(HEAD_DIM // 8):
                            txl.ptx.st.global_.v4.b32(
                                out.ptr_to([out_base + i * 4]),
                                o_row_bf16[i * 4],
                                o_row_bf16[i * 4 + 1],
                                o_row_bf16[i * 4 + 2],
                                o_row_bf16[i * 4 + 3],
                            )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(staged_l, seq_x, at=(0,), owns=staging_rows(warp_id))
                    txl.cuda.iket.range_end(epi_token[0])
                txl.assign(it_x, it_x + 1)
            softmax_task.__exit__(None, None, None)

        txl.cuda.cta_sync()
        with txl.if_(txl.thread_id() == 0), txl.then_():
            done = txl.local_scalar("int32")
            txl.ptx.atom.acq_rel.gpu.global_.add.s32(done, sched.ptr_to([1]), txl.int32(1))
            with txl.if_(done == num_ctas - 1), txl.then_():
                txl.ptx.st.relaxed.gpu.global_.b32(sched.ptr_to([0]), txl.int32(0))
                txl.ptx.st.relaxed.gpu.global_.b32(sched.ptr_to([1]), txl.int32(0))
        with txl.if_(tvm_tirx.tirx.all(wg_id == 0, warp_id == 0)), txl.then_():
            dealloc = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(dealloc, tmem_addr.ptr_to([0]))
            txl.ptx[TMEM_RELINQUISH]()
            txl.ptx[TMEM_DEALLOC](dealloc, txl.uint32(N_COLS_TMEM))

    return msa_prefill_union


def make_prep_kernel(
    *,
    total_q,
    hq,
    hkv,
    topk,
    nblk,
    cap,
    num_seqs,
    paged,
    num_chunks,
    item_batch,
    num_ctas_main,
    backend_config=None,
):
    GQA = hq // hkv
    NBLK = nblk
    TOPK = topk
    TOTAL_Q = total_q
    HQ = hq
    B = num_seqs
    TOK = BLK_M // GQA
    NITEMS = hkv * B * NBLK
    N_PREP = num_chunks * hkv
    ROUNDS = ceildiv(NITEMS, PREP_THREADS)
    ITEM_BATCH = item_batch
    assert NBLK <= PREP_THREADS

    @txl.kernel()
    def msa_reverse_prep(
        q2k: txl.Tensor((txl.int64(),), "int32"),
        cu_q: txl.Tensor((txl.int64(),), "int32"),
        cu_k: txl.Tensor((txl.int64(),), "int32"),
        seqused: txl.Tensor((txl.int64(),), "int32"),
        cursor: txl.Tensor((txl.int64(),), "int32"),
        edge_table: txl.Tensor((txl.int64(),), "int32"),
        deg: txl.Tensor((txl.int64(),), "int32"),
        arrivals: txl.Tensor((txl.int64(),), "int32"),
        out: txl.Tensor((txl.int64(),), "int32"),
        plan: txl.Tensor((txl.int64(),), "int32"),
        batch_tab: txl.Tensor((txl.int64(),), "int32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(num_chunks, hkv), block=PREP_THREADS // 32 * 32),
            backend_config=backend_config,
        )

        cid = txl.cta_id()
        chunk, h = cid[0], cid[1]
        tid = txl.thread_id()
        lane = txl.cast(txl.lane_id(), "int32")
        warp = tid >> 5
        if USE_PDL:
            txl.ptx.griddepcontrol.launch_dependents()
        pool = txl.smem_pool()
        counts = pool.alloc((NBLK,), "int32", align=16)
        bases = pool.alloc((NBLK,), "int32", align=16)
        wsum = pool.alloc((PREP_THREADS // 32,), "int32", align=16)
        last_flag = pool.alloc((4,), "int32", align=16)
        SEQ_ROWS = ceildiv(B + 1, 4) * 4
        seq_q0 = pool.alloc((SEQ_ROWS,), "int32", align=16)
        seq_kvlen = pool.alloc((SEQ_ROWS,), "int32", align=16)

        def ld_shared_i32(ptr):
            v = txl.local_scalar("int32")
            txl.ptx.ld.shared.b32(v, ptr)
            return v

        def block_excl_scan(val):
            """Exclusive prefix of `val` over the CTA's threads; returns (exclusive, total)."""
            incl = txl.local_scalar("int32", init=val)
            for d in (1, 2, 4, 8, 16):
                other = txl.local_scalar("int32")
                txl.ptx.shfl_sync.up.b32(
                    other, incl, txl.uint32(d), txl.uint32(0), txl.uint32(0xFFFFFFFF)
                )
                with txl.if_(lane >= d), txl.then_():
                    txl.assign(incl, incl + other)
            with txl.if_(lane == 31), txl.then_():
                txl.ptx.st.shared.b32(wsum.ptr_to([warp]), incl)
            txl.cuda.cta_sync()
            woff = txl.local_scalar("int32", init=0)
            total = txl.local_scalar("int32", init=0)
            for w in range(PREP_THREADS // 32):
                v = ld_shared_i32(wsum.ptr_to([w]))
                txl.assign(total, total + v)
                with txl.if_(txl.int32(w) < warp), txl.then_():
                    txl.assign(woff, woff + v)
            txl.cuda.cta_sync()
            return incl - val + woff, total

        def chunk_of(tp, total):
            """Guided self-scheduling batch size for an item whose first tile sits at queue position tp."""
            return txl.max(
                txl.min((total - tp) // (2 * num_ctas_main), txl.int32(ITEM_BATCH)), txl.int32(1)
            )

        def ldg(ptr):
            v = txl.local_scalar("int32")
            txl.ptx.ld.global_.nc.b32(v, ptr)
            return v

        tok_abs = chunk * PREP_THREADS + tid
        chunk_begin = chunk * PREP_THREADS
        chunk_end = txl.min(chunk_begin + PREP_THREADS, TOTAL_Q)

        # One Task per CTA, its (chunk, kv head) (records/msa_prefill_multishape/plan.md). The done count on plan[2] hands every CTA's cursor
        # increments to the last CTA, which plans the schedule.
        launcher = mk.link()
        done = mk.link(mk.contracts.Counter, plan)
        prep_task = mk.task("prep", (chunk, h))
        prep_task.__enter__()
        token_rows = (tok_abs * HQ + h * GQA) * (HEAD_DIM // 2)
        mk.take(launcher, 0, owns=(
            W(counts[:]), W(bases[:]), W(wsum[:]), W(last_flag[:]), W(seq_q0[:]), W(seq_kvlen[:]),
            R(q2k[(h * TOTAL_Q + chunk_begin) * TOPK : (h * TOTAL_Q + chunk_end) * TOPK]), R(cu_q[:]),
            R(seqused[:]) if paged else R(cu_k[:]),
            ADD(cursor[h * B * NBLK : (h + 1) * B * NBLK]),
            APPEND(edge_table[h * B * NBLK * cap : (h + 1) * B * NBLK * cap]),
            W(deg[h * TOTAL_Q + chunk_begin : h * TOTAL_Q + chunk_end]),
            W(arrivals[h * TOTAL_Q + chunk_begin : h * TOTAL_Q + chunk_end]),
            # The rows of this thread's token for the head group (zeroed when it selects no block).
            W(out[token_rows : token_rows + txl.Select(tok_abs < TOTAL_Q, GQA * (HEAD_DIM // 2), 0)]),
        ))
        idxs = txl.alloc_local([TOPK], "int32")
        pos = txl.alloc_local([TOPK], "int32")
        n_valid = txl.local_scalar("int32", init=0)

        for bidx in range(B):
            q0 = ldg(cu_q.ptr_to([bidx]))
            q1 = ldg(cu_q.ptr_to([bidx + 1]))
            overlaps = txl.And(chunk_begin < q1, chunk_end > q0)
            with txl.if_(overlaps), txl.then_():
                t_local = tok_abs - q0
                valid_tok = txl.And(tok_abs >= q0, tok_abs < q1)
                with txl.if_(tid < NBLK), txl.then_():
                    txl.ptx.st.shared.b32(counts.ptr_to([tid]), txl.int32(0))
                txl.cuda.cta_sync()
                for s in range(TOPK):
                    txl.assign(idxs[s], txl.int32(-1))
                    txl.assign(pos[s], txl.int32(0))
                txl.assign(n_valid, txl.int32(0))
                with txl.if_(valid_tok), txl.then_():
                    base = (h * TOTAL_Q + tok_abs) * TOPK
                    for vec in range(TOPK // 4):
                        txl.ptx.ld.global_.nc.v4.b32(
                            idxs[vec * 4],
                            idxs[vec * 4 + 1],
                            idxs[vec * 4 + 2],
                            idxs[vec * 4 + 3],
                            q2k.ptr_to([base + vec * 4]),
                        )
                    for s in range(TOPK):
                        with txl.if_(txl.And(idxs[s] >= 0, idxs[s] < NBLK)):
                            with txl.then_():
                                old = txl.local_scalar("int32")
                                txl.ptx.atom.shared.add.s32(
                                    old, counts.ptr_to([idxs[s]]), txl.int32(1)
                                )
                                txl.assign(pos[s], old)
                                txl.assign(n_valid, n_valid + 1)
                            with txl.else_():
                                txl.assign(idxs[s], txl.int32(-1))
                txl.cuda.cta_sync()
                item_base = (h * B + bidx) * NBLK
                with txl.if_(tid < NBLK), txl.then_():
                    c = txl.local_scalar("int32")
                    txl.ptx.ld.shared.b32(c, counts.ptr_to([tid]))
                    with txl.if_(c > 0), txl.then_():
                        gbase = txl.local_scalar("int32")
                        txl.ptx.atom.relaxed.gpu.global_.add.s32(
                            gbase, cursor.ptr_to([item_base + tid]), c
                        )
                        txl.ptx.st.shared.b32(bases.ptr_to([tid]), gbase)
                txl.cuda.cta_sync()
                with txl.if_(valid_tok), txl.then_():
                    for s in range(TOPK):
                        with txl.if_(idxs[s] >= 0), txl.then_():
                            gb = txl.local_scalar("int32")
                            txl.ptx.ld.shared.b32(gb, bases.ptr_to([idxs[s]]))
                            txl.ptx.st.global_.b32(
                                edge_table.ptr_to([(item_base + idxs[s]) * cap + gb + pos[s]]),
                                txl.bitwise_or(t_local, txl.shift_left(txl.int32(s), 24)),
                            )
                    txl.ptx.st.global_.b32(deg.ptr_to([h * TOTAL_Q + tok_abs]), n_valid)
                    txl.ptx.st.global_.b32(arrivals.ptr_to([h * TOTAL_Q + tok_abs]), txl.int32(0))
                    with txl.if_(n_valid == 0), txl.then_():
                        for g in range(GQA):
                            row_base = (tok_abs * HQ + h * GQA + g) * (HEAD_DIM // 2)
                            for i in range(HEAD_DIM // 8):
                                txl.ptx.st.global_.v4.b32(
                                    out.ptr_to([row_base + i * 4]),
                                    txl.int32(0),
                                    txl.int32(0),
                                    txl.int32(0),
                                    txl.int32(0),
                                )
                txl.cuda.cta_sync()

        with txl.if_(tid == 0), txl.then_():
            # Port: the Counter's release add (the source's atom.acq_rel); its result elects the last CTA.
            last = mk.give(done, 0, at=(2, N_PREP), owns=ADD(cursor[h * B * NBLK : (h + 1) * B * NBLK]))
            txl.ptx.st.shared.b32(
                last_flag.ptr_to([0]), txl.Select(last, txl.int32(1), txl.int32(0))
            )
        txl.cuda.cta_sync()
        # The plan is the next occurrence of the CTA (a give and its take belong to different Tile occurrences):
        # what it uses returns to the launch after the CTA barrier.
        planned = (W(counts[:]), W(bases[:]), W(wsum[:]), W(last_flag[:]), W(seq_q0[:]), W(seq_kvlen[:]), R(cu_q[:]),
                   R(seqused[:]) if paged else R(cu_k[:]))
        mk.give(launcher, 2, owns=planned)
        prep_task.__exit__(None, None, None)
        plan_task = mk.task("plan", (chunk, h))
        plan_task.__enter__()
        mk.take(launcher, 2, owns=planned)
        with txl.if_(ld_shared_i32(last_flag.ptr_to([0])) != 0), txl.then_():
            # Port: every thread of the last CTA acquires every CTA's increments (the source's thread 0 waited
            # before the CTA barrier; its add was acq_rel).
            mk.take(done, 0, at=(2, N_PREP), owns=R(cursor[:]))
            txl.ptx.fence.acq_rel.gpu()
            mk.take(launcher, 1, owns=(W(plan[0:2]), W(batch_tab[:])))
            cnts = [txl.local_scalar("int32", init=0) for _ in range(ROUNDS)]
            tiles = [txl.local_scalar("int32", init=0) for _ in range(ROUNDS)]
            tps = [txl.local_scalar("int32", init=0) for _ in range(ROUNDS)]
            nbs = [txl.local_scalar("int32", init=0) for _ in range(ROUNDS)]
            bps = [txl.local_scalar("int32", init=0) for _ in range(ROUNDS)]

            for r in range(ROUNDS):
                i = r * PREP_THREADS + tid
                with txl.if_(i < NITEMS), txl.then_():
                    txl.ptx.ld.relaxed.gpu.global_.b32(cnts[r], cursor.ptr_to([i]))
            for r in range(ceildiv(B + 1, PREP_THREADS)):
                sidx = r * PREP_THREADS + tid
                with txl.if_(sidx <= B), txl.then_():
                    txl.ptx.st.shared.b32(seq_q0.ptr_to([sidx]), ldg(cu_q.ptr_to([sidx])))
                    with txl.if_(sidx < B), txl.then_():
                        if paged:
                            txl.ptx.st.shared.b32(
                                seq_kvlen.ptr_to([sidx]), ldg(seqused.ptr_to([sidx]))
                            )
                        else:
                            txl.ptx.st.shared.b32(
                                seq_kvlen.ptr_to([sidx]),
                                ldg(cu_k.ptr_to([sidx + 1])) - ldg(cu_k.ptr_to([sidx])),
                            )
            carry = txl.local_scalar("int32", init=0)
            for r in range(ROUNDS):
                i = r * PREP_THREADS + tid
                txl.assign(
                    tiles[r], txl.Select(i < NITEMS, (cnts[r] + (TOK - 1)) // TOK, txl.int32(0))
                )
                excl, tot = block_excl_scan(tiles[r])
                txl.assign(tps[r], carry + excl)
                txl.assign(carry, carry + tot)
            total_tiles = txl.local_scalar("int32", init=carry)
            carry2 = txl.local_scalar("int32", init=0)
            for r in range(ROUNDS):
                i = r * PREP_THREADS + tid
                ch = chunk_of(tps[r], total_tiles)
                txl.assign(nbs[r], txl.Select(i < NITEMS, (tiles[r] + ch - 1) // ch, txl.int32(0)))
                excl2, tot2 = block_excl_scan(nbs[r])
                txl.assign(bps[r], carry2 + excl2)
                txl.assign(carry2, carry2 + tot2)
            with txl.if_(tid == 0), txl.then_():
                txl.ptx.st.global_.b32(plan.ptr_to([0]), carry2)
                txl.ptx.st.global_.b32(plan.ptr_to([1]), total_tiles)
                # Port: the Counter's reset (st.relaxed.gpu; the source's st.global).
                mk.init(done, at=2)
            for r in range(ROUNDS):
                i = r * PREP_THREADS + tid
                with txl.if_(i < NITEMS), txl.then_():
                    hh = i // (B * NBLK)
                    rem = i - hh * (B * NBLK)
                    bidx = rem // NBLK
                    blk = rem - bidx * NBLK
                    q0 = ld_shared_i32(seq_q0.ptr_to([bidx]))
                    q1 = ld_shared_i32(seq_q0.ptr_to([bidx + 1]))
                    kv_len = ld_shared_i32(seq_kvlen.ptr_to([bidx]))
                    pos_off = kv_len - (q1 - q0)
                    ch = chunk_of(tps[r], total_tiles)
                    j = txl.local_scalar("int32", init=0)
                    with txl.while_(j < nbs[r]):
                        base = (bps[r] + j) * 12
                        t0 = tps[r] + j * ch
                        txl.ptx.st.global_.v4.b32(
                            batch_tab.ptr_to([base]), i, t0, txl.min(ch, tiles[r] - j * ch), tps[r]
                        )
                        txl.ptx.st.global_.v4.b32(
                            batch_tab.ptr_to([base + 4]), cnts[r], q0, pos_off, hh
                        )
                        txl.ptx.st.global_.v4.b32(
                            batch_tab.ptr_to([base + 8]), bidx, blk, txl.int32(0), txl.int32(0)
                        )
                        txl.assign(j, j + 1)
        plan_task.__exit__(None, None, None)

    return msa_reverse_prep


def make_main_kernel(
    *,
    total_q,
    hq,
    hkv,
    topk,
    nblk,
    cap,
    num_seqs,
    paged,
    max_pages,
    kv_fp8,
    num_ctas,
    compact_s2f6=False,
    fused_combine=False,
    backend_config=None,
):
    GQA = hq // hkv
    assert GQA in (4, 8, 16)
    TOK = BLK_M // GQA
    NBLK = nblk
    NITEMS = hkv * num_seqs * NBLK
    TOPK = topk
    TOTAL_Q = total_q
    HQ, HKV, B = hq, hkv, num_seqs
    Q_TILE_BYTES = BLK_M * HEAD_DIM * F16_BYTES
    KV_TILE_BYTES = BLK_N * HEAD_DIM * F16_BYTES
    STG_TILE_BYTES = BLK_N * HEAD_DIM
    KV_STAGES = 2
    STG_DEPTH = 1
    SOFTMAX_REGS = 168
    EPI_REGS = 112
    WG3_REGS = 64
    TOK_HALF = TOK // 2
    assert TOK % 2 == 0
    Q_HALF_BYTES = TOK_HALF * GQA * 2 * HEAD_DIM
    FUSED = fused_combine
    CHUNK = 32
    ITEM_BATCH = 10 if kv_fp8 else BATCH

    @txl.kernel()
    def msa_reverse_main(
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        out: txl.Tensor((txl.int64(),), "int32"),
        q_raw: txl.Tensor((txl.int64(),), "int32"),
        cu_q: txl.Tensor((txl.int64(),), "int32"),
        cu_k: txl.Tensor((txl.int64(),), "int32"),
        page_table: txl.Tensor((txl.int64(),), "int32"),
        seqused: txl.Tensor((txl.int64(),), "int32"),
        cursor: txl.Tensor((txl.int64(),), "int32"),
        edge_table: txl.Tensor((txl.int64(),), "int32"),
        deg: txl.Tensor((txl.int64(),), "int32"),
        arrivals: txl.Tensor((txl.int64(),), "int32"),
        o_part: txl.Tensor((txl.int64(),), "int32"),
        q_part: txl.Tensor((txl.int64(),), "int32"),
        m_part: txl.Tensor((txl.int64(),), "float32"),
        l_part: txl.Tensor((txl.int64(),), "float32"),
        sched: txl.Tensor((txl.int64(),), "int32"),
        batch_tab: txl.Tensor((txl.int64(),), "int32"),
        plan: txl.Tensor((txl.int64(),), "int32"),
        scale_log2: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_ctas, block=16 * 32, programmatic_stream_serialization=USE_PDL
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        warp_cta = txl.warp_id()
        wg_id = warp_cta >> 2
        warp_id = warp_cta & 3
        tid_in_wg = txl.thread_id() & 127
        lane = txl.lane_id()

        smem = txl.smem_pool()
        q_smem = smem.alloc((2, BLK_M, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        k_smem = smem.alloc((KV_STAGES, BLK_N, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        v_smem = smem.alloc((KV_STAGES, BLK_N, HEAD_DIM), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)

        def stage16(tile):
            return tile.rows * tile.cols * tile.bits // 8 // 16

        Q_STAGE16 = stage16(q_smem)
        KV_STAGE16 = stage16(k_smem)

        def lo_uniform(desc):
            desc_lo = txl.alloc_local((1,), "uint32")
            desc_hi = txl.alloc_local((1,), "uint32")
            txl.assign(desc_lo[0], txl.uniform(txl.cast(desc.value, "uint32")))
            txl.assign(desc_hi[0], txl.cast(txl.shift_right(desc.value, txl.uint64(32)), "uint32"))
            return desc_lo, desc_hi

        def desc_at(desc, off16):
            lo, hi = desc
            packed = txl.alloc_local((1,), "uint64")
            low = (
                lo[0]
                if isinstance(off16, int) and off16 == 0
                else lo[0] + txl.cast(off16, "uint32")
            )
            txl.assign(
                packed[0],
                txl.bitwise_or(
                    txl.shift_left(txl.cast(hi[0], "uint64"), txl.uint64(32)),
                    txl.cast(low, "uint64"),
                ),
            )
            return packed[0]

        def encode(view, major="k"):
            desc, off16 = view.encode(major=major, mma_k=MMA_K)
            return lo_uniform(desc), off16

        q_desc, qoff = encode(q_smem[0])
        k_desc, koff = encode(k_smem[0])
        v_desc, mnoff = encode(v_smem[0], major="mn")

        tmem_addr = smem.alloc((1,), "uint32")
        edge_list = smem.alloc((ESLOTS * TOK,), "int32", align=16)
        meta = smem.alloc((ESLOTS * META_FIELDS,), "int32")
        stats = smem.alloc((STATS_SLOTS * BLK_M * 6,), "int32")
        xmax = smem.alloc((2 * 2 * BLK_M,), "float32")
        stats_hdr = smem.alloc((STATS_SLOTS * 2,), "int32")

        q_full = txl.MBarrier(smem, 2)
        q_full.init(2)
        q_empty = txl.TCGen05Bar(smem, 2, phase_offset=1)
        q_empty.init(1)
        edges_ready = txl.MBarrier(smem, ESLOTS)
        edges_ready.init(32)
        edges_free = txl.MBarrier(smem, ESLOTS, phase_offset=1)
        edges_free.init(256 + 64 + 32)
        if kv_fp8:
            kv_full = txl.MBarrier(smem, KV_STAGES)
            kv_full.init(128 if EPI_CONV else 256)
            kv_tma = txl.TMABar(smem, KV_STAGES)
            kv_tma.init(1)
            if EPI_CONV:
                kv_issued = txl.MBarrier(smem, KV_STAGES)
                kv_issued.init(1)
        else:
            kv_full = txl.TMABar(smem, KV_STAGES)
            kv_full.init(1)
        kv_empty = txl.TCGen05Bar(smem, KV_STAGES, phase_offset=1)
        kv_empty.init(1)
        s_full = txl.TCGen05Bar(smem, 2)
        s_full.init(1)
        s_empty = txl.MBarrier(smem, 2, phase_offset=1)
        s_empty.init(256)
        p_full = txl.MBarrier(smem, 2)
        p_full.init(256)
        pv_done = txl.TCGen05Bar(smem, 2, phase_offset=1)
        pv_done.init(1)
        o_full = txl.TCGen05Bar(smem, 2)
        o_full.init(1)
        o_empty = txl.MBarrier(smem, 2, phase_offset=1)
        o_empty.init(128)
        stats_ready = txl.MBarrier(smem, STATS_SLOTS)
        stats_ready.init(256)
        stats_free = txl.MBarrier(smem, STATS_SLOTS, phase_offset=1)
        stats_free.init(128)

        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        # Tasks (records/msa_prefill_multishape/plan.md): "load" (warp 13, per tile), "gather" (warps 14-15, per tile), "mma" (warp 12), "softmax"
        # (both softmax warpgroups), "epilogue" and, with fp8, "convert" (the epilogue warpgroup), one per CTA each.
        # Every handoff is a link; ids are stages and slots. The source's probes stay outside every Task.
        Mbarrier = mk.contracts.Mbarrier
        launcher = mk.link()
        # The takes spin without a suspend hint, as the source's probes poll (records/msa_prefill_multishape/plan.md, difference 6).
        edges_ready_l = mk.link(Mbarrier, edges_ready, wait_hint="none")
        edges_free_l = mk.link(Mbarrier, edges_free, wait_hint="none")
        q_full_l = mk.link(Mbarrier, q_full, wait_hint="none")
        q_empty_l = mk.link(Mbarrier, q_empty, wait_hint="none")
        kv_empty_l = mk.link(Mbarrier, kv_empty, wait_hint="none")
        if kv_fp8:
            kv_tma_l = mk.link(Mbarrier, kv_tma, wait_hint="none")
            kv_issued_l = mk.link(Mbarrier, kv_issued, wait_hint="none")
        kv_full_l = mk.link(Mbarrier, kv_full, wait_hint="none")
        s_full_l = mk.link(Mbarrier, s_full)
        s_empty_l = mk.link(Mbarrier, s_empty, wait_hint="none")
        p_full_l = mk.link(Mbarrier, p_full, wait_hint="none")
        pv_done_l = mk.link(Mbarrier, pv_done)
        o_full_l = mk.link(Mbarrier, o_full)
        o_empty_l = mk.link(Mbarrier, o_empty, wait_hint="none")
        stats_ready_l = mk.link(Mbarrier, stats_ready)
        stats_free_l = mk.link(Mbarrier, stats_free)
        cta_item = txl.cast(txl.cta_id(), "int32")

        def tcols(col, width, rows=(0, 128)):
            """Tensor Memory columns [col, col + width) of lanes `rows`."""
            return W((tmem_addr, rows[0], rows[1], col, col + width))

        def stats_slot(sslot, half=None):
            """Statistics slot ``sslot``: its rows and its header; softmax half 1 writes word 2 of each row (its
            partial sum), half 0 the rest."""
            if half is None:
                return (W(stats[sslot * BLK_M * 6 : (sslot + 1) * BLK_M * 6]), W(stats_hdr[sslot * 2 : sslot * 2 + 2]))
            if half == 1:
                return mk.permission.each(BLK_M, lambda r: W(stats[(sslot * BLK_M + r) * 6 + 2 : (sslot * BLK_M + r) * 6 + 3]))
            return (mk.permission.each(BLK_M, lambda r: (W(stats[(sslot * BLK_M + r) * 6 : (sslot * BLK_M + r) * 6 + 2]),
                                                         W(stats[(sslot * BLK_M + r) * 6 + 3 : (sslot * BLK_M + r) * 6 + 6]))),
                    W(stats_hdr[sslot * 2 : sslot * 2 + 2]))

        def edge_slot(eslot, own):
            """Edge slot ``eslot``: its edge list and its metadata."""
            return (own(edge_list[eslot * TOK : (eslot + 1) * TOK]),
                    own(meta[eslot * META_FIELDS : (eslot + 1) * META_FIELDS]))

        def byte_view(tile, size):
            """A checker-only uint8 view of ``tile``'s bytes (nothing reads it)."""
            return txl.decl_tensor((size,), "uint8",
                                   data=txl.ptr_byte_offset(tile[0].ptr_to(0, 0), 0, ty=txl.Ptr("uint8", "shared.dyn")),
                                   scope="shared.dyn")

        if kv_fp8:
            k_bytes = byte_view(k_smem, KV_STAGES * KV_TILE_BYTES)
            v_bytes = byte_view(v_smem, KV_STAGES * KV_TILE_BYTES)

        def kv_ring_stage(s_, half=None):
            """K/V stage ``s_``; fp8: the lower (0) or upper (1) half of each tile, where the TMA lands."""
            if half is None:
                return W(k_smem[s_]), W(v_smem[s_])
            lo = s_ * KV_TILE_BYTES + half * (KV_TILE_BYTES // 2)
            return W(k_bytes[lo : lo + KV_TILE_BYTES // 2]), W(v_bytes[lo : lo + KV_TILE_BYTES // 2])

        q_bytes = byte_view(q_smem, 2 * Q_TILE_BYTES)

        # The launch's gives: every edge slot and ring stage starts free.
        for s_ in range(ESLOTS):
            mk.give(edges_free_l, s_, at=(s_, 1), completion="init", owns=edge_slot(s_, W))
        for s_ in range(2):
            mk.give(q_empty_l, s_, at=(s_, 1), completion="init", owns=W(q_smem[s_]))
        for s_ in range(KV_STAGES):
            mk.give(kv_empty_l, s_, at=(s_, 1), completion="init", owns=kv_ring_stage(s_))
        for s_ in range(2):
            mk.give(s_empty_l, s_, at=(s_, 1), completion="init", owns=tcols(s_ * 256 + 64, 64))
            mk.give(pv_done_l, s_, at=(s_, 1), completion="init", owns=())
            mk.give(o_empty_l, s_, at=(s_, 1), completion="init", owns=tcols(s_ * 256 + 128, 128))
        for s_ in range(STATS_SLOTS):
            mk.give(stats_free_l, s_, at=(s_, 1), completion="init", owns=stats_slot(s_))

        def kv_box(tensor_map_handle, blk, bidx, h, kv_start):
            """The K or V box ``issue_kv`` copies for block ``blk`` of sequence ``bidx``, kv head ``h``."""
            if paged:
                page = txl.max(page_table[bidx * max_pages + blk], 0)
                if kv_fp8:
                    return R(tensor_map(txl.address_of(tensor_map_handle), (0, HEAD_DIM), (0, BLK_N), (h, h + 1),
                                        (page, page + 1)))
                return R(tensor_map(txl.address_of(tensor_map_handle), (0, HEAD_DIM // 2), (0, BLK_N), (0, 2),
                                    (h, h + 1), (page, page + 1)))
            row = kv_start + blk * BLK_N
            if kv_fp8:
                return R(tensor_map(txl.address_of(tensor_map_handle), (0, HEAD_DIM), (row, row + BLK_N), (h, h + 1)))
            return R(tensor_map(txl.address_of(tensor_map_handle), (0, HEAD_DIM // 2), (row, row + BLK_N),
                                (h * 2, h * 2 + 2)))

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def commit(bar, stage):
            txl.ptx[TCGEN05_COMMIT](bar.ptr_to([stage]))

        def tmem(col):
            return txl.cuda.get_tmem_addr(txl.uint32(0), 0, col)

        def tmem_load(dst, dst_offset, tmem_col, width):
            chain = TMEM_LD_16 if width == 16 else TMEM_LD_32
            txl.ptx[chain](*(dst[dst_offset + i] for i in range(width)), tmem_col)

        def tmem_store(src, src_offset, tmem_col):
            txl.ptx[TMEM_ST_16](tmem_col, *(src[src_offset + i] for i in range(16)))

        def ld_shared_i32(ptr):
            value = txl.local_scalar("int32")
            txl.ptx.ld.shared.b32(value, ptr)
            return value

        def ld_shared_f32(ptr):
            value = txl.local_scalar("float32")
            txl.ptx.ld.shared.b32(value, ptr)
            return value

        def ldg_i32(ptr):
            value = txl.local_scalar("int32")
            txl.ptx.ld.global_.nc.b32(value, ptr)
            return value

        def ldg_i32_coherent(ptr):
            value = txl.local_scalar("int32")
            txl.ptx.ld.relaxed.gpu.global_.b32(value, ptr)
            return value

        def meta_ptr(stage, field):
            return meta.ptr_to([stage * META_FIELDS + field])

        def iket_range(name, *, leader_only=False):
            token = txl.alloc_local([1], "uint32")
            if leader_only:
                txl.assign(token[0], txl.cuda.iket.sentinel_token(name))
                with txl.if_(warp_id == 0), txl.then_():
                    txl.assign(token[0], txl.cuda.iket.range_start(name))
            else:
                txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        def cast_f32x2_bf16x2(dst_u32, src, offset):
            txl.ptx.cvt.rn.bf16x2.f32(dst_u32[offset // 2], src[offset + 1], src[offset])

        def mul_f32x2(values, idx, multiplier):
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            txl.ptx.mov.b64(packed, values[idx], values[idx + 1])
            txl.ptx.mov.b64(rhs, multiplier, multiplier)
            txl.ptx.mul.rz.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(values[idx], values[idx + 1], packed)

        def reduce_max_128(out_, values):
            C = 8
            temp = txl.alloc_local([C], "float32")
            for i in range(C):
                txl.ptx.mov.b32(temp[i], txl.max(values[2 * i], values[2 * i + 1]))
            for g in range(1, BLK_N // (2 * C)):
                for i in range(C):
                    txl.ptx[MAX3_F32](
                        temp[i], temp[i], values[2 * C * g + 2 * i], values[2 * C * g + 2 * i + 1]
                    )
            txl.ptx[MAX3_F32](temp[0], temp[0], temp[1], temp[2])
            txl.ptx[MAX3_F32](temp[3], temp[3], temp[4], temp[5])
            txl.ptx[MAX3_F32](out_[0], temp[6], temp[7], temp[0])
            txl.assign(out_[0], txl.max(out_[0], temp[3]))

        def shl_u32_clamp(val, shift):
            result = txl.local_scalar("uint32")
            txl.ptx.shl.b32(result, val, shift)
            return result

        EX2_C = (0.999924481, 0.693121034, 0.242640083, 0.055922036)
        FP32_ROUND_INT = float(2**23 + 2**22)

        def ex2_poly_pair(vals, idx):
            """vals[idx], vals[idx+1] <- 2^vals (FMA pipe): round, cubic on the fraction, exponent injection."""
            xc = txl.alloc_local([2], "float32")
            txl.ptx.mov.b32(xc[0], txl.max(vals[idx], -126.0))
            txl.ptx.mov.b32(xc[1], txl.max(vals[idx + 1], -126.0))
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            addend = txl.local_scalar("uint64")
            rnd = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xc[0], xc[1])
            txl.ptx.mov.b64(rhs, txl.float32(FP32_ROUND_INT), txl.float32(FP32_ROUND_INT))
            txl.ptx.add.rm.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(rnd[0], rnd[1], packed)
            back = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, rnd[0], rnd[1])
            txl.ptx.sub.rn.ftz.f32x2(packed, packed, rhs)
            txl.ptx.mov.b64(back[0], back[1], packed)
            frac = txl.local_scalar("uint64")
            txl.ptx.mov.b64(packed, xc[0], xc[1])
            txl.ptx.mov.b64(rhs, back[0], back[1])
            txl.ptx.sub.rn.ftz.f32x2(frac, packed, rhs)
            poly = txl.local_scalar("uint64")
            txl.ptx.mov.b64(poly, txl.float32(EX2_C[3]), txl.float32(EX2_C[3]))
            for cc in (EX2_C[2], EX2_C[1], EX2_C[0]):
                txl.ptx.mov.b64(addend, txl.float32(cc), txl.float32(cc))
                txl.ptx.fma.rn.ftz.f32x2(poly, poly, frac, addend)
            pv = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(pv[0], pv[1], poly)
            for e in range(2):
                r_i = txl.local_scalar("int32")
                p_i = txl.local_scalar("int32")
                e_i = txl.local_scalar("int32")
                o_i = txl.local_scalar("int32")
                txl.ptx.mov.b32(r_i, rnd[e])
                txl.ptx.mov.b32(p_i, pv[e])
                txl.ptx.shl.b32(e_i, r_i, txl.uint32(23))
                txl.ptx.add.s32(o_i, e_i, p_i)
                txl.ptx.mov.b32(vals[idx + e], o_i)

        def convert_fp8_wg(tile_view):
            """Expand the fp8 tile staged in the upper 16 KB of this bf16 tile in place.

            One 128-thread warpgroup owns one row per thread.  Each fp8 row (128 B, swizzled by
            row&7) is read completely before its bf16 halves are written: half 1 lands on the
            row's own fp8 bytes, half 0 on the tile's first 16 KB.
            """
            row = tid_in_wg
            src = txl.alloc_local([32], "uint32")
            for c in range(8):
                pc = txl.bitwise_xor(txl.int32(c), txl.bitwise_and(row, 7))
                txl.ptx.ld.shared.v4.b32(
                    src[c * 4],
                    src[c * 4 + 1],
                    src[c * 4 + 2],
                    src[c * 4 + 3],
                    txl.ptx.addr(tile_view.ptr_to(0, 0), KV_TILE_BYTES // 2 + row * 128 + pc * 16),
                )
            for c in range(8):
                outw = txl.alloc_local([8], "uint32")
                for w in range(4):
                    txl.ptx.cvt.rn.bf16x2.e4m3x2(outw[2 * w], txl.cast(src[c * 4 + w], "uint16"))
                    txl.ptx.cvt.rn.bf16x2.e4m3x2(
                        outw[2 * w + 1],
                        txl.cast(txl.shift_right(src[c * 4 + w], txl.uint32(16)), "uint16"),
                    )
                for half in range(2):
                    txl.ptx.st.shared.v4.b32(
                        tile_view.ptr_to(row, c * 16 + half * 8),
                        outw[half * 4],
                        outw[half * 4 + 1],
                        outw[half * 4 + 2],
                        outw[half * 4 + 3],
                    )

        sp = txl.specialize(chain_dispatch=True)
        r_sm0 = sp.role("sm0", warps=[0, 1, 2, 3], regs=SOFTMAX_REGS)
        r_sm1 = sp.role("sm1", warps=[4, 5, 6, 7], regs=SOFTMAX_REGS)
        r_epi = sp.role("epi", warps=[8, 9, 10, 11], regs=EPI_REGS)
        wg3 = sp.warpgroup("wg3", warps=range(12, 16), regs=WG3_REGS)
        r_mma = sp.role("mma", warps=[12], group=wg3)
        r_load = sp.role("load", warps=[13], group=wg3)
        r_gather = sp.role("gather", warps=[14, 15], group=wg3)

        with txl.if_(warp_cta == 12), txl.then_():
            txl.ptx[TMEM_ALLOC](txl.address_of(tmem_addr[0]), txl.uint32(512))
            txl.cuda.warp_sync()
        if USE_PDL:
            txl.ptx.griddepcontrol.launch_dependents()

        if USE_PDL:
            txl.ptx.griddepcontrol.wait()

        with wg3:
            with r_load:
                total_batches = ldg_i32(plan.ptr_to([0]))
                t_seq = txl.local_scalar("int32", init=0)
                cur_item = txl.local_scalar("int32", init=-1)
                kvs = txl.local_scalar("int32", init=KV_STAGES - 1)
                kv_uses = [txl.local_scalar("int32", init=0) for _ in range(KV_STAGES)]
                n_kvblocks = txl.local_scalar("int32", init=0)
                kv_policy = txl.local_scalar("uint64")
                txl.ptx.createpolicy.fractional.L2__evict_first.b64(kv_policy, txl.float32(1.0))
                NCP = TOK // 4
                assert 1 + NCP <= 32

                def grab_raw():
                    """Issue the batch-counter atomic (lane 0); the result is broadcast later by locate()."""
                    g = txl.local_scalar("int32", init=0)
                    with txl.if_(lane == 0), txl.then_():
                        old = txl.local_scalar("int32")
                        txl.ptx.atom.relaxed.gpu.global_.add.s32(
                            old, sched.ptr_to([0]), txl.int32(1)
                        )
                        txl.assign(g, old + num_ctas)
                    return g

                def block_page(bidx, blk):
                    page = txl.local_scalar(
                        "int32", init=ldg_i32(page_table.ptr_to([bidx * max_pages + blk]))
                    )
                    return txl.max(page, 0)

                def issue_kv(blk, bidx, h, kv_start, tensor_map, dst_ptr, mbar_ptr):
                    if kv_fp8:
                        if paged:
                            txl.ptx[TMA_G2S_4D_H](
                                dst_ptr,
                                txl.address_of(tensor_map),
                                txl.int32(0),
                                txl.int32(0),
                                txl.cast(h, "int32"),
                                txl.cast(block_page(bidx, blk), "int32"),
                                mbar_ptr,
                                kv_policy,
                            )
                        else:
                            txl.ptx[TMA_G2S_3D_H](
                                dst_ptr,
                                txl.address_of(tensor_map),
                                txl.int32(0),
                                txl.cast(kv_start + blk * BLK_N, "int32"),
                                txl.cast(h, "int32"),
                                mbar_ptr,
                                kv_policy,
                            )
                    else:
                        if paged:
                            txl.ptx[TMA_G2S_5D_H](
                                dst_ptr,
                                txl.address_of(tensor_map),
                                txl.int32(0),
                                txl.int32(0),
                                txl.int32(0),
                                txl.cast(h, "int32"),
                                txl.cast(block_page(bidx, blk), "int32"),
                                mbar_ptr,
                                kv_policy,
                            )
                        else:
                            txl.ptx[TMA_G2S_3D_H](
                                dst_ptr,
                                txl.address_of(tensor_map),
                                txl.int32(0),
                                txl.cast(kv_start + blk * BLK_N, "int32"),
                                txl.cast(h * 2, "int32"),
                                mbar_ptr,
                                kv_policy,
                            )

                def issue_block(item, h, bidx, blk):
                    """TMA the item's K/V into stage `kvs` (already advanced and known to be free)."""
                    if paged:
                        kv_start = txl.int32(0)
                    else:
                        kv_start = ldg_i32(cu_k.ptr_to([bidx]))
                    for s_ in range(KV_STAGES):
                        with txl.if_(kvs == s_), txl.then_():
                            with txl.if_(elected()), txl.then_():
                                # The block's K and V boxes, read by the copies until the launch ends.
                                mk.take(launcher, n_kvblocks, owns=(kv_box(k_map, blk, bidx, h, kv_start),
                                                                    kv_box(v_map, blk, bidx, h, kv_start)))
                                if kv_fp8:
                                    mb = txl.cuda.cvta_generic_to_shared(kv_tma.ptr_to([s_]))
                                    issue_kv(
                                        blk,
                                        bidx,
                                        h,
                                        kv_start,
                                        k_map,
                                        txl.ptx.addr(k_smem[s_].ptr_to(0, 0), KV_TILE_BYTES // 2),
                                        mb,
                                    )
                                    issue_kv(
                                        blk,
                                        bidx,
                                        h,
                                        kv_start,
                                        v_map,
                                        txl.ptx.addr(v_smem[s_].ptr_to(0, 0), KV_TILE_BYTES // 2),
                                        mb,
                                    )
                                    mk.give(kv_tma_l, s_, at=(s_,), completion="target", tx=2 * STG_TILE_BYTES,
                                            owns=kv_ring_stage(s_, 1))
                                else:
                                    issue_kv(
                                        blk,
                                        bidx,
                                        h,
                                        kv_start,
                                        k_map,
                                        k_smem[s_].ptr_to(0, 0),
                                        txl.cuda.cvta_generic_to_shared(kv_full.ptr_to([s_])),
                                    )
                                    issue_kv(
                                        blk,
                                        bidx,
                                        h,
                                        kv_start,
                                        v_map,
                                        v_smem[s_].ptr_to(0, 0),
                                        txl.cuda.cvta_generic_to_shared(kv_full.ptr_to([s_])),
                                    )
                                    mk.give(kv_full_l, s_, at=(s_,), completion="target", tx=2 * KV_TILE_BYTES,
                                            owns=kv_ring_stage(s_))
                            txl.assign(kv_uses[s_], kv_uses[s_] + 1)
                            if kv_fp8 and EPI_CONV:
                                with txl.if_(elected()), txl.then_():
                                    # The tiles' lower halves, which the epilogue's conversion writes.
                                    mk.give(kv_issued_l, s_, at=(s_,), owns=kv_ring_stage(s_, 0))
                    txl.assign(n_kvblocks, n_kvblocks + 1)
                    txl.assign(cur_item, item)

                @contextlib.contextmanager
                def load_task():
                    """The "load" Task of the tile `t_seq` publishes next, with the schedule and the K/V bounds
                    (read-only); the source's probes stay outside it."""
                    with mk.task("load", t_seq):
                        mk.take(launcher, 0, owns=(R(batch_tab[:]), *((R(page_table[:]),) if paged else (R(cu_k[:]),))))
                        yield

                def next_stage_free():
                    """Non-blocking: is the stage after `kvs` released?"""
                    ns = txl.local_scalar("int32", init=kvs + 1)
                    with txl.if_(ns == KV_STAGES), txl.then_():
                        txl.assign(ns, 0)
                    ok = txl.local_scalar("uint32", init=0)
                    for s_ in range(KV_STAGES):
                        with txl.if_(ns == s_), txl.then_():
                            txl.ptx.mbarrier.test_wait.parity.shared.b64(
                                ok, kv_empty.ptr_to([s_]), txl.uint32((kv_uses[s_] & 1) ^ 1)
                            )
                    return ok

                class Batch:
                    """Register-resident description of one planned (item-aligned) batch."""

                    def __init__(self):
                        self.g = txl.local_scalar("int32", init=0)
                        self.item = txl.local_scalar("int32", init=0)
                        self.t0 = txl.local_scalar("int32", init=0)
                        self.n = txl.local_scalar("int32", init=0)
                        self.h = txl.local_scalar("int32", init=0)
                        self.bidx = txl.local_scalar("int32", init=0)
                        self.blk = txl.local_scalar("int32", init=0)
                        self.item_first = txl.local_scalar("int32", init=0)
                        self.cnt = txl.local_scalar("int32", init=0)
                        self.q0 = txl.local_scalar("int32", init=0)
                        self.pos_off = txl.local_scalar("int32", init=0)
                        self.kvs = txl.local_scalar("int32", init=0)
                        self.use = txl.local_scalar("int32", init=0)
                        self.new = txl.local_scalar("int32", init=0)
                        self.loaded = txl.local_scalar("int32", init=0)

                    def locate(self, g_raw):
                        """Resolve a batch index (lane-0 value) to item / tile range; issue the metadata loads."""
                        txl.assign(self.g, txl.uniform(g_raw))
                        txl.assign(self.n, 0)
                        txl.assign(self.loaded, 0)
                        txl.assign(self.new, 0)
                        with txl.if_(self.g < total_batches), txl.then_():
                            e = txl.alloc_local([12], "int32")
                            base = self.g * 12
                            for v in range(3):
                                txl.ptx.ld.global_.nc.v4.b32(
                                    e[4 * v],
                                    e[4 * v + 1],
                                    e[4 * v + 2],
                                    e[4 * v + 3],
                                    batch_tab.ptr_to([base + 4 * v]),
                                )
                            txl.assign(self.item, e[0])
                            txl.assign(self.t0, e[1])
                            txl.assign(self.n, e[2])
                            txl.assign(self.item_first, e[3])
                            txl.assign(self.cnt, e[4])
                            txl.assign(self.q0, e[5])
                            txl.assign(self.pos_off, e[6])
                            txl.assign(self.h, e[7])
                            txl.assign(self.bidx, e[8])
                            txl.assign(self.blk, e[9])

                    def mark_loaded(self, is_new):
                        txl.assign(self.kvs, kvs)
                        txl.assign(self.use, n_kvblocks - 1)
                        txl.assign(self.new, is_new)
                        txl.assign(self.loaded, 1)

                    def ensure_loaded(self):
                        """Blocking: make sure this batch's K/V is (being) loaded into a kv stage."""
                        with txl.if_(txl.And(self.n > 0, self.loaded == 0)), txl.then_():
                            with txl.if_(self.item != cur_item):
                                with txl.then_():
                                    txl.assign(kvs, kvs + 1)
                                    with txl.if_(kvs == KV_STAGES), txl.then_():
                                        txl.assign(kvs, 0)
                                    kvt = iket_range("ld-kv")
                                    for s_ in range(KV_STAGES):
                                        with txl.if_(kvs == s_), txl.then_():
                                            mk.take(kv_empty_l, s_, at=(s_, kv_uses[s_] & 1), owns=kv_ring_stage(s_))
                                    issue_block(self.item, self.h, self.bidx, self.blk)
                                    txl.cuda.iket.range_end(kvt[0])
                                    self.mark_loaded(txl.int32(1))
                                with txl.else_():
                                    self.mark_loaded(txl.int32(0))

                    def try_load(self):
                        """Non-blocking variant used while the load warp polls for a free edge slot."""
                        with txl.if_(txl.And(self.n > 0, self.loaded == 0)), txl.then_():
                            with txl.if_(self.item != cur_item):
                                with txl.then_():
                                    with txl.if_(next_stage_free() != txl.uint32(0)), txl.then_(), load_task():
                                        txl.assign(kvs, kvs + 1)
                                        with txl.if_(kvs == KV_STAGES), txl.then_():
                                            txl.assign(kvs, 0)
                                        # Port: the stage's take after the source's probe found it free (records/msa_prefill_multishape/plan.md).
                                        for s_ in range(KV_STAGES):
                                            with txl.if_(kvs == s_), txl.then_():
                                                mk.take(kv_empty_l, s_, at=(s_, kv_uses[s_] & 1),
                                                        owns=kv_ring_stage(s_))
                                        kvt = iket_range("ld-kv")
                                        issue_block(self.item, self.h, self.bidx, self.blk)
                                        txl.cuda.iket.range_end(kvt[0])
                                        self.mark_loaded(txl.int32(1))
                                with txl.else_():
                                    self.mark_loaded(txl.int32(0))

                    def copy_from(self, other):
                        for a, b in (
                            (self.g, other.g),
                            (self.item, other.item),
                            (self.t0, other.t0),
                            (self.n, other.n),
                            (self.h, other.h),
                            (self.bidx, other.bidx),
                            (self.blk, other.blk),
                            (self.item_first, other.item_first),
                            (self.cnt, other.cnt),
                            (self.q0, other.q0),
                            (self.pos_off, other.pos_off),
                            (self.kvs, other.kvs),
                            (self.use, other.use),
                            (self.new, other.new),
                            (self.loaded, other.loaded),
                        ):
                            txl.assign(a, b)

                def wait_edge_slot(eslot, other):
                    """Wait for edge slot `eslot` to be free; meanwhile prefetch `other`'s K/V when its stage frees."""
                    parity = ((t_seq // ESLOTS) & 1) ^ 1
                    ok = txl.local_scalar("uint32", init=0)
                    wf_tok = iket_range("ld-wait-free")
                    txl.ptx.mbarrier.test_wait.parity.shared.b64(
                        ok, edges_free.ptr_to([eslot]), txl.uint32(parity)
                    )
                    with txl.while_(ok == txl.uint32(0)):
                        other.try_load()
                        txl.cuda.nano_sleep(txl.uint32(32))
                        txl.ptx.mbarrier.test_wait.parity.shared.b64(
                            ok, edges_free.ptr_to([eslot]), txl.uint32(parity)
                        )
                    txl.cuda.iket.range_end(wf_tok[0])

                def publish(bt, bi, other, rel):
                    """Publish tile bt.t0 + bi: async edge-list copy + metadata into the next edge slot."""
                    t = bt.t0 + bi
                    local_tile = t - bt.item_first
                    n_valid = txl.min(TOK, bt.cnt - local_tile * TOK)
                    edge_base = bt.item * cap + local_tile * TOK
                    eslot = t_seq & (ESLOTS - 1)
                    wait_edge_slot(eslot, other)
                    with load_task():
                        # Port: the slot's take after the source's probes found it free (records/msa_prefill_multishape/plan.md).
                        mk.take(edges_free_l, eslot, at=(eslot, (t_seq // ESLOTS) & 1), owns=edge_slot(eslot, W))
                        pub_tok = iket_range("ld-pub")
                        with txl.if_(txl.And(lane >= 1, lane <= NCP)), txl.then_():
                            off = (txl.cast(lane, "int32") - 1) * 4
                            mk.take(launcher, t_seq, owns=R(edge_table[edge_base + off : edge_base + off + 4]))
                            txl.ptx.cp.async_.cg.shared.global_(
                                edge_list.ptr_to([eslot * TOK + off]),
                                edge_table.ptr_to([edge_base + off]),
                                16,
                                16,
                            )
                            mk.give(edges_ready_l, eslot, at=(eslot,), completion="cp_async",
                                    owns=W(edge_list[eslot * TOK + off : eslot * TOK + off + 4]))
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_NVALID), n_valid)
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_BLK), bt.blk)
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_KVS), bt.kvs)
                            txl.ptx.st.shared.b32(
                                meta_ptr(eslot, M_NEWKV), txl.Select(bi == 0, bt.new, 0)
                            )
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_RELKV), rel)
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_H), bt.h)
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_B), bt.bidx)
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_EDGE), edge_base)
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_POSOFF), bt.pos_off)
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_Q0), bt.q0)
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_KVUSE), bt.use)
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_BIDX), bt.bidx)
                        txl.cuda.warp_sync()
                        with txl.if_(txl.Or(lane == 0, lane > NCP)), txl.then_():
                            # Lane 0: the slot's metadata.
                            mk.give(edges_ready_l, eslot, at=(eslot,),
                                    owns=W(meta[eslot * META_FIELDS : eslot * META_FIELDS
                                                + txl.Select(lane == 0, META_FIELDS, 0)]))
                        txl.cuda.iket.range_end(pub_tok[0])
                        txl.assign(t_seq, t_seq + 1)

                def publish_stops():
                    for extra in range(2):
                        ts = t_seq + extra
                        eslot = ts & (ESLOTS - 1)
                        mk.take(edges_free_l, eslot, at=(eslot, (ts // ESLOTS) & 1), owns=edge_slot(eslot, W))
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.st.shared.b32(meta_ptr(eslot, M_NVALID), txl.int32(-1))
                        txl.cuda.warp_sync()
                        # The stop slot: lane 0 its metadata, lanes 1..NCP their part of the (unwritten) edge list.
                        stop_off = (txl.cast(lane, "int32") - 1) * 4
                        stop_words = txl.Select(txl.And(lane >= 1, lane <= NCP), 4, 0)
                        mk.give(edges_ready_l, eslot, at=(eslot,), owns=(
                            W(meta[eslot * META_FIELDS : eslot * META_FIELDS + txl.Select(lane == 0, META_FIELDS, 0)]),
                            W(edge_list[eslot * TOK + txl.max(stop_off, 0) : eslot * TOK + txl.max(stop_off, 0) + stop_words]),
                        ))

                A = Batch()
                Bt = Batch()
                g_b = grab_raw()
                g_next = grab_raw()
                # A "load" Task per tile, named by its tile count; the batch counter's atomics and the source's
                # probes are outside (Residual).
                with mk.task("load", t_seq):
                    # The schedule and the K/V bounds, read-only.
                    mk.take(launcher, 0, owns=(R(batch_tab[:]), *((R(page_table[:]),) if paged else (R(cu_k[:]),))))
                    loc_tok = iket_range("pro-locate")
                    first_raw = txl.local_scalar("int32", init=txl.cast(txl.cta_id(), "int32"))
                    A.locate(first_raw)
                    txl.cuda.iket.range_end(loc_tok[0])
                    A.ensure_loaded()
                    locb_tok = iket_range("pro-locate-b")
                    Bt.locate(g_b)
                    txl.cuda.iket.range_end(locb_tok[0])
                running = txl.local_scalar("int32", init=1)
                with txl.while_(running != 0):
                    with txl.if_(A.n == 0):
                        with txl.then_():
                            with mk.task("load", t_seq):
                                publish_stops()
                            txl.assign(running, 0)
                        with txl.else_():
                            with load_task():
                                A.ensure_loaded()
                                last = A.n - 1
                                rel_last = txl.Select(
                                    txl.Or(Bt.n == 0, Bt.item != A.item), txl.int32(1), txl.int32(0)
                                )
                            # Each tile's publish enters its own Task after the source's probes.
                            with txl.serial(A.n, unroll=False) as bi:
                                publish(A, bi, Bt, txl.Select(bi == last, rel_last, txl.int32(0)))
                            with load_task():
                                A.copy_from(Bt)
                                Bt.locate(g_next)
                            txl.assign(g_next, grab_raw())

            with r_gather:
                gw = warp_cta - 14
                t_g = txl.local_scalar("int32", init=0)
                running_g = txl.local_scalar("int32", init=1)
                # Port: the tile whose edge slot the gathers took (records/msa_prefill_multishape/plan.md).
                edges_taken = txl.local_scalar("int32", init=-1)
                lane_i = txl.cast(lane, "int32")

                def try_bar_g(bar, stage, parity):
                    ok = txl.local_scalar("uint32")
                    txl.ptx.mbarrier.test_wait.parity.shared.b64(
                        ok, bar.ptr_to([stage]), txl.uint32(parity)
                    )
                    return ok

                with txl.while_(running_g != 0):
                    # A "gather" Task per tile (both warps); the source's probes are outside it.
                    progressed = txl.local_scalar("int32", init=0)
                    stage = t_g & 1
                    par = (t_g >> 1) & 1
                    eslot = t_g & (ESLOTS - 1)
                    epar = (t_g // ESLOTS) & 1
                    with txl.if_(try_bar_g(edges_ready, eslot, epar) != txl.uint32(0)), txl.then_():
                        with mk.task("gather", t_g):
                            # Port: the slot's take after the source's probe found it published, once per tile
                            # (a later attempt at the tile probes again; records/msa_prefill_multishape/plan.md).
                            with txl.if_(edges_taken != t_g), txl.then_():
                                mk.take(edges_ready_l, eslot, at=(eslot, epar), owns=edge_slot(eslot, R))
                                txl.assign(edges_taken, t_g)
                            n_valid = ld_shared_i32(meta_ptr(eslot, M_NVALID))
                        with txl.if_(n_valid < 0), txl.then_():
                            txl.assign(running_g, 0)
                        with txl.if_(n_valid >= 0), txl.then_():
                            with (
                                txl.if_(try_bar_g(q_empty, stage, par ^ 1) != txl.uint32(0)),
                                txl.then_(),
                                mk.task("gather", t_g),
                            ):
                                # Port: the Q stage's take after the source's probe found it free (records/msa_prefill_multishape/plan.md).
                                mk.take(q_empty_l, stage, at=(stage, par), owns=W(q_smem[stage]))
                                h = ld_shared_i32(meta_ptr(eslot, M_H))
                                q0_g = ld_shared_i32(meta_ptr(eslot, M_Q0))
                                gt = iket_range("gather-q")
                                rowbase0 = q0_g * HQ + h * GQA
                                with txl.if_(elected()), txl.then_():
                                    # The source's arming arrive, before the copies; each lane's copies follow.
                                    mk.give(q_full_l, stage, at=(stage,), completion="target", tx=Q_HALF_BYTES,
                                            owns=())

                                for rnd in range(ceildiv(TOK_HALF, 32)):
                                    jj = rnd * 32 + lane_i
                                    with txl.if_(jj < TOK_HALF), txl.then_():
                                        j = gw * TOK_HALF + jj
                                        e_j = ld_shared_i32(edge_list.ptr_to([eslot * TOK + j]))
                                        q_row = (
                                            rowbase0
                                            + txl.Select(
                                                j < n_valid, txl.bitwise_and(e_j, 0xFFFFFF), 0
                                            )
                                            * HQ
                                        )
                                        for ks in range(2):
                                            dst_byte = (
                                                ks * BLK_M * (HEAD_DIM // 2)
                                                + j * GQA * (HEAD_DIM // 2)
                                            ) * F16_BYTES
                                            # The token's query rows, read by the copy until the launch ends.
                                            mk.take(launcher, t_g, owns=R(tensor_map(
                                                txl.address_of(q_map), (ks * (HEAD_DIM // 2), (ks + 1) * (HEAD_DIM // 2)),
                                                (q_row, q_row + GQA))))
                                            txl.ptx[TMA_G2S_2D_H](
                                                txl.ptx.addr(q_smem[stage].ptr_to(0, 0), dst_byte),
                                                txl.address_of(q_map),
                                                txl.int32(ks * (HEAD_DIM // 2)),
                                                q_row,
                                                txl.cuda.cvta_generic_to_shared(
                                                    q_full.ptr_to([stage])
                                                ),
                                                txl.uint64(0x14F0000000000000),
                                            )
                                            row_byte = stage * Q_TILE_BYTES + dst_byte
                                            mk.give(q_full_l, stage, at=(stage,), completion="target",
                                                    owns=W(q_bytes[row_byte : row_byte + GQA * (HEAD_DIM // 2) * F16_BYTES]))
                                txl.cuda.iket.range_end(gt[0])
                                mk.give(edges_free_l, eslot, at=(eslot,), owns=edge_slot(eslot, R))
                                txl.assign(t_g, t_g + 1)
                                txl.assign(progressed, 1)
                    with txl.if_(progressed == 0), txl.then_():
                        txl.cuda.nano_sleep(txl.uint32(64))

            with r_mma:
                tb_raw = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(tb_raw, tmem_addr.ptr_to([0]))
                tmem_base = txl.local_scalar("uint32", init=txl.uniform(tb_raw))
                t_m = txl.local_scalar("int32", init=0)
                have_prev = txl.local_scalar("int32", init=0)
                prev_kvs = txl.local_scalar("int32", init=0)
                prev_rel = txl.local_scalar("int32", init=0)
                running_m = txl.local_scalar("int32", init=1)

                def gemm_qk(stage, kv_stage):
                    tok = iket_range("mma-qk")
                    with txl.if_(elected()), txl.then_():
                        for ki in range(HEAD_DIM // MMA_K):
                            txl.ptx[MMA_F16](
                                tmem_base + txl.uint32(stage * 256),
                                desc_at(q_desc, stage * Q_STAGE16 + qoff(ki)),
                                desc_at(k_desc, kv_stage * KV_STAGE16 + koff(ki)),
                                txl.uint32(ID_QK),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                ki != 0,
                            )
                    txl.cuda.iket.range_end(tok[0])

                def gemm_pv(stage, kv_stage):
                    tok = iket_range("mma-pv")
                    with txl.if_(elected()), txl.then_():
                        for ki in range(BLK_N // MMA_K):
                            txl.ptx[MMA_F16](
                                tmem_base + txl.uint32(stage * 256 + 128),
                                tmem_base + txl.uint32(stage * 256 + ki * (MMA_K // 2)),
                                desc_at(v_desc, kv_stage * KV_STAGE16 + mnoff(ki)),
                                txl.uint32(ID_PV),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                ki != 0,
                            )
                    txl.cuda.iket.range_end(tok[0])

                def try_bar(bar, stage, parity):
                    ok = txl.local_scalar("uint32")
                    txl.ptx.mbarrier.test_wait.parity.shared.b64(
                        ok, bar.ptr_to([stage]), txl.uint32(parity)
                    )
                    return ok

                # The MMA Task holds the score stages from the launch; the probes are Residual (a Task takes no
                # order from them) and each one that found its phase complete is followed by the link's take.
                def mma():
                    return mk.task("mma", cta_item)

                with mma():
                    # P's columns of both score stages (the rest of S comes from s_empty, O from o_empty).
                    mk.take(launcher, 0, owns=(tcols(0, 64), tcols(256, 64)))
                tq = txl.local_scalar("int32", init=0)
                tp = txl.local_scalar("int32", init=0)
                stop_seen = txl.local_scalar("int32", init=0)
                prev_kvs = txl.local_scalar("int32", init=-1)
                done_m = txl.local_scalar("int32", init=0)
                # Port: the tile whose edge slot the MMA warp took (records/msa_prefill_multishape/plan.md).
                edges_taken = txl.local_scalar("int32", init=-1)
                with txl.while_(done_m == 0):
                    progressed = txl.local_scalar("int32", init=0)

                    with txl.if_(txl.And(stop_seen == 0, tq - tp < 2)), txl.then_():
                        eslot = tq & (ESLOTS - 1)
                        with (
                            txl.if_(
                                try_bar(edges_ready, eslot, (tq // ESLOTS) & 1) != txl.uint32(0)
                            ),
                            txl.then_(),
                        ):
                            with mma():
                                # Port: the slot's take after the source's probe found it published, once per
                                # tile (a later attempt at the tile probes again; records/msa_prefill_multishape/plan.md).
                                with txl.if_(edges_taken != tq), txl.then_():
                                    mk.take(edges_ready_l, eslot, at=(eslot, (tq // ESLOTS) & 1),
                                            owns=edge_slot(eslot, R))
                                    txl.assign(edges_taken, tq)
                                n_valid = ld_shared_i32(meta_ptr(eslot, M_NVALID))
                            with txl.if_(n_valid < 0):
                                with txl.then_():
                                    txl.assign(stop_seen, 1)
                                    txl.assign(progressed, 1)
                                with txl.else_():
                                    stage = tq & 1
                                    par = (tq >> 1) & 1
                                    with mma():
                                        kv_stage = ld_shared_i32(meta_ptr(eslot, M_KVS))
                                        new_kv = ld_shared_i32(meta_ptr(eslot, M_NEWKV))
                                        kv_use = ld_shared_i32(meta_ptr(eslot, M_KVUSE))
                                    ready = txl.local_scalar(
                                        "uint32", init=try_bar(q_full, stage, par)
                                    )
                                    txl.assign(
                                        ready,
                                        txl.bitwise_and(ready, try_bar(s_empty, stage, par ^ 1)),
                                    )

                                    txl.assign(
                                        ready,
                                        txl.bitwise_and(ready, try_bar(pv_done, stage, par ^ 1)),
                                    )
                                    with txl.if_(new_kv != 0), txl.then_():
                                        for s_ in range(KV_STAGES):
                                            with txl.if_(kv_stage == s_), txl.then_():
                                                txl.assign(
                                                    ready,
                                                    txl.bitwise_and(
                                                        ready,
                                                        try_bar(kv_full, s_, (kv_use // KV_STAGES) & 1),
                                                    ),
                                                )
                                    with txl.if_(ready != txl.uint32(0)), txl.then_():
                                        with mma():
                                            # Port: the Q stage's, a new block's and the score stage's takes after
                                            # the source's probes found them loaded and free (records/msa_prefill_multishape/plan.md).
                                            mk.take(q_full_l, stage, at=(stage, par), owns=W(q_smem[stage]))
                                            with txl.if_(new_kv != 0), txl.then_():
                                                for s_ in range(KV_STAGES):
                                                    with txl.if_(kv_stage == s_), txl.then_():
                                                        mk.take(kv_full_l, s_, at=(s_, (kv_use // KV_STAGES) & 1),
                                                                owns=kv_ring_stage(s_))
                                            # The score columns the softmax returns at once (the P columns come
                                            # back with P).
                                            mk.take(s_empty_l, stage, at=(stage, par), owns=tcols(stage * 256 + 64, 64))
                                            for s_ in range(KV_STAGES):
                                                with txl.if_(kv_stage == s_), txl.then_():
                                                    gemm_qk(stage, s_)
                                            with txl.if_(elected()), txl.then_():
                                                mk.give(s_full_l, stage, at=(stage,), completion="tcgen05",
                                                        owns=tcols(stage * 256, 128))
                                                mk.give(q_empty_l, stage, at=(stage,), completion="tcgen05",
                                                        owns=W(q_smem[stage]))
                                            txl.assign(tq, tq + 1)
                                            txl.assign(progressed, 1)

                    with txl.if_(tp < tq), txl.then_():
                        eslot_p = tp & (ESLOTS - 1)
                        pstage = tp & 1
                        ppar = (tp >> 1) & 1
                        pready = txl.local_scalar("uint32", init=try_bar(p_full, pstage, ppar))
                        txl.assign(
                            pready, txl.bitwise_and(pready, try_bar(o_empty, pstage, ppar ^ 1))
                        )
                        with txl.if_(pready != txl.uint32(0)), txl.then_():
                            with mma():
                                # Port: P's and the O stage's takes after the source's probes found them
                                # published (records/msa_prefill_multishape/plan.md).
                                mk.take(p_full_l, pstage, at=(pstage, ppar), owns=tcols(pstage * 256, 64))
                                mk.take(o_empty_l, pstage, at=(pstage, ppar), owns=tcols(pstage * 256 + 128, 128))
                                # Port: P came from the softmax's tcgen05.st, the free O stage from the epilogue's
                                # tcgen05.ld (records/msa_prefill_multishape/plan.md).
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                kvs_p = ld_shared_i32(meta_ptr(eslot_p, M_KVS))
                                rel_p = ld_shared_i32(meta_ptr(eslot_p, M_RELKV))

                                with txl.if_(txl.And(prev_kvs >= 0, kvs_p != prev_kvs)), txl.then_():
                                    with txl.if_(elected()), txl.then_():
                                        for s_ in range(KV_STAGES):
                                            with txl.if_(prev_kvs == s_), txl.then_():
                                                mk.give(kv_empty_l, s_, at=(s_,), completion="tcgen05",
                                                        owns=kv_ring_stage(s_))
                                for s_ in range(KV_STAGES):
                                    with txl.if_(kvs_p == s_), txl.then_():
                                        gemm_pv(pstage, s_)
                                with txl.if_(elected()), txl.then_():
                                    mk.give(o_full_l, pstage, at=(pstage,), completion="tcgen05",
                                            owns=tcols(pstage * 256 + 128, 128))
                                    mk.give(pv_done_l, pstage, at=(pstage,), completion="tcgen05", owns=())

                                with txl.if_(rel_p != 0):
                                    with txl.then_():
                                        with txl.if_(elected()), txl.then_():
                                            for s_ in range(KV_STAGES):
                                                with txl.if_(kvs_p == s_), txl.then_():
                                                    mk.give(kv_empty_l, s_, at=(s_,), completion="tcgen05",
                                                            owns=kv_ring_stage(s_))
                                        txl.assign(prev_kvs, -1)
                                    with txl.else_():
                                        txl.assign(prev_kvs, kvs_p)
                                mk.give(edges_free_l, eslot_p, at=(eslot_p,), owns=edge_slot(eslot_p, R))
                                txl.assign(tp, tp + 1)
                                txl.assign(progressed, 1)
                    with txl.if_(txl.And(stop_seen != 0, tp == tq)), txl.then_():
                        txl.assign(done_m, 1)
                    with txl.if_(progressed == 0), txl.then_():
                        txl.cuda.nano_sleep(txl.uint32(32))

                with mma():
                    with txl.if_(prev_kvs >= 0), txl.then_():
                        with txl.if_(elected()), txl.then_():
                            for s_ in range(KV_STAGES):
                                with txl.if_(prev_kvs == s_), txl.then_():
                                    mk.give(kv_empty_l, s_, at=(s_,), completion="tcgen05", owns=kv_ring_stage(s_))

        def softmax_role(half):
            t_x = txl.local_scalar("int32", init=0)
            running_x = txl.local_scalar("int32", init=1)
            tok_local = tid_in_wg // GQA
            lanes = (warp_id * 32, warp_id * 32 + 32)
            softmax_task = mk.task("softmax", cta_item)
            softmax_task.__enter__()
            # This half's row maxima (both score stages).
            mk.take(launcher, 0, owns=(
                W(xmax[half * BLK_M : (half + 1) * BLK_M]), W(xmax[(2 + half) * BLK_M : (3 + half) * BLK_M]),
            ))
            with txl.while_(running_x != 0):
                stage = t_x & 1
                par = (t_x >> 1) & 1
                eslot = t_x & (ESLOTS - 1)
                epar = (t_x // ESLOTS) & 1
                sslot = stage + 2 * ((t_x >> 1) % (STATS_SLOTS // 2))
                spar = ((t_x >> 1) // (STATS_SLOTS // 2)) & 1
                mk.take(edges_ready_l, eslot, at=(eslot, epar), owns=edge_slot(eslot, R))
                n_valid = ld_shared_i32(meta_ptr(eslot, M_NVALID))
                with txl.if_(n_valid < 0), txl.then_():
                    mk.take(stats_free_l, sslot, at=(sslot, spar), owns=stats_slot(sslot, half))
                    if half == 0:
                        with txl.if_(tid_in_wg == 0), txl.then_():
                            txl.ptx.st.shared.b32(stats_hdr.ptr_to([sslot * 2 + 1]), txl.int32(1))
                    mk.give(stats_ready_l, sslot, at=(sslot,), owns=stats_slot(sslot, half))
                    txl.assign(running_x, 0)
                with txl.if_(n_valid >= 0), txl.then_():
                    blk = ld_shared_i32(meta_ptr(eslot, M_BLK))
                    pos_off = ld_shared_i32(meta_ptr(eslot, M_POSOFF))
                    q0_s = ld_shared_i32(meta_ptr(eslot, M_Q0))
                    h_s = ld_shared_i32(meta_ptr(eslot, M_H))
                    e = ld_shared_i32(edge_list.ptr_to([eslot * TOK + tok_local]))
                    valid = tok_local < n_valid
                    t_local = txl.bitwise_and(e, 0xFFFFFF)
                    q_pos = pos_off + t_local
                    col_limit = txl.local_scalar(
                        "int32",
                        init=txl.Select(
                            valid, txl.min(txl.max(q_pos - blk * BLK_N + 1, 0), BLK_N), 0
                        ),
                    )
                    mk.give(edges_free_l, eslot, at=(eslot,), owns=edge_slot(eslot, R))

                    if kv_fp8 and not EPI_CONV:
                        new_kv = ld_shared_i32(meta_ptr(eslot, M_NEWKV))
                        with txl.if_(new_kv != 0), txl.then_():
                            kv_stage = ld_shared_i32(meta_ptr(eslot, M_KVS))
                            kv_use = ld_shared_i32(meta_ptr(eslot, M_KVUSE))
                            xt = iket_range("xform-k" if half == 0 else "xform-v", leader_only=True)
                            for s_ in range(KV_STAGES):
                                with txl.if_(kv_stage == s_), txl.then_():
                                    kv_tma.wait(s_, (kv_use // KV_STAGES) & 1)
                                    txl.ptx.fence.proxy.async_.shared__cta()
                                    if half == 0:
                                        convert_fp8_wg(k_smem[s_])
                                    else:
                                        convert_fp8_wg(v_smem[s_])
                                    txl.ptx.fence.proxy.async_.shared__cta()
                                    kv_full.arrive(s_)
                            txl.cuda.iket.range_end(xt[0])

                    ws_tok = iket_range("sm-wait-s", leader_only=True)
                    mk.take(s_full_l, stage, at=(stage, par), owns=tcols(stage * 256 + 64 * half, 64, lanes))
                    # Port: S was written by the QK the commit tracks (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    txl.cuda.iket.range_end(ws_tok[0])
                    sc_tok = iket_range("sm-compute", leader_only=True)
                    s_half = txl.alloc_local([64], "float32")
                    p_half = txl.alloc_local([32], "uint32")
                    tmem_load(s_half, 0, tmem(stage * 256 + 64 * half), 32)
                    tmem_load(s_half, 32, tmem(stage * 256 + 64 * half + 32), 32)
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    # Port: the S loads are ordered before S is freed (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    # Half 1's columns back to the MMA warp; half 0's carry P (both halves') and return with it.
                    mk.give(s_empty_l, stage, at=(stage,), owns=() if half == 0 else tcols(stage * 256 + 64, 64, lanes))
                    my_limit = col_limit - 64 * half
                    with txl.if_(my_limit < 64), txl.then_():
                        for s_ in range(2):
                            k_keep = txl.max(my_limit - s_ * 32, 0)
                            mask_inv = txl.local_scalar("uint32")
                            txl.assign(
                                mask_inv,
                                shl_u32_clamp(txl.uint32(0xFFFFFFFF), txl.cast(k_keep, "uint32")),
                            )
                            for i in range(32):
                                c = s_ * 32 + i
                                in_bound = txl.bitwise_and(
                                    txl.bitwise_not(mask_inv),
                                    txl.shift_left(txl.uint32(1), txl.uint32(i)),
                                )
                                txl.ptx.mov.b32(
                                    s_half[c],
                                    txl.Select(
                                        txl.cast(in_bound, "bool"), s_half[c], txl.float32(NEG_INF)
                                    ),
                                )

                    temp = txl.alloc_local([8], "float32")
                    for i in range(8):
                        txl.ptx.mov.b32(temp[i], txl.max(s_half[2 * i], s_half[2 * i + 1]))
                    for g in range(1, 4):
                        for i in range(8):
                            txl.ptx[MAX3_F32](
                                temp[i], temp[i], s_half[16 * g + 2 * i], s_half[16 * g + 2 * i + 1]
                            )
                    txl.ptx[MAX3_F32](temp[0], temp[0], temp[1], temp[2])
                    txl.ptx[MAX3_F32](temp[3], temp[3], temp[4], temp[5])
                    txl.ptx[MAX3_F32](temp[0], temp[0], temp[6], temp[7])
                    my_max = txl.local_scalar("float32", init=txl.max(temp[0], temp[3]))
                    txl.ptx.st.shared.b32(
                        xmax.ptr_to([(stage * 2 + half) * BLK_M + tid_in_wg]), my_max
                    )
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(256))
                    other_max = ld_shared_f32(
                        xmax.ptr_to([(stage * 2 + (1 - half)) * BLK_M + tid_in_wg])
                    )
                    row_max = txl.local_scalar(
                        "float32",
                        init=txl.Select(
                            col_limit > 0, txl.max(my_max, other_max), txl.float32(NEG_INF)
                        ),
                    )
                    row_max_safe = txl.if_then_else(
                        row_max == txl.float32(NEG_INF), txl.float32(0.0), row_max
                    )
                    m_scaled = txl.local_scalar("float32", init=row_max_safe * scale_log2)
                    bias = txl.local_scalar(
                        "float32",
                        init=txl.Select(
                            col_limit > 0, txl.float32(0.0) - m_scaled, txl.float32(NEG_INF)
                        ),
                    )
                    scale_pair = txl.local_scalar("uint64")
                    bias_pair = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(scale_pair, scale_log2, scale_log2)
                    txl.ptx.mov.b64(bias_pair, bias, bias)
                    pair_tmp = txl.local_scalar("uint64")
                    sum_acc = [txl.local_scalar("uint64") for _ in range(4)]
                    for a in sum_acc:
                        txl.ptx.mov.b64(a, txl.float32(0.0), txl.float32(0.0))
                    for i in range(32):
                        idx = 2 * i
                        txl.ptx.mov.b64(pair_tmp, s_half[idx], s_half[idx + 1])
                        txl.ptx.fma.rz.ftz.f32x2(pair_tmp, pair_tmp, scale_pair, bias_pair)
                        txl.ptx.mov.b64(s_half[idx], s_half[idx + 1], pair_tmp)
                        if not SKIP_EXP:
                            if (i % 8) < EMU_PER_8:
                                ex2_poly_pair(s_half, idx)
                            else:
                                txl.ptx.ex2.approx.ftz.f32(s_half[idx], s_half[idx])
                                txl.ptx.ex2.approx.ftz.f32(s_half[idx + 1], s_half[idx + 1])
                        txl.ptx.mov.b64(pair_tmp, s_half[idx], s_half[idx + 1])
                        txl.ptx.add.rn.ftz.f32x2(sum_acc[i % 4], sum_acc[i % 4], pair_tmp)
                        cast_f32x2_bf16x2(p_half, s_half, idx)
                    mk.take(pv_done_l, stage, at=(stage, par), owns=())
                    # Port: P overwrites columns the last PV and the other half's S loads read (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    for i in range(2):
                        tmem_store(p_half, i * 16, tmem(stage * 256 + 32 * half + i * 16))
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # Port: the P stores are ordered before P is published (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_full_l, stage, at=(stage,), owns=tcols(stage * 256 + 32 * half, 32, lanes))
                    for step in (2, 1):
                        for a in range(step):
                            txl.ptx.add.rn.ftz.f32x2(sum_acc[a], sum_acc[a], sum_acc[a + step])
                    sum_lo = txl.local_scalar("float32")
                    sum_hi = txl.local_scalar("float32")
                    txl.ptx.mov.b64(sum_lo, sum_hi, sum_acc[0])
                    part_sum = txl.local_scalar("float32", init=sum_lo + sum_hi)
                    mk.take(stats_free_l, sslot, at=(sslot, spar), owns=stats_slot(sslot, half))
                    sbase = (sslot * BLK_M + tid_in_wg) * 6
                    txl.ptx.st.shared.b32(stats.ptr_to([sbase + 1 + half]), part_sum)
                    if half == 0:
                        txl.ptx.st.shared.b32(stats.ptr_to([sbase]), m_scaled)
                        txl.ptx.st.shared.b32(
                            stats.ptr_to([sbase + 3]), txl.Select(valid, q0_s + t_local, -1)
                        )
                        txl.ptx.st.shared.b32(stats.ptr_to([sbase + 4]), txl.shift_right(e, 24))
                        with txl.if_(tid_in_wg == 0), txl.then_():
                            txl.ptx.st.shared.b32(stats_hdr.ptr_to([sslot * 2]), h_s)
                            txl.ptx.st.shared.b32(stats_hdr.ptr_to([sslot * 2 + 1]), txl.int32(0))
                    mk.give(stats_ready_l, sslot, at=(sslot,), owns=stats_slot(sslot, half))
                    txl.cuda.iket.range_end(sc_tok[0])
                txl.assign(t_x, t_x + 1)
            softmax_task.__exit__(None, None, None)

        with r_sm0:
            softmax_role(0)
        with r_sm1:
            softmax_role(1)

        with r_epi:
            t_e = txl.local_scalar("int32", init=0)
            running_e = txl.local_scalar("int32", init=1)
            tok_local = tid_in_wg // GQA
            head_local = tid_in_wg % GQA
            if kv_fp8 and EPI_CONV:
                conv_use = txl.local_scalar("int32", init=0)

                def expand_issued_blocks():
                    """Expand fp8 K/V of every issued block whose TMA has landed, in issue order."""
                    go = txl.local_scalar("int32", init=1)
                    with txl.while_(go != 0):
                        txl.assign(go, 0)
                        for s_ in range(KV_STAGES):
                            with txl.if_(txl.And(go == 0, conv_use % KV_STAGES == s_)), txl.then_():
                                issued = txl.local_scalar("uint32")
                                txl.ptx.mbarrier.test_wait.parity.shared.b64(
                                    issued,
                                    kv_issued.ptr_to([s_]),
                                    txl.uint32((conv_use // KV_STAGES) & 1),
                                )
                                landed = txl.local_scalar("uint32", init=txl.uint32(0))
                                with txl.if_(issued != txl.uint32(0)), txl.then_():
                                    txl.ptx.mbarrier.test_wait.parity.shared.b64(
                                        landed,
                                        kv_tma.ptr_to([s_]),
                                        txl.uint32((conv_use // KV_STAGES) & 1),
                                    )
                                with txl.if_(landed != txl.uint32(0)), txl.then_():
                                    with mk.task("convert", cta_item):
                                        # Port: the block's takes after the source's probes found it issued and
                                        # landed (records/msa_prefill_multishape/plan.md).
                                        mk.take(kv_issued_l, s_, at=(s_, (conv_use // KV_STAGES) & 1),
                                                owns=kv_ring_stage(s_, 0))
                                        mk.take(kv_tma_l, s_, at=(s_, (conv_use // KV_STAGES) & 1),
                                                owns=kv_ring_stage(s_, 1))
                                        xt = iket_range("xform-epi", leader_only=True)
                                        txl.ptx.fence.proxy.async_.shared__cta()
                                        convert_fp8_wg(k_smem[s_])
                                        convert_fp8_wg(v_smem[s_])
                                        txl.ptx.fence.proxy.async_.shared__cta()
                                        mk.give(kv_full_l, s_, at=(s_,), owns=kv_ring_stage(s_))
                                        txl.cuda.iket.range_end(xt[0])
                                    txl.assign(conv_use, conv_use + 1)
                                    txl.assign(go, 1)

            epi_lanes = (warp_id * 32, warp_id * 32 + 32)
            with txl.while_(running_e != 0):
                stage = t_e & 1
                par = (t_e >> 1) & 1
                i_s = t_e >> 1
                sslot = stage + 2 * (i_s % (STATS_SLOTS // 2))
                spar = (i_s // (STATS_SLOTS // 2)) & 1
                if kv_fp8 and EPI_CONV:
                    sr = txl.local_scalar("uint32", init=txl.uint32(0))
                    txl.ptx.mbarrier.test_wait.parity.shared.b64(
                        sr, stats_ready.ptr_to([sslot]), txl.uint32(spar)
                    )
                    with txl.while_(sr == txl.uint32(0)):
                        expand_issued_blocks()
                        txl.ptx.mbarrier.test_wait.parity.shared.b64(
                            sr, stats_ready.ptr_to([sslot]), txl.uint32(spar)
                        )
                        with txl.if_(sr == txl.uint32(0)), txl.then_():
                            txl.cuda.nano_sleep(txl.uint32(64))
                # The probes stay outside the Task; the slot's take follows them (records/msa_prefill_multishape/plan.md).
                epi_task = mk.task("epilogue", cta_item)
                epi_task.__enter__()
                mk.take(stats_ready_l, sslot, at=(sslot, spar), owns=stats_slot(sslot))
                stop = ld_shared_i32(stats_hdr.ptr_to([sslot * 2 + 1]))
                with txl.if_(stop != 0), txl.then_():
                    txl.assign(running_e, 0)
                with txl.if_(stop == 0), txl.then_():
                    h = ld_shared_i32(stats_hdr.ptr_to([sslot * 2]))
                    sbase = (sslot * BLK_M + tid_in_wg) * 6
                    m_scaled = ld_shared_f32(stats.ptr_to([sbase]))
                    row_sum = ld_shared_f32(stats.ptr_to([sbase + 1])) + ld_shared_f32(
                        stats.ptr_to([sbase + 2])
                    )
                    t_abs = txl.local_scalar("int32", init=ld_shared_i32(stats.ptr_to([sbase + 3])))
                    slot = txl.local_scalar("int32", init=ld_shared_i32(stats.ptr_to([sbase + 4])))
                    mk.give(stats_free_l, sslot, at=(sslot,), owns=stats_slot(sslot))
                    valid = t_abs >= 0
                    hq_row = txl.max(t_abs, 0) * HQ + h * GQA + head_local
                    pidx = hq_row * TOPK + slot
                    has_mass = txl.And(valid, row_sum > txl.float32(0.0))
                    # The row's partial of this edge's slot: written once in the launch, kept to its end.
                    pwords = (HEAD_DIM // 4) if compact_s2f6 else (HEAD_DIM // 2)
                    mk.take(launcher, t_e, owns=(
                        W(o_part[pidx * pwords : pidx * pwords + txl.Select(has_mass, pwords, 0)]),
                        W(m_part[pidx : pidx + txl.Select(valid, 1, 0)]),
                        W(l_part[pidx : pidx + txl.Select(valid, 1, 0)]),
                        *((W(q_part[pidx : pidx + txl.Select(valid, 1, 0)]),) if compact_s2f6 else ()),
                    ))
                    wo_tok = iket_range("ep-wait-o", leader_only=True)
                    mk.take(o_full_l, stage, at=(stage, par), owns=tcols(stage * 256 + 128, 128, epi_lanes))
                    # Port: O was written by the PV the commit tracks (records/msa_prefill_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    txl.cuda.iket.range_end(wo_tok[0])
                    ep_tok = iket_range("ep-store", leader_only=True)
                    pbase = pidx * ((HEAD_DIM // 4) if compact_s2f6 else (HEAD_DIM // 2))
                    scale_word = txl.local_scalar("int32", init=0)
                    quarters = [txl.alloc_local([32], "float32") for _ in range(2)]
                    tmem_load(quarters[0], 0, tmem(stage * 256 + 128), 32)
                    for qtr in range(4):
                        cur = quarters[qtr % 2]
                        if qtr + 1 < 4:
                            tmem_load(
                                quarters[(qtr + 1) % 2],
                                0,
                                tmem(stage * 256 + 128 + (qtr + 1) * 32),
                                32,
                            )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        if qtr == 3:
                            # Port: the O loads are ordered before O is freed (records/msa_prefill_multishape/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(o_empty_l, stage, at=(stage,), owns=tcols(stage * 256 + 128, 128, epi_lanes))
                        if compact_s2f6:
                            max_abs = txl.local_scalar("float32", init=txl.float32(0.0))
                            # Quantize the raw PV numerator.  The combine uses
                            # exp(m-M), while its denominator still includes l;
                            # this is algebraically identical to normalizing
                            # here and later multiplying by exp(m-M)*l.

                            t1 = txl.alloc_local([11], "float32")
                            for i in range(10):
                                txl.ptx["max.abs.f32"](
                                    t1[i], cur[3 * i], cur[3 * i + 1], cur[3 * i + 2]
                                )
                            txl.ptx["max.abs.f32"](t1[10], cur[30], cur[31], cur[31])
                            t2 = txl.alloc_local([4], "float32")
                            for i in range(3):
                                txl.ptx[MAX3_F32](t2[i], t1[3 * i], t1[3 * i + 1], t1[3 * i + 2])
                            txl.ptx.mov.b32(t2[3], txl.max(t1[9], t1[10]))
                            txl.ptx[MAX3_F32](max_abs, t2[0], t2[1], t2[2])
                            txl.assign(max_abs, txl.max(max_abs, t2[3]))
                            scaled_max = txl.local_scalar(
                                "float32", init=max_abs * txl.float32(64.0 / 127.0)
                            )
                            scaled_bits = txl.local_scalar("uint32")
                            txl.ptx.mov.b32(scaled_bits, scaled_max)
                            scale_exp = txl.local_scalar(
                                "int32",
                                init=txl.cast(
                                    txl.bitwise_and(
                                        txl.shift_right(scaled_bits, txl.uint32(23)),
                                        txl.uint32(0xFF),
                                    ),
                                    "int32",
                                )
                                + txl.Select(
                                    txl.bitwise_and(scaled_bits, txl.uint32(0x7FFFFF))
                                    != txl.uint32(0),
                                    1,
                                    0,
                                ),
                            )
                            txl.assign(
                                scale_exp,
                                txl.Select(max_abs > txl.float32(0.0), scale_exp, txl.int32(127)),
                            )
                            scale_pair = txl.local_scalar(
                                "uint16",
                                init=txl.cast(
                                    txl.bitwise_or(
                                        scale_exp, txl.shift_left(scale_exp, txl.int32(8))
                                    ),
                                    "uint16",
                                ),
                            )
                            qwords = txl.alloc_local([8], "uint32")
                            for i in range(8):
                                lo = txl.local_scalar("uint16")
                                hi = txl.local_scalar("uint16")
                                txl.ptx["cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.f32"](
                                    lo, cur[i * 4 + 1], cur[i * 4], scale_pair
                                )
                                txl.ptx["cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.f32"](
                                    hi, cur[i * 4 + 3], cur[i * 4 + 2], scale_pair
                                )
                                txl.assign(
                                    qwords[i],
                                    txl.bitwise_or(
                                        txl.cast(lo, "uint32"),
                                        txl.shift_left(txl.cast(hi, "uint32"), txl.uint32(16)),
                                    ),
                                )
                            txl.assign(
                                scale_word,
                                txl.bitwise_or(
                                    scale_word,
                                    txl.shift_left(
                                        txl.bitwise_and(scale_exp, txl.int32(0xFF)),
                                        txl.int32(qtr * 8),
                                    ),
                                ),
                            )
                            if not SKIP_STORES:
                                with txl.if_(has_mass), txl.then_():
                                    txl.ptx.st.global_.L2__evict_last.v8.b32(
                                        o_part.ptr_to([pbase + qtr * 8]),
                                        *(qwords[i] for i in range(8)),
                                    )
                        else:
                            o_bf16 = txl.alloc_local([16], "uint32")
                            for i in range(16):
                                cast_f32x2_bf16x2(o_bf16, cur, 2 * i)
                            if not SKIP_STORES:
                                with txl.if_(has_mass), txl.then_():
                                    for i in range(2):
                                        txl.ptx.st.global_.L2__evict_last.v8.b32(
                                            o_part.ptr_to([pbase + qtr * 16 + i * 8]),
                                            *(o_bf16[i * 8 + w] for w in range(8)),
                                        )
                    with txl.if_(valid), txl.then_():
                        if compact_s2f6:
                            txl.ptx.st.global_.b32(q_part.ptr_to([pidx]), scale_word)
                        txl.ptx.st.global_.f32(
                            m_part.ptr_to([pidx]),
                            txl.Select(has_mass, m_scaled, txl.float32(NEG_INF)),
                        )
                        txl.ptx.st.global_.f32(
                            l_part.ptr_to([pidx]), txl.Select(has_mass, row_sum, txl.float32(0.0))
                        )
                    txl.cuda.iket.range_end(ep_tok[0])
                epi_task.__exit__(None, None, None)
                txl.assign(t_e, t_e + 1)

        txl.cuda.cta_sync()
        is_last_cta = smem.alloc((1,), "int32")
        with txl.if_(txl.thread_id() == 0), txl.then_():
            done = txl.local_scalar("int32")
            txl.ptx.atom.acq_rel.gpu.global_.add.s32(done, sched.ptr_to([1]), txl.int32(1))
            txl.ptx.st.shared.b32(is_last_cta.ptr_to([0]), txl.Select(done == num_ctas - 1, 1, 0))
        txl.cuda.cta_sync()
        with txl.if_(ld_shared_i32(is_last_cta.ptr_to([0])) != 0), txl.then_():
            tid_all = txl.thread_id()
            for j in range(ceildiv(NITEMS, 512)):
                idx = j * 512 + tid_all
                with txl.if_(idx < NITEMS), txl.then_():
                    txl.ptx.st.relaxed.gpu.global_.b32(cursor.ptr_to([idx]), txl.int32(0))
            with txl.if_(tid_all == 0), txl.then_():
                txl.ptx.st.relaxed.gpu.global_.b32(sched.ptr_to([0]), txl.int32(0))
                txl.ptx.st.relaxed.gpu.global_.b32(sched.ptr_to([1]), txl.int32(0))
        with txl.if_(tvm_tirx.tirx.all(wg_id == 0, warp_id == 0)), txl.then_():
            dealloc = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(dealloc, tmem_addr.ptr_to([0]))
            txl.ptx[TMEM_RELINQUISH]()
            txl.ptx[TMEM_DEALLOC](dealloc, txl.uint32(512))

    return msa_reverse_main


def make_combine_kernel(*, total_q, hq, hkv, topk, num_ctas, backend_config=None):
    GQA = hq // hkv
    TOPK = topk
    TOTAL_Q = total_q
    HQ = hq
    ROWS = total_q * hq
    ROWS_PER_CTA = 32

    @txl.kernel()
    def msa_reverse_combine(
        out: txl.Tensor((txl.int64(),), "int32"),
        deg: txl.Tensor((txl.int64(),), "int32"),
        o_part: txl.Tensor((txl.int64(),), "int32"),
        m_part: txl.Tensor((txl.int64(),), "float32"),
        l_part: txl.Tensor((txl.int64(),), "float32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_ctas, block=8 * 32, programmatic_stream_serialization=USE_PDL
            ),
            backend_config=backend_config,
        )

        if USE_PDL:
            txl.ptx.griddepcontrol.wait()
        tid = txl.thread_id()
        row = txl.cta_id() * ROWS_PER_CTA + (tid >> 3)
        lane8 = tid & 7
        row_valid = row < ROWS
        tok = row // HQ
        hq_i = row - tok * HQ
        h = hq_i // GQA
        subgroup_base = txl.local_scalar(
            "uint32", init=txl.bitwise_and(txl.lane_id(), txl.uint32(0x18))
        )

        # One Task per CTA (records/msa_prefill_multishape/plan.md): each thread reads its row's degree, partials and statistics and writes its
        # eighth of the output row.
        launcher = mk.link()
        combine_task = mk.task("combine", txl.cta_id())
        combine_task.__enter__()
        live = txl.Select(row_valid, 1, 0)
        mk.take(launcher, 0, owns=(
            R(deg[:]),
            R(o_part[row * TOPK * (HEAD_DIM // 2) : (row + live) * TOPK * (HEAD_DIM // 2)]),
            R(m_part[row * TOPK : (row + live) * TOPK]), R(l_part[row * TOPK : (row + live) * TOPK]),
            W(out[row * (HEAD_DIM // 2) + lane8 * 8 : row * (HEAD_DIM // 2) + lane8 * 8 + live * 8]),
        ))
        d = txl.local_scalar("int32", init=0)
        with txl.if_(txl.And(row_valid, lane8 == 0)), txl.then_():
            txl.ptx.ld.global_.nc.b32(d, deg.ptr_to([h * TOTAL_Q + tok]))
        txl.ptx.shfl_sync.idx.b32(d, d, subgroup_base, txl.uint32(31), txl.uint32(0xFFFFFFFF))

        mvals = [txl.local_scalar("float32", init=txl.float32(NEG_INF)) for _ in range(TOPK)]
        lvals = [txl.local_scalar("float32", init=txl.float32(0.0)) for _ in range(TOPK)]
        weights = [txl.local_scalar("float32", init=txl.float32(0.0)) for _ in range(TOPK)]
        inv_w = txl.local_scalar("float32", init=txl.float32(1.0))
        with txl.if_(txl.And(row_valid, lane8 == 0)), txl.then_():
            for s_i in range(TOPK):
                with txl.if_(s_i < d), txl.then_():
                    txl.ptx.ld.global_.nc.b32(mvals[s_i], m_part.ptr_to([row * TOPK + s_i]))
                    txl.ptx.ld.global_.nc.b32(lvals[s_i], l_part.ptr_to([row * TOPK + s_i]))
            M = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            for s_i in range(TOPK):
                txl.assign(M, txl.max(M, mvals[s_i]))
            M_safe = txl.if_then_else(M == txl.float32(NEG_INF), txl.float32(0.0), M)
            wsum = txl.local_scalar("float32", init=txl.float32(0.0))
            for s_i in range(TOPK):
                with txl.if_(txl.And(s_i < d, lvals[s_i] > txl.float32(0.0))), txl.then_():
                    txl.ptx.ex2.approx.ftz.f32(weights[s_i], mvals[s_i] - M_safe)
                    txl.assign(wsum, wsum + weights[s_i] * lvals[s_i])
            txl.ptx.rcp.approx.ftz.f32(
                inv_w, txl.Select(wsum > txl.float32(0.0), wsum, txl.float32(1.0))
            )
        for s_i in range(TOPK):
            txl.ptx.shfl_sync.idx.b32(
                weights[s_i], weights[s_i], subgroup_base, txl.uint32(31), txl.uint32(0xFFFFFFFF)
            )
        txl.ptx.shfl_sync.idx.b32(
            inv_w, inv_w, subgroup_base, txl.uint32(31), txl.uint32(0xFFFFFFFF)
        )

        with txl.if_(txl.And(row_valid, d > 0)), txl.then_():
            acc = [txl.local_scalar("uint64") for _ in range(8)]
            for i in range(8):
                txl.ptx.mov.b64(acc[i], txl.float32(0.0), txl.float32(0.0))
            for sb in range(0, TOPK, 4):
                words = [txl.alloc_local([8], "uint32") for _ in range(4)]
                for sj in range(4):
                    s_i = sb + sj
                    with txl.if_(weights[s_i] > txl.float32(0.0)), txl.then_():
                        pb = (row * TOPK + s_i) * (HEAD_DIM // 2) + lane8 * 8
                        txl.ptx.ld.global_.nc.v8.b32(
                            *(words[sj][wi] for wi in range(8)), o_part.ptr_to([pb])
                        )
                for sj in range(4):
                    s_i = sb + sj
                    with txl.if_(weights[s_i] > txl.float32(0.0)), txl.then_():
                        w_pair = txl.local_scalar("uint64")
                        txl.ptx.mov.b64(w_pair, weights[s_i], weights[s_i])
                        for wi in range(8):
                            lo_f = txl.local_scalar("float32")
                            hi_f = txl.local_scalar("float32")
                            partial_pair = txl.local_scalar("uint64")
                            txl.ptx.mov.b32(lo_f, txl.shift_left(words[sj][wi], txl.uint32(16)))
                            txl.ptx.mov.b32(
                                hi_f, txl.bitwise_and(words[sj][wi], txl.uint32(0xFFFF0000))
                            )
                            txl.ptx.mov.b64(partial_pair, lo_f, hi_f)
                            txl.ptx.fma.rn.ftz.f32x2(acc[wi], partial_pair, w_pair, acc[wi])
            inv_pair = txl.local_scalar("uint64")
            txl.ptx.mov.b64(inv_pair, inv_w, inv_w)
            outw = txl.alloc_local([8], "uint32")
            for i in range(8):
                lo_f = txl.local_scalar("float32")
                hi_f = txl.local_scalar("float32")
                txl.ptx.mul.rz.ftz.f32x2(acc[i], acc[i], inv_pair)
                txl.ptx.mov.b64(lo_f, hi_f, acc[i])
                txl.ptx.cvt.rn.bf16x2.f32(outw[i], hi_f, lo_f)
            ob = row * (HEAD_DIM // 2) + lane8 * 8
            txl.ptx.st.global_.v8.b32(out.ptr_to([ob]), *(outw[w] for w in range(8)))
        combine_task.__exit__(None, None, None)

    return msa_reverse_combine


def make_combine_kernel_tma(
    *, total_q, hq, hkv, topk, num_ctas, compact_s2f6=False, backend_config=None
):
    """Top-k-4/8 merge with one overlapped TMA load per CTA."""
    assert topk in (4, 8)
    GQA = hq // hkv
    TOPK = topk
    TOTAL_Q = total_q
    HQ = hq
    ROWS = total_q * hq
    ROWS_PER_CTA = 32 if topk == 4 else 16
    WARPS = ROWS_PER_CTA // 4
    TILE_BYTES = ROWS_PER_CTA * TOPK * HEAD_DIM * (1 if compact_s2f6 else F16_BYTES)

    @txl.kernel()
    def msa_reverse_combine_tma(
        part_map: txl.Ptr(txl.TensorMap),
        out: txl.Tensor((txl.int64(),), "int32"),
        deg: txl.Tensor((txl.int64(),), "int32"),
        q_part: txl.Tensor((txl.int64(),), "int32"),
        m_part: txl.Tensor((txl.int64(),), "float32"),
        l_part: txl.Tensor((txl.int64(),), "float32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_ctas, block=WARPS * 32, programmatic_stream_serialization=USE_PDL
            ),
            backend_config=backend_config,
        )

        if USE_PDL:
            txl.ptx.griddepcontrol.wait()
        tid = txl.thread_id()
        lane = txl.lane_id()
        warp = txl.warp_id()
        local_row = tid >> 3
        row = txl.cta_id() * ROWS_PER_CTA + local_row
        lane8 = tid & 7
        row_valid = row < ROWS
        tok = row // HQ
        hq_i = row - tok * HQ
        h = hq_i // GQA
        subgroup_base = txl.local_scalar("uint32", init=txl.bitwise_and(lane, txl.uint32(0x18)))

        def iket_range(name, *, warp0_only=False):
            token = txl.alloc_local([1], "uint32")
            if warp0_only:
                txl.assign(token[0], txl.cuda.iket.sentinel_token(name))
                with txl.if_(warp == 0), txl.then_():
                    txl.assign(token[0], txl.cuda.iket.range_start(name))
            else:
                txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        smem = txl.smem_pool()
        if compact_s2f6:
            part_smem = smem.alloc((ROWS_PER_CTA * TOPK, HEAD_DIM), "uint8", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        else:
            part_smem = smem.alloc(
                (ROWS_PER_CTA * TOPK * 2, HEAD_DIM // 2), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM
            )
        part_full = txl.TMABar(smem, 1)
        part_full.init(1)
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        # Tasks (records/msa_prefill_multishape/plan.md): "combine_copy" (warp 0's elected lane) copies the CTA's partial rows into shared memory
        # and gives them on part_full; "combine" (every thread) takes them after reading its row's degree and
        # statistics, and writes its eighth of the output row.
        launcher = mk.link()
        part_full_l = mk.link(mk.contracts.Mbarrier, part_full)
        combine_task = mk.task("combine", txl.cta_id())
        combine_task.__enter__()
        live = txl.Select(row_valid, 1, 0)
        mk.take(launcher, 0, owns=(
            R(deg[:]),
            R(m_part[row * TOPK : (row + live) * TOPK]), R(l_part[row * TOPK : (row + live) * TOPK]),
            *((R(q_part[row * TOPK : (row + live) * TOPK]),) if compact_s2f6 else ()),
            W(out[row * (HEAD_DIM // 2) + lane8 * 8 : row * (HEAD_DIM // 2) + lane8 * 8 + live * 8]),
        ))

        combine_task.__exit__(None, None, None)
        issue_tok = iket_range("combine-tma-issue", warp0_only=True)
        with txl.if_(txl.And(warp == 0, txl.cuda.elect_sync() != txl.uint32(0))), txl.then_(), \
                mk.task("combine_copy", txl.cta_id()):
            mk.take(launcher, 0, owns=W(part_smem))
            # The CTA's partial rows, read by the copy until the launch ends.
            first_row = txl.cta_id() * ROWS_PER_CTA
            if compact_s2f6:
                mk.take(launcher, 1, owns=R(tensor_map(txl.address_of(part_map), (0, HEAD_DIM), (0, TOPK),
                                                       (first_row, first_row + ROWS_PER_CTA))))
            else:
                mk.take(launcher, 1, owns=R(tensor_map(txl.address_of(part_map), (0, HEAD_DIM // 2), (0, 2),
                                                       (0, TOPK), (first_row, first_row + ROWS_PER_CTA))))
            if compact_s2f6:
                txl.ptx[TMA_G2S_3D](
                    part_smem.ptr_to(0, 0),
                    txl.address_of(part_map),
                    txl.int32(0),
                    txl.int32(0),
                    txl.cast(txl.cta_id() * ROWS_PER_CTA, "int32"),
                    txl.cuda.cvta_generic_to_shared(part_full.ptr_to([0])),
                )
            else:
                txl.ptx[TMA_G2S_4D](
                    part_smem.ptr_to(0, 0),
                    txl.address_of(part_map),
                    txl.int32(0),
                    txl.int32(0),
                    txl.int32(0),
                    txl.cast(txl.cta_id() * ROWS_PER_CTA, "int32"),
                    txl.cuda.cvta_generic_to_shared(part_full.ptr_to([0])),
                )
            mk.give(part_full_l, 0, at=(0,), completion="target", tx=TILE_BYTES, owns=W(part_smem))
        txl.cuda.iket.range_end(issue_tok[0])
        combine_task = mk.task("combine", txl.cta_id())
        combine_task.__enter__()

        scalar_tok = iket_range("combine-scalars")
        d = txl.local_scalar("int32", init=0)
        with txl.if_(txl.And(row_valid, lane8 == 0)), txl.then_():
            txl.ptx.ld.global_.nc.b32(d, deg.ptr_to([h * TOTAL_Q + tok]))
        txl.ptx.shfl_sync.idx.b32(d, d, subgroup_base, txl.uint32(31), txl.uint32(0xFFFFFFFF))

        mvals = [txl.local_scalar("float32", init=txl.float32(NEG_INF)) for _ in range(TOPK)]
        lvals = [txl.local_scalar("float32", init=txl.float32(0.0)) for _ in range(TOPK)]
        weights = [txl.local_scalar("float32", init=txl.float32(0.0)) for _ in range(TOPK)]
        inv_w = txl.local_scalar("float32", init=txl.float32(1.0))

        qw = txl.alloc_local([TOPK], "int32")
        if compact_s2f6:
            with txl.if_(row_valid), txl.then_():
                for v in range(TOPK // 4):
                    txl.ptx.ld.global_.nc.v4.b32(
                        qw[4 * v],
                        qw[4 * v + 1],
                        qw[4 * v + 2],
                        qw[4 * v + 3],
                        q_part.ptr_to([row * TOPK + 4 * v]),
                    )
        with txl.if_(txl.And(row_valid, lane8 == 0)), txl.then_():
            mraw = txl.alloc_local([TOPK], "uint32")
            lraw = txl.alloc_local([TOPK], "uint32")
            for v in range(TOPK // 4):
                txl.ptx.ld.global_.nc.v4.b32(
                    mraw[4 * v],
                    mraw[4 * v + 1],
                    mraw[4 * v + 2],
                    mraw[4 * v + 3],
                    m_part.ptr_to([row * TOPK + 4 * v]),
                )
                txl.ptx.ld.global_.nc.v4.b32(
                    lraw[4 * v],
                    lraw[4 * v + 1],
                    lraw[4 * v + 2],
                    lraw[4 * v + 3],
                    l_part.ptr_to([row * TOPK + 4 * v]),
                )
            for s_i in range(TOPK):
                with txl.if_(s_i < d), txl.then_():
                    txl.ptx.mov.b32(mvals[s_i], mraw[s_i])
                    txl.ptx.mov.b32(lvals[s_i], lraw[s_i])
            M = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            for s_i in range(TOPK):
                txl.assign(M, txl.max(M, mvals[s_i]))
            M_safe = txl.if_then_else(M == txl.float32(NEG_INF), txl.float32(0.0), M)
            wsum = txl.local_scalar("float32", init=txl.float32(0.0))
            for s_i in range(TOPK):
                with txl.if_(txl.And(s_i < d, lvals[s_i] > txl.float32(0.0))), txl.then_():
                    txl.ptx.ex2.approx.ftz.f32(weights[s_i], mvals[s_i] - M_safe)
                    if compact_s2f6:
                        txl.assign(wsum, wsum + weights[s_i] * lvals[s_i])
                    else:
                        txl.assign(wsum, wsum + weights[s_i] * lvals[s_i])
            txl.ptx.rcp.approx.ftz.f32(
                inv_w, txl.Select(wsum > txl.float32(0.0), wsum, txl.float32(1.0))
            )
        for s_i in range(TOPK):
            txl.ptx.shfl_sync.idx.b32(
                weights[s_i], weights[s_i], subgroup_base, txl.uint32(31), txl.uint32(0xFFFFFFFF)
            )
        txl.ptx.shfl_sync.idx.b32(
            inv_w, inv_w, subgroup_base, txl.uint32(31), txl.uint32(0xFFFFFFFF)
        )
        txl.cuda.iket.range_end(scalar_tok[0])

        wait_tok = iket_range("combine-tma-wait")
        mk.take(part_full_l, 0, at=(0, 0), owns=W(part_smem))
        txl.cuda.iket.range_end(wait_tok[0])
        vector_tok = iket_range("combine-vector")
        with txl.if_(txl.And(row_valid, d > 0)), txl.then_():
            acc = [txl.local_scalar("uint64") for _ in range(8)]
            for i in range(8):
                txl.ptx.mov.b64(acc[i], txl.float32(0.0), txl.float32(0.0))
            if compact_s2f6:
                col = lane8 * 16
            else:
                half = lane8 >> 2
                col = txl.bitwise_and(lane8, 3) * 16
            for sb in range(0, TOPK, 4):
                words = [txl.alloc_local([8], "uint32") for _ in range(4)]
                for sj in range(4):
                    s_i = sb + sj
                    if compact_s2f6:
                        raw = txl.alloc_local([4], "uint32")
                        smem_row = local_row * TOPK + s_i
                        txl.ptx.ld.shared.v4.b32(
                            raw[0], raw[1], raw[2], raw[3], part_smem.ptr_to(smem_row, col)
                        )
                        scale_exp = txl.local_scalar(
                            "int32",
                            init=txl.bitwise_and(
                                txl.shift_right(qw[s_i], (lane8 >> 1) * 8), txl.int32(0xFF)
                            ),
                        )
                        scale_pair = txl.local_scalar(
                            "uint16",
                            init=txl.cast(
                                txl.bitwise_or(scale_exp, txl.shift_left(scale_exp, txl.int32(8))),
                                "uint16",
                            ),
                        )
                        for wi in range(4):
                            txl.ptx["cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2"](
                                words[sj][2 * wi], txl.cast(raw[wi], "uint16"), scale_pair
                            )
                            txl.ptx["cvt.rn.scaled::n2::ue8m0.bf16x2.s2f6x2"](
                                words[sj][2 * wi + 1],
                                txl.cast(txl.shift_right(raw[wi], txl.uint32(16)), "uint16"),
                                scale_pair,
                            )
                    else:
                        smem_row = (local_row * TOPK + s_i) * 2 + half
                        txl.ptx.ld.shared.v4.b32(
                            words[sj][0],
                            words[sj][1],
                            words[sj][2],
                            words[sj][3],
                            part_smem.ptr_to(smem_row, col),
                        )
                        txl.ptx.ld.shared.v4.b32(
                            words[sj][4],
                            words[sj][5],
                            words[sj][6],
                            words[sj][7],
                            part_smem.ptr_to(smem_row, col + 8),
                        )
                for sj in range(4):
                    s_i = sb + sj
                    with txl.if_(weights[s_i] > txl.float32(0.0)), txl.then_():
                        w_pair = txl.local_scalar("uint64")
                        txl.ptx.mov.b64(w_pair, weights[s_i], weights[s_i])
                        for wi in range(8):
                            lo_f = txl.local_scalar("float32")
                            hi_f = txl.local_scalar("float32")
                            partial_pair = txl.local_scalar("uint64")
                            txl.ptx.mov.b32(lo_f, txl.shift_left(words[sj][wi], txl.uint32(16)))
                            txl.ptx.mov.b32(
                                hi_f, txl.bitwise_and(words[sj][wi], txl.uint32(0xFFFF0000))
                            )
                            txl.ptx.mov.b64(partial_pair, lo_f, hi_f)
                            txl.ptx.fma.rn.ftz.f32x2(acc[wi], partial_pair, w_pair, acc[wi])
            inv_pair = txl.local_scalar("uint64")
            txl.ptx.mov.b64(inv_pair, inv_w, inv_w)
            outw = txl.alloc_local([8], "uint32")
            for i in range(8):
                lo_f = txl.local_scalar("float32")
                hi_f = txl.local_scalar("float32")
                txl.ptx.mul.rz.ftz.f32x2(acc[i], acc[i], inv_pair)
                txl.ptx.mov.b64(lo_f, hi_f, acc[i])
                txl.ptx.cvt.rn.bf16x2.f32(outw[i], hi_f, lo_f)
            ob = row * (HEAD_DIM // 2) + lane8 * 8
            txl.ptx.st.global_.v8.b32(out.ptr_to([ob]), *(outw[w] for w in range(8)))
        txl.cuda.iket.range_end(vector_tok[0])
        combine_task.__exit__(None, None, None)

    return msa_reverse_combine_tma
