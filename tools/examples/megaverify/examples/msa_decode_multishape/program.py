# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Annotated q16 two-tile route of the MSA sparse decode (see records/msa_decode_multishape/plan.md).

The device code is the pinned original's ``_build_q16_twotile_factory`` and
``setup_q16_twotile`` with task/link annotations and the four synchronization
changes of records/msa_decode_multishape/plan.md; the other routes of ``original.py`` are not ported.
"""
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import torch

from tirx_harness import megaverify as mk
import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tirx_kernels.runner import backend_config_key, cuda_target, resolve_backend_config

from tirx_kernels.msa.msa_decode_multishape import BLK, HEAD_DIM, LOG2E, _encode

R, W = mk.permission.R, mk.permission.W
_EXEC_CACHE = {}


def _build_q16_twotile_factory(*, backend_config=None):
    HEAD_DIM = 128
    BLK_N = 128
    BLK_M = 128
    GQA = 16
    TOK_PER_TILE = BLK_M // GQA
    N_TILES = 2
    TOK_PER_CTA = TOK_PER_TILE * N_TILES
    KV_DEPTH = 4
    N_COLS_TMEM = 512
    MMA_N = 128
    MMA_K = 16
    MAX_BLOCKS = 32
    LOG2E = 1.4426950408889634
    K_SPLIT = 2 * MMA_K
    P_SPLIT_Q = 1
    N_SUM_ACC = 8
    MAX_CHAINS = 8
    EMU_PAIRS = 2
    EMU_START = 0
    RESCALE_THRESHOLD = 8.0
    NEG_INF = float("-inf")
    F16_BYTES = 2

    TMA_G2S_3D = "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
    KV_CACHE_POLICY = 0x12F0000000000000
    TMA_G2S_4D = (
        "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::1"
    )
    TMA_S2G_4D = "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group"
    MMA_F16 = "tcgen05.mma.cta_group::1.kind::f16"
    TMEM_LD_16 = "tcgen05.ld.sync.aligned.32x32b.x16.b32"
    TMEM_LD_32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
    TMEM_ST_16 = "tcgen05.st.sync.aligned.32x32b.x16.b32"
    TMEM_ALLOC = "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"
    TMEM_DEALLOC = "tcgen05.dealloc.cta_group::1.sync.aligned.b32"
    TMEM_RELINQUISH = "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"
    TCGEN05_COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    MAX3_F32 = "max.f32"
    LD_Q2K = "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.u32"
    ST_OUTPUT = "st.global.L1::no_allocate.L2::evict_first.v8.b32"

    ID_QK = 0x08200490
    ID_PV = 0x08210490

    def ceildiv(a, b):
        return (a + b - 1) // b

    def make_kernel(BATCH, SEQLEN_Q, HQ, HKV, TOPK, NUM_CTAS):
        assert HQ == HKV * GQA
        assert TOPK == 16
        assert SEQLEN_Q == TOK_PER_CTA
        TOTAL_Q = BATCH * SEQLEN_Q
        NUM_ITEMS = BATCH * HKV
        NUM_CTAS = min(NUM_CTAS, NUM_ITEMS)

        FULL_TASKS = (NUM_ITEMS // NUM_CTAS) * NUM_CTAS
        R_SPLIT = NUM_ITEMS - FULL_TASKS
        SPLIT = R_SPLIT > 0
        NUM_TASKS = FULL_TASKS + 2 * R_SPLIT
        Q_TILE_BYTES = BLK_M * HEAD_DIM * F16_BYTES
        KV_TILE_BYTES = BLK_N * HEAD_DIM * F16_BYTES

        @txl.kernel()
        def msa_decode_qmajor_union(
            q_map: txl.Ptr(txl.TensorMap),
            k_map: txl.Ptr(txl.TensorMap),
            v_map: txl.Ptr(txl.TensorMap),
            out: txl.Tensor((txl.int64(),), "bfloat16"),
            q2k: txl.Tensor((txl.int64(),), "int32"),
            cu_k: txl.Tensor((txl.int64(),), "int32"),
            sched: txl.Tensor((txl.int64(),), "int32"),
            mrg_o: txl.Tensor((txl.int64(),), "float32"),
            mrg_ml: txl.Tensor((txl.int64(),), "float32"),
            mrg_ctl: txl.Tensor((txl.int64(),), "int32"),
            scale_log2: "float32",
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=NUM_CTAS, block=12 * 32),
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

            def stage16(tile):
                return tile.rows * tile.cols * tile.bits // 8 // 16

            Q_STAGE16 = stage16(q_smem)
            KV_STAGE16 = stage16(k_smem)

            def lo_uniform(desc):
                desc_lo = txl.alloc_local((1,), "uint32")
                desc_hi = txl.alloc_local((1,), "uint32")
                txl.assign(desc_lo[0], txl.uniform(txl.cast(desc.value, "uint32")))
                txl.assign(
                    desc_hi[0], txl.cast(txl.shift_right(desc.value, txl.uint64(32)), "uint32")
                )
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

            union_meta = smem.alloc((16,), "int32")
            token_masks = smem.alloc((2 * TOK_PER_CTA,), "uint32")
            output_lane_masks = smem.alloc((2, MAX_BLOCKS, N_TILES, 4), "uint32")

            kv_pipe = txl.PipelineState(KV_DEPTH, phase=0)
            score_epoch = txl.PipelineState(1, phase=0)
            tmem_epoch = txl.PipelineState(1, phase=0)
            q_epoch = txl.PipelineState(1, phase=0)

            q_load = txl.Pipeline(smem, N_TILES, full="tma", empty="tcgen05", empty_phase_offset=1)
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
            union_ready = txl.MBarrier(smem, 2)
            union_ready.init(32)
            union_free = txl.MBarrier(smem, 2)
            # Change 1: the MMA warp reads the slot too; its 32 lanes arrive after
            # their last read (the original counts only the softmax threads).
            union_free.init(256 + 32)

            txl.ptx.fence.proxy.async_.shared__cta()
            txl.ptx.fence.mbarrier_init.release.cluster()
            txl.cuda.cta_sync()

            Mbarrier = mk.contracts.Mbarrier
            launcher = mk.link()
            meta_ready = mk.link(Mbarrier, union_ready)
            meta_free = mk.link(Mbarrier, union_free)
            q_full = mk.link(Mbarrier, q_load.full)
            q_empty = mk.link(Mbarrier, q_load.empty)
            kv_full = mk.link(Mbarrier, kv_load.full)
            kv_empty = mk.link(Mbarrier, kv_load.empty)
            # Tensor Memory: S, P and O between the MMA warp and the softmax warps.
            s_full = mk.link(Mbarrier, s_ready)
            s_free = mk.link(Mbarrier, s_consumed)
            p_head = mk.link(Mbarrier, p_o_rescale)
            p_tail = mk.link(Mbarrier, p_ready_2)
            pv_full = mk.link(Mbarrier, pv_done)
            o_full = mk.link(Mbarrier, o_ready)
            o_empty = mk.link(Mbarrier, o_free)
            # The exponent turn between the warpgroups: round g of warpgroup w's barrier is id 2 * g + w.
            xu_next = mk.link(Mbarrier, xu_turn)
            if SPLIT:
                merge = mk.link(mk.contracts.Counter, mrg_ctl)
                relay = mk.link(mk.contracts.NamedBarrier, count=128, rendezvous=True)
                merge_rows = txl.decl_tensor(
                    (2 * R_SPLIT, HEAD_DIM // 4, BLK_M, 4), "float32", data=mrg_o.data, scope="global"
                )

            def tm(col, width, rows=(0, 128)):
                """Tensor Memory columns [col, col + width) of lanes `rows`."""
                return W((tmem_addr, rows[0], rows[1], col, col + width))

            def meta_slot(slot_, own=W):
                return (
                    own(union_meta[slot_ * 8 : slot_ * 8 + 8]),
                    own(token_masks[slot_ * TOK_PER_CTA : (slot_ + 1) * TOK_PER_CTA]),
                    own(output_lane_masks[slot_ : slot_ + 1, :, :, :]),
                )

            def merge_piece(kind, slot_, tid):
                base = slot_ * 2 * BLK_M
                return (
                    kind(merge_rows[slot_ : slot_ + 1, :, tid : tid + 1, :]),
                    kind(mrg_ml[base + tid : base + tid + 1]),
                    kind(mrg_ml[base + BLK_M + tid : base + BLK_M + tid + 1]),
                )

            def merge_whole(kind, slot_, include=1):
                return (
                    kind(merge_rows[slot_ : slot_ + include, :, :, :]),
                    kind(mrg_ml[slot_ * 2 * BLK_M : (slot_ + include) * 2 * BLK_M]),
                )

            # The launch's gives: the empty side of each ring starts complete.
            for slot_ in range(2):
                mk.give(meta_free, slot_ - 2, at=(slot_, 1), completion="init", owns=meta_slot(slot_))
            for i_q in range(N_TILES):
                mk.give(q_empty, i_q - N_TILES, at=(i_q, 0), completion="init", owns=W(q_smem[i_q]))
                mk.give(pv_full, i_q - N_TILES, at=(i_q, 1), completion="init", owns=())
                mk.give(o_empty, i_q - N_TILES, at=(i_q, 1), completion="init",
                        owns=tm((N_TILES + i_q) * MMA_N, MMA_N))
            for stage in range(KV_DEPTH):
                mk.give(kv_empty, stage - KV_DEPTH, at=(stage, 0), completion="init", owns=W(k_smem[stage]))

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
                            temp[i],
                            temp[i],
                            values[2 * C * g + 2 * i],
                            values[2 * C * g + 2 * i + 1],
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

            POLY_EX2_DEG3 = (1.0, 0.6951461434364319, 0.22756439447402954, 0.07711908966302872)
            FP32_ROUND_INT = float(2**23 + 2**22)

            def ex2_emulation_2(out_, idx, x, y):
                xy_clamped = txl.alloc_local([2], "float32")
                txl.ptx.mov.b32(xy_clamped[0], txl.max(x, -127.0))
                txl.ptx.mov.b32(xy_clamped[1], txl.max(y, -127.0))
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
                    txl.ptx.fma.rz.ftz.f32x2(packed, packed, rhs, addend)
                    txl.ptx.mov.b64(xy_frac_ex2[0], xy_frac_ex2[1], packed)
                txl.ptx.mov.b32(out_[idx], combine_int_frac_ex2(xy_rounded[0], xy_frac_ex2[0]))
                txl.ptx.mov.b32(out_[idx + 1], combine_int_frac_ex2(xy_rounded[1], xy_frac_ex2[1]))

            sp = txl.specialize(chain_dispatch=True)
            r_softmax = sp.role("softmax", warps=[0, 1, 2, 3, 4, 5, 6, 7], regs=232)
            wg3 = sp.warpgroup("wg3", warps=range(8, 12), regs=40)
            r_mma = sp.role("mma", warps=[8], group=wg3)
            r_load = sp.role("load", warps=[9], group=wg3)
            r_store = sp.role("store", warps=[10], group=wg3)
            r_idle = sp.role("idle", warps=[11], group=wg3)

            with txl.if_(warp_cta == 8), txl.then_():
                txl.ptx[TMEM_ALLOC](txl.address_of(tmem_addr[0]), txl.uint32(N_COLS_TMEM))
                txl.cuda.warp_sync()
            with txl.if_(tvm_tirx.tirx.all(wg_id == 2, warp_id == 0)), txl.then_():
                allocated = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(allocated, tmem_addr.ptr_to([0]))
                txl.cuda.trap_when_assert_failed(allocated == txl.uint32(0))

            with wg3:
                with r_load:
                    it = txl.local_scalar("int32", init=0)
                    running = txl.local_scalar("int32", init=1)
                    kv_seq = txl.local_scalar("int32", init=0)
                    with txl.while_(running != 0):
                        slot = it & 1
                        grabbed = txl.local_scalar("int32", init=0)
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.atom.relaxed.gpu.global_.add.s32(
                                grabbed, sched.ptr_to([0]), txl.int32(1)
                            )
                        task = txl.local_scalar("int32", init=txl.uniform(grabbed))
                        with mk.task("load", it):
                            mk.take(meta_free, it - 2, at=(slot, ((it >> 1) + 1) & 1), owns=meta_slot(slot))
                            with txl.if_(task >= NUM_TASKS):
                                with txl.then_():
                                    with txl.if_(lane == 0), txl.then_():
                                        txl.ptx.st.shared.b32(
                                            union_meta.ptr_to([slot * 8]), txl.int32(-1)
                                        )
                                    mk.give(meta_ready, it, at=(slot,), owns=meta_slot(slot))
                                    txl.assign(running, 0)
                                with txl.else_():
                                    is_split = txl.local_scalar("int32", init=0)
                                    half = txl.local_scalar("int32", init=0)
                                    s_idx = txl.local_scalar("int32", init=0)
                                    item = txl.local_scalar("int32", init=task)
                                    if SPLIT:
                                        with txl.if_(task >= FULL_TASKS), txl.then_():
                                            txl.assign(is_split, 1)
                                            txl.assign(half, (task - FULL_TASKS) & 1)
                                            txl.assign(s_idx, (task - FULL_TASKS) >> 1)
                                            txl.assign(item, FULL_TASKS + s_idx)
                                    batch = item // HKV
                                    kv_head = item % HKV
                                    tok_base = batch * SEQLEN_Q
                                    kv_s = txl.local_scalar("int32")
                                    kv_e = txl.local_scalar("int32")
                                    q2k_rows = (kv_head * TOTAL_Q + tok_base) * TOPK
                                    inputs = (R(cu_k[batch : batch + 2]), R(q2k[q2k_rows : q2k_rows + TOK_PER_CTA * TOPK]))
                                    # Read-only inputs, kept to the end of the launch (as the TMA sources).
                                    mk.take(launcher, it, owns=inputs)
                                    txl.ptx.ld.global_.nc.b32(kv_s, cu_k.ptr_to([batch]))
                                    txl.ptx.ld.global_.nc.b32(kv_e, cu_k.ptr_to([batch + 1]))
                                    kv_len = kv_e - kv_s
                                    causal_off = kv_len - SEQLEN_Q
                                    union_token = iket_range("union-build")
                                    idxs = txl.alloc_local([8], "int32")
                                    idxs_i32 = txl.decl_tensor(
                                        (8,), "int32", data=idxs.data, scope="local"
                                    )
                                    idxs_u32 = idxs_i32.view("uint32")
                                    q2k_base = (kv_head * TOTAL_Q + tok_base + (lane >> 1)) * TOPK + (
                                        lane & 1
                                    ) * 8
                                    txl.ptx[LD_Q2K](
                                        *(idxs_u32[i] for i in range(8)), q2k.ptr_to([q2k_base])
                                    )
                                    my_mask = txl.local_scalar("uint32", init=txl.uint32(0))
                                    for s in range(8):
                                        bit = txl.Select(
                                            txl.And(idxs[s] >= 0, idxs[s] < MAX_BLOCKS),
                                            txl.shift_left(
                                                txl.uint32(1), txl.cast(txl.max(idxs[s], 0), "uint32")
                                            ),
                                            txl.uint32(0),
                                        )
                                        txl.assign(my_mask, txl.bitwise_or(my_mask, bit))
                                    other_half = txl.local_scalar("uint32")
                                    txl.ptx.shfl_sync.bfly.b32(
                                        other_half,
                                        my_mask,
                                        txl.uint32(1),
                                        txl.uint32(31),
                                        txl.uint32(0xFFFFFFFF),
                                    )
                                    txl.assign(my_mask, txl.bitwise_or(my_mask, other_half))
                                    token_selection_mask = txl.local_scalar("uint32", init=my_mask)
                                    with txl.if_((lane & 1) == 0), txl.then_():
                                        txl.ptx.st.shared.b32(
                                            token_masks.ptr_to([slot * TOK_PER_CTA + (lane >> 1)]),
                                            my_mask,
                                        )

                                    q_pos_min = causal_off
                                    q_pos_max = q_pos_min + (TOK_PER_CTA - 1)
                                    b_max = txl.max(q_pos_max, -1) // BLK_N
                                    b_min = txl.max(q_pos_min, 0) // BLK_N
                                    vis_mask = txl.local_scalar("uint32", init=txl.uint32(0xFFFFFFFF))
                                    with txl.if_(b_max < MAX_BLOCKS - 1), txl.then_():
                                        txl.assign(
                                            vis_mask,
                                            txl.shift_left(txl.uint32(1), txl.cast(b_max + 1, "uint32"))
                                            - txl.uint32(1),
                                        )
                                    with txl.if_(b_max < 0), txl.then_():
                                        txl.assign(vis_mask, txl.uint32(0))
                                    txl.assign(my_mask, vis_mask)
                                    lo_mask = txl.local_scalar("uint32", init=txl.uint32(0xFFFFFFFF))
                                    with txl.if_(b_min < MAX_BLOCKS), txl.then_():
                                        txl.assign(
                                            lo_mask,
                                            txl.shift_left(txl.uint32(1), txl.cast(b_min, "uint32"))
                                            - txl.uint32(1),
                                        )
                                    count = txl.local_scalar("uint32")
                                    txl.ptx.popc.b32(count, my_mask)
                                    n_masked = txl.local_scalar("uint32")
                                    txl.ptx.popc.b32(
                                        n_masked, txl.bitwise_and(my_mask, txl.bitwise_not(lo_mask))
                                    )
                                    with txl.if_(count == txl.uint32(0)), txl.then_():
                                        txl.assign(my_mask, txl.uint32(1))
                                        txl.assign(count, txl.uint32(1))
                                        txl.assign(n_masked, txl.uint32(1))

                                    cnt_h = txl.local_scalar("uint32", init=count)
                                    nm_h = txl.local_scalar("uint32", init=n_masked)
                                    lo_h = txl.local_scalar("int32", init=0)
                                    dummy = txl.local_scalar("int32", init=0)
                                    if SPLIT:
                                        with txl.if_(is_split != 0), txl.then_():
                                            nh = txl.local_scalar(
                                                "uint32", init=(count + txl.uint32(1)) >> txl.uint32(1)
                                            )
                                            with txl.if_(half == 0):
                                                with txl.then_():
                                                    txl.assign(cnt_h, nh)
                                                    txl.assign(nm_h, txl.min(n_masked, nh))
                                                with txl.else_():
                                                    with txl.if_(count >= txl.uint32(2)):
                                                        with txl.then_():
                                                            txl.assign(cnt_h, count - nh)
                                                            txl.assign(
                                                                nm_h,
                                                                txl.Select(
                                                                    n_masked > nh,
                                                                    n_masked - nh,
                                                                    txl.uint32(0),
                                                                ),
                                                            )
                                                            txl.assign(lo_h, txl.cast(nh, "int32"))
                                                        with txl.else_():
                                                            txl.assign(cnt_h, txl.uint32(1))
                                                            txl.assign(nm_h, txl.uint32(1))
                                                            txl.assign(dummy, 1)
                                        with txl.if_(dummy != 0), txl.then_():
                                            with txl.if_((lane & 1) == 0), txl.then_():
                                                txl.ptx.st.shared.b32(
                                                    token_masks.ptr_to(
                                                        [slot * TOK_PER_CTA + (lane >> 1)]
                                                    ),
                                                    txl.uint32(0),
                                                )
                                    blk_hi = txl.local_scalar("int32", init=b_max - lo_h)
                                    with txl.if_(dummy != 0), txl.then_():
                                        txl.assign(blk_hi, 0)
                                    with txl.if_(lane == 0), txl.then_():
                                        txl.ptx.st.shared.b32(
                                            union_meta.ptr_to([slot * 8]), txl.cast(cnt_h, "int32")
                                        )
                                        txl.ptx.st.shared.b32(
                                            union_meta.ptr_to([slot * 8 + 1]), txl.cast(nm_h, "int32")
                                        )
                                        # Encode the logical half as 1/2 (zero means unsplit).
                                        # The merge must not depend on which CTA reaches an
                                        # atomic counter first: swapping the FMA operands can
                                        # move the final BF16 output by one ULP.
                                        txl.ptx.st.shared.b32(
                                            union_meta.ptr_to([slot * 8 + 6]),
                                            txl.Select(is_split != 0, half + 1, 0),
                                        )
                                        txl.ptx.st.shared.b32(union_meta.ptr_to([slot * 8 + 7]), s_idx)
                                        txl.ptx.st.shared.b32(
                                            union_meta.ptr_to([slot * 8 + 2]), tok_base
                                        )
                                        txl.ptx.st.shared.b32(
                                            union_meta.ptr_to([slot * 8 + 3]), kv_head
                                        )
                                        txl.ptx.st.shared.b32(union_meta.ptr_to([slot * 8 + 4]), blk_hi)
                                        txl.ptx.st.shared.b32(
                                            union_meta.ptr_to([slot * 8 + 5]), causal_off
                                        )
                                    blk = txl.local_scalar(
                                        "uint32",
                                        init=txl.Select(
                                            txl.cast(lane, "uint32") < cnt_h,
                                            txl.cast(blk_hi - lane, "uint32"),
                                            txl.uint32(0),
                                        ),
                                    )
                                    selected_tokens = txl.local_scalar("uint32", init=txl.uint32(0))
                                    for tok in range(TOK_PER_CTA):
                                        tok_mask = txl.local_scalar("uint32")
                                        txl.ptx.shfl_sync.idx.b32(
                                            tok_mask,
                                            token_selection_mask,
                                            txl.uint32(2 * tok),
                                            txl.uint32(31),
                                            txl.uint32(0xFFFFFFFF),
                                        )
                                        selected_bit = txl.bitwise_and(
                                            txl.shift_right(tok_mask, blk), txl.uint32(1)
                                        )
                                        txl.assign(
                                            selected_tokens,
                                            txl.bitwise_or(
                                                selected_tokens,
                                                txl.shift_left(selected_bit, txl.uint32(tok)),
                                            ),
                                        )
                                    if SPLIT:
                                        with txl.if_(dummy != 0), txl.then_():
                                            txl.assign(selected_tokens, txl.uint32(0))
                                    disabled_tokens = txl.bitwise_and(
                                        txl.bitwise_not(selected_tokens), txl.uint32(0xFFFF)
                                    )

                                    for i_q in range(N_TILES):
                                        mk.take(q_empty, (it - 1) * N_TILES + i_q, at=(i_q, q_epoch.phase),
                                                owns=W(q_smem[i_q]))
                                    with txl.if_(txl.cast(lane, "uint32") < cnt_h), txl.then_():
                                        for i_q in range(N_TILES):
                                            for pair in range(4):
                                                tok_lo = i_q * TOK_PER_TILE + 2 * pair
                                                lo = txl.Select(
                                                    txl.bitwise_and(
                                                        disabled_tokens, txl.uint32(1 << tok_lo)
                                                    )
                                                    != txl.uint32(0),
                                                    txl.uint32(0x0000FFFF),
                                                    txl.uint32(0),
                                                )
                                                hi = txl.Select(
                                                    txl.bitwise_and(
                                                        disabled_tokens, txl.uint32(1 << (tok_lo + 1))
                                                    )
                                                    != txl.uint32(0),
                                                    txl.uint32(0xFFFF0000),
                                                    txl.uint32(0),
                                                )
                                                txl.ptx.st.shared.b32(
                                                    output_lane_masks.ptr_to([slot, lane, i_q, pair]),
                                                    txl.bitwise_or(lo, hi),
                                                )
                                    mk.give(meta_ready, it, at=(slot,), owns=meta_slot(slot))
                                    txl.cuda.iket.range_end(union_token[0])

                                    for i_q in range(N_TILES):
                                        tma_q_token = iket_range("issue-tma-q")
                                        with txl.if_(elected()), txl.then_():
                                            # The loader never observes the TMA's completion: it keeps
                                            # the read-only source, returned at the end of the launch.
                                            mk.take(launcher, it * N_TILES + i_q, owns=R(mk.permission.tensor_map(
                                                txl.address_of(q_map), (0, HEAD_DIM // 2), (kv_head * GQA, kv_head * GQA + GQA),
                                                (tok_base + i_q * TOK_PER_TILE, tok_base + (i_q + 1) * TOK_PER_TILE), (0, 2))))
                                            txl.ptx[TMA_G2S_4D](
                                                q_smem[i_q].ptr_to(0, 0),
                                                txl.address_of(q_map),
                                                txl.int32(0),
                                                txl.cast(kv_head * GQA, "int32"),
                                                txl.cast(tok_base + i_q * TOK_PER_TILE, "int32"),
                                                txl.int32(0),
                                                txl.cuda.cvta_generic_to_shared(
                                                    q_load.full.ptr_to([i_q])
                                                ),
                                            )
                                            mk.give(q_full, it * N_TILES + i_q, at=(i_q,), owns=W(q_smem[i_q]),
                                                    completion="target", tx=Q_TILE_BYTES)
                                        txl.cuda.iket.range_end(tma_q_token[0])
                                    q_epoch.advance()

                                    def load_kv(blk_, tensor_map, is_v):
                                        mk.take(kv_empty, kv_seq - KV_DEPTH, at=(kv_pipe.stage, kv_pipe.phase),
                                                owns=W(k_smem[kv_pipe.stage]))
                                        tma_kv_token = iket_range(
                                            "issue-tma-v" if is_v else "issue-tma-k"
                                        )
                                        with txl.if_(elected()), txl.then_():
                                            mk.take(launcher, kv_seq, owns=R(mk.permission.tensor_map(
                                                txl.address_of(tensor_map), (0, HEAD_DIM // 2),
                                                (kv_s + blk_ * BLK_N, kv_s + (blk_ + 1) * BLK_N), (kv_head * 2, kv_head * 2 + 2))))
                                            txl.ptx[TMA_G2S_3D](
                                                (v_smem if is_v else k_smem)[kv_pipe.stage].ptr_to(
                                                    0, 0
                                                ),
                                                txl.address_of(tensor_map),
                                                txl.int32(0),
                                                txl.cast(kv_s + blk_ * BLK_N, "int32"),
                                                txl.cast(kv_head * 2, "int32"),
                                                txl.cuda.cvta_generic_to_shared(
                                                    kv_load.full.ptr_to([kv_pipe.stage])
                                                ),
                                                txl.uint64(KV_CACHE_POLICY),
                                            )
                                            mk.give(kv_full, kv_seq, at=(kv_pipe.stage,), owns=W(k_smem[kv_pipe.stage]),
                                                    completion="target", tx=KV_TILE_BYTES)
                                        txl.cuda.iket.range_end(tma_kv_token[0])
                                        kv_pipe.advance()
                                        txl.assign(kv_seq, kv_seq + 1)

                                    blk_cur = txl.local_scalar("int32", init=blk_hi)
                                    load_kv(blk_cur, k_map, False)
                                    with txl.serial(txl.cast(cnt_h, "int32"), unroll=False) as _k:
                                        with txl.if_(_k + 1 < txl.cast(cnt_h, "int32")):
                                            with txl.then_():
                                                blk_nxt = txl.local_scalar("int32", init=blk_cur - 1)
                                                load_kv(blk_nxt, k_map, False)
                                                load_kv(blk_cur, v_map, True)
                                                txl.assign(blk_cur, blk_nxt)
                                            with txl.else_():
                                                load_kv(blk_cur, v_map, True)
                                    txl.assign(it, it + 1)

                with r_mma:
                    it_m = txl.local_scalar("int32", init=0)
                    gstep_m = txl.local_scalar("int32", init=0)
                    kv_seq_m = txl.local_scalar("int32", init=0)

                    tb_raw = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.u32(tb_raw, tmem_addr.ptr_to([0]))
                    tmem_base = txl.local_scalar("uint32", init=txl.uniform(tb_raw))

                    def load_output_lane_mask(slot_, list_idx, q_stage):
                        disabled = txl.alloc_local([4], "uint32")
                        for word in range(4):
                            txl.ptx.ld.shared.u32(
                                disabled[word],
                                output_lane_masks.ptr_to([slot_, list_idx, q_stage, word]),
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
                            mk.give(s_full, rnd * N_TILES + q_stage, at=(q_stage,), owns=tm(q_stage * MMA_N, MMA_N),
                                    completion="tcgen05")
                        txl.cuda.iket.range_end(qk_token[0])

                    def gemm_pv_part1(i_q, kv_stage, should_accumulate, disabled):
                        for ki in range(K_SPLIT // MMA_K):
                            with txl.if_(elected()), txl.then_():
                                txl.ptx[MMA_F16](
                                    tmem_base + txl.uint32((N_TILES + i_q) * MMA_N),
                                    tmem_base
                                    + txl.uint32(
                                        (1 - i_q) * MMA_N + MMA_N // 2 + ki * (MMA_K // 2)
                                    ),
                                    desc_at(v_desc, kv_stage * KV_STAGE16 + mnoff(ki)),
                                    txl.uint32(ID_PV),
                                    disabled[0],
                                    disabled[1],
                                    disabled[2],
                                    disabled[3],
                                    True if ki != 0 else txl.cast(should_accumulate, "bool"),
                                )

                    def gemm_pv_part2(i_q, kv_stage, disabled):
                        mk.take(p_tail, gstep_m * N_TILES + i_q, at=(i_q, tmem_epoch.phase),
                                owns=tm((1 - i_q) * MMA_N + MMA_N // 2 + K_SPLIT // 2, (BLK_N - K_SPLIT) // 2))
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
                            # O to its softmax warpgroup for the next block's rescale; on
                            # warpgroup 1's last block also the P region its PV read.
                            mk.give(pv_full, gstep_m * N_TILES + i_q, at=(i_q,), completion="tcgen05", owns=(
                                tm((N_TILES + i_q) * MMA_N, txl.Select(n + 1 < n_blocks_, MMA_N, 0)),
                                tm((1 - i_q) * MMA_N + MMA_N // 2,
                                   txl.Select(txl.And(i_q == 1, n + 2 == n_blocks_), MMA_N // 2, 0)),
                            ))
                        txl.cuda.iket.range_end(pv_token[0])

                    running_m = txl.local_scalar("int32", init=1)
                    with txl.while_(running_m != 0):
                        slot_m = it_m & 1
                        with mk.task("mma", it_m):
                            mk.take(meta_ready, it_m, at=(slot_m, (it_m >> 1) & 1), owns=(
                                R(union_meta[slot_m * 8 : slot_m * 8 + 1]),
                                R(output_lane_masks[slot_m : slot_m + 1, :, :, :]),
                            ))
                            n_blocks = ld_shared_i32(union_meta.ptr_to([slot_m * 8]))
                            with txl.if_(n_blocks < 0), txl.then_():
                                txl.assign(running_m, 0)
                            with txl.if_(n_blocks > 0), txl.then_():
                                # S0 and S1, kept between items (an item's last PVs may
                                # still read P in them: pipelined before the next QKs).
                                mk.take(launcher, it_m, owns=tm(0, N_TILES * MMA_N))
                                acc = txl.local_scalar("int32", init=0)
                                for i_q in range(N_TILES):
                                    mk.take(q_full, it_m * N_TILES + i_q, at=(i_q, q_epoch.phase), owns=W(q_smem[i_q]))
                                    if i_q == 0:
                                        mk.take(kv_full, kv_seq_m, at=(kv_pipe.stage, kv_pipe.phase),
                                                owns=W(k_smem[kv_pipe.stage]))
                                    first_disabled = txl.alloc_local([4], "uint32")
                                    for word in range(4):
                                        txl.assign(first_disabled[word], txl.uint32(0))
                                    gemm_qk(i_q, kv_pipe.stage, first_disabled, gstep_m)
                                    if i_q == N_TILES - 1:
                                        with txl.if_(elected()), txl.then_():
                                            mk.give(kv_empty, kv_seq_m, at=(kv_pipe.stage,), owns=W(k_smem[kv_pipe.stage]),
                                                    completion="tcgen05")
                                kv_pipe.advance()
                                txl.assign(kv_seq_m, kv_seq_m + 1)
                                with txl.if_(n_blocks == 1), txl.then_():
                                    for i_q in range(N_TILES):
                                        with txl.if_(elected()), txl.then_():
                                            mk.give(q_empty, it_m * N_TILES + i_q, at=(i_q,), owns=W(q_smem[i_q]),
                                                    completion="tcgen05")
                                with txl.serial(n_blocks, unroll=False) as n:
                                    has_next = n + 1 < n_blocks
                                    k_stage = txl.local_scalar("int32", init=kv_pipe.stage)
                                    k_phase = txl.local_scalar("int32", init=kv_pipe.phase)
                                    k_id = txl.local_scalar("int32", init=kv_seq_m)
                                    with txl.if_(has_next), txl.then_():
                                        kv_pipe.advance()
                                        txl.assign(kv_seq_m, kv_seq_m + 1)
                                    v_stage = txl.local_scalar("int32", init=kv_pipe.stage)
                                    v_phase = txl.local_scalar("int32", init=kv_pipe.phase)
                                    v_id = txl.local_scalar("int32", init=kv_seq_m)
                                    kv_pipe.advance()
                                    txl.assign(kv_seq_m, kv_seq_m + 1)
                                    for i_q in range(N_TILES):
                                        current_disabled = load_output_lane_mask(slot_m, n, i_q)
                                        with txl.if_(has_next), txl.then_():
                                            if i_q == 0:
                                                mk.take(kv_full, k_id, at=(k_stage, k_phase), owns=W(k_smem[k_stage]))
                                            # S lower half for the next QK (on tile 0's first block
                                            # the upper half too; later the P that PV read).
                                            mk.take(s_free, gstep_m * N_TILES + i_q, at=(i_q, gstep_m & 1), owns=tm(
                                                i_q * MMA_N, txl.Select(txl.And(i_q == 0, n == 0), MMA_N, MMA_N // 2)))
                                            txl.ptx.tcgen05.fence__after_thread_sync()
                                            next_disabled = load_output_lane_mask(slot_m, n + 1, i_q)
                                            gemm_qk(i_q, k_stage, next_disabled, gstep_m + 1)
                                            with txl.if_(n == n_blocks - 2), txl.then_():
                                                with txl.if_(elected()), txl.then_():
                                                    mk.give(q_empty, it_m * N_TILES + i_q, at=(i_q,), owns=W(q_smem[i_q]),
                                                            completion="tcgen05")
                                            if i_q == N_TILES - 1:
                                                with txl.if_(elected()), txl.then_():
                                                    mk.give(kv_empty, k_id, at=(k_stage,), owns=W(k_smem[k_stage]),
                                                            completion="tcgen05")
                                        if i_q == 0:
                                            mk.take(kv_full, v_id, at=(v_stage, v_phase), owns=W(k_smem[v_stage]))
                                        with txl.if_(n == 0), txl.then_():
                                            # One after_thread_sync, the next take's, serves both waits.
                                            mk.take(o_empty, (it_m - 1) * N_TILES + i_q, at=(i_q, (it_m + 1) & 1),
                                                    owns=tm((N_TILES + i_q) * MMA_N, MMA_N))
                                        # P's head; O back from the rescale after the first block; S
                                        # lower half on the last block.
                                        mk.take(p_head, gstep_m * N_TILES + i_q, at=(i_q, tmem_epoch.phase), owns=(
                                            tm((1 - i_q) * MMA_N + MMA_N // 2, K_SPLIT // 2),
                                            tm((N_TILES + i_q) * MMA_N, txl.Select(n == 0, 0, MMA_N)),
                                            tm(i_q * MMA_N, txl.Select(n + 1 == n_blocks, MMA_N // 2, 0)),
                                        ))
                                        txl.ptx.tcgen05.fence__after_thread_sync()
                                        gemm_pv(i_q, v_stage, acc, current_disabled, n, n_blocks)
                                        if i_q == N_TILES - 1:
                                            with txl.if_(elected()), txl.then_():
                                                mk.give(kv_empty, v_id, at=(v_stage,), owns=W(k_smem[v_stage]),
                                                        completion="tcgen05")
                                        with txl.if_(n == n_blocks - 1), txl.then_():
                                            with txl.if_(elected()), txl.then_():
                                                mk.give(o_full, it_m * N_TILES + i_q, at=(i_q,),
                                                        owns=tm((N_TILES + i_q) * MMA_N, MMA_N), completion="tcgen05")
                                    txl.assign(acc, 1)
                                    tmem_epoch.advance()
                                    txl.assign(gstep_m, gstep_m + 1)
                                # Change 1: the MMA warp's last read of the slot is done.
                                mk.give(meta_free, it_m, at=(slot_m,), owns=(
                                    R(union_meta[slot_m * 8 : slot_m * 8 + 1]),
                                    R(output_lane_masks[slot_m : slot_m + 1, :, :, :]),
                                ))
                                mk.give(launcher, it_m, owns=tm(0, N_TILES * MMA_N))
                                q_epoch.advance()
                        txl.assign(it_m, it_m + 1)

                with r_store:
                    pass

                with r_idle:
                    pass

            with r_softmax:
                it_x = txl.local_scalar("int32", init=0)
                gstep_x = txl.local_scalar("int32", init=0)
                with txl.if_(wg_id == 1), txl.then_():
                    with mk.task("xu_turn_first", warp_cta):
                        mk.give(xu_next, 0, at=(0,), owns=())
                tok_local = tid_in_wg // GQA
                head_local = tid_in_wg % GQA
                row_max = txl.local_scalar("float32")
                row_sum = txl.alloc_local([1], "float32")
                rows = (warp_id * 32, warp_id * 32 + 32)
                other = 1 - wg_id
                p_cols = other * MMA_N + MMA_N // 2  # this warpgroup's P, over the other S's upper half
                o_cols = (N_TILES + wg_id) * MMA_N
                sel_mask = txl.local_scalar("uint32")
                q_pos = txl.local_scalar("int32")

                def mask_r2p(s_chunk, col_limit, ncol):
                    CHUNK_SIZE = 32
                    for s_ in range(ceildiv(ncol, CHUNK_SIZE)):
                        k_keep = txl.max(col_limit - s_ * CHUNK_SIZE, 0)
                        mask_inv = txl.local_scalar("uint32")
                        txl.assign(
                            mask_inv,
                            shl_u32_clamp(txl.uint32(0xFFFFFFFF), txl.cast(k_keep, "uint32")),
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

                def apply_causal_mask(s_chunk, blk_):
                    col_limit_right = q_pos - blk_ * BLK_N + 1
                    mask_r2p(s_chunk, col_limit_right, BLK_N)

                def rescale_o_rows(scale):
                    RESCALE_TILE = 16
                    o_row = txl.alloc_local([RESCALE_TILE], "float32")
                    for d_tile in range(HEAD_DIM // RESCALE_TILE):
                        d_start = d_tile * RESCALE_TILE
                        addr = tmem((N_TILES + wg_id) * MMA_N + d_start)
                        tmem_load(o_row, 0, addr, RESCALE_TILE)
                        for i in range(RESCALE_TILE // 2):
                            mul_f32x2(o_row, 2 * i, scale)
                        tmem_store(o_row, 0, addr)
                    txl.ptx.tcgen05.wait__st.sync.aligned()

                def softmax_step(blk_, other_par, n, other_round, apply_mask=False, is_first=False):
                    last = n + 1 == n_blocks_s
                    # Warpgroup 1's P on its last block (of several) goes over S0's upper
                    # half as the MMA warp returns it after its PV, not as warpgroup 0 frees it.
                    last_p_reuse = txl.And(wg_id == 1, txl.And(n_blocks_s > 1, last))
                    s_chunk = txl.alloc_local([BLK_N], "float32")
                    p_chunk = txl.alloc_local([BLK_N // 2], "uint32")
                    selected = txl.local_scalar(
                        "int32",
                        init=txl.cast(
                            txl.bitwise_and(
                                txl.shift_right(sel_mask, txl.cast(blk_, "uint32")), txl.uint32(1)
                            ),
                            "int32",
                        ),
                    )

                    any_sel = txl.local_scalar("uint32", init=txl.uint32(1))
                    if not is_first:
                        txl.ptx.vote_sync.any.pred(
                            any_sel, txl.ptx.pred(selected), txl.uint32(0xFFFFFFFF)
                        )
                    mk.take(s_full, gstep_x * N_TILES + wg_id, at=(wg_id, score_epoch.phase),
                            owns=tm(wg_id * MMA_N, MMA_N, rows))
                    txl.ptx.tcgen05.fence__after_thread_sync()

                    def give_scores():
                        # Lower half to the MMA warp (before the item's last block),
                        # upper half to the MMA warp or the other warpgroup's P.
                        mk.give(s_free, gstep_x * N_TILES + wg_id, at=(wg_id,), owns=(
                            tm(wg_id * MMA_N, txl.Select(last, 0, MMA_N // 2), rows),
                            tm(wg_id * MMA_N + MMA_N // 2, MMA_N // 2, rows),
                        ))

                    def take_p_region(o_width):
                        mk.take(pv_full, (gstep_x - 1) * N_TILES + wg_id, at=(wg_id, (gstep_x + 1) & 1), owns=(
                            tm(o_cols, o_width, rows),
                            tm(p_cols, txl.Select(last_p_reuse, MMA_N // 2, 0), rows),
                        ))
                        mk.take(s_free, other_round * N_TILES + other, at=(other, other_par),
                                owns=tm(p_cols, txl.Select(last_p_reuse, 0, MMA_N // 2), rows))
                        txl.ptx.tcgen05.fence__after_thread_sync()

                    def give_p_head():
                        mk.give(p_head, gstep_x * N_TILES + wg_id, at=(wg_id,), owns=(
                            tm(p_cols, K_SPLIT // 2, rows),
                            tm(o_cols, 0 if is_first else MMA_N, rows),
                            tm(wg_id * MMA_N, txl.Select(last, MMA_N // 2, 0), rows),
                        ))

                    def give_p_tail():
                        mk.give(p_tail, gstep_x * N_TILES + wg_id, at=(wg_id,),
                                owns=tm(p_cols + K_SPLIT // 2, (BLK_N - K_SPLIT) // 2, rows))

                    def active_body():
                        softmax_max_token = iket_range("softmax-max", leader_only=True)
                        tile_max = txl.alloc_local([1], "float32")
                        for chunk_idx in range(BLK_N // 32):
                            tmem_load(
                                s_chunk, chunk_idx * 32, tmem(wg_id * MMA_N + chunk_idx * 32), 32
                            )
                        if apply_mask:
                            apply_causal_mask(s_chunk, blk_)
                        row_max_old = txl.local_scalar("float32")
                        if is_first:
                            reduce_max_128(tile_max, s_chunk)
                            txl.assign(
                                tile_max[0],
                                txl.Select(selected != 0, tile_max[0], txl.float32(NEG_INF)),
                            )
                        else:
                            txl.assign(row_max_old, row_max)
                            txl.assign(tile_max[0], row_max_old)
                            reduce_max_128(tile_max, s_chunk, accum=True)
                            txl.assign(
                                tile_max[0], txl.Select(selected != 0, tile_max[0], row_max_old)
                            )
                        # Change 2/3: the score loads complete, then the release fence.
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        give_scores()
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
                                any_needs_rescale,
                                txl.ptx.pred(should_rescale),
                                txl.uint32(0xFFFFFFFF),
                            )
                            with txl.if_(any_needs_rescale != 0), txl.then_():
                                rescale_token = iket_range("rescale", leader_only=True)
                                mk.take(pv_full, (gstep_x - 1) * N_TILES + wg_id, at=(wg_id, (gstep_x + 1) & 1),
                                        owns=tm(o_cols, MMA_N, rows))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                rescale_o_rows(acc_scale)
                                txl.cuda.iket.range_end(rescale_token[0])
                        turn_token = iket_range("xu-turn-wait", leader_only=True)
                        mk.take(xu_next, 2 * gstep_x + wg_id, at=(wg_id, gstep_x & 1), owns=())
                        txl.cuda.iket.range_end(turn_token[0])
                        softmax_exp2_token = iket_range("softmax-exp2", leader_only=True)
                        bias = txl.local_scalar("float32")
                        txl.assign(
                            bias,
                            txl.Select(
                                selected != 0,
                                txl.float32(0.0) - row_max_scaled,
                                txl.float32(NEG_INF),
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
                        mk.give(xu_next, 2 * (gstep_x + wg_id) + 1 - wg_id, at=(1 - wg_id,), owns=())
                        txl.cuda.warp_sync()
                        for frag_idx in range(4):
                            for i in range(BLK_N // 4 // 2):
                                idx = frag_idx * BLK_N // 4 + 2 * i
                                txl.ptx.mov.b64(pair_tmp, s_chunk[idx], s_chunk[idx + 1])
                                acc_k = sum_acc[(frag_idx * (BLK_N // 8) + i) % N_SUM_ACC]
                                txl.ptx.add.rn.ftz.f32x2(acc_k, acc_k, pair_tmp)
                                cast_f32x2_bf16x2(p_chunk, s_chunk, idx)
                            if frag_idx == P_SPLIT_Q - 1:
                                take_p_region(
                                    0 if is_first else txl.Select(any_needs_rescale != 0, 0, MMA_N)
                                )
                                for i in range(P_SPLIT_Q):
                                    tmem_store(
                                        p_chunk,
                                        i * BLK_N // 4 // 2,
                                        tmem(
                                            ((1 - wg_id) * 2 * MMA_N + MMA_N + i * BLK_N // 4) // 2
                                        ),
                                    )
                            if frag_idx == P_SPLIT_Q:
                                txl.ptx.tcgen05.wait__st.sync.aligned()
                                txl.ptx.tcgen05.fence__before_thread_sync()  # change 3
                                give_p_head()
                        txl.cuda.iket.range_end(softmax_exp2_token[0])
                        softmax_tmem_st_token = iket_range("softmax-tmem-st", leader_only=True)
                        for i in range(4 - P_SPLIT_Q):
                            tmem_store(
                                p_chunk,
                                (P_SPLIT_Q + i) * BLK_N // 4 // 2,
                                tmem(
                                    ((1 - wg_id) * 2 * MMA_N + MMA_N + (P_SPLIT_Q + i) * BLK_N // 4)
                                    // 2
                                ),
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()  # change 3
                        give_p_tail()
                        txl.cuda.iket.range_end(softmax_tmem_st_token[0])
                        softmax_sum_token = iket_range("softmax-sum", leader_only=True)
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

                    def idle_body():
                        give_scores()
                        mk.take(xu_next, 2 * gstep_x + wg_id, at=(wg_id, gstep_x & 1), owns=())
                        txl.cuda.warp_sync()
                        mk.give(xu_next, 2 * (gstep_x + wg_id) + 1 - wg_id, at=(1 - wg_id,), owns=())
                        txl.cuda.warp_sync()
                        take_p_region(MMA_N)
                        give_p_head()
                        give_p_tail()

                    if is_first:
                        active_body()
                    else:
                        with txl.if_(any_sel != 0):
                            with txl.then_():
                                active_body()
                            with txl.else_():
                                idle_body()
                    score_epoch.advance()
                    txl.assign(gstep_x, gstep_x + 1)

                running_x = txl.local_scalar("int32", init=1)
                with txl.while_(running_x != 0):
                    slot_x = it_x & 1
                    reads = (
                        R(union_meta[slot_x * 8 : slot_x * 8 + 8]),
                        R(token_masks[slot_x * TOK_PER_CTA + wg_id * TOK_PER_TILE :
                                      slot_x * TOK_PER_CTA + (wg_id + 1) * TOK_PER_TILE]),
                    )
                    sm_task = [mk.task("softmax", (it_x, warp_cta))]
                    sm_task[0].__enter__()
                    mk.take(meta_ready, it_x, at=(slot_x, (it_x >> 1) & 1), owns=reads)
                    n_blocks_s = ld_shared_i32(union_meta.ptr_to([slot_x * 8]))
                    with txl.if_(n_blocks_s < 0), txl.then_():
                        txl.assign(running_x, 0)
                    # The Task leaves and re-enters at the item's branch, so that the split merge can leave it
                    # inside the branch (Task scopes nest in the branches).
                    sm_task[0].__exit__(None, None, None)
                    with txl.if_(n_blocks_s > 0), txl.then_():
                        sm_task[0] = mk.task("softmax", (it_x, warp_cta))
                        sm_task[0].__enter__()
                        n_masked_s = ld_shared_i32(union_meta.ptr_to([slot_x * 8 + 1]))
                        causal_off_x = ld_shared_i32(union_meta.ptr_to([slot_x * 8 + 5]))

                        txl.assign(q_pos, causal_off_x + wg_id * TOK_PER_TILE + tok_local)
                        mask_lane = txl.local_scalar("uint32", init=txl.uint32(0))
                        with txl.if_(head_local == 0), txl.then_():
                            txl.ptx.ld.shared.b32(
                                mask_lane,
                                token_masks.ptr_to(
                                    [slot_x * TOK_PER_CTA + wg_id * TOK_PER_TILE + tok_local]
                                ),
                            )
                        txl.ptx.shfl_sync.idx.b32(
                            sel_mask,
                            mask_lane,
                            txl.bitwise_and(txl.cast(lane, "uint32"), txl.uint32(0xFFFFFFF0)),
                            txl.uint32(31),
                            txl.uint32(0xFFFFFFFF),
                        )
                        blk_hi_x = ld_shared_i32(union_meta.ptr_to([slot_x * 8 + 4]))

                        def other_parity(n):
                            if_wg0 = gstep_x & 1
                            nxt = txl.Select(n + 1 < n_blocks_s, (gstep_x + 1) & 1, gstep_x & 1)
                            return txl.Select(wg_id == 0, if_wg0, nxt)

                        def other_round(n):
                            nxt = txl.Select(n + 1 < n_blocks_s, gstep_x + 1, gstep_x)
                            return txl.Select(wg_id == 0, gstep_x, nxt)

                        blk0 = blk_hi_x
                        softmax_step(
                            blk0, other_parity(txl.int32(0)), txl.int32(0), other_round(txl.int32(0)),
                            apply_mask=True, is_first=True,
                        )
                        n_masked_rest = txl.max(n_masked_s - 1, 0)
                        with txl.serial(n_masked_rest, unroll=False) as i:
                            blk_m = blk_hi_x - 1 - i
                            softmax_step(blk_m, other_parity(1 + i), 1 + i, other_round(1 + i), apply_mask=True)
                        start_plain = txl.max(n_masked_s, 1)
                        with txl.serial(n_blocks_s - start_plain, unroll=False) as i:
                            blk_p = blk_hi_x - start_plain - i
                            softmax_step(
                                blk_p, other_parity(start_plain + i), start_plain + i, other_round(start_plain + i),
                                apply_mask=False,
                            )

                        split_x = ld_shared_i32(union_meta.ptr_to([slot_x * 8 + 6]))
                        s_x = ld_shared_i32(union_meta.ptr_to([slot_x * 8 + 7]))
                        tok_base_x = ld_shared_i32(union_meta.ptr_to([slot_x * 8 + 2]))
                        kv_head_x = ld_shared_i32(union_meta.ptr_to([slot_x * 8 + 3]))
                        mk.give(meta_free, it_x, at=(slot_x,), owns=reads)

                        epi_wait_token = iket_range("epi-wait-o", leader_only=True)
                        mk.take(o_full, it_x * N_TILES + wg_id, at=(wg_id, it_x & 1), owns=tm(o_cols, MMA_N, rows))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        txl.cuda.iket.range_end(epi_wait_token[0])
                        epi_token = iket_range("epi-store", leader_only=True)
                        EPI_LD = 32
                        o_row_f32 = txl.alloc_local([HEAD_DIM], "float32")
                        for d_tile in range(HEAD_DIM // EPI_LD):
                            tmem_load(
                                o_row_f32,
                                d_tile * EPI_LD,
                                tmem((N_TILES + wg_id) * MMA_N + d_tile * EPI_LD),
                                EPI_LD,
                            )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()  # change 3
                        mk.give(o_empty, it_x * N_TILES + wg_id, at=(wg_id,), owns=tm(o_cols, MMA_N, rows))
                        l_row = txl.local_scalar("float32", init=row_sum[0])
                        do_stage = txl.local_scalar("int32", init=1)
                        if SPLIT:
                            # The split merge leaves the softmax Task: its relay is a rendezvous of the warpgroup's four
                            # softmax warps, cut into the merge Tasks before and after it (`merge`, `merge_after`, records/msa_decode_multishape/plan.md).
                            sm_task[0].__exit__(None, None, None)
                            with txl.if_(split_x != 0), txl.then_():
                                ctl_base = (s_x * 2 + wg_id) * 2
                                order = split_x - 1
                                ml_base = ((s_x * 2 + wg_id) * 2) * BLK_M

                                o_base = (s_x * 2 + wg_id) * BLK_M * HEAD_DIM + tid_in_wg * 4
                                merge_slot = s_x * 2 + wg_id
                                with txl.if_(order == 0):
                                    with txl.then_():
                                        with mk.task("merge", (it_x, warp_cta)):
                                            mk.take(launcher, merge_slot, owns=merge_piece(W, merge_slot, tid_in_wg))
                                            txl.ptx.st.global_.f32(
                                                mrg_ml.ptr_to([ml_base + tid_in_wg]), row_max
                                            )
                                            txl.ptx.st.global_.f32(
                                                mrg_ml.ptr_to([ml_base + BLK_M + tid_in_wg]), row_sum[0]
                                            )
                                            for i in range(HEAD_DIM // 4):
                                                txl.ptx.st.global_.v4.f32(
                                                    mrg_o.ptr_to([o_base + i * (BLK_M * 4)]),
                                                    o_row_f32[4 * i],
                                                    o_row_f32[4 * i + 1],
                                                    o_row_f32[4 * i + 2],
                                                    o_row_f32[4 * i + 3],
                                                )
                                            # The warpgroup's partial reaches thread 0 at the existing join, which
                                            # ends the Task (a give and its take belong to different occurrences).
                                            mk.give(relay, merge_slot, at=(1 + wg_id,), owns=merge_piece(W, merge_slot, tid_in_wg))
                                        with mk.task("merge_after", (it_x, warp_cta)):
                                            mk.take(relay, merge_slot, at=(1 + wg_id,),
                                                    owns=merge_whole(W, merge_slot, txl.Select(tid_in_wg == 0, 1, 0)))
                                            with txl.if_(tid_in_wg == 0), txl.then_():
                                                # Change 4: a release increment (was fence + relaxed store).
                                                mk.give(merge, merge_slot, at=(ctl_base + 1, 1), owns=merge_whole(W, merge_slot))
                                        txl.assign(do_stage, 0)
                                    with txl.else_():
                                        with mk.task("merge", (it_x, warp_cta)):
                                            # Change 4: thread 0 acquires the partial and relays it at a
                                            # warpgroup join; the flag is reset after that join.
                                            with txl.if_(tid_in_wg == 0), txl.then_():
                                                mk.take(merge, merge_slot, at=(ctl_base + 1, 1), owns=merge_whole(R, merge_slot))
                                            mk.give(relay, merge_slot, at=(1 + wg_id,),
                                                    owns=merge_whole(R, merge_slot, txl.Select(tid_in_wg == 0, 1, 0)))
                                        with mk.task("merge_after", (it_x, warp_cta)):
                                            mk.take(relay, merge_slot, at=(1 + wg_id,), owns=merge_piece(R, merge_slot, tid_in_wg))
                                            with txl.if_(tid_in_wg == 0), txl.then_():
                                                mk.init(merge, at=ctl_base + 1)
                                            m_b = txl.local_scalar("float32")
                                            l_b = txl.local_scalar("float32")
                                            txl.ptx.ld.relaxed.gpu.global_.f32(
                                                m_b, mrg_ml.ptr_to([ml_base + tid_in_wg])
                                            )
                                            txl.ptx.ld.relaxed.gpu.global_.f32(
                                                l_b, mrg_ml.ptr_to([ml_base + BLK_M + tid_in_wg])
                                            )
                                            m_ab = txl.local_scalar(
                                                "float32", init=txl.max(row_max, m_b)
                                            )
                                            m_safe = txl.local_scalar(
                                                "float32",
                                                init=txl.if_then_else(
                                                    m_ab == txl.float32(NEG_INF), txl.float32(0.0), m_ab
                                                ),
                                            )
                                            a_a = txl.local_scalar("float32")
                                            a_b = txl.local_scalar("float32")
                                            txl.ptx.ex2.approx.ftz.f32(
                                                a_a, (row_max - m_safe) * scale_log2
                                            )
                                            txl.ptx.ex2.approx.ftz.f32(a_b, (m_b - m_safe) * scale_log2)
                                            txl.assign(l_row, row_sum[0] * a_a + l_b * a_b)
                                            MRG_CHUNK = 32
                                            for c in range(HEAD_DIM // MRG_CHUNK):
                                                ob = txl.alloc_local([MRG_CHUNK], "float32")
                                                for i in range(MRG_CHUNK // 4):
                                                    txl.ptx.ld.relaxed.gpu.global_.v4.f32(
                                                        ob[4 * i],
                                                        ob[4 * i + 1],
                                                        ob[4 * i + 2],
                                                        ob[4 * i + 3],
                                                        mrg_o.ptr_to(
                                                            [
                                                                o_base
                                                                + (c * (MRG_CHUNK // 4) + i)
                                                                * (BLK_M * 4)
                                                            ]
                                                        ),
                                                    )
                                                for i in range(MRG_CHUNK):
                                                    txl.assign(
                                                        o_row_f32[c * MRG_CHUNK + i],
                                                        o_row_f32[c * MRG_CHUNK + i] * a_a
                                                        + ob[i] * a_b,
                                                    )
                            sm_task[0] = mk.task("softmax", (it_x, warp_cta))
                            sm_task[0].__enter__()
                        with txl.if_(do_stage != 0), txl.then_():
                            acc_O_row_is_zero_or_nan = tvm_tirx.tirx.any(
                                l_row == txl.float32(0.0), l_row != l_row
                            )
                            norm_scale = txl.local_scalar("float32")
                            txl.ptx.rcp.approx.ftz.f32(
                                norm_scale,
                                txl.Select(acc_O_row_is_zero_or_nan, txl.float32(1.0), l_row),
                            )

                            row_elem = (
                                (tok_base_x + wg_id * TOK_PER_TILE + tok_local) * (HKV * GQA)
                                + kv_head_x * GQA
                                + head_local
                            ) * HEAD_DIM
                            # Each output row is written once per launch: kept to its end.
                            mk.take(launcher, it_x, owns=W(out[row_elem : row_elem + HEAD_DIM]))
                            for d_tile in range(HEAD_DIM // EPI_LD):
                                d_start = d_tile * EPI_LD
                                o_tile_bf16 = txl.alloc_local([EPI_LD // 2], "uint32")
                                for i in range(EPI_LD // 2):
                                    mul_f32x2(o_row_f32, d_start + 2 * i, norm_scale)
                                for i in range(EPI_LD // 2):
                                    txl.ptx.cvt.rn.bf16x2.f32(
                                        o_tile_bf16[i],
                                        o_row_f32[d_start + 2 * i + 1],
                                        o_row_f32[d_start + 2 * i],
                                    )
                                for i in range(EPI_LD // 16):
                                    w0 = i * 8
                                    txl.ptx[ST_OUTPUT](
                                        out.ptr_to([row_elem + d_start + i * 16]),
                                        *(o_tile_bf16[w0 + j] for j in range(8)),
                                    )
                        txl.cuda.iket.range_end(epi_token[0])
                        txl.assign(it_x, it_x + 1)
                        sm_task[0].__exit__(None, None, None)

            txl.cuda.cta_sync()
            with txl.if_(txl.thread_id() == 0), txl.then_():
                done = txl.local_scalar("int32")
                txl.ptx.atom.acq_rel.gpu.global_.add.s32(done, sched.ptr_to([1]), txl.int32(1))
                with txl.if_(done == NUM_CTAS - 1), txl.then_():
                    txl.ptx.st.relaxed.gpu.global_.b32(sched.ptr_to([0]), txl.int32(0))
                    txl.ptx.st.relaxed.gpu.global_.b32(sched.ptr_to([1]), txl.int32(0))
            with txl.if_(tvm_tirx.tirx.all(wg_id == 0, warp_id == 0)), txl.then_():
                dealloc = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(dealloc, tmem_addr.ptr_to([0]))
                txl.ptx[TMEM_RELINQUISH]()
                txl.ptx[TMEM_DEALLOC](dealloc, txl.uint32(N_COLS_TMEM))

        return msa_decode_qmajor_union

    return make_kernel


make_kernel_q16_twotile = _build_q16_twotile_factory()


def setup_q16_twotile(data, B, seqlen_q, *, backend_config=None):
    backend_config = resolve_backend_config(backend_config)
    cache_config = backend_config_key(backend_config)
    q = data["q"]
    k = data["k"]
    v = data["v"]
    q2k = data["q2k_indices"]
    cu_k = data["cu_seqlens_k"]
    out = data["output"]
    B = int(B)
    T = int(seqlen_q)
    total_q, hq, d = q.shape
    total_k, hkv, dk = k.shape
    topk = int(q2k.shape[-1])
    assert B == 128 and T == 16
    assert total_q == B * T and total_k == B * 4096
    assert hq == 64 and hkv == 4 and d == HEAD_DIM and dk == HEAD_DIM
    assert topk == 16
    assert q.dtype == torch.bfloat16
    assert k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
    assert cu_k is not None
    assert data["page_table"] is None and data["seqused_k"] is None
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert q2k.is_contiguous() and cu_k.is_contiguous() and out.is_contiguous()

    device = q.device
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    key = ("q16_twotile", B, T, hq, hkv, topk, int(num_sms))
    ex = _EXEC_CACHE.get((cache_config, key))
    if ex is None:
        backend_config = resolve_backend_config(
            backend_config,
            defaults={
                "cuda": {
                    "ptxas": [
                        "-v",
                        "--warn-on-local-memory-usage",
                        "--register-usage-level=" + str(6),
                    ]
                }
            },
        )
        kernel = _build_q16_twotile_factory(backend_config=backend_config)(
            B, T, hq, hkv, topk, int(num_sms)
        )
        target = cuda_target(backend_config=backend_config)
        ex = tvm_tirx.tirx.compile(kernel.mod, target=target, pipeline="tirx")
        _EXEC_CACHE[(cache_config, key)] = ex

    scale_log2 = float(data["softmax_scale"]) * LOG2E
    q_map = _encode(
        q,
        "bfloat16",
        (HEAD_DIM // 2, hq, total_q, 2),
        (HEAD_DIM * 2, hq * HEAD_DIM * 2, (HEAD_DIM // 2) * 2),
        (HEAD_DIM // 2, 16, 8, 2),
    )
    kv_dims = (HEAD_DIM // 2, total_k, hkv * 2)
    kv_strides = (hkv * HEAD_DIM * 2, (HEAD_DIM // 2) * 2)
    kv_box = (HEAD_DIM // 2, BLK, 2)
    k_map = _encode(k, "bfloat16", kv_dims, kv_strides, kv_box, l2_promotion=3)
    v_map = _encode(v, "bfloat16", kv_dims, kv_strides, kv_box, l2_promotion=3)

    sched = torch.zeros(2, dtype=torch.int32, device=device)
    num_items = B * hkv
    num_ctas = min(int(num_sms), num_items)
    r_split = num_items - (num_items // num_ctas) * num_ctas
    n_slots = max(r_split, 1) * 2
    mrg_o = torch.zeros(n_slots * 128 * HEAD_DIM, dtype=torch.float32, device=device)
    mrg_ml = torch.zeros(n_slots * 2 * 128, dtype=torch.float32, device=device)
    mrg_ctl = torch.zeros(n_slots * 2, dtype=torch.int32, device=device)
    q2k_flat = q2k.view(-1)
    out_flat = out.view(-1)
    args = (
        q_map.ptr,
        k_map.ptr,
        v_map.ptr,
        out_flat,
        q2k_flat,
        cu_k,
        sched,
        mrg_o,
        mrg_ml,
        mrg_ctl,
        scale_log2,
    )
    keep = (
        q,
        k,
        v,
        q2k,
        q2k_flat,
        cu_k,
        out,
        out_flat,
        sched,
        mrg_o,
        mrg_ml,
        mrg_ctl,
        q_map,
        k_map,
        v_map,
    )

    def run():
        ex(*args)

    run._keep = keep
    run._cfg = {"family": "q16-two-tile-native-ex2", "num_ctas": num_ctas}
    run()
    torch.cuda.synchronize(device)
    return run


def get_kernel(batch, hkv, num_ctas, *, backend_config=None):
    """The q16 two-tile PrimFunc for `batch` requests of 16 tokens, `hkv` KV heads and `num_ctas` CTAs."""
    factory = make_kernel_q16_twotile if backend_config is None else _build_q16_twotile_factory(
        backend_config=backend_config)
    return factory(batch, 16, 16 * hkv, hkv, 16, num_ctas).func
