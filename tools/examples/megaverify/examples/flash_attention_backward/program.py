# This file is a TIRx port of code from flash-attention
# (https://github.com/Dao-AILab/flash-attention @ d7e4dba3),
# Copyright (c) 2025, Ted Zadouri, Markus Hoehnerbach, Jay Shah, Tri Dao.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""SM100 two-CTA FlashAttention backward (preprocess, core, output cast) decomposed into tasks; see records/flash_attention_backward/plan.md."""

import math

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config
from tvm_tirx.backend.cuda.cpp.descriptors import encode_smem_descriptor_base_uint64

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashattention.flash_attention_backward import (
    CAST_BLOCK,
    CAST_GROUP_WIDTH,
    CAST_GROUPS_PER_THREAD,
    LOG2_E,
    PRE_BLOCK,
    PRE_ROWS_PER_BLOCK,
    PRE_THREADS_PER_ROW,
)

R, W, ADD = mk.permission.R, mk.permission.W, mk.permission.ADD

# ---------------------------------------------------------------------------
# preprocess: dPsum + LSE-log2 + dQ clear
# ---------------------------------------------------------------------------


def build_preprocess(B, S, H, D, *, backend_config=None):
    """dPsum/LSE-log2 and the dQ accumulation clear, in one pass.

    Sixteen lanes own one row, reduce with width-16 shuffles, and clear the
    matching dQ slice.
    """
    if S % PRE_ROWS_PER_BLOCK:
        raise ValueError("the SM100 backward preprocess requires seq_len divisible by 128")
    elems_per_thread = D // PRE_THREADS_PER_ROW
    rows_per_wave = PRE_BLOCK // PRE_THREADS_PER_ROW
    row_iters = PRE_ROWS_PER_BLOCK // rows_per_wave
    nblk = S // PRE_ROWS_PER_BLOCK
    thor = resolve_backend_config(backend_config)["cuda"]["arch"] == "sm_110a"

    @txl.kernel()
    def preprocess_kernel(
        dO_g: txl.Tensor((txl.int64(),), "float16"),
        O_g: txl.Tensor((txl.int64(),), "float16"),
        LSE_g: txl.Tensor((txl.int64(),), "float32"),
        dpsum_g: txl.Tensor((txl.int64(),), "float32"),
        LSE_log2_g: txl.Tensor((txl.int64(),), "float32"),
        dQ_accum_g: txl.Tensor((txl.int64(),), "float32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(nblk, H, B), block=PRE_BLOCK // 32 * 32),
            backend_config=resolve_backend_config(backend_config),
        )

        bx, by, bz = txl.cta_id()
        # One task per CTA (128 rows of one head): its lanes' shuffles stay inside it.
        launcher = mk.link()
        item = (bz * H + by) * nblk + bx
        task = mk.task("row_statistics", item)
        task.__enter__()
        rows = (bz * H + by) * S + bx * PRE_ROWS_PER_BLOCK

        def row_of(tensor, r):
            """Row ``r`` of the CTA's 128 rows of a (B, S, H, D) tensor."""
            at = ((bz * S + bx * PRE_ROWS_PER_BLOCK + r) * H + by) * D
            return R(tensor[at : at + D])

        mk.take(launcher, item, owns=(
            mk.permission.each(PRE_ROWS_PER_BLOCK, lambda r: (row_of(dO_g, r), row_of(O_g, r))),
            R(LSE_g[rows : rows + PRE_ROWS_PER_BLOCK]), W(dpsum_g[rows : rows + PRE_ROWS_PER_BLOCK]),
            W(LSE_log2_g[rows : rows + PRE_ROWS_PER_BLOCK]),
            W(dQ_accum_g[rows * D : (rows + PRE_ROWS_PER_BLOCK) * D]),
        ))

        tx = txl.thread_id()
        col_in_row = tx % PRE_THREADS_PER_ROW
        row_in_wave = tx // PRE_THREADS_PER_ROW
        d_start = col_in_row * elems_per_thread

        def dot_f16x8(dst, lhs, rhs):
            """Accumulate eight f16 products in f32."""
            lhs_words = txl.alloc_local([4], "uint32")
            rhs_words = txl.alloc_local([4], "uint32")
            lhs_halves = txl.alloc_local([2], "uint16")
            rhs_halves = txl.alloc_local([2], "uint16")
            if not thor:
                lhs_value = txl.alloc_local([2], "float32")
                rhs_value = txl.alloc_local([2], "float32")
            txl.ptx.ld.global_.nc.v4.b32(
                lhs_words[0], lhs_words[1], lhs_words[2], lhs_words[3], lhs
            )
            txl.ptx.ld.global_.nc.v4.b32(
                rhs_words[0], rhs_words[1], rhs_words[2], rhs_words[3], rhs
            )
            txl.assign(dst[0], txl.float32(0))
            for pair in range(4):
                txl.ptx.mov.b32(lhs_halves[0], lhs_halves[1], lhs_words[pair])
                if not thor:
                    for element in range(2):
                        txl.ptx.cvt.f32.f16(lhs_value[element], lhs_halves[element])
                txl.ptx.mov.b32(rhs_halves[0], rhs_halves[1], rhs_words[pair])
                if thor:
                    for element in range(2):
                        txl.ptx.fma.rn.f32.f16(
                            dst[0], lhs_halves[element], rhs_halves[element], dst[0]
                        )
                else:
                    for element in range(2):
                        txl.ptx.cvt.f32.f16(rhs_value[element], rhs_halves[element])
                    for element in range(2):
                        txl.ptx.fma.rn.ftz.f32(
                            dst[0], lhs_value[element], rhs_value[element], dst[0]
                        )

        # Overlap the independent LSE load with the O/dO dot products.
        lse_for_log2 = txl.local_scalar("float32", init=txl.float32(0))
        with txl.if_(tx < PRE_ROWS_PER_BLOCK), txl.then_():
            txl.ptx.ld.global_.f32(
                lse_for_log2, LSE_g.ptr_to([(bz * H + by) * S + bx * PRE_ROWS_PER_BLOCK + tx])
            )

        acc = txl.alloc_local([1], "float32")
        for row_iter in range(row_iters):
            s = bx * PRE_ROWS_PER_BLOCK + row_iter * rows_per_wave + row_in_wave
            row_base = ((bz * S + s) * H + by) * D + d_start
            dot_f16x8(acc, dO_g.ptr_to([row_base]), O_g.ptr_to([row_base]))

            dq_base = ((bz * H + by) * S + s) * D + d_start
            for chunk in range(elems_per_thread // 4):
                txl.ptx.st.global_.v4.f32(
                    dQ_accum_g.ptr_to([dq_base + chunk * 4]),
                    txl.float32(0),
                    txl.float32(0),
                    txl.float32(0),
                    txl.float32(0),
                )

            # Keep the shuffle collective outside the row-leader guard.
            # width=PRE_THREADS_PER_ROW packs into shfl's clamp operand as
            # ((32 - width) << 8) | 0x1F.
            shfl_clamp = txl.uint32(((32 - PRE_THREADS_PER_ROW) << 8) | 0x1F)
            peer_acc = txl.local_scalar("float32")
            for delta in (8, 4, 2, 1):
                txl.ptx.shfl_sync.bfly.b32(
                    peer_acc, acc[0], txl.uint32(delta), shfl_clamp, txl.uint32(0xFFFFFFFF)
                )
                txl.assign(acc[0], acc[0] + peer_acc)
            with txl.if_(col_in_row == 0), txl.then_():
                txl.ptx.st.global_.f32(dpsum_g.ptr_to([(bz * H + by) * S + s]), acc[0])

        # One independent scalar per row: spread the 128 rows over 128 threads
        # instead of serializing eight conversions on each row leader.
        with txl.if_(tx < PRE_ROWS_PER_BLOCK), txl.then_():
            lse_s = (bz * H + by) * S + bx * PRE_ROWS_PER_BLOCK + tx
            txl.ptx.st.global_.f32(
                LSE_log2_g.ptr_to([lse_s]),
                txl.if_then_else(
                    lse_for_log2 == txl.float32(-float("inf")),
                    txl.float32(0),
                    lse_for_log2 * txl.float32(LOG2_E),
                ),
            )
        task.__exit__(None, None, None)

    return preprocess_kernel


# ---------------------------------------------------------------------------
# cast: scale and transpose the head-major dQ accumulation to fp16
# ---------------------------------------------------------------------------


def _build_cast_f32_to_f16_default(B, S, H, D, scale, *, backend_config=None):
    """Build the original cast path used by the existing SM100 family."""
    groups_per_block = CAST_BLOCK * CAST_GROUPS_PER_THREAD
    num_groups = B * S * H * (D // CAST_GROUP_WIDTH)
    nblk = (num_groups + groups_per_block - 1) // groups_per_block

    @txl.kernel()
    def cast_kernel(
        src: txl.Tensor((txl.int64(),), "float32"), dst: txl.Tensor((txl.int64(),), "float16")
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=nblk, block=CAST_BLOCK // 32 * 32),
            backend_config=resolve_backend_config(backend_config),
        )

        bx = txl.cta_id()
        tx = txl.thread_id()
        # One task per CTA (its 1024 four-element groups); each lane takes the four source vectors it reads.
        launcher = mk.link()
        task = mk.task("cast_query_gradient", bx)
        task.__enter__()
        first = bx * (groups_per_block * CAST_GROUP_WIDTH)
        mk.take(launcher, bx, owns=W(dst[first : txl.min(first + groups_per_block * CAST_GROUP_WIDTH,
                                                         num_groups * CAST_GROUP_WIDTH)]))

        def scale_cast_f32x4_f16x4(dst_ptr, src_ptr):
            source = txl.alloc_local([4], "float32")
            scaled = txl.alloc_local([4], "float32")
            packed = txl.alloc_local([2], "uint32")
            txl.ptx.ld.global_.v4.f32(source[0], source[1], source[2], source[3], src_ptr)
            for element in range(4):
                txl.ptx.mul.rn.f32(scaled[element], source[element], txl.float32(scale))
            txl.ptx.cvt.rn.f16x2.f32(packed[0], scaled[1], scaled[0])
            txl.ptx.cvt.rn.f16x2.f32(packed[1], scaled[3], scaled[2])
            txl.ptx.st.global_.v2.b32(dst_ptr, packed[0], packed[1])

        for e in range(CAST_GROUPS_PER_THREAD):
            group = bx * groups_per_block + e * CAST_BLOCK + tx
            with txl.if_(group < num_groups), txl.then_():
                d_group = group % (D // CAST_GROUP_WIDTH)
                h = group // (D // CAST_GROUP_WIDTH) % H
                s = group // (D // CAST_GROUP_WIDTH * H) % S
                b = group // (D // CAST_GROUP_WIDTH * H * S)
                d = d_group * CAST_GROUP_WIDTH
                s_in_block = s % 128
                src_s = (
                    s // 128 * 128
                    + ((s_in_block >> 5) & 1)
                    + (((d >> 6) & 1) << 1)
                    + (((d >> 2) & 15) << 2)
                    + (((s_in_block >> 6) & 1) << 6)
                )
                src_d = (s_in_block & 31) << 2
                source = ((b * H + h) * S + src_s) * D + src_d
                mk.take(launcher, bx, owns=R(src[source : source + CAST_GROUP_WIDTH]))
                scale_cast_f32x4_f16x4(
                    dst.ptr_to([((b * S + s) * H + h) * D + d]),
                    src.ptr_to([((b * H + h) * S + src_s) * D + src_d]),
                )
        task.__exit__(None, None, None)

    return cast_kernel


def _build_cast_f32_to_f16_thor(B, S, H, D, scale, *, backend_config=None):
    """Scale and transpose the head-major accumulator to sequence-major f16."""
    if S % 128:
        raise ValueError("the SM100 backward cast requires seq_len divisible by 128")

    tile_rows = 128
    tile_elements = tile_rows * D
    groups_per_tile = tile_elements // CAST_GROUP_WIDTH

    @txl.kernel()
    def cast_kernel(
        src: txl.Tensor((txl.int64(),), "float32"), dst: txl.Tensor((txl.int64(),), "float16")
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(S // tile_rows, H, B), block=4 * 32),
            backend_config=resolve_backend_config(backend_config),
        )

        bx, by, bz = txl.cta_id()
        tx = txl.thread_id()
        staging = txl.alloc_tensor((tile_elements,), "float32", scope="shared.dyn", align=1024)
        values = txl.alloc_local((4,), "float32")
        scaled = txl.alloc_local((4,), "float32")
        packed = txl.alloc_local((2,), "uint32")
        tile_src = ((bz * H + by) * S + bx * tile_rows) * D
        # One task per CTA (one 128-row tile of one head): the staging transpose stays inside it.
        launcher = mk.link()
        item = (bz * H + by) * (S // tile_rows) + bx

        def output_row(r):
            at = ((bz * S + bx * tile_rows + r) * H + by) * D
            return W(dst[at : at + D])

        task = mk.task("cast_query_gradient", item)
        task.__enter__()
        mk.take(launcher, item, owns=(R(src[tile_src : tile_src + tile_elements]), W(staging[:]),
                                      mk.permission.each(tile_rows, output_row)))

        def staging_ptr(row, col):
            # The TCGen05 fragment remap below makes one warp visit source rows
            # 0,4,...,60,2,6,...,62 at a fixed four-float column.  Spread that
            # permutation over all 32 vector banks while keeping the physical
            # coalesced-load deposit conflict-free as well.
            row_bank = (row // 4) % 16 + ((row // 2) % 2) * 16
            group = txl.bitwise_xor(col // CAST_GROUP_WIDTH, row_bank)
            return staging.ptr_to([row * D + group * CAST_GROUP_WIDTH])

        # Coalesce the physical accumulator read before remapping its TCGen05
        # fragment layout.  This matches FA4's one-CTA-per-128-row staging.
        for group_pass in range(groups_per_tile // 128):
            group = group_pass * 128 + tx
            element = group * CAST_GROUP_WIDTH
            txl.ptx.ld.global_.v4.f32(
                values[0], values[1], values[2], values[3], src.ptr_to([tile_src + element])
            )
            txl.ptx.st.shared.v4.f32(
                staging_ptr(element // D, element % D), values[0], values[1], values[2], values[3]
            )
        txl.cuda.cta_sync()

        for group_pass in range(groups_per_tile // 128):
            group = group_pass * 128 + tx
            s_in_block = group // (D // CAST_GROUP_WIDTH)
            d = group % (D // CAST_GROUP_WIDTH) * CAST_GROUP_WIDTH
            src_s = (
                ((s_in_block >> 5) & 1)
                + (((d >> 6) & 1) << 1)
                + (((d >> 2) & 15) << 2)
                + (((s_in_block >> 6) & 1) << 6)
            )
            src_d = (s_in_block & 31) << 2
            txl.ptx.ld.shared.v4.f32(
                values[0], values[1], values[2], values[3], staging_ptr(src_s, src_d)
            )
            for element in range(4):
                txl.ptx.mul.rn.f32(scaled[element], values[element], txl.float32(scale))
            txl.ptx.cvt.rn.f16x2.f32(packed[0], scaled[1], scaled[0])
            txl.ptx.cvt.rn.f16x2.f32(packed[1], scaled[3], scaled[2])
            output_s = bx * tile_rows + s_in_block
            txl.ptx.st.global_.v2.b32(
                dst.ptr_to([((bz * S + output_s) * H + by) * D + d]), packed[0], packed[1]
            )
        task.__exit__(None, None, None)

    return cast_kernel


def build_cast_f32_to_f16(B, S, H, D, scale, *, backend_config=None):
    """Scale and transpose dQ, selecting Thor's coalesced staging schedule."""
    if resolve_backend_config(backend_config)["cuda"]["arch"] == "sm_110a":
        return _build_cast_f32_to_f16_thor(B, S, H, D, scale, backend_config=backend_config)
    return _build_cast_f32_to_f16_default(B, S, H, D, scale, backend_config=backend_config)


# ---------------------------------------------------------------------------
# Main kernel
# ---------------------------------------------------------------------------


def build_kernel(
    BATCH,
    HEADS_PER_BATCH,
    SEQ_LEN,
    HEAD_DIM=128,
    *,
    causal=False,
    attention_scale=None,
    sm_count=148,
    backend_config=None,
):
    if HEAD_DIM != 128:
        raise ValueError("the SM100 2-CTA backward kernel currently requires head_dim=128")
    if SEQ_LEN % 256:
        raise ValueError("the SM100 2-CTA backward kernel requires seq_len divisible by 256")
    if sm_count < 2:
        raise ValueError("the SM100 2-CTA backward kernel requires at least two SMs")

    # Leave the first KiB to the barriers allocated before the matrix payloads.
    POOL_Q_ROW = 1024

    NUM_HEADS = BATCH * HEADS_PER_BATCH
    CTA_GROUP = 2
    CLUSTER_SIZE = 2
    BLK_M = 128
    BLK_N = 256  # 2 CTAs x 128 rows each
    CTA_N = BLK_N // CTA_GROUP  # 128 per CTA
    MMA_N = 128
    B_N = BLK_M // CTA_GROUP  # 64: per-CTA B rows for row-split
    B_N_COL = HEAD_DIM // CTA_GROUP  # 64: per-CTA B cols for col-split
    EPI_N = 64
    STRIP_SIZE = 64
    DQ_RED_N = 8
    DQ_STAGES = 4
    DQ_M_PER_CTA = 64
    DQ_ROWS_PER_STAGE = DQ_RED_N
    DQ_REDUCE_ITERS = DQ_M_PER_CTA // DQ_ROWS_PER_STAGE

    NUM_M_TILES = SEQ_LEN // BLK_M
    NUM_N_TILES = SEQ_LEN // BLK_N

    softmax_scale = 1.0 / math.sqrt(HEAD_DIM) if attention_scale is None else float(attention_scale)
    log2e = 1.4426950408889634
    scale_log2 = softmax_scale * log2e
    DTYPE_SIZE = 2
    _ = sm_count  # kept for the public signature; the schedule is single-tile

    # TMA byte counts
    CTA_N_BYTES = CTA_N * HEAD_DIM * DTYPE_SIZE  # 32KB per CTA's K or V load
    Q_ROW_BYTES = B_N * HEAD_DIM * DTYPE_SIZE  # 16KB per CTA's Q row-split
    Q_COL_BYTES = BLK_M * B_N_COL * DTYPE_SIZE  # 16KB per CTA's Q col-split
    LSE_BYTES = BLK_M * 4
    DPSUM_BYTES = BLK_M * 4
    K_COL_BYTES = BLK_N * B_N_COL * DTYPE_SIZE  # 32KB
    KV_TOTAL_BYTES = (CTA_N_BYTES * 2 + K_COL_BYTES) * CTA_GROUP
    Q_BATCH_BYTES = Q_ROW_BYTES * CTA_GROUP
    QCOL_BATCH_BYTES = Q_COL_BYTES * CTA_GROUP
    DO_BATCH_BYTES = (Q_ROW_BYTES + Q_COL_BYTES) * CTA_GROUP

    # TMEM packing. dQ aliases the upper half of S/P; dP and dS alias each other
    # after the compute warps drain dP.
    TMEM_OFF_A = 0  # S/P
    TMEM_OFF_DQ = MMA_N // 2  # dQ (64), aliases S/P
    TMEM_OFF_B = MMA_N  # dV accumulator (128)
    TMEM_OFF_DP = 2 * MMA_N  # dP/dS (256)
    TMEM_OFF_C = 3 * MMA_N  # dK accumulator (384)

    # kind::f16 = fp16 A/B into an fp32 accumulator. The .ss and .ts table
    # entries share this chain and are told apart by the A operand's dtype:
    # u64 is a shared-memory descriptor, u32 a TMEM address.
    MMA_F16 = "tcgen05.mma.cta_group::2.kind::f16"
    # Decode the fixed tcgen05 descriptors rather than duplicating their fields.
    ID_SS = 270532624  # 0x10200010: M=256 N=128, A k-major, B k-major
    ID_TS = 270598160  # 0x10210010: M=256 N=128, A in tmem,  B mn-major
    ID_DQ = 136413200  # 0x08218010: M=128 N=128, A mn-major, B mn-major
    DESC_K_ROW = encode_smem_descriptor_base_uint64(1024, 64, txl.SwizzleMode.SWIZZLE_128B_ATOM.value)
    DESC_ROW = encode_smem_descriptor_base_uint64(512, 64, txl.SwizzleMode.SWIZZLE_128B_ATOM.value)
    DESC_MN = encode_smem_descriptor_base_uint64(0, 64, txl.SwizzleMode.SWIZZLE_128B_ATOM.value)

    # cta_group::2 takes an EIGHT-lane disable-output-lane vector; nothing is
    # disabled here, but the operands are not optional.
    MMA_KEEP_ALL_LANES = (0,) * 8

    # 2-SM cluster TMA load: unicast (no .multicast::cluster) and no cache
    # policy, so only the completion and cta_group tokens ride the chain.
    TMA_G2S_2SM = (
        "cp.async.bulk.tensor.{dim}d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
    )
    TMA_S2G = "cp.async.bulk.tensor.{dim}d.global.shared::cta.tile.bulk_group"
    TMA_S2G_REDUCE = "cp.reduce.async.bulk.tensor.{dim}d.global.shared::cta.{redop}.tile.bulk_group"
    BULK_G2S_CTA = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
    BULK_S2C = "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes"
    # pair_mask names both CTAs of the pair, so the commit is the multicast form.

    XN = NUM_N_TILES * CLUSTER_SIZE

    # fmt: off
    @txl.kernel()
    def kernel(
        Q_g: txl.Tensor((txl.int64(),), "float16"),
        K_g: txl.Tensor((txl.int64(),), "float16"),
        V_g: txl.Tensor((txl.int64(),), "float16"),
        dO_g: txl.Tensor((txl.int64(),), "float16"),
        LSE_g: txl.Tensor((txl.int64(),), "float32"),
        dpsum_g: txl.Tensor((txl.int64(),), "float32"),
        dK_g: txl.Tensor((txl.int64(),), "float16"),
        dV_g: txl.Tensor((txl.int64(),), "float16"),
        dQ_acc_g: txl.Tensor((txl.int64(),), "float32"),
        q_row_map: txl.Ptr(txl.TensorMap),
        q_col_map: txl.Ptr(txl.TensorMap),
        k_row_map: txl.Ptr(txl.TensorMap),
        k_col_map: txl.Ptr(txl.TensorMap),
        v_row_map: txl.Ptr(txl.TensorMap),
        do_row_map: txl.Ptr(txl.TensorMap),
        do_col_map: txl.Ptr(txl.TensorMap),
        dk_map: txl.Ptr(txl.TensorMap),
        dv_map: txl.Ptr(txl.TensorMap),
        dq_map: txl.Ptr(txl.TensorMap),
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(XN, NUM_HEADS), block=16 * 32, cluster=(CLUSTER_SIZE,), preferred_cluster=[CLUSTER_SIZE]), kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1), backend_config=resolve_backend_config(backend_config))

        cluster_rank_ = txl.cuda.cluster_cta_id('x')
        bx, by = txl.cta_id()
        lane_id = txl.lane_id()
        id_in_pair = cluster_rank_ % CTA_GROUP
        pair_leader_rank = cluster_rank_ - id_in_pair

        # ---------------- barriers, in the original's declaration order -----
        smem = txl.smem_pool()
        tmem_addr = smem.alloc((1,), "uint32")
        # orig picks wg3/warp0/lane0 = CTA thread 384 as this one's init leader.
        tmem_dealloc_mbar = txl.MBarrier(smem, 1, leader=(txl.thread_id() == 12 * 32))

        tma_kv = txl.TMABar(smem, 1)
        tma_a = txl.TMABar(smem, 1)  # depth 1: single buf_A
        tma_q = txl.TMABar(smem, 1)  # single-stage in the current 2-CTA schedule
        tma_lse = txl.TMABar(smem, 1)
        tma_dpsum = txl.TMABar(smem, 1)
        tma_qcol = txl.TMABar(smem, 1)  # depth 1: Q_col single-buf
        mma2wg0_s = txl.TCGen05Bar(smem, 1)
        mma2wg0_dp = txl.TCGen05Bar(smem, 1)
        mma2wg0_dq = txl.TCGen05Bar(smem, 1)
        ds_exch_mbar = txl.MBarrier(smem, 1)  # DSMEM exchange completion
        ds_exch_consumed = txl.TCGen05Bar(smem, 1)  # dQ MMA released the DSMEM buffer
        wg02mma = txl.MBarrier(smem, 1)  # softmax fully done (incl DSMEM) -> Phase E
        wg02mma_tmem = txl.MBarrier(smem, 1)  # softmax dS in TMEM only -> Phase D
        strip_ready = txl.MBarrier(smem, 1)
        s_tmem_consumed = txl.MBarrier(smem, 1)  # next S read drained before dQ write
        buf_a_consumed = txl.TCGen05Bar(smem, 1)
        q_consumed = txl.TCGen05Bar(smem, 1)
        lse_consumed = txl.MBarrier(smem, 1)
        dpsum_consumed = txl.MBarrier(smem, 1)
        qcol_consumed = txl.TCGen05Bar(smem, 1)
        dq_tmem_free = txl.MBarrier(smem, 1)
        dv_done = txl.TCGen05Bar(smem, 1)  # dV accumulator ready -> epilogue stage 0
        dk_done = txl.TCGen05Bar(smem, 1)  # dK accumulator ready -> epilogue stage 1
        # txl.smem_pool has no base-move spelling; the in-tree pool it wraps does,
        # and the epilogue tiles below genuinely alias K/V storage.
        smem.pool.move_base_to(POOL_Q_ROW)

        # ---------------- smem plan -----------------------------------------
        # Physical order matches the upstream 2-CTA D=128 SharedStorage:
        # sQ, sK, sV, sdO, sQt, sdOt, sdS_xchg, sKt, sdS.
        # swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM is the composed layout the original spells by hand as
        # `tma_shared_layout`: the last two dims tiled into [8, 64] f16 atoms
        # with the xor inside the atom.
        Q_row = smem.alloc((1, B_N, HEAD_DIM), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)  # 16KB
        K_smem = smem.alloc((CTA_N, HEAD_DIM), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)  # 32KB
        V_smem = smem.alloc((CTA_N, HEAD_DIM), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)  # 32KB
        dO_row = smem.alloc((B_N, HEAD_DIM), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)  # 16KB
        Q_col = smem.alloc((BLK_M, B_N_COL), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)  # 16KB
        dO_col = smem.alloc((BLK_M, B_N_COL), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)  # 16KB
        dS_send = smem.alloc((CTA_N, B_N), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)  # 16KB
        K_col = smem.alloc((BLK_N, B_N_COL), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)  # 32KB
        dS_exch = smem.alloc((BLK_N, B_N), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)  # 32KB
        sLSE = smem.alloc((1, BLK_M), "float32")  # 512B
        sDPsum = smem.alloc((BLK_M,), "float32")  # 512B
        # One flat row per stage: the original's (BLK_M, DQ_RED_N) row-major
        # tile linearises identically and the writes below are flat anyway.
        dQ_smem = smem.alloc((DQ_STAGES, BLK_M * DQ_RED_N), "float32", align=1024)
        # The two-stage dKV epilogue reuses sV for dV and sK for dK.
        smem.pool.move_base_to(smem.offset_of(K_smem))
        dK_epi = smem.alloc((2, CTA_N, EPI_N), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        smem.pool.move_base_to(smem.offset_of(V_smem))
        dV_epi = smem.alloc((2, CTA_N, EPI_N), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)

        tma_kv.init(1)
        tma_a.init(1)
        tma_q.init(1)
        tma_lse.init(1)
        tma_dpsum.init(1)
        tma_qcol.init(1)
        mma2wg0_s.init(1)
        mma2wg0_dp.init(1)
        mma2wg0_dq.init(1)
        wg02mma.init(CTA_GROUP)
        wg02mma_tmem.init(8 * CTA_GROUP)  # one elected thread per compute warp
        strip_ready.init(8 * CTA_GROUP)
        s_tmem_consumed.init(8 * CTA_GROUP)
        buf_a_consumed.init(1)  # Phase C commit releases dO/dOt
        q_consumed.init(1)  # signaled by tcgen05.commit
        # LSE/dPsum are CTA-local streams: one elected lane in each of the eight
        # compute warps releases the single buffer after its warp consumed it.
        lse_consumed.init(8)
        dpsum_consumed.init(8)
        qcol_consumed.init(1)  # signaled by tcgen05.commit
        dq_tmem_free.init(4 * CTA_GROUP)  # one elected thread per reducer warp
        ds_exch_mbar.init(1)
        ds_exch_consumed.init(1)
        dv_done.init(1)
        dk_done.init(1)
        tmem_dealloc_mbar.init(32)

        pair_mask = txl.bitwise_or(
            txl.shift_left(txl.int32(1), pair_leader_rank),
            txl.shift_left(txl.int32(1), pair_leader_rank + 1),
        )

        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.barrier.cluster.arrive.relaxed()
        txl.ptx.barrier.cluster.wait()

        # TMA barrier remote view for the leader's mbar
        tma_kv_cta0 = tma_kv.remote_view(pair_leader_rank)
        tma_q_cta0 = tma_q.remote_view(pair_leader_rank)
        tma_qcol_cta0 = tma_qcol.remote_view(pair_leader_rank)
        tma_a_cta0 = tma_a.remote_view(pair_leader_rank)

        # Every physical 2-CTA cluster owns exactly one logical KV tile for the
        # kernel lifetime (upstream SingleTileScheduler).
        n_tile_idx = bx // CLUSTER_SIZE
        b_idx = by // HEADS_PER_BATCH
        h_idx = by % HEADS_PER_BATCH
        n_st = n_tile_idx * BLK_N
        n_st_cta = n_st + id_in_pair * CTA_N
        # In causal mode a K/V tile n only receives gradients from Q rows at or
        # below its first row; BLK_N is exactly two BLK_M tiles, so skipping the
        # all-zero leading tiles keeps the pipeline trip count even.
        m_tile_start = n_tile_idx * (BLK_N // BLK_M) if causal else 0
        num_m_tiles_this_n = NUM_M_TILES - m_tile_start
        m_st_first = m_tile_start * BLK_M

        # ---------------- the task ------------------------------------------
        # One task per CTA, all 16 warps, on the cluster's KV tile; every handoff between the pair's CTAs is a link
        # on the source's barrier, the CTA-local synchronization stays the source's (records/flash_attention_backward/plan.md).
        launcher = mk.link()
        pair = (0, CTA_GROUP)
        mine = (id_in_pair, id_in_pair + 1)
        peer = (1 - id_in_pair, 2 - id_in_pair)

        def tm(lo, hi, rows=(0, 128), ctas=pair):
            """Tensor Memory columns [lo, hi) of ``rows`` (both CTAs by default: the pair's MMA)."""
            return W((tmem_addr, rows[0], rows[1], lo, hi), ctas=ctas)

        def exch(sender, ctas):
            """The dS_exch rows CTA ``sender`` produces (its own stores there, its copy into the peer)."""
            return W(dS_exch.buf[sender * CTA_N : sender * CTA_N + CTA_N, 0:B_N], ctas=ctas)

        # The cluster TMA streams complete on the pair leader's barrier: CTA 0 arms it for both CTAs' bytes (a
        # target give with tx), each CTA's copies are a target give without an instruction.
        q_full = mk.link(mk.contracts.Mbarrier, tma_q, domain="cluster")
        do_full = mk.link(mk.contracts.Mbarrier, tma_a, domain="cluster")
        qcol_full = mk.link(mk.contracts.Mbarrier, tma_qcol, domain="cluster")
        kv_full = mk.link(mk.contracts.Mbarrier, tma_kv, domain="cluster")
        # The leader MMA's commits, multicast to both CTAs.
        commit = dict(cta_group=CTA_GROUP, cta_mask=pair_mask)
        q_empty = mk.link(mk.contracts.Mbarrier, q_consumed, **commit)
        do_empty = mk.link(mk.contracts.Mbarrier, buf_a_consumed, **commit)
        qcol_empty = mk.link(mk.contracts.Mbarrier, qcol_consumed, **commit)
        ds_empty = mk.link(mk.contracts.Mbarrier, ds_exch_consumed, **commit)
        s_full = mk.link(mk.contracts.Mbarrier, mma2wg0_s, **commit)
        dp_full = mk.link(mk.contracts.Mbarrier, mma2wg0_dp, **commit)
        dq_full = mk.link(mk.contracts.Mbarrier, mma2wg0_dq, **commit)
        dv_full = mk.link(mk.contracts.Mbarrier, dv_done, **commit)
        dk_full = mk.link(mk.contracts.Mbarrier, dk_done, **commit)
        # Both CTAs' warps arrive on the leader's barrier: Tensor Memory only (records/flash_attention_backward/plan.md, change 2).
        tmem_handoff = dict(remote=0)
        p_full = mk.link(mk.contracts.Mbarrier, strip_ready, **tmem_handoff)
        ds_tmem_full = mk.link(mk.contracts.Mbarrier, wg02mma_tmem, **tmem_handoff)
        s_free = mk.link(mk.contracts.Mbarrier, s_tmem_consumed, **tmem_handoff)
        dq_free = mk.link(mk.contracts.Mbarrier, dq_tmem_free, **tmem_handoff)
        # The dS exchange: the sender arms the peer's barrier and copies its half there; the peer's relay warp
        # passes both on to the leader's MMA.
        ds_full = mk.link(mk.contracts.Mbarrier, ds_exch_mbar, remote=1 - id_in_pair)
        ds_relay = mk.link(mk.contracts.Mbarrier, wg02mma, remote=0)
        # The CTA-local LSE and dPsum streams: the TMA warp's bulk copies to the compute warps.
        lse_full = mk.link(mk.contracts.Mbarrier, tma_lse)
        lse_empty = mk.link(mk.contracts.Mbarrier, lse_consumed)
        dpsum_full = mk.link(mk.contracts.Mbarrier, tma_dpsum)
        dpsum_empty = mk.link(mk.contracts.Mbarrier, dpsum_consumed)

        # The first cycle of each ring whose consumer waits first: the launch's give.
        mk.give(q_empty, 0, at=(0, 1), completion="init", owns=W(Q_row[0]))
        mk.give(do_empty, 0, at=(0, 1), completion="init", owns=(W(dO_row), W(dO_col)))
        mk.give(qcol_empty, 0, at=(0, 1), completion="init", owns=W(Q_col))
        mk.give(ds_empty, 0, at=(0, 1), completion="init",
                owns=(exch(id_in_pair, mine), exch(id_in_pair, peer), W(dS_send)))
        mk.give(dq_free, 0, at=(0, 1), completion="init", owns=())
        mk.give(lse_empty, 0, at=(0, 1), completion="init", owns=W(sLSE))
        mk.give(dpsum_empty, 0, at=(0, 1), completion="init", owns=W(sDPsum))

        item = by * XN + bx
        bh_rows = (b_idx * HEADS_PER_BATCH + h_idx) * SEQ_LEN
        # Launcher take ids: per CTA, slot 0 the K/V boxes, slot 1 + 8 m + k the m-th tile's k-th piece, the last five
        # the dQ staging, K/V's buffers, the Tensor Memory, the dV and dK boxes.
        ids_per_cta = 6 + 8 * NUM_M_TILES

        def take_id(m_st, kind):
            return item * ids_per_cta + 1 + 8 * (m_st // BLK_M) + kind

        def give_loaded(link, owns, tx):
            """This CTA's copies of a cluster stream (no instruction), then CTA 0 arms the barrier for both CTAs'
            bytes: the source's arrive.expect_tx."""
            mk.give(link, 0, at=(0,), owns=owns, completion="target")
            with txl.if_(id_in_pair == 0), txl.then_():
                mk.give(link, 0, at=(0,), owns=(), completion="target", tx=tx)

        def row_box(tensormap, row, rows):
            """A (D/2, rows, 2, 1, 1) box of a row-major stream (the head split into two halves)."""
            return (tensormap, (0, HEAD_DIM // 2), (row, row + rows), (0, 2), (h_idx, h_idx + 1), (b_idx, b_idx + 1))

        def col_box(tensormap, col, cols, row, rows):
            return (tensormap, (col, col + cols), (row, row + rows), (h_idx, h_idx + 1), (b_idx, b_idx + 1))

        # ---------------- shared user closures ------------------------------

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def tmem_load(width, dst, dst_offset, base, row, col):
            txl.ptx[f"tcgen05.ld.sync.aligned.32x32b.x{width}.b32"](
                *[dst[dst_offset + i] for i in range(width)], txl.cuda.get_tmem_addr(txl.uint32(base), row, col)
            )

        def tmem_store(width, src, src_offset, base, row, col):
            txl.ptx[f"tcgen05.st.sync.aligned.32x32b.x{width}.b32"](
                txl.cuda.get_tmem_addr(txl.uint32(base), row, col), *[src[src_offset + i] for i in range(width)]
            )

        def tma_g2s(dim, dst_ptr, mbar, tensormap, *coords):
            txl.ptx[TMA_G2S_2SM.format(dim=dim)](
                dst_ptr, txl.address_of(tensormap), *coords, mbar
            )

        def tma_s2g(dim, src_ptr, tensormap, *coords):
            txl.ptx[TMA_S2G.format(dim=dim)](txl.address_of(tensormap), *coords, src_ptr)

        def mma_chain2(d, *, a, b, idesc, accumulate, dol=MMA_KEEP_ALL_LANES):
            """Issue an unpredicated cta_group::2 chain inside ``elect_sync``.

            ``txl.idioms.mma_chain`` emits predicated MMAs, so this local expansion
            preserves the original instruction form and descriptor hoisting.
            """
            (b_desc, b_off), n_k = b
            if isinstance(a, int):  # ts-form: one k-tile is 8 tmem columns
                a_ops = [txl.uint32(a + kp * 8) for kp in range(n_k)]
            else:
                (a_desc, a_off), _ = a
                a_ops = [a_desc + a_off(kp) for kp in range(n_k)]
            for kp in range(n_k):
                txl.ptx[MMA_F16](
                    txl.uint32(d),
                    a_ops[kp],
                    b_desc + b_off(kp),
                    txl.uint32(idesc),
                    *dol,
                    txl.ptx.pred(accumulate if kp == 0 else 1),
                )

        # ================================================================
        # roles. The original's `wg_id == 3` / `1 <= wg_id <= 2` / else split,
        # stated as the warp partition it is. tirx-lite checks the exact partition
        # of 0..15, contiguity, regs 8-aligned in [24, 256], budget <= 65536,
        # and setmaxnreg warpgroup-uniformity.
        # ================================================================
        sp = txl.specialize()
        mma = sp.role("mma", warps=[12], regs=104)
        tma = sp.role("tma", warps=[13], regs=104)
        relay = sp.role("relay", warps=[14], regs=104)
        idle = sp.role("idle", warps=[15], regs=104)
        compute = sp.role("compute", warps=list(range(4, 12)), regs=136)
        dq_reduce = sp.role("dq_reduce", warps=[0, 1, 2, 3], regs=136)

        # ================================================================
        # WG3: MMA (warp0) + TMA (warp1) + relay (warp2); warp3 idle.
        # ================================================================
        # ---- TMA warp -----------------------------------------------------
        with tma, mk.task("tma", item):
            mk.take(launcher, item * ids_per_cta + ids_per_cta - 4, owns=(W(K_smem), W(V_smem), W(K_col)))
            with txl.if_(elected()), txl.then_():
                for m in (
                    q_row_map, q_col_map, k_row_map, k_col_map, v_row_map,
                    do_row_map, do_col_map, dk_map, dv_map, dq_map,
                ):
                    txl.ptx.prefetch.tensormap(txl.address_of(m))
            q_cons_ph = txl.PipelineState(1, phase=1)
            lse_cons_ph = txl.PipelineState(1, phase=1)
            qcol_cons_ph = txl.PipelineState(1, phase=1)
            a_cons_ph = txl.PipelineState(1, phase=1)
            dpsum_cons_ph = txl.PipelineState(1, phase=1)

            def load_q_row(m_st):
                mk.take(q_empty, 0, at=(0, q_cons_ph.phase), owns=W(Q_row[0]))
                with txl.if_(elected()), txl.then_():
                    mk.take(launcher, take_id(m_st, 0), owns=R(row_box(q_row_map, m_st + id_in_pair * B_N, B_N)))
                    tma_g2s(
                        5, Q_row[0].ptr_to(0, 0), tma_q_cta0.ptr_to([0]), q_row_map,
                        0, m_st + id_in_pair * B_N, 0, h_idx, b_idx,
                    )
                    give_loaded(q_full, W(Q_row[0]), Q_BATCH_BYTES)
                q_cons_ph.advance()

            def load_lse(m_st):
                mk.take(lse_empty, 0, at=(0, lse_cons_ph.phase), owns=W(sLSE))
                with txl.if_(elected()), txl.then_():
                    mk.take(launcher, take_id(m_st, 1), owns=R(LSE_g[bh_rows + m_st : bh_rows + m_st + BLK_M]))
                    txl.ptx[BULK_G2S_CTA](
                        sLSE.ptr_to([0, 0]),
                        LSE_g.ptr_to([(b_idx * HEADS_PER_BATCH + h_idx) * SEQ_LEN + m_st]),
                        txl.uint32(LSE_BYTES),
                        tma_lse.ptr_to([0]),
                    )
                    # Port: the source arms the barrier before the copy, the give after it (records/flash_attention_backward/plan.md).
                    mk.give(lse_full, 0, at=(0,), owns=W(sLSE), completion="target", tx=LSE_BYTES)
                lse_cons_ph.advance()

            def load_do(m_st):
                mk.take(do_empty, 0, at=(0, a_cons_ph.phase), owns=(W(dO_row), W(dO_col)))
                with txl.if_(elected()), txl.then_():
                    mk.take(launcher, take_id(m_st, 2), owns=(
                        R(row_box(do_row_map, m_st + id_in_pair * B_N, B_N)),
                        R(col_box(do_col_map, id_in_pair * B_N_COL, B_N_COL, m_st, BLK_M))))
                    tma_g2s(
                        5, dO_row.ptr_to(0, 0), tma_a_cta0.ptr_to([0]), do_row_map,
                        0, m_st + id_in_pair * B_N, 0, h_idx, b_idx,
                    )
                    tma_g2s(
                        4, dO_col.ptr_to(0, 0), tma_a_cta0.ptr_to([0]), do_col_map,
                        id_in_pair * B_N_COL, m_st, h_idx, b_idx,
                    )
                    give_loaded(do_full, (W(dO_row), W(dO_col)), DO_BATCH_BYTES)
                a_cons_ph.advance()

            def load_dpsum(m_st):
                mk.take(dpsum_empty, 0, at=(0, dpsum_cons_ph.phase), owns=W(sDPsum))
                with txl.if_(elected()), txl.then_():
                    mk.take(launcher, take_id(m_st, 3), owns=R(dpsum_g[bh_rows + m_st : bh_rows + m_st + BLK_M]))
                    txl.ptx[BULK_G2S_CTA](
                        sDPsum.ptr_to([0]),
                        dpsum_g.ptr_to([(b_idx * HEADS_PER_BATCH + h_idx) * SEQ_LEN + m_st]),
                        txl.uint32(DPSUM_BYTES),
                        tma_dpsum.ptr_to([0]),
                    )
                    # Port: the source arms the barrier before the copy, the give after it (records/flash_attention_backward/plan.md).
                    mk.give(dpsum_full, 0, at=(0,), owns=W(sDPsum), completion="target", tx=DPSUM_BYTES)
                dpsum_cons_ph.advance()

            def load_q_col(m_st):
                mk.take(qcol_empty, 0, at=(0, qcol_cons_ph.phase), owns=W(Q_col))
                with txl.if_(elected()), txl.then_():
                    mk.take(launcher, take_id(m_st, 4), owns=R(col_box(q_col_map, id_in_pair * B_N_COL, B_N_COL,
                                                                       m_st, BLK_M)))
                    tma_g2s(
                        4, Q_col.ptr_to(0, 0), tma_qcol_cta0.ptr_to([0]), q_col_map,
                        id_in_pair * B_N_COL, m_st, h_idx, b_idx,
                    )
                    give_loaded(qcol_full, W(Q_col), QCOL_BATCH_BYTES)
                qcol_cons_ph.advance()

            # K/V: each CTA loads its CTA_N=128 rows; K_col is all BLK_N
            # rows and this CTA's 64 columns.
            with txl.if_(elected()), txl.then_():
                mk.take(launcher, item * ids_per_cta, owns=(
                    R(row_box(k_row_map, n_st_cta, CTA_N)), R(row_box(v_row_map, n_st_cta, CTA_N)),
                    R(col_box(k_col_map, id_in_pair * B_N_COL, B_N_COL, n_st, BLK_N))))
                tma_g2s(
                    5, K_smem.ptr_to(0, 0), tma_kv_cta0.ptr_to([0]), k_row_map,
                    0, n_st_cta, 0, h_idx, b_idx,
                )
                tma_g2s(
                    5, V_smem.ptr_to(0, 0), tma_kv_cta0.ptr_to([0]), v_row_map,
                    0, n_st_cta, 0, h_idx, b_idx,
                )
                tma_g2s(
                    4, K_col.ptr_to(0, 0), tma_kv_cta0.ptr_to([0]), k_col_map,
                    id_in_pair * B_N_COL, n_st, h_idx, b_idx,
                )
                give_loaded(kv_full, (W(K_smem), W(V_smem), W(K_col)), KV_TOTAL_BYTES)

            # Prologue: Q/Q_col/dO use the cluster MMA pipelines; LSE and
            # dPsum use independent CTA-local bulk-copy pipelines.
            load_q_row(m_st_first)
            load_lse(m_st_first)
            load_do(m_st_first)
            load_dpsum(m_st_first)

            # Every stream is single-stage and released at the earliest
            # observable consumption point. Qt trails the row-major streams
            # by one M tile, so it is issued at the front of the trip.
            with txl.serial(num_m_tiles_this_n - 1, unroll=False) as i_m:
                m_st_next = (m_tile_start + i_m + 1) * BLK_M
                load_q_col(m_st_next - BLK_M)
                load_q_row(m_st_next)
                load_lse(m_st_next)
                load_do(m_st_next)
                load_dpsum(m_st_next)

            # The producer loop issues Qt for tiles [0, N-2]; fill the final
            # tile for the dK tail once its predecessor released the buffer.
            load_q_col((m_tile_start + num_m_tiles_this_n - 1) * BLK_M)

        # ---- MMA warp -----------------------------------------------------
        with mma:
            # The physical MMA warp owns TMEM allocation in both CTAs.
            txl.ptx.tcgen05.alloc.cta_group__2.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_addr), txl.uint32(512)
            )
            txl.ptx.barrier.sync(txl.uint32(5), 416)
            mma_task = mk.task("mma", item)
            mma_task.__enter__()

            # Only the pair leader issues the cta_group::2 matrix work.
            with txl.if_(id_in_pair == 0), txl.then_():
                # Every operand is one of three physical layouts. Their fields
                # are compile-time constants; only the start address is live.
                anchor = Q_row[0]
                # Materialized: `descriptor` below reads it once textually but
                # is called eight times, so a lazy binding would re-issue the
                # cvta per descriptor.
                anchor_start = txl.local_scalar(
                    "uint64",
                    init=txl.cast(
                        txl.shift_right(
                            txl.cuda.cvta_generic_to_shared(anchor.ptr_to(0, 0)), txl.uint32(4)
                        ),
                        "uint64",
                    ),
                )

                def descriptor(base, view):
                    delta16 = (smem.offset_of(view) - smem.offset_of(anchor)) // 16
                    start = txl.bitwise_and(
                        anchor_start + txl.uint64(delta16), txl.uint64(0x3FFF)
                    )
                    # Plain value: cheap arithmetic over the materialized anchor.
                    # Routing each descriptor through a local instead spills the
                    # MMA warp (STACK 8 -> 136 B on the causal shapes, measured).
                    return txl.bitwise_or(txl.uint64(base), start)

                def k_major_off(ldo):
                    return lambda kp: (kp % 4) * 2 + (kp // 4) * ldo

                def mn_off(kp):
                    return kp * 128

                k_row_off = k_major_off(1024)
                row_off = k_major_off(512)
                d_k_row = ((descriptor(DESC_K_ROW, K_smem), k_row_off), 8)
                d_v_row = ((descriptor(DESC_K_ROW, V_smem), k_row_off), 8)
                d_do_row = ((descriptor(DESC_ROW, dO_row), row_off), 8)
                d_q_col = ((descriptor(DESC_MN, Q_col), mn_off), 8)
                d_do_col = ((descriptor(DESC_MN, dO_col), mn_off), 8)
                d_k_col = ((descriptor(DESC_MN, K_col), mn_off), 16)
                d_ds_exch = ((descriptor(DESC_MN, dS_exch), mn_off), 16)
                if not causal:
                    d_q_row_hoisted = ((descriptor(DESC_ROW, anchor), row_off), 8)

                def q_row_operand():
                    """The Q-row descriptor for one Phase-A issue.

                    Noncausal shapes hoist it. Causal shapes rebuild it because
                    carrying it across the 2-CTA MMA loop costs uniform registers.
                    """
                    if not causal:
                        return d_q_row_hoisted
                    # Keep the causal Q-row descriptor issue-local: carrying it
                    # across the loop costs uniform registers.
                    q_row_start = txl.cast(
                        txl.shift_right(
                            txl.cuda.cvta_generic_to_shared(anchor.ptr_to(0, 0)), txl.uint32(4)
                        ),
                        "uint64",
                    )
                    q_row_desc = txl.bitwise_or(
                        txl.uint64(DESC_ROW),
                        txl.bitwise_and(q_row_start, txl.uint64(0x3FFF)),
                    )
                    return ((q_row_desc, row_off), 8)

                kv_ph = txl.PipelineState(1, phase=0)
                q_ph = txl.PipelineState(1, phase=0)
                qcol_ph = txl.PipelineState(1, phase=0)
                a_ph = txl.PipelineState(1, phase=0)
                wg0_ph = txl.PipelineState(1, phase=0)  # wg02mma_tmem -> Phase D
                wg0_smem_ph = txl.PipelineState(1, phase=0)  # peer DSMEM -> Phase E
                strip_ready_ph = txl.PipelineState(1, phase=0)
                s_tmem_consumed_ph = txl.PipelineState(1, phase=0)
                dq_tmem_free_ph = txl.PipelineState(1, phase=1)

                accum_var = txl.local_scalar("int32")
                accum_dv = txl.local_scalar("int32")
                accum_dk = txl.local_scalar("int32")

                def phase_a():
                    """S = K @ Q_row^T, M=256 (128/CTA)."""
                    mk.take(q_full, 0, at=(0, q_ph.phase), owns=W(Q_row[0], ctas=pair))
                    q_ph.advance()

                def phase_a_issue():
                    txl.assign(accum_var, 0)
                    with txl.if_(elected()), txl.then_():
                        mma_chain2(
                            TMEM_OFF_A, a=d_k_row, b=q_row_operand(),
                            idesc=ID_SS, accumulate=accum_var,
                        )
                    with txl.if_(elected()), txl.then_():
                        mk.give(s_full, 0, at=(0,), owns=tm(0, 128), completion="tcgen05")
                        mk.give(q_empty, 0, at=(0,), owns=W(Q_row[0], ctas=pair), completion="tcgen05")

                def phase_b():
                    """dP = V @ dO_row^K."""
                    mk.take(do_full, 0, at=(0, a_ph.phase), owns=(W(dO_row, ctas=pair), W(dO_col, ctas=pair)))
                    a_ph.advance()
                    txl.assign(accum_var, 0)
                    with txl.if_(elected()), txl.then_():
                        mma_chain2(
                            TMEM_OFF_DP, a=d_v_row, b=d_do_row,
                            idesc=ID_SS, accumulate=accum_var,
                        )
                    with txl.if_(elected()), txl.then_():
                        mk.give(dp_full, 0, at=(0,), owns=tm(256, 384), completion="tcgen05")

                def phase_c(step):
                    """dV += P^T @ dO_col; waits for the P strips."""
                    # P (with all of S on the first tile: the dQ alias is not in use yet).
                    mk.take(p_full, 0, at=(0, strip_ready_ph.phase), owns=tm(0, txl.Select(step == 0, 128, 64)))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    strip_ready_ph.advance()
                    with txl.if_(elected()), txl.then_():
                        mma_chain2(
                            TMEM_OFF_B, a=TMEM_OFF_A * 2, b=d_do_col,
                            idesc=ID_TS, accumulate=accum_dv,
                        )
                    txl.assign(accum_dv, 1)
                    with txl.if_(elected()), txl.then_():
                        mk.give(do_empty, 0, at=(0,), owns=(W(dO_row, ctas=pair), W(dO_col, ctas=pair)),
                                completion="tcgen05")

                def phase_d(*, is_last=False):
                    """dK += dS_tmem @ Q_col^K.

                    Once issued, ordered UMMA execution lets the following dP
                    reuse the dS/dP TMEM region.  ``is_last`` is the post-loop
                    Phase D[N-1]: it releases dK with the same elect, and skips
                    the accumulate flag no later trip reads.
                    """
                    mk.take(ds_tmem_full, 0, at=(0, wg0_ph.phase), owns=tm(256, 384))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    wg0_ph.advance()
                    mk.take(qcol_full, 0, at=(0, qcol_ph.phase), owns=W(Q_col, ctas=pair))
                    qcol_ph.advance()
                    with txl.if_(elected()), txl.then_():
                        mma_chain2(
                            TMEM_OFF_C, a=TMEM_OFF_DP, b=d_q_col,
                            idesc=ID_TS, accumulate=accum_dk,
                        )
                    with txl.if_(elected()), txl.then_():
                        mk.give(qcol_empty, 0, at=(0,), owns=W(Q_col, ctas=pair), completion="tcgen05")
                        if is_last:
                            # sdKVaccum stage 1: release dK independently after
                            # its final update, while the final dQ path is live.
                            mk.give(dk_full, 0, at=(0,), owns=(tm(384, 512), W(K_smem, ctas=pair)),
                                    completion="tcgen05")
                    if not is_last:
                        txl.assign(accum_dk, 1)

                def phase_e_issue():
                    txl.assign(accum_var, 0)
                    with txl.if_(elected()), txl.then_():
                        mma_chain2(
                            TMEM_OFF_DQ, a=d_ds_exch, b=d_k_col,
                            idesc=ID_DQ, accumulate=accum_var,
                        )
                    with txl.if_(elected()), txl.then_():
                        mk.give(dq_full, 0, at=(0,), owns=tm(64, 128), completion="tcgen05")
                        mk.give(ds_empty, 0, at=(0,), owns=(W(dS_exch, ctas=pair), W(dS_send, ctas=pair)),
                                completion="tcgen05")

                mk.take(kv_full, 0, at=(0, kv_ph.phase), owns=(W(K_smem, ctas=pair), W(V_smem, ctas=pair),
                                                                W(K_col, ctas=pair)))
                # Both CTAs' Tensor Memory, first written by the leader's MMAs.
                mk.take(launcher, item * ids_per_cta + ids_per_cta - 3, owns=tm(0, 512))
                kv_ph.advance()
                txl.assign(accum_dv, 0)
                txl.assign(accum_dk, 0)

                # ---- special first M-tile (i=0): A, B, C only ----
                phase_a()
                phase_a_issue()
                phase_b()
                phase_c(0)

                # ---- main loop: M-tiles 1..N-1 ----
                with txl.serial(num_m_tiles_this_n - 1, unroll=False) as _i_m:
                    # From the second trip onward Phase A also waits until the
                    # reducer drained the previous dQ tile aliasing the upper
                    # half of S.
                    phase_a()
                    # dQ of tile i-2 (none before the second trip).
                    mk.take(dq_free, 0, at=(0, dq_tmem_free_ph.phase), owns=tm(64, txl.Select(_i_m > 0, 128, 64)))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dq_tmem_free_ph.advance()
                    phase_a_issue()
                    phase_d()
                    phase_b()
                    # Phase E[i-1]: dQ = dS_exch^T @ K_col. dQ aliases the upper
                    # half of S, so as in FA4's delayed dS producer commit this
                    # requires both the current dS exchange and the next tile's
                    # drained S loads.
                    mk.take(ds_relay, 0, at=(0, wg0_smem_ph.phase), owns=(W(dS_exch, ctas=pair), W(dS_send, ctas=pair)))
                    wg0_smem_ph.advance()
                    mk.take(s_free, 0, at=(0, s_tmem_consumed_ph.phase), owns=tm(64, 128))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    s_tmem_consumed_ph.advance()
                    phase_e_issue()
                    phase_c(_i_m + 1)

                # dV is complete before the remaining dK/dQ tail. Match
                # sdKVaccum stage 0 by releasing all compute warps now so its
                # epilogue overlaps the tail below.
                with txl.if_(elected()), txl.then_():
                    mk.give(dv_full, 0, at=(0,), owns=(tm(128, 256), W(V_smem, ctas=pair)), completion="tcgen05")

                # ---- after the loop: Phase D[N-1], Phase E[N-1] ----
                phase_d(is_last=True)

                # The final dQ reuses the same TMEM destination; unlike a loop
                # trip there is no following Phase-A prologue to carry this
                # release wait, so consume it explicitly before the last write.
                mk.take(dq_free, 0, at=(0, dq_tmem_free_ph.phase), owns=tm(64, 128))
                txl.ptx.tcgen05.fence__after_thread_sync()
                dq_tmem_free_ph.advance()
                mk.take(ds_relay, 0, at=(0, wg0_smem_ph.phase), owns=(W(dS_exch, ctas=pair), W(dS_send, ctas=pair)))
                wg0_smem_ph.advance()
                phase_e_issue()

                # Consume the final reducer release before TMEM teardown.
                mk.take(dq_free, 0, at=(0, dq_tmem_free_ph.phase), owns=tm(64, 128))

            mma_task.__exit__(None, None, None)
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__2.sync.aligned()
            txl.ptx.barrier.sync(txl.uint32(5), 416)
            tmem_dealloc_mbar.arrive(0, remote=1 - id_in_pair, pred=True)
            tmem_dealloc_mbar.wait(0, 0)
            tmem_dealloc_addr = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tmem_dealloc_addr, tmem_addr.ptr_to([0]))
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](
                tmem_dealloc_addr, txl.uint32(512)
            )

        # ---- relay warp ---------------------------------------------------
        with relay, mk.task("relay", item):
            # Relay the per-CTA DSMEM completion to one leader-local
            # barrier, keeping the MMA warp off the cross-CTA wait path.
            relay_ph = txl.PipelineState(1, phase=0)
            with txl.serial(num_m_tiles_this_n, unroll=False) as _r:
                # The peer's half: its own rows and the rows its copy wrote here, with its copy's source.
                exchanged = (exch(1 - id_in_pair, peer), exch(1 - id_in_pair, mine), W(dS_send, ctas=peer))
                mk.take(ds_full, 0, at=(0, relay_ph.phase), owns=exchanged)
                relay_ph.advance()
                with txl.if_(elected()), txl.then_():
                    mk.give(ds_relay, 0, at=(0,), owns=exchanged, pred=True)

        with idle:
            pass

        # ================================================================
        # WG1+WG2: softmax grad + dS + split epilogue
        # ================================================================
        with compute:
            txl.ptx.barrier.sync(txl.uint32(5), 416)
            compute_task = mk.task("compute", item)
            compute_task.__enter__()
            role_warp = txl.warp_id_in_role()
            compute_wg = role_warp // 4  # WG1 -> 0, WG2 -> 1
            warp_id = role_warp % 4
            wg_bar = compute_wg + 11  # the original's `wg_id + 10`
            row_local = warp_id * 32 + lane_id
            # WG0 -> strip 0 (cols 0:64), WG1 -> strip 1 (cols 64:128)
            strip_off = compute_wg * STRIP_SIZE
            rows = (warp_id * 32, warp_id * 32 + 32)

            gemm_s_ph = txl.PipelineState(1, phase=0)
            lse_ph = txl.PipelineState(1, phase=0)
            gemm_dp_ph = txl.PipelineState(1, phase=0)
            dpsum_ph = txl.PipelineState(1, phase=0)
            dv_done_ph = txl.PipelineState(1, phase=0)
            dk_done_ph = txl.PipelineState(1, phase=0)
            ds_exch_consumed_ph = txl.PipelineState(1, phase=1)

            def fma_scale_sub_f32x2(scores, scale, lse):
                """``scores * scale - lse``, all three packed f32x2."""
                neg_lse = txl.local_scalar("uint64")
                result = txl.local_scalar("uint64")
                sign_mask = txl.bitwise_or(
                    txl.shift_left(txl.uint64(0x80000000), txl.uint64(32)), txl.uint64(0x80000000)
                )
                txl.ptx.xor.b64(neg_lse, lse, sign_mask)
                txl.ptx.fma.rn.f32x2(result, scores, scale, neg_lse)
                return result

            with txl.serial(num_m_tiles_this_n, unroll=False) as i_m_inner:
                i_m = m_tile_start + i_m_inner
                m_st_val = i_m * BLK_M

                # LSE is an independent CTA-local stream: consumed and released
                # as soon as P is formed, while Q_row is released by Phase A.
                mk.take(lse_full, 0, at=(0, lse_ph.phase), owns=R(sLSE))

                # ---- wait Phase A: S^T ready in TMEM ----
                mk.take(s_full, 0, at=(0, gemm_s_ph.phase), owns=tm(strip_off, strip_off + STRIP_SIZE, rows, None))
                txl.ptx.tcgen05.fence__after_thread_sync()
                gemm_s_ph.advance()

                S_strip = txl.alloc_local([STRIP_SIZE], "float32")
                tmem_s_col = TMEM_OFF_A + strip_off
                for stage in range(STRIP_SIZE // 32):
                    tmem_load(32, S_strip, stage * 32, TMEM_OFF_A, 0, tmem_s_col + stage * 32)
                # D=128 aliases dQ with the upper half of S. Match FA4's delayed
                # dS commit: publish the previous tile's dQ-safe token as soon as
                # this warp drained the next tile's S load, before any P math.
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # Port: the S loads before the arrivals and the barrier that release S (records/flash_attention_backward/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                # Port: every lane's S loads before lane 0's arrive (records/flash_attention_backward/plan.md).
                txl.cuda.warp_sync()
                with txl.if_((i_m_inner > 0) & (lane_id == 0)), txl.then_():
                    # The upper half of S (the second warpgroup's strip): the dQ alias.
                    mk.give(s_free, 0, at=(0,), owns=tm(64, txl.Select(compute_wg == 1, 128, 64), rows, None),
                            pred=True)

                # P^T = exp2(S^T * scale_log2 - LSE_log2[m]); the base conversion
                # is hoisted into preprocess.
                P_f16 = txl.alloc_local([STRIP_SIZE], "float16")
                P_f16_u32 = P_f16.view("uint32")
                tmem_p_col = TMEM_OFF_A * 2 + strip_off
                for stage in range(STRIP_SIZE // 32):
                    for j_inner in range(32 // 2):
                        j = stage * (32 // 2) + j_inner
                        lse_pair = txl.alloc_local([2], "float32")
                        txl.ptx.ld.shared.v2.f32(
                            lse_pair[0], lse_pair[1], sLSE.ptr_to([0, strip_off + 2 * j])
                        )
                        scaled_pair = fma_scale_sub_f32x2(
                            txl.cuda.make_float2(S_strip[2 * j], S_strip[2 * j + 1]),
                            txl.cuda.make_float2(txl.float32(scale_log2), txl.float32(scale_log2)),
                            txl.cuda.make_float2(lse_pair[0], lse_pair[1]),
                        )
                        txl.ptx.mov.b32(S_strip[2 * j], txl.cuda.float2_x(scaled_pair))
                        txl.ptx.mov.b32(S_strip[2 * j + 1], txl.cuda.float2_y(scaled_pair))
                        txl.ptx.ex2.approx.ftz.f32(S_strip[2 * j], S_strip[2 * j])
                        txl.ptx.ex2.approx.ftz.f32(S_strip[2 * j + 1], S_strip[2 * j + 1])
                    if causal:
                        # Only the first two Q tiles overlapping this 256-row
                        # K/V cluster can intersect the diagonal. The uniform
                        # branch is hoisted out of the unrolled element loop so
                        # later tiles pay one branch per 32-column stage.
                        with txl.if_(i_m < m_tile_start + BLK_N // BLK_M), txl.then_():
                            key_idx = n_st_cta + row_local
                            for j_inner in range(32 // 2):
                                j = stage * (32 // 2) + j_inner
                                query_idx_0 = m_st_val + strip_off + 2 * j
                                txl.ptx.mov.b32(S_strip[2 * j], txl.if_then_else(
                                    query_idx_0 >= key_idx, S_strip[2 * j], txl.float32(0)
                                ))
                                txl.ptx.mov.b32(S_strip[2 * j + 1], txl.if_then_else(
                                    query_idx_0 + 1 >= key_idx,
                                    S_strip[2 * j + 1],
                                    txl.float32(0),
                                ))
                    for j_inner in range(32 // 2):
                        j = stage * (32 // 2) + j_inner
                        txl.cuda.float22half2(
                            txl.address_of(P_f16[2 * j]), txl.address_of(S_strip[2 * j])
                        )

                    # P aliases S in TMEM: once the first 32-column register
                    # stage is ready, drain both S loads and synchronize the
                    # compute warps before the first store.
                    if stage == 0:
                        txl.ptx.bar.sync(txl.uint32(8), 256)
                        # Port: the other warpgroup's S loads before the P stores over them (records/flash_attention_backward/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()

                    tmem_store(
                        16, P_f16_u32, stage * 16, TMEM_OFF_A, 0,
                        (tmem_p_col + stage * 32) // 2,
                    )
                lse_ph.advance()
                txl.ptx.tcgen05.wait__st.sync.aligned()
                # Port: the P stores before the barrier and strip_ready (records/flash_attention_backward/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.sync(txl.uint32(8), 256)
                # Bridge the generic LSE reads into the async proxy, then publish
                # the release only after the rendezvous ordered every reader.
                with txl.if_(lane_id == 0), txl.then_():
                    mk.give(lse_empty, 0, at=(0,), owns=R(sLSE))

                with txl.if_(elected()), txl.then_():
                    # P (the first warpgroup names its columns 0-64), and on the first tile the rest of S.
                    mk.give(p_full, 0, at=(0,), owns=tm(strip_off, strip_off + txl.Select(
                        (compute_wg == 0) | (i_m_inner == 0), STRIP_SIZE, 0), rows, None), pred=True)

                # ---- Phase B: wait for dPsum and dP^T, read strip ----
                mk.take(dpsum_full, 0, at=(0, dpsum_ph.phase), owns=R(sDPsum))
                mk.take(dp_full, 0, at=(0, gemm_dp_ph.phase),
                        owns=tm(TMEM_OFF_DP + strip_off, TMEM_OFF_DP + strip_off + STRIP_SIZE, rows, None))
                txl.ptx.tcgen05.fence__after_thread_sync()
                gemm_dp_ph.advance()

                dP_strip = txl.alloc_local([STRIP_SIZE], "float32")
                # .f32x2 writes its destination as one packed 64-bit register,
                # so address the same storage in pairs.
                dP_pairs = dP_strip.view("uint64")
                tmem_dp_col = TMEM_OFF_DP + strip_off
                for stage in range(STRIP_SIZE // 32):
                    tmem_load(32, dP_strip, stage * 32, TMEM_OFF_A, 0, tmem_dp_col + stage * 32)

                # dS^T[n,m] = P^T[n,j] * (dP^T[n,j] - dpsum[m])
                for j in range(STRIP_SIZE // 2):
                    dpsum_pair = txl.alloc_local([2], "float32")
                    txl.ptx.ld.shared.v2.f32(
                        dpsum_pair[0], dpsum_pair[1], sDPsum.ptr_to([strip_off + 2 * j])
                    )
                    txl.ptx.sub.rn.ftz.f32x2(
                        dP_pairs[j],
                        txl.cuda.make_float2(dP_strip[2 * j], dP_strip[2 * j + 1]),
                        txl.cuda.make_float2(dpsum_pair[0], dpsum_pair[1]),
                    )
                    txl.ptx.mul.rn.ftz.f32x2(
                        dP_pairs[j],
                        txl.cuda.make_float2(S_strip[2 * j], S_strip[2 * j + 1]),
                        txl.cuda.make_float2(dP_strip[2 * j], dP_strip[2 * j + 1]),
                    )

                dpsum_ph.advance()
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # Port: the dP loads before the barrier that releases them (records/flash_attention_backward/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()

                dS_full_f16 = txl.alloc_local([STRIP_SIZE], "float16")
                for j in range(STRIP_SIZE // 2):
                    txl.cuda.float22half2(
                        txl.address_of(dS_full_f16[2 * j]), txl.address_of(dP_strip[2 * j])
                    )

                txl.ptx.bar.sync(txl.uint32(8), 256)
                # Port: the other warpgroup's dP loads before the dS stores over them (records/flash_attention_backward/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                tmem_store(
                    32, dS_full_f16.view("uint32"), 0, TMEM_OFF_A, 0,
                    (TMEM_OFF_DP * 2 + strip_off) // 2,
                )
                txl.ptx.tcgen05.wait__st.sync.aligned()
                # Port: the dS stores before wg02mma_tmem (records/flash_attention_backward/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                # Port: every lane's dS stores before the elected lane's arrive (records/flash_attention_backward/plan.md).
                txl.cuda.warp_sync()

                # The dK MMA only consumes dS from TMEM: release that dependency
                # before the independent SMEM visibility / DSMEM exchange path.
                with txl.if_(elected()), txl.then_():
                    mk.give(ds_tmem_full, 0, at=(0,), pred=True,
                            owns=tm(TMEM_OFF_DP + strip_off, TMEM_OFF_DP + strip_off + STRIP_SIZE, rows, None))

                # The DSMEM path is independent of dK. The buffer is
                # single-stage, so wait until the preceding dQ MMA stopped
                # reading it before publishing the next tile.
                mk.take(ds_empty, 0, at=(0, ds_exch_consumed_ph.phase),
                        owns=(exch(id_in_pair, mine), exch(id_in_pair, peer), W(dS_send)))
                # The empty barrier orders TCGEN completion; this proxy fence
                # bridges that completed async-proxy read to the generic stores
                # that reuse dS_exch.
                txl.ptx.fence.proxy.async_.shared__cta()
                ds_exch_consumed_ph.advance()
                # Logical (row, col) into the swizzled tile: the composed layout
                # re-applies the xor the original spells by hand with a signed
                # stride table (`RowiseSwizzleOffset`).
                with txl.if_(compute_wg == id_in_pair):
                    with txl.then_():
                        for ni in range(STRIP_SIZE // 8):
                            txl.ptx.st.weak.shared__cta.b128(
                                dS_exch.ptr_to(id_in_pair * CTA_N + row_local, ni * 8),
                                dS_full_f16.view("uint128")[ni],
                            )
                    with txl.else_():
                        for ni in range(STRIP_SIZE // 8):
                            txl.ptx.st.weak.shared__cta.b128(
                                dS_send.ptr_to(row_local, ni * 8),
                                dS_full_f16.view("uint128")[ni],
                            )

                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.sync(txl.uint32(8), 256)

                # This fence/rendezvous bridges both the dS stores used by the
                # DSMEM copy and the completed generic dPsum reads.
                with txl.if_(lane_id == 0), txl.then_():
                    mk.give(dpsum_empty, 0, at=(0,), owns=R(sDPsum))

                # The sender WG starts the peer copy directly. Its source has
                # independent storage, so the load warp can reuse dO as soon as
                # Phase C commits, without a relay-warp drain.
                with txl.if_((compute_wg != id_in_pair) & (warp_id == 0) & (lane_id == 0)), txl.then_():
                    peer_cta = 1 - id_in_pair
                    ds_copy_bytes = CTA_N * B_N * DTYPE_SIZE
                    # mapa writes its result, so the peer-window addresses are
                    # computed into registers first.
                    remote_mbar = txl.local_scalar("uint32")
                    txl.ptx.mapa.shared__cluster.u32(
                        remote_mbar,
                        txl.cuda.cvta_generic_to_shared(ds_exch_mbar.ptr_to([0])),
                        txl.uint32(peer_cta),
                    )
                    remote_dst = txl.local_scalar("uint32")
                    txl.ptx.mapa.shared__cluster.u32(
                        remote_dst,
                        txl.cuda.cvta_generic_to_shared(dS_exch.ptr_to(id_in_pair * CTA_N, 0)),
                        txl.uint32(peer_cta),
                    )
                    # This CTA's own rows, stored by its warpgroup before the barrier, with the arming arrive.
                    mk.give(ds_full, 0, at=(0,), owns=exch(id_in_pair, mine), completion="target",
                            tx=ds_copy_bytes)
                    txl.ptx[BULK_S2C](
                        remote_dst,
                        dS_send.ptr_to(0, 0),
                        txl.uint32(ds_copy_bytes),
                        remote_mbar,
                    )
                    # The copy: the peer's rows it writes and its source.
                    mk.give(ds_full, 0, at=(0,), owns=(exch(id_in_pair, peer), W(dS_send)), completion="target")

            # ---- two-stage dKV epilogue ----
            # Both compute WGs split dV by 64-column halves, then dK the same
            # way. Stage 0 overlaps the MMA dK/dQ tail.
            def epilogue_stage(done_bar, done_ph, tmem_off, epi_tile, epi_buffer, tensormap, scale_by=None):
                # This warpgroup's 64 columns of the CTA's 128 output rows.
                mk.take(launcher, (item + 1) * ids_per_cta - (1 if tensormap is dk_map else 2),
                        owns=W(col_box(tensormap, compute_wg * EPI_N, EPI_N, n_st_cta, CTA_N)))
                mk.take(done_bar, 0, at=(0, done_ph.phase), owns=(
                    tm(tmem_off + compute_wg * EPI_N, tmem_off + compute_wg * EPI_N + EPI_N, rows, None),
                    W(epi_buffer)))
                txl.ptx.tcgen05.fence__after_thread_sync()
                done_ph.advance()
                acc = txl.alloc_local([EPI_N], "float32")
                acc_pairs = acc.view("uint64")
                out = txl.alloc_local([EPI_N], "float16")
                tmem_load(64, acc, 0, TMEM_OFF_A, 0, tmem_off + compute_wg * EPI_N)
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for j in range(EPI_N // 2):
                    if scale_by is not None:
                        txl.ptx.mul.rn.ftz.f32x2(
                            acc_pairs[j],
                            txl.cuda.make_float2(acc[2 * j], acc[2 * j + 1]),
                            txl.cuda.make_float2(txl.float32(scale_by), txl.float32(scale_by)),
                        )
                    txl.cuda.float22half2(txl.address_of(out[2 * j]), txl.address_of(acc[2 * j]))
                for ni in range(EPI_N // 8):
                    txl.ptx.st.weak.shared__cta.b128(
                        epi_tile[compute_wg].ptr_to(row_local, ni * 8),
                        out.view("uint128")[ni],
                    )
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.sync(txl.cast(wg_bar, "uint32"), 128)
                with txl.if_((warp_id == 0) & (lane_id == 0)), txl.then_():
                    tma_s2g(
                        4, epi_tile[compute_wg].ptr_to(0, 0), tensormap,
                        compute_wg * EPI_N, n_st_cta, h_idx, b_idx,
                    )
                with txl.if_(warp_id == 0), txl.then_():
                    txl.ptx.bar.arrive(txl.cast(wg_bar, "uint32"), 160)
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.sync(txl.cast(wg_bar, "uint32"), 160)

            epilogue_stage(dv_full, dv_done_ph, TMEM_OFF_B, dV_epi, V_smem, dv_map)
            epilogue_stage(dk_full, dk_done_ph, TMEM_OFF_C, dK_epi, K_smem, dk_map, softmax_scale)
            # Keep both terminal dV/dK stores asynchronous but in one explicit
            # bulk group so their lifetime stays visible; neither source is
            # reused.
            with txl.if_((warp_id == 0) & (lane_id == 0)), txl.then_():
                txl.ptx.cp.async_.bulk.commit_group()
            # Port: the accumulator loads before the deallocation's barrier (records/flash_attention_backward/plan.md).
            txl.ptx.tcgen05.fence__before_thread_sync()
            compute_task.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(5), 416)

        # ================================================================
        # WG0: dQ reduce (TMEM -> SMEM -> TMA reduce)
        # ================================================================
        with dq_reduce:
            txl.ptx.barrier.sync(txl.uint32(5), 416)
            reduce_task = mk.task("dq_reduce", item)
            reduce_task.__enter__()
            mk.take(launcher, item * ids_per_cta + ids_per_cta - 5, owns=W(dQ_smem))
            warp_id = txl.warp_id_in_role()
            row_local = warp_id * 32 + lane_id
            rows = (warp_id * 32, warp_id * 32 + 32)
            gemm_dq_ph = txl.PipelineState(1, phase=0)

            with txl.serial(num_m_tiles_this_n, unroll=False) as i_m_inner:
                m_st_val = (m_tile_start + i_m_inner) * BLK_M

                mk.take(dq_full, 0, at=(0, gemm_dq_ph.phase), owns=tm(64, 128, rows, None))
                txl.ptx.tcgen05.fence__after_thread_sync()
                gemm_dq_ph.advance()

                # Datapath-B readback is a physical (128, 64) image of the
                # logical (64, 128) dQ tile.
                dQ_full = txl.alloc_local([64], "float32")
                tmem_load(32, dQ_full, 32, TMEM_OFF_DQ, warp_id * 32, 0)
                tmem_load(32, dQ_full, 0, TMEM_OFF_DQ, warp_id * 32, 32)

                # Drain dQ before releasing the shared dP/dQ region.
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # Port: the dQ loads before dq_tmem_free (records/flash_attention_backward/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.cuda.warp_sync()
                with txl.if_(elected()), txl.then_():
                    mk.give(dq_free, 0, at=(0,), owns=tm(64, 128, rows, None), pred=True)

                m_st_cta = m_st_val + id_in_pair * DQ_M_PER_CTA
                # The CTA's 64 rows of the tile's dQ accumulator (TMA reduce-add).
                mk.take(launcher, take_id(m_st_val, 5),
                        owns=ADD(col_box(dq_map, 0, HEAD_DIM, m_st_cta, DQ_M_PER_CTA)))
                # Materialize elect_sync while all 32 lanes are converged.
                dq_reduce_elected = txl.local_scalar("uint32", init=txl.cuda.elect_sync())

                for stage in range(DQ_REDUCE_ITERS):
                    smem_slot = stage % DQ_STAGES
                    dq_reg_st = ((stage + DQ_REDUCE_ITERS // 2) % DQ_REDUCE_ITERS) * DQ_RED_N
                    for chunk in range(DQ_RED_N // 4):
                        txl.ptx.st.weak.shared__cta.b128(
                            dQ_smem.ptr_to([smem_slot, chunk * BLK_M * 4 + row_local * 4]),
                            dQ_full.view("uint128")[(dq_reg_st + chunk * 4) // 4],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.warpgroup_sync(4)

                    with txl.if_(warp_id == 0), txl.then_():
                        with txl.if_(dq_reduce_elected != txl.uint32(0)), txl.then_():
                            txl.ptx[TMA_S2G_REDUCE.format(dim=4, redop="add")](
                                txl.address_of(dq_map),
                                0,
                                m_st_cta + stage * DQ_ROWS_PER_STAGE,
                                h_idx,
                                b_idx,
                                dQ_smem.ptr_to([smem_slot, 0]),
                            )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group(DQ_STAGES - 1)
                    txl.cuda.warpgroup_sync(4)

            # Wait for all pending TMA reduces
            with txl.if_(warp_id == 0), txl.then_():
                txl.ptx.cp.async_.bulk.wait_group(0)
            txl.cuda.warpgroup_sync(4)
            reduce_task.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(5), 416)

    # fmt: on
    return kernel


def get_kernel(kernel, batch_size, seq_len, num_heads, head_dim=128, is_causal=False, *, backend_config=None):
    """One kernel of the pipeline: ``preprocess``, ``core`` or ``cast`` (the original's get_kernel returns the core)."""
    scale = 1.0 / math.sqrt(head_dim)
    if kernel == "preprocess":
        return build_preprocess(batch_size, seq_len, num_heads, head_dim, backend_config=backend_config).func
    if kernel == "cast":
        return build_cast_f32_to_f16(batch_size, seq_len, num_heads, head_dim, scale,
                                     backend_config=backend_config).func
    return build_kernel(batch_size, num_heads, seq_len, head_dim, causal=is_causal, attention_scale=scale,
                        backend_config=backend_config).func
