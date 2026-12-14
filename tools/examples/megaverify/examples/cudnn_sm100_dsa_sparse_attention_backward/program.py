# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 DSA sparse attention backward (row statistics, main backward, dKV conversion, sink gradient)
decomposed into Tasks; see records/cudnn_sm100_dsa_sparse_attention_backward/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.dsa._sparse_attention_backward import spec
from tirx_kernels.ported.cudnn.dsa._sparse_attention_backward.kernel import (
    BAR_COMPUTE_SYNC,
    BAR_LOAD_KV_SYNC,
    BAR_REDUCE_SYNC,
    BAR_T2R_DKV01_DONE,
    BAR_T2R_DKV23_DONE,
    BAR_T2R_DKV4_DONE,
    BAR_TMEM_ALLOC,
    BAR_TMEM_DEALLOC,
    BWD_THREADS,
    BWD_WARPS,
    COMPUTE_WARPS,
    DSINK_BLOCK_Q,
    DSINK_THREADS,
    EMPTY_WARP,
    LOAD_KV_WARPS,
    LOAD_WARP,
    MMA_WARP,
    REDUCE_WARPS,
    REGS_COMPUTE,
    REGS_EMPTY,
    REGS_LOAD,
    REGS_LOAD_KV,
    REGS_MMA,
    REGS_REDUCE,
    SUM_ODO_ELEM_PER_LOAD,
    SUM_ODO_THREADS_D,
    SUM_ODO_THREADS_Q,
    TMA_G2S,
    TMA_S2G,
    TMEM_ALLOC_COLUMNS,
    TMEM_DKV0_OFFSET,
    TMEM_DKV1_OFFSET,
    TMEM_DKV2_D512_OFFSET,
    TMEM_DKV2_D576_OFFSET,
    TMEM_DKV3_OFFSET,
    TMEM_DKV4_OFFSET,
    TMEM_DP_OFFSET,
    TMEM_DQ0_OFFSET,
    TMEM_DQ1_OFFSET,
    TMEM_DQ2_OFFSET,
    TMEM_DQ3_OFFSET,
    TMEM_DQ4_OFFSET,
    TMEM_S_OFFSET,
    _ADD_WIDE,
    _CVT_NARROW,
    _CVT_PACK,
    _CVT_WIDE,
    _ELEM,
    _IDESC,
    _MUL_HALF,
    _butterfly_sum_f32,
    _desc_at,
    _desc_base,
    _gemm,
    _log2_soft,
    _tile_byte,
)

R, W, ADD = mk.permission.R, mk.permission.W, mk.permission.ADD


def _bwd_load(
    desc_q,
    desc_do,
    desc_dq,
    smem,
    off_q,
    off_do,
    off_lse,
    off_sum,
    ws,
    p_qdo,
    p_lse,
    p_sum,
    token,
    head_block,
    plane,
    lane,
    head_dim,
    head_dim_v,
    num_head,
    block,
    launcher,
    qdo_empty_link,
    qdo_full_link,
    qdo_smem,
    stats_links,
):
    """Role `load` (warp 17), with the plan's markers."""
    (lse_empty_link, lse_full_link, lse_cells), (sum_empty_link, sum_full_link, sum_cells) = stats_links
    q_bytes = block * head_dim * 2
    do_bytes = block * head_dim_v * 2
    for desc in (desc_q, desc_do, desc_dq):
        txl.ptx.prefetch.tensormap(txl.address_of(desc))

    heads = (head_block * block, txl.min(head_block * block + block, num_head))
    qdo_leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
    with txl.if_(qdo_leader != txl.uint32(0)), txl.then_():
        mk.take(qdo_empty_link, 0, at=(0, 1), owns=qdo_smem)
        # The token's Q and dO boxes.
        mk.take(launcher, 1, owns=(R((desc_q, (0, head_dim), heads, (token, token + 1))),
                                   R((desc_do, (0, head_dim_v), heads, (token, token + 1)))))
        for b in range(head_dim // 64):
            txl.ptx[TMA_G2S](
                smem.ptr_to([_tile_byte(off_q, 0, b * 64)]),
                txl.address_of(desc_q),
                txl.int32(b * 64),
                head_block * block,
                token,
                p_qdo.full.buf.ptr_to([0]),
                txl.uint64(0),
            )
        for b in range(head_dim_v // 64):
            txl.ptx[TMA_G2S](
                smem.ptr_to([_tile_byte(off_do, 0, b * 64)]),
                txl.address_of(desc_do),
                txl.int32(b * 64),
                head_block * block,
                token,
                p_qdo.full.buf.ptr_to([0]),
                txl.uint64(0),
            )
        # Port: the source arms qdo_full (arrive.expect_tx) before its copies (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
        mk.give(qdo_full_link, 0, at=(0,), completion="target", tx=q_bytes + do_bytes, owns=qdo_smem)

    slot = token * num_head + head_block * block
    ignore_src = txl.ptx.pred(lane * 2 >= txl.int32(num_head))
    # This lane's two rows of each workspace plane (none past the heads: ignore-src).
    first = txl.min(lane * 2, num_head - head_block * block)
    last = txl.min(lane * 2 + 2, num_head - head_block * block)
    mk.take(lse_empty_link, 0, at=(0, 1), owns=W(lse_cells))
    mk.take(launcher, 2, owns=R(ws[plane + slot + first : plane + slot + last]))
    txl.ptx["cp.async.ca.shared.global"](
        smem.ptr_to([off_lse + lane * 8]), ws.ptr_to([plane + slot + lane * 2]), 8, ignore_src
    )
    mk.give(lse_full_link, 0, at=(0,), completion="cp_async", owns=W(lse_cells))

    mk.take(sum_empty_link, 0, at=(0, 1), owns=W(sum_cells))
    mk.take(launcher, 3, owns=R(ws[slot + first : slot + last]))
    txl.ptx["cp.async.ca.shared.global"](
        smem.ptr_to([off_sum + lane * 8]), ws.ptr_to([slot + lane * 2]), 8, ignore_src
    )
    mk.give(sum_full_link, 0, at=(0,), completion="cp_async", owns=W(sum_cells))


def _gather_or_zero(smem, addr, kv, row, col, src_row, head_dim, live):
    """One lane's 128-bit slot of one gathered KV row, or a zero fill (the original's)."""
    if live is None:
        txl.ptx["cp.async.cg.shared.global"](
            smem.ptr_to([addr]), kv.ptr_to([src_row * head_dim + col]), 16, 16
        )
        return
    with txl.if_(live):
        with txl.then_():
            txl.ptx["cp.async.cg.shared.global"](
                smem.ptr_to([addr]), kv.ptr_to([src_row * head_dim + col]), 16, 16
            )
        with txl.else_():
            txl.ptx["st.shared.v4.b32"](
                smem.ptr_to([addr]), txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0)
            )


def _bwd_load_kv(
    kv,
    topk_idxs,
    smem,
    off_k,
    p_k,
    tile_count,
    topk,
    token,
    tid,
    lane,
    head_dim,
    seqlen_kv,
    max_topk,
    has_topk_length,
    block,
    launcher,
    k_empty_link,
    k_full_link,
    k_smem,
):
    """Role `load_KV` (warps 0-3), with the plan's markers."""
    lwarp = tid // 32  # 0..3 within the role
    rows_per_warp = block // 4
    groups = head_dim // 64
    full_tiles = (topk % txl.int32(block)) == txl.int32(0)  # :1344

    lane0_rd = txl.local_scalar("uint32")
    txl.assign(lane0_rd, txl.cast(lane == txl.int32(0), "uint32"))

    def read_indices(tile_index):
        """This warp's 16 top-k indices, read by lane 0 and broadcast."""
        r = txl.alloc_local([16], "int32")
        for i in range(rows_per_warp):
            row = i * 4 + lwarp
            gidx = tile_index * txl.int32(block) + txl.int32(row)
            v = txl.local_scalar("int32", init=txl.int32(-1))
            if max_topk % block:
                issue = (lane == 0) & (gidx < txl.int32(max_topk))
            else:
                issue = lane0_rd
            txl.ptx["ld.global.b32"](v, topk_idxs.ptr_to([token * max_topk + gidx]), pred=issue)
            bc = txl.local_scalar("int32")
            txl.ptx.shfl_sync.idx.b32(bc, v, txl.uint32(0), txl.uint32(31), txl.uint32(0xFFFFFFFF))
            txl.assign(r[i], bc)
        return r

    def sources(tile_index, r, is_first):
        """The KV slots this lane copies for the tile's rows (none where it stores zeros)."""
        owns = ()
        for i in range(rows_per_warp):
            row = i * 4 + lwarp
            gidx = tile_index * txl.int32(block) + txl.int32(row)
            src_row = r[i]
            if has_topk_length:
                live = (gidx < topk) if is_first else None
            else:
                live = (gidx < topk) & (src_row >= txl.int32(0))
            base = txl.max(src_row, 0) * head_dim
            width = 8 if live is None else txl.if_then_else(live, 8, 0)
            cols = [lane // txl.int32(8) * txl.int32(64) + j * 256 + (lane % txl.int32(8)) * txl.int32(8)
                    for j in range(2)]
            if groups == 9:
                cols.append(txl.int32(8 * 64) + (lane % txl.int32(8)) * txl.int32(8))
            for k, col in enumerate(cols):
                w = width if k < 2 else txl.if_then_else(lane < txl.int32(8), width, 0)
                owns += (R(kv[base + col : base + col + w]),)
        return owns

    def gather_rows(tile_index, r, is_first):
        """One tile's 64 rows (the original's)."""
        for i in range(rows_per_warp):
            row = i * 4 + lwarp
            gidx = tile_index * txl.int32(block) + txl.int32(row)
            src_row = r[i]
            if has_topk_length:
                live = (gidx < topk) if is_first else None
            else:
                live = (gidx < topk) & (src_row >= txl.int32(0))
            for j in range(2):
                g = lane // txl.int32(8) + txl.int32(j * 4)
                slot = (lane % txl.int32(8)) * txl.int32(8)
                col = g * txl.int32(64) + slot
                _gather_or_zero(
                    smem, _tile_byte(off_k, row, col), kv, row, col, src_row, head_dim, live
                )
            if groups == 9:
                with txl.if_(lane < txl.int32(8)), txl.then_():
                    slot = (lane % txl.int32(8)) * txl.int32(8)
                    tcol = txl.int32(8 * 64) + slot
                    _gather_or_zero(
                        smem, _tile_byte(off_k, row, tcol), kv, row, tcol, src_row, head_dim, live
                    )

    def publish():
        """Drain the gather and hand the tile to the MMA warp."""
        txl.ptx["cp.async.commit_group"]()
        txl.ptx["cp.async.wait_group"](txl.int32(0))
        txl.ptx["fence.proxy.async.shared::cta"]()
        txl.ptx.bar.sync(txl.uint32(BAR_LOAD_KV_SYNC[0]), txl.uint32(BAR_LOAD_KV_SYNC[1]))
        mk.give(k_full_link, 0, at=(0,), owns=k_smem)

    def acquire(st):
        mk.take(k_empty_link, 0, at=(0, st.phase ^ 1), owns=k_smem)

    # The token's top-k indices (lane 0 reads them).
    mk.take(launcher, 4, owns=R(topk_idxs[token * max_topk : token * max_topk
                                          + txl.min(tile_count * block, max_topk)]))
    st = txl.PipelineState(1, phase=0)
    tile_index = txl.local_scalar("int32", init=tile_count - txl.int32(1))

    r0 = read_indices(tile_index)
    acquire(st)
    with txl.if_(full_tiles):
        with txl.then_():
            mk.take(launcher, 5, owns=sources(tile_index, r0, is_first=False))
            gather_rows(tile_index, r0, is_first=False)
        with txl.else_():
            mk.take(launcher, 5, owns=sources(tile_index, r0, is_first=True))
            gather_rows(tile_index, r0, is_first=True)
    publish()
    st.advance()
    txl.assign(tile_index, tile_index - txl.int32(1))

    with txl.while_(tile_index >= txl.int32(0)):
        r = read_indices(tile_index)
        acquire(st)
        mk.take(launcher, 5, owns=sources(tile_index, r, is_first=False))
        gather_rows(tile_index, r, is_first=False)
        publish()
        st.advance()
        txl.assign(tile_index, tile_index - txl.int32(1))


def make_bwd_kernel(*, head_dim, num_head, dtype, max_topk, has_topk_length, backend_config=None):
    """The main backward kernel (the original's ``make_bwd_kernel``) with the plan's markers."""
    spec.check_dispatch(
        {
            "head_dim": head_dim,
            "num_head": num_head,
            "dtype": dtype,
            "topk_mode": "full",
            "sink_mode": "normal",
            "has_topk_length": has_topk_length,
        }
    )
    head_dim_v = spec.head_dim_v_for(head_dim)
    elem = _ELEM[dtype]
    block = spec.BLOCK_TILE
    idesc = _IDESC[dtype]
    head_blocks = (num_head + block - 1) // block

    @txl.kernel()
    def bwd(
        desc_q: txl.Ptr(txl.TensorMap),
        desc_do: txl.Ptr(txl.TensorMap),
        desc_dq: txl.Ptr(txl.TensorMap),
        kv: txl.Tensor((txl.int64(),), elem),
        dq: txl.Tensor((txl.int64(),), elem),
        ws_dkv: txl.Tensor((txl.int64(),), "float32"),
        topk_idxs: txl.Tensor((txl.int64(),), "int32"),
        topk_length: txl.Tensor((txl.int64(),), "int32"),
        ws: txl.Tensor((txl.int64(),), "float32"),
        seqlen_q: "int32",
        seqlen_kv: "int32",
        plane: "int32",
        scale: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=[seqlen_q, (num_head + block - 1) // block, 1], block=BWD_WARPS * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        token, head_block, _z = txl.cta_id()
        tid = txl.thread_id()
        txl.keep_alive(dq.data)
        launcher = mk.link()
        cta = token * head_blocks + head_block
        # The token's dQ rows of this head block.
        dq_rows = (token * (num_head * head_dim) + head_block * block * head_dim,
                   token * (num_head * head_dim) + txl.min(head_block * block + block, num_head) * head_dim)

        if has_topk_length:
            topk = txl.local_scalar("int32")
            txl.ptx["ld.global.b32"](topk, topk_length.ptr_to([token]))
        else:
            txl.keep_alive(topk_length.data)
            topk = txl.local_scalar("int32", init=txl.int32(max_topk))

        with txl.if_(topk <= txl.int32(0)), txl.then_():
            zero_dq = mk.task("zero_dq", cta)
            zero_dq.__enter__()
            mk.take(launcher, 0, owns=W(dq[dq_rows[0] : dq_rows[1]]))
            i = txl.local_scalar("int32", init=tid)
            with txl.while_(i < txl.int32(head_dim * block)):
                head_offset = i // txl.int32(head_dim)
                dim_idx = i % txl.int32(head_dim)
                head_idx = head_block * block + head_offset
                with txl.if_(head_idx < txl.int32(num_head)), txl.then_():
                    zero = txl.local_scalar("uint16", init=txl.uint16(0))
                    txl.ptx["st.global.b16"](
                        dq.ptr_to([token * (num_head * head_dim) + head_idx * head_dim + dim_idx]),
                        zero,
                    )
                txl.assign(i, i + txl.int32(BWD_THREADS))
            zero_dq.__exit__(None, None, None)

        with txl.if_(topk > txl.int32(0)), txl.then_():
            txl.keep_alive(ws_dkv.data)
            tile_count = (topk + txl.int32(block - 1)) // txl.int32(block)

            dkv2_offset = TMEM_DKV2_D576_OFFSET if head_dim > 512 else TMEM_DKV2_D512_OFFSET
            war_gen_a = BAR_T2R_DKV23_DONE if head_dim > 512 else BAR_T2R_DKV4_DONE
            war_gen_b = BAR_T2R_DKV4_DONE if head_dim > 512 else BAR_T2R_DKV01_DONE
            tail = head_dim - 512

            q_bytes = block * head_dim * 2
            do_bytes = block * head_dim_v * 2
            p_bytes = block * block * 2
            OFF_Q = 1024
            OFF_K = OFF_Q + q_bytes
            OFF_DO = OFF_K + q_bytes
            OFF_P = OFF_DO + do_bytes
            OFF_DS = OFF_P + p_bytes
            OFF_LSE = OFF_DS + p_bytes
            OFF_SUM = OFF_LSE + block * 4
            shared_bytes = OFF_SUM + block * 4
            OFF_DQ = OFF_K
            OFF_DQ4 = OFF_K + 2 * p_bytes

            smem = txl.alloc_tensor((shared_bytes,), "uint8", scope="shared.dyn", align=1024)
            pool = txl.smem_pool(base=smem)
            smem_base = txl.local_scalar("uint32")
            txl.assign(smem_base, txl.cuda.cvta_generic_to_shared(smem.ptr_to([0])))

            p_qdo = txl.Pipeline(pool, 1, full="tma", empty="tcgen05", init_full=1, init_empty=1)
            p_k = txl.Pipeline(pool, 1, full="mbar", empty="tcgen05", init_full=128, init_empty=1)
            p_lse = txl.Pipeline(pool, 1, full="mbar", empty="mbar", init_full=32, init_empty=128)
            p_sum = txl.Pipeline(pool, 1, full="mbar", empty="mbar", init_full=32, init_empty=128)
            p_s = txl.Pipeline(pool, 1, full="tcgen05", empty="mbar", init_full=1, init_empty=128)
            p_dp = txl.Pipeline(pool, 1, full="tcgen05", empty="mbar", init_full=1, init_empty=128)
            p_dq = txl.Pipeline(pool, 1, full="tcgen05", empty="mbar", init_full=1, init_empty=128)
            p_p = txl.Pipeline(pool, 1, full="mbar", empty="tcgen05", init_full=128, init_empty=1)
            p_ds = txl.Pipeline(pool, 1, full="mbar", empty="tcgen05", init_full=128, init_empty=1)
            p_dkv = txl.Pipeline(pool, 2, full="tcgen05", empty="mbar", init_full=1, init_empty=256)

            tmem_hold = pool.alloc((1,), "int32", align=4)

            # The Q/dO, K, LSE and sum buffers and the dQ staging move between the Tasks of a CTA through links
            # (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
            lse_full_link = mk.link(mk.contracts.Mbarrier, p_lse.full)
            lse_empty_link = mk.link(mk.contracts.Mbarrier, p_lse.empty)
            sum_full_link = mk.link(mk.contracts.Mbarrier, p_sum.full)
            sum_empty_link = mk.link(mk.contracts.Mbarrier, p_sum.empty)
            lse_cells, sum_cells = smem[OFF_LSE:OFF_SUM], smem[OFF_SUM:shared_bytes]
            qdo_full_link = mk.link(mk.contracts.Mbarrier, p_qdo.full)
            qdo_empty_link = mk.link(mk.contracts.Mbarrier, p_qdo.empty)
            k_full_link = mk.link(mk.contracts.Mbarrier, p_k.full)
            k_empty_link = mk.link(mk.contracts.Mbarrier, p_k.empty)
            dq_full_link = mk.link(mk.contracts.Mbarrier, p_dq.full)
            # The roles' TMEM and shared hand-offs (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
            dq_empty_link = mk.link(mk.contracts.Mbarrier, p_dq.empty)
            s_full_link = mk.link(mk.contracts.Mbarrier, p_s.full)
            s_empty_link = mk.link(mk.contracts.Mbarrier, p_s.empty)
            dp_full_link = mk.link(mk.contracts.Mbarrier, p_dp.full)
            dp_empty_link = mk.link(mk.contracts.Mbarrier, p_dp.empty)
            p_full_link = mk.link(mk.contracts.Mbarrier, p_p.full)
            p_empty_link = mk.link(mk.contracts.Mbarrier, p_p.empty)
            ds_full_link = mk.link(mk.contracts.Mbarrier, p_ds.full)
            ds_empty_link = mk.link(mk.contracts.Mbarrier, p_ds.empty)
            dkv_full_link = mk.link(mk.contracts.Mbarrier, p_dkv.full)
            dkv_empty_link = mk.link(mk.contracts.Mbarrier, p_dkv.empty)
            # The reduce warps return a generation's dKV columns at its named barrier (288 threads): their
            # bar.arrive, the MMA warp's bar.sync (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md); each barrier of the source is its own link.
            dkv_done = {bar[0]: mk.link(mk.contracts.NamedBarrier, count=bar[1])
                        for bar in (BAR_T2R_DKV01_DONE, BAR_T2R_DKV4_DONE, BAR_T2R_DKV23_DONE)}
            staging_bytes = 2 * p_bytes + (p_bytes if tail else 0)

            def region(offset, size):
                return W(smem[offset : offset + size])

            qdo_smem = (region(OFF_Q, q_bytes), region(OFF_DO, do_bytes))
            k_smem = region(OFF_K, q_bytes)
            staging = region(OFF_DQ, staging_bytes)

            def k_rest(cut):
                """``sK``, less the dQ staging at its start when ``cut`` (the last tile's release)."""
                return W(smem[OFF_K + txl.if_then_else(cut, staging_bytes, 0) : OFF_K + q_bytes])

            mk.give(qdo_empty_link, 0, at=(0, 1), completion="init", owns=qdo_smem)
            mk.give(k_empty_link, 0, at=(0, 1), completion="init", owns=k_smem)
            mk.give(lse_empty_link, 0, at=(0, 1), completion="init", owns=W(lse_cells))
            mk.give(sum_empty_link, 0, at=(0, 1), completion="init", owns=W(sum_cells))

            def tmem(first, last, lanes=((0, 128),)):
                return tuple(W((tmem_hold, lo, hi, first, last)) for lo, hi in lanes)

            # S and dP share columns 0-63: S in the first 16 lanes of each quarter, dP in the other 16.
            s_cols = tmem(TMEM_S_OFFSET, TMEM_S_OFFSET + 64, tuple((q * 32, q * 32 + 16) for q in range(4)))
            dp_cols = tmem(TMEM_DP_OFFSET, TMEM_DP_OFFSET + 64, tuple((q * 32 + 16, q * 32 + 32) for q in range(4)))

            def dkv_cols(*offsets):
                return sum((tmem(off, off + 64) for off in offsets), ())

            dkv01_cols = dkv_cols(TMEM_DKV0_OFFSET, TMEM_DKV1_OFFSET)
            dkv4_cols = dkv_cols(TMEM_DKV4_OFFSET)
            dkv23_cols = dkv_cols(dkv2_offset, TMEM_DKV3_OFFSET)
            p_smem, ds_smem = region(OFF_P, p_bytes), region(OFF_DS, p_bytes)
            mk.give(s_empty_link, 0, at=(0, 1), completion="init", owns=s_cols)
            mk.give(dp_empty_link, 0, at=(0, 1), completion="init", owns=dp_cols)
            mk.give(p_empty_link, 0, at=(0, 1), completion="init", owns=p_smem)
            mk.give(ds_empty_link, 0, at=(0, 1), completion="init", owns=ds_smem)
            mk.give(dq_empty_link, 0, at=(0, 1), completion="init", owns=())
            for stage in range(2):
                mk.give(dkv_empty_link, stage, at=(stage, 1), completion="init", owns=())
            txl.ptx["fence.mbarrier_init.release.cluster"]()
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(BWD_THREADS))

            dq_columns = (TMEM_DQ0_OFFSET, (TMEM_DQ4_OFFSET if tail else TMEM_DQ3_OFFSET) + 64)
            # What dq_full gives the dQ epilogue: the staging and the dQ columns.
            dq_payload = (staging, W((tmem_hold, 0, 128) + dq_columns))

            sp = txl.specialize(chain_dispatch=True)
            r_load = sp.role("load", warps=[LOAD_WARP], regs=REGS_LOAD)
            r_mma = sp.role("mma", warps=[MMA_WARP], regs=REGS_MMA)
            r_compute = sp.role("compute", warps=list(COMPUTE_WARPS), regs=REGS_COMPUTE)
            r_reduce = sp.role("reduce", warps=list(REDUCE_WARPS), regs=REGS_REDUCE)
            r_loadkv = sp.role("load_kv", warps=list(LOAD_KV_WARPS), regs=REGS_LOAD_KV)
            r_empty = sp.role("empty", warps=[EMPTY_WARP, EMPTY_WARP + 1], regs=REGS_EMPTY)

            lane = tid % 32

            with r_load, mk.task("load", cta):
                _bwd_load(
                    desc_q,
                    desc_do,
                    desc_dq,
                    smem,
                    OFF_Q,
                    OFF_DO,
                    OFF_LSE,
                    OFF_SUM,
                    ws,
                    p_qdo,
                    p_lse,
                    p_sum,
                    token,
                    head_block,
                    plane,
                    lane,
                    head_dim,
                    head_dim_v,
                    num_head,
                    block,
                    launcher,
                    qdo_empty_link,
                    qdo_full_link,
                    qdo_smem,
                    ((lse_empty_link, lse_full_link, lse_cells), (sum_empty_link, sum_full_link, sum_cells)),
                )

            with r_mma:
                # TMEM is allocated, published and deallocated outside the roles' Tasks (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                txl.ptx.bar.sync(txl.uint32(BAR_TMEM_ALLOC[0]), txl.uint32(BAR_TMEM_ALLOC[1]))
                tcol = txl.local_scalar("uint32")
                txl.ptx.ld.shared.b32(tcol, tmem_hold.ptr_to([0]))
                mma_task = mk.task("mma", cta)
                mma_task.__enter__()
                # The dKV columns (d 512: dKV2's apart) and dQ's.
                mk.take(launcher, 0, owns=dkv01_cols + (() if tail else dkv23_cols[:1]) + dq_payload[1:])
                t_s = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_S_OFFSET))
                t_dp = txl.cuda.get_tmem_addr(tcol, txl.uint32(16), txl.uint32(TMEM_DP_OFFSET))

                t_dkv = [
                    txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(off))
                    for off in (TMEM_DKV0_OFFSET, TMEM_DKV1_OFFSET)
                ]
                t_dkv4 = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_DKV4_OFFSET))
                t_dkv23 = [
                    txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(off))
                    for off in (dkv2_offset, TMEM_DKV3_OFFSET)
                ]
                t_dq = [
                    txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(off))
                    for off in (TMEM_DQ0_OFFSET, TMEM_DQ1_OFFSET, TMEM_DQ2_OFFSET, TMEM_DQ3_OFFSET)
                ]
                t_dq4 = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_DQ4_OFFSET))

                D_WIDE = _desc_base(512, 64)
                D_NARROW_K = _desc_base(0, 64)
                d_q_k = _desc_at(D_WIDE, smem_base + txl.uint32(OFF_Q))
                d_k_k = _desc_at(D_WIDE, smem_base + txl.uint32(OFF_K))
                d_do_k = _desc_at(D_WIDE, smem_base + txl.uint32(OFF_DO))
                d_p_k = _desc_at(D_NARROW_K, smem_base + txl.uint32(OFF_P))
                d_ds_k = _desc_at(D_NARROW_K, smem_base + txl.uint32(OFF_DS))
                d_ds_mn = _desc_at(D_WIDE, smem_base + txl.uint32(OFF_DS))
                d_do_mn = [
                    _desc_at(D_WIDE, smem_base + txl.uint32(OFF_DO + b * 16384)) for b in range(4)
                ]
                d_q_mn = [
                    _desc_at(D_WIDE, smem_base + txl.uint32(OFF_Q + b * 16384)) for b in range(5)
                ]
                d_k_mn = [
                    _desc_at(D_WIDE, smem_base + txl.uint32(OFF_K + b * 16384)) for b in range(5)
                ]

                lane0 = txl.local_scalar("uint32", init=txl.cuda.elect_sync())

                st_k = txl.PipelineState(1, phase=0)
                st_s = txl.PipelineState(1, phase=0)
                st_dp = txl.PipelineState(1, phase=0)
                st_p = txl.PipelineState(1, phase=0)
                st_ds_m = txl.PipelineState(1, phase=0)
                st_dkv = txl.PipelineState(2, phase=0)
                acc_dq = txl.local_scalar("int32", init=0)
                mk.take(qdo_full_link, 0, at=(0, 0), owns=qdo_smem)
                mk.take(dq_empty_link, 0, at=(0, 1), owns=())

                idx = txl.local_scalar("int32", init=tile_count - txl.int32(1))
                with txl.while_(idx >= txl.int32(0)):
                    mk.take(k_full_link, 0, at=(0, st_k.phase), owns=k_smem)
                    mk.take(s_empty_link, 0, at=(0, st_s.phase ^ 1), owns=s_cols)
                    _gemm(
                        t_s,
                        (d_q_k, *(512, 2)),
                        (d_k_k, *(512, 2)),
                        idesc["qk"],
                        0,
                        head_dim // 64,
                        4,
                        pred=lane0,
                    )
                    mk.give(s_full_link, 0, at=(0,), completion="tcgen05", pred=lane0, owns=s_cols)

                    mk.take(dp_empty_link, 0, at=(0, st_dp.phase ^ 1), owns=dp_cols)
                    _gemm(
                        t_dp,
                        (d_do_k, *(512, 2)),
                        (d_k_k, *(512, 2)),
                        idesc["qk"],
                        0,
                        head_dim_v // 64,
                        4,
                        pred=lane0,
                    )
                    mk.give(dp_full_link, 0, at=(0,), completion="tcgen05", pred=lane0, owns=dp_cols)

                    mk.take(p_full_link, 0, at=(0, st_p.phase), owns=p_smem)
                    mk.take(dkv_empty_link, st_dkv.stage, at=(st_dkv.stage, st_dkv.phase ^ 1), owns=())
                    with txl.if_(idx != tile_count - txl.int32(1)), txl.then_():
                        mk.take(dkv_done[war_gen_a[0]], 0, at=(war_gen_a[0],), owns=dkv23_cols)
                    # Port: the reduce warps loaded the previous generation's columns (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    for j in range(2):
                        _gemm(
                            t_dkv[j],
                            (d_do_mn[j], *(256, 128)),
                            (d_p_k, *(4, 2)),
                            idesc["dkv"],
                            0,
                            2,
                            2,
                            pred=lane0,
                        )
                    mk.take(ds_full_link, 0, at=(0, st_ds_m.phase), owns=ds_smem)
                    for j in range(2):
                        _gemm(
                            t_dkv[j],
                            (d_q_mn[j], *(256, 128)),
                            (d_ds_k, *(4, 2)),
                            idesc["dkv"],
                            1,
                            2,
                            2,
                            pred=lane0,
                        )
                    mk.give(dkv_full_link, st_dkv.stage, at=(st_dkv.stage,), completion="tcgen05", pred=lane0,
                            owns=dkv01_cols)
                    st_dkv.advance()

                    if tail:
                        mk.take(dkv_done[BAR_T2R_DKV01_DONE[0]], 0, at=(BAR_T2R_DKV01_DONE[0],), owns=dkv01_cols)
                        # Port: the stage's previous release, which barrier 7 already orders before (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                        mk.take(dkv_empty_link, st_dkv.stage, at=(st_dkv.stage, st_dkv.phase ^ 1), owns=())
                        # Port: the reduce warps loaded dKV0, which dKV4 overwrites (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        _gemm(
                            t_dkv4,
                            (d_q_mn[4], *(256, 128)),
                            (d_ds_k, *(4, 2)),
                            idesc["dkv4"],
                            0,
                            2,
                            2,
                            pred=lane0,
                        )
                        mk.give(dkv_full_link, st_dkv.stage, at=(st_dkv.stage,), completion="tcgen05", pred=lane0,
                                owns=dkv4_cols)
                        st_dkv.advance()

                    for j in range(4):
                        _gemm(
                            t_dq[j],
                            (d_k_mn[j], *(256, 128)),
                            (d_ds_mn, *(256, 128)),
                            idesc["dq"],
                            acc_dq,
                            2,
                            2,
                            pred=lane0,
                        )
                    if tail:
                        _gemm(
                            t_dq4,
                            (d_k_mn[4], *(256, 128)),
                            (d_ds_mn, *(256, 128)),
                            idesc["dq4"],
                            acc_dq,
                            2,
                            2,
                            pred=lane0,
                        )

                    # The last tile's release keeps the dQ staging (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    mk.give(k_empty_link, 0, at=(0,), completion="tcgen05", pred=lane0,
                            owns=k_rest(idx == txl.int32(0)))

                    mk.take(dkv_done[war_gen_b[0]], 0, at=(war_gen_b[0],), owns=dkv4_cols if tail else dkv01_cols)
                    mk.take(dkv_empty_link, st_dkv.stage, at=(st_dkv.stage, st_dkv.phase ^ 1), owns=())
                    # Port: the reduce warps loaded the columns generation B overwrites (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    for j in range(2):
                        _gemm(
                            t_dkv23[j],
                            (d_do_mn[2 + j], *(256, 128)),
                            (d_p_k, *(4, 2)),
                            idesc["dkv"],
                            0,
                            2,
                            2,
                            pred=lane0,
                        )
                    mk.give(p_empty_link, 0, at=(0,), completion="tcgen05", pred=lane0, owns=p_smem)
                    for j in range(2):
                        _gemm(
                            t_dkv23[j],
                            (d_q_mn[2 + j], *(256, 128)),
                            (d_ds_k, *(4, 2)),
                            idesc["dkv"],
                            1,
                            2,
                            2,
                            pred=lane0,
                        )
                    mk.give(dkv_full_link, st_dkv.stage, at=(st_dkv.stage,), completion="tcgen05", pred=lane0,
                            owns=dkv23_cols)
                    mk.give(ds_empty_link, 0, at=(0,), completion="tcgen05", pred=lane0, owns=ds_smem)
                    st_dkv.advance()

                    txl.assign(acc_dq, txl.int32(1))
                    st_k.advance()
                    st_s.advance()
                    st_dp.advance()
                    st_p.advance()
                    st_ds_m.advance()
                    txl.assign(idx, idx - txl.int32(1))

                mk.take(dkv_done[war_gen_a[0]], 0, at=(war_gen_a[0],), owns=dkv23_cols)
                mk.give(dq_full_link, 0, at=(0,), completion="tcgen05", pred=lane0, owns=dq_payload)
                mk.give(qdo_empty_link, 0, at=(0,), completion="tcgen05", pred=lane0, owns=qdo_smem)
                mma_task.__exit__(None, None, None)

            with r_compute:
                rwarp = txl.warp_id_in_role()
                rtid = txl.tid_in_role()
                with txl.if_(rwarp == txl.int32(0)), txl.then_():
                    txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                        txl.cuda.cvta_generic_to_shared(tmem_hold.ptr_to([0])),
                        txl.uint32(TMEM_ALLOC_COLUMNS),
                    )
                txl.ptx.bar.sync(txl.uint32(BAR_TMEM_ALLOC[0]), txl.uint32(BAR_TMEM_ALLOC[1]))
                tcol = txl.local_scalar("uint32")
                txl.ptx.ld.shared.b32(tcol, tmem_hold.ptr_to([0]))
                compute = mk.task("compute", cta)
                compute.__enter__()
                t_s = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_S_OFFSET))

                t_dp = txl.cuda.get_tmem_addr(tcol, txl.uint32(16), txl.uint32(TMEM_DP_OFFSET))

                gsub = rtid // txl.int32(4)
                base_row = (gsub // txl.int32(8)) * txl.int32(16) + gsub % txl.int32(8)

                mk.take(lse_full_link, 0, at=(0, 0), owns=R(lse_cells))
                mk.take(sum_full_link, 0, at=(0, 0), owns=R(sum_cells))
                lse_lo = txl.local_scalar("float32")
                lse_hi = txl.local_scalar("float32")
                txl.ptx["ld.shared.b32"](lse_lo, smem.ptr_to([OFF_LSE + base_row * txl.int32(4)]))
                txl.ptx["ld.shared.b32"](
                    lse_hi, smem.ptr_to([OFF_LSE + (base_row + txl.int32(8)) * txl.int32(4)])
                )
                sum_lo = txl.local_scalar("float32")
                sum_hi = txl.local_scalar("float32")
                txl.ptx["ld.shared.b32"](sum_lo, smem.ptr_to([OFF_SUM + base_row * txl.int32(4)]))
                txl.ptx["ld.shared.b32"](
                    sum_hi, smem.ptr_to([OFF_SUM + (base_row + txl.int32(8)) * txl.int32(4)])
                )

                scale_log2e = txl.local_scalar("float32")
                txl.ptx["mul.f32"](scale_log2e, scale, txl.float32(1.4426950408889634))

                st_s = txl.PipelineState(1, phase=0)
                st_dp = txl.PipelineState(1, phase=0)
                st_p = txl.PipelineState(1, phase=0)
                st_ds = txl.PipelineState(1, phase=0)
                idx = txl.local_scalar("int32", init=tile_count - txl.int32(1))
                with txl.while_(idx >= txl.int32(0)):
                    mk.take(s_full_link, 0, at=(0, st_s.phase), owns=s_cols)
                    mk.take(p_empty_link, 0, at=(0, st_p.phase ^ 1), owns=p_smem)
                    # Port: S was written by the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    rs = txl.alloc_local([32], "float32")
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                        *[rs[i] for i in range(32)], t_s
                    )

                    scale2 = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(scale2, scale_log2e, scale_log2e)
                    lse2_lo = txl.local_scalar("uint64")
                    lse2_hi = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(lse2_lo, lse_lo, lse_lo)
                    txl.ptx.mov.b64(lse2_hi, lse_hi, lse_hi)
                    for i in range(0, 32, 2):
                        packed = txl.local_scalar("uint64")
                        txl.ptx.mov.b64(packed, rs[i], rs[i + 1])
                        addend = lse2_lo if (i % 4) < 2 else lse2_hi
                        txl.ptx["fma.rn.f32x2"](packed, packed, scale2, addend)
                        txl.ptx.mov.b64(rs[i], rs[i + 1], packed)
                        txl.ptx["ex2.approx.ftz.f32"](rs[i], rs[i])
                        txl.ptx["ex2.approx.ftz.f32"](rs[i + 1], rs[i + 1])

                    rp = txl.alloc_local([16], "uint32")
                    for i in range(16):
                        txl.ptx[_CVT_PACK[dtype]](rp[i], rs[2 * i + 1], rs[2 * i])
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )
                    for b in range(4):
                        txl.ptx["stmatrix.sync.aligned.m8n8.x4.trans.shared.b16"](
                            smem.ptr_to(
                                [
                                    _tile_byte(
                                        OFF_P,
                                        txl.int32(16 * b) + rtid % txl.int32(16),
                                        (rtid // txl.int32(32)) * txl.int32(16)
                                        + (rtid % txl.int32(32)) // txl.int32(16) * txl.int32(8),
                                    )
                                ]
                            ),
                            rp[4 * b],
                            rp[4 * b + 2],
                            rp[4 * b + 1],
                            rp[4 * b + 3],
                        )
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    mk.give(p_full_link, 0, at=(0,), owns=p_smem)
                    st_p.advance()
                    mk.give(s_empty_link, 0, at=(0,), owns=s_cols)

                    mk.take(dp_full_link, 0, at=(0, st_dp.phase), owns=dp_cols)
                    mk.take(ds_empty_link, 0, at=(0, st_ds.phase ^ 1), owns=ds_smem)
                    # Port: dP was written by the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    rdp = txl.alloc_local([32], "float32")
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x8.b32"](
                        *[rdp[i] for i in range(32)], t_dp
                    )

                    sum2_lo = txl.local_scalar("uint64")
                    sum2_hi = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(sum2_lo, sum_lo, sum_lo)
                    txl.ptx.mov.b64(sum2_hi, sum_hi, sum_hi)
                    scl2 = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(scl2, scale, scale)
                    for i in range(0, 32, 2):
                        packed = txl.local_scalar("uint64")
                        txl.ptx.mov.b64(packed, rdp[i], rdp[i + 1])
                        addend = sum2_lo if (i % 4) < 2 else sum2_hi
                        txl.ptx["add.rn.f32x2"](packed, packed, addend)
                        pv = txl.local_scalar("uint64")
                        txl.ptx.mov.b64(pv, rs[i], rs[i + 1])
                        txl.ptx["mul.rn.f32x2"](packed, packed, pv)
                        txl.ptx["mul.f32x2"](packed, packed, scl2)
                        txl.ptx.mov.b64(rdp[i], rdp[i + 1], packed)

                    rq = txl.alloc_local([16], "uint32")
                    for i in range(16):
                        txl.ptx[_CVT_PACK[dtype]](rq[i], rdp[2 * i + 1], rdp[2 * i])
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    # Port: dP's loads are complete; dp_empty hands the columns back to the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(dp_empty_link, 0, at=(0,), owns=dp_cols)
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )
                    for b in range(4):
                        txl.ptx["stmatrix.sync.aligned.m8n8.x4.trans.shared.b16"](
                            smem.ptr_to(
                                [
                                    _tile_byte(
                                        OFF_DS,
                                        txl.int32(16 * b) + rtid % txl.int32(16),
                                        (rtid // txl.int32(32)) * txl.int32(16)
                                        + (rtid % txl.int32(32)) // txl.int32(16) * txl.int32(8),
                                    )
                                ]
                            ),
                            rq[4 * b],
                            rq[4 * b + 2],
                            rq[4 * b + 1],
                            rq[4 * b + 3],
                        )
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    mk.give(ds_full_link, 0, at=(0,), owns=ds_smem)
                    st_ds.advance()

                    st_s.advance()
                    st_dp.advance()
                    txl.assign(idx, idx - txl.int32(1))

                mk.give(lse_empty_link, 0, at=(0,), owns=R(lse_cells))
                mk.give(sum_empty_link, 0, at=(0,), owns=R(sum_cells))
                compute.__exit__(None, None, None)

                epilogue = mk.task("dq_epilogue", cta)
                epilogue.__enter__()
                mk.take(dq_full_link, 0, at=(0, 0), owns=dq_payload)
                # Port: dQ was written by the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                txl.ptx["fence.proxy.async.shared::cta"]()
                t_dq_e = [
                    (tcol, off)
                    for off in (TMEM_DQ0_OFFSET, TMEM_DQ1_OFFSET, TMEM_DQ2_OFFSET, TMEM_DQ3_OFFSET)
                ]
                for i in range(4):
                    with txl.if_(rwarp == txl.int32(0)), txl.then_():
                        txl.ptx["cp.async.bulk.wait_group.read"](txl.int32(0))
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )
                    rdq = txl.alloc_local([64], "float32")
                    for e in range(8):
                        a = txl.cuda.get_tmem_addr(
                            t_dq_e[i][0], txl.int32(0), txl.int32(t_dq_e[i][1] + 8 * e)
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x8.b32"](
                            *[rdq[8 * e + k] for k in range(8)], a
                        )
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    if i == 3 and not tail:
                        # Port: the last dQ loads (d 512) are complete; barriers reach the deallocating warp (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                    for j in range(64):
                        qv = txl.local_scalar("uint16")
                        txl.ptx[_CVT_NARROW[dtype]](qv, rdq[j])
                        txl.ptx["st.shared.b16"](
                            smem.ptr_to([_tile_byte(OFF_DQ, txl.int32(j), rtid)]), qv
                        )
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )
                    with txl.if_(txl.And(rwarp == txl.int32(0), lane == 0)), txl.then_():
                        if i == 0:
                            # The token's dQ box.
                            mk.take(launcher, 6, owns=W((desc_dq, (0, head_dim),
                                                         (head_block * block,
                                                          txl.min(head_block * block + block, num_head)),
                                                         (token, token + 1))))
                        for h in range(2):
                            txl.ptx[TMA_S2G](
                                txl.address_of(desc_dq),
                                txl.int32(i * 128 + h * 64),
                                head_block * txl.int32(block),
                                token,
                                smem.ptr_to([OFF_DQ + h * 8192]),
                                txl.uint64(0),
                            )
                        txl.ptx["cp.async.bulk.commit_group"]()
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )
                if tail:
                    with txl.if_(rwarp == txl.int32(0)), txl.then_():
                        txl.ptx["cp.async.bulk.wait_group.read"](txl.int32(0))
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )
                    rq4 = txl.alloc_local([32], "float32")
                    for e in range(4):
                        a4 = txl.cuda.get_tmem_addr(
                            tcol, txl.int32(0), txl.int32(TMEM_DQ4_OFFSET + 16 * e)
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x2.b32"](
                            *[rq4[8 * e + k] for k in range(8)], a4
                        )
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    # Port: the last dQ loads (dQ4) are complete; barriers reach the deallocating warp (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    dim_b = (rtid // txl.int32(32)) * txl.int32(16) + (
                        rtid % txl.int32(32)
                    ) // txl.int32(4)
                    head_b = (rtid % txl.int32(4)) * txl.int32(2)
                    for j in range(32):
                        qv = txl.local_scalar("uint16")
                        txl.ptx[_CVT_NARROW[dtype]](qv, rq4[j])
                        txl.ptx["st.shared.b16"](
                            smem.ptr_to(
                                [
                                    _tile_byte(
                                        OFF_DQ4,
                                        head_b + txl.int32((j % 2) + (j // 4) * 8),
                                        dim_b + txl.int32(((j // 2) % 2) * 8),
                                    )
                                ]
                            ),
                            qv,
                        )
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )
                    with txl.if_(txl.And(rwarp == txl.int32(0), lane == 0)), txl.then_():
                        txl.ptx[TMA_S2G](
                            txl.address_of(desc_dq),
                            txl.int32(512),
                            head_block * txl.int32(block),
                            token,
                            smem.ptr_to([OFF_DQ4]),
                            txl.uint64(0),
                        )
                        txl.ptx["cp.async.bulk.commit_group"]()
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_COMPUTE_SYNC[0]), txl.uint32(BAR_COMPUTE_SYNC[1])
                    )

                mk.give(dq_empty_link, 0, at=(0,), owns=())
                txl.ptx["cp.async.bulk.wait_group.read"](txl.int32(0))
                epilogue.__exit__(None, None, None)

                with txl.if_(rwarp == txl.int32(0)), txl.then_():
                    txl.ptx.bar.sync(
                        txl.uint32(BAR_TMEM_DEALLOC[0]), txl.uint32(BAR_TMEM_DEALLOC[1])
                    )
                    txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                        tcol, txl.uint32(TMEM_ALLOC_COLUMNS)
                    )

            with r_reduce:
                txl.ptx.bar.sync(txl.uint32(BAR_TMEM_ALLOC[0]), txl.uint32(BAR_TMEM_ALLOC[1]))
                rtcol = txl.local_scalar("uint32")
                txl.ptx.ld.shared.b32(rtcol, tmem_hold.ptr_to([0]))
                reduce_task = mk.task("reduce", cta)
                reduce_task.__enter__()

                def columns_done(bar, cols):
                    """Port: the reduce warps' bar.sync on ``bar`` is a bar.arrive, their give of ``cols`` to the MMA
                    warp (a give and its take belong to different Tiles; records/cudnn_sm100_dsa_sparse_attention_backward/plan.md)."""
                    mk.give(dkv_done[bar[0]], 0, at=(bar[0],), owns=cols)
                rtid = txl.tid_in_role()
                wg = rtid // txl.int32(128)
                wtid = rtid % txl.int32(128)

                def t2r(col):
                    regs = txl.alloc_local([32], "float32")
                    for e in range(2):
                        a = txl.cuda.get_tmem_addr(
                            rtcol, txl.int32(16 * e), txl.int32(col) + wg * txl.int32(32)
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x4.b32"](
                            *[regs[16 * e + j] for j in range(16)], a
                        )
                    return regs

                def t2r1(col):
                    regs = txl.alloc_local([16], "float32")
                    a = txl.cuda.get_tmem_addr(
                        rtcol, txl.int32(0), txl.int32(col) + wg * txl.int32(32)
                    )
                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x4.b32"](
                        *[regs[j] for j in range(16)], a
                    )
                    return regs

                col_group = (wtid // txl.int32(4)) * txl.int32(4)
                row_base = wg * txl.int32(32) + (wtid % txl.int32(4)) * txl.int32(2)

                full_tiles = (topk % txl.int32(block)) == txl.int32(0)  # :2194

                def rows_for(tile_index):
                    r = txl.alloc_local([8], "int32")
                    for i in range(8):
                        g = (
                            tile_index * txl.int32(block)
                            + row_base
                            + txl.int32((i // 2) * 8 + (i % 2))
                        )
                        txl.assign(r[i], txl.int32(-1))
                        with txl.if_(full_tiles):
                            with txl.then_():
                                txl.ptx["ld.global.b32"](
                                    r[i], topk_idxs.ptr_to([token * txl.int32(max_topk) + g])
                                )
                            with txl.else_():
                                with txl.if_(g < topk), txl.then_():
                                    txl.ptx["ld.global.b32"](
                                        r[i], topk_idxs.ptr_to([token * txl.int32(max_topk) + g])
                                    )
                    return r

                def targets(r):
                    """The dKV workspace slots this thread adds into for its rows (none for a row of -1)."""
                    owns = ()
                    for i in range(8):
                        base = txl.max(r[i], 0) * head_dim
                        width = txl.if_then_else(r[i] >= txl.int32(0), 4, 0)
                        for sub_tile in range(4):
                            at = base + sub_tile * 128 + col_group
                            owns += (ADD(ws_dkv[at : at + width]),)
                        if tail:
                            at = base + 512 + (wtid // txl.int32(4)) * txl.int32(2)
                            owns += (ADD(ws_dkv[at : at + width // 2]),)
                    return owns

                sink4 = txl.alloc_local([4], "float32")

                def reduce4(regs, r, sub_tile):
                    for i in range(8):
                        b = i * 2 - i % 2
                        if True:
                            txl.ptx["atom.global.add.v4.f32"](
                                sink4[0],
                                sink4[1],
                                sink4[2],
                                sink4[3],
                                ws_dkv.ptr_to(
                                    [
                                        r[i] * txl.int32(head_dim)
                                        + txl.int32(sub_tile * 128)
                                        + col_group
                                    ]
                                ),
                                regs[b],
                                regs[b + 2],
                                regs[b + 16],
                                regs[b + 18],
                                pred=r[i] >= txl.int32(0),
                            )
                    txl.ptx.bar.sync(txl.uint32(BAR_REDUCE_SYNC[0]), txl.uint32(BAR_REDUCE_SYNC[1]))

                # The token's top-k indices.
                mk.take(launcher, 4, owns=R(topk_idxs[token * max_topk : token * max_topk
                                                      + txl.min(tile_count * block, max_topk)]))
                st_r = txl.PipelineState(2, phase=0)
                ridx = txl.local_scalar("int32", init=tile_count - txl.int32(1))
                with txl.while_(ridx >= txl.int32(0)):
                    r = rows_for(ridx)
                    mk.take(launcher, 7, owns=targets(r))

                    mk.take(dkv_full_link, st_r.stage, at=(st_r.stage, st_r.phase), owns=dkv01_cols)
                    # Port: dKV0/1 were written by the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    g0 = t2r(TMEM_DKV0_OFFSET)
                    g1 = t2r(TMEM_DKV1_OFFSET)
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    # Port: the dKV0/1 loads are complete; the barrier hands the columns back to the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    columns_done(BAR_T2R_DKV01_DONE, dkv01_cols)
                    reduce4(g0, r, 0)
                    reduce4(g1, r, 1)
                    mk.give(dkv_empty_link, st_r.stage, at=(st_r.stage,), owns=())
                    st_r.advance()

                    if tail:
                        mk.take(dkv_full_link, st_r.stage, at=(st_r.stage, st_r.phase), owns=dkv4_cols)
                        # Port: dKV4 was written by the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        g4 = t2r1(TMEM_DKV4_OFFSET)
                        txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                        # Port: the dKV4 loads are complete; the barrier hands the columns back to the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        columns_done(BAR_T2R_DKV4_DONE, dkv4_cols)
                        for i in range(8):
                            b = i * 2 - i % 2
                            if True:
                                txl.ptx["atom.global.add.v2.f32"](
                                    sink4[0],
                                    sink4[1],
                                    ws_dkv.ptr_to(
                                        [
                                            r[i] * txl.int32(head_dim)
                                            + txl.int32(512)
                                            + (wtid // txl.int32(4)) * txl.int32(2)
                                        ]
                                    ),
                                    g4[b],
                                    g4[b + 2],
                                    pred=r[i] >= txl.int32(0),
                                )
                        txl.ptx.bar.sync(
                            txl.uint32(BAR_REDUCE_SYNC[0]), txl.uint32(BAR_REDUCE_SYNC[1])
                        )
                        mk.give(dkv_empty_link, st_r.stage, at=(st_r.stage,), owns=())
                        st_r.advance()

                    mk.take(dkv_full_link, st_r.stage, at=(st_r.stage, st_r.phase), owns=dkv23_cols)
                    # Port: dKV2/3 were written by the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    g2 = t2r(dkv2_offset)
                    g3 = t2r(TMEM_DKV3_OFFSET)
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    # Port: the dKV2/3 loads are complete; the barrier hands the columns back to the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    columns_done(war_gen_a, dkv23_cols)
                    reduce4(g2, r, 2)
                    reduce4(g3, r, 3)
                    mk.give(dkv_empty_link, st_r.stage, at=(st_r.stage,), owns=())
                    st_r.advance()

                    txl.assign(ridx, ridx - txl.int32(1))
                reduce_task.__exit__(None, None, None)

                txl.ptx["bar.arrive"](
                    txl.uint32(BAR_TMEM_DEALLOC[0]), txl.uint32(BAR_TMEM_DEALLOC[1])
                )

            with r_loadkv, mk.task("load_kv", cta):
                _bwd_load_kv(
                    kv,
                    topk_idxs,
                    smem,
                    OFF_K,
                    p_k,
                    tile_count,
                    topk,
                    token,
                    tid,
                    lane,
                    head_dim,
                    seqlen_kv,
                    max_topk,
                    has_topk_length,
                    block,
                    launcher,
                    k_empty_link,
                    k_full_link,
                    k_smem,
                )

            with r_empty:
                pass

            _unused = (seqlen_q, scale)

    return bwd


def make_sum_odo_kernel(*, head_dim, num_head, dtype, max_topk, backend_config=None):
    """The row statistics (the original's ``make_sum_odo_kernel``) with the plan's markers."""
    head_dim_v = spec.head_dim_v_for(head_dim)
    block_q = 40 if max_topk == 1024 else 41
    elem = _ELEM[dtype]
    mul_half = _MUL_HALF[dtype]
    add_wide = _ADD_WIDE[dtype]
    cvt_wide = _CVT_WIDE[dtype]
    d_steps = head_dim_v // SUM_ODO_ELEM_PER_LOAD // SUM_ODO_THREADS_D
    q_arms = (block_q + SUM_ODO_THREADS_Q - 1) // SUM_ODO_THREADS_Q

    @txl.kernel()
    def sum_odo(
        out: txl.Tensor((txl.int64(),), elem),
        dout: txl.Tensor((txl.int64(),), elem),
        lse: txl.Tensor((txl.int64(),), "float32"),
        attn_sink: txl.Tensor((txl.int64(),), "float32"),
        ws: txl.Tensor((txl.int64(),), "float32"),
        seqlen_q: "int32",
        plane: "int32",
        sum_odo_scale: "float32",
        lse_scale: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=[(seqlen_q + block_q - 1) // block_q, num_head, 1],
                block=SUM_ODO_THREADS_D * SUM_ODO_THREADS_Q // 32 * 32,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        tid = txl.thread_id()
        q_block, head, _b = txl.cta_id()
        # One Task per CTA (a block of queries of one head).
        launcher = mk.link()
        task = mk.task("row_statistics", q_block * num_head + head)
        task.__enter__()
        tidx = tid % SUM_ODO_THREADS_D
        tidy = tid // SUM_ODO_THREADS_D

        log2_e = txl.local_scalar("float32")
        txl.ptx.neg.f32(log2_e, lse_scale)

        for arm in range(q_arms):
            idx_q_t = tidy + arm * SUM_ODO_THREADS_Q
            idx_q = idx_q_t + block_q * q_block
            with txl.if_((idx_q_t < txl.int32(block_q)) & (idx_q < seqlen_q)), txl.then_():
                acc = txl.local_scalar("float32", init=txl.float32(0.0))
                base_o = idx_q * (num_head * head_dim_v) + head * head_dim_v
                # The query's O and dO rows of this head.
                mk.take(launcher, arm, owns=(R(out[base_o : base_o + head_dim_v]),
                                             R(dout[base_o : base_o + head_dim_v])))
                for i in range(d_steps):
                    d = (tidx + i * SUM_ODO_THREADS_D) * SUM_ODO_ELEM_PER_LOAD
                    ow = txl.alloc_local([2], "uint32")
                    dw = txl.alloc_local([2], "uint32")
                    txl.ptx["ld.global.v2.b32"](ow[0], ow[1], out.ptr_to([base_o + d]))
                    txl.ptx["ld.global.v2.b32"](dw[0], dw[1], dout.ptr_to([base_o + d]))
                    narrow = []
                    for half in range(2):
                        prod = txl.local_scalar("uint32")
                        txl.ptx[mul_half](prod, ow[half], dw[half])
                        lo = txl.local_scalar("uint16")
                        hi = txl.local_scalar("uint16")
                        txl.ptx["mov.b32"](lo, hi, prod)
                        narrow += [lo, hi]
                    frag = txl.local_scalar("float32")
                    txl.ptx[cvt_wide](frag, narrow[0])
                    for nv in narrow[1:]:
                        txl.ptx[add_wide](frag, nv, frag)
                    txl.ptx["add.f32"](acc, acc, frag)

                total = _butterfly_sum_f32(acc, (1, 2, 4))

                with txl.if_(tidx == txl.int32(0)), txl.then_():
                    slot = idx_q * num_head + head
                    # The query's LSE and the head's sink; its two workspace slots.
                    mk.take(launcher, q_arms + arm, owns=(
                        R(lse[slot : slot + 1]), R(attn_sink[head : head + 1]), W(ws[slot : slot + 1]),
                        W(ws[plane + slot : plane + slot + 1]),
                    ))
                    lse_v = txl.local_scalar("float32")
                    sink_v = txl.local_scalar("float32")
                    txl.ptx["ld.global.b32"](lse_v, lse.ptr_to([idx_q * num_head + head]))
                    txl.ptx["ld.global.b32"](sink_v, attn_sink.ptr_to([head]))

                    lse_log2 = txl.local_scalar("float32")
                    sink_log2 = txl.local_scalar("float32")
                    txl.ptx["mul.f32"](lse_log2, lse_v, log2_e)
                    txl.ptx["mul.f32"](sink_log2, sink_v, log2_e)
                    m = txl.local_scalar("float32")
                    txl.ptx["max.f32"](m, lse_log2, sink_log2)
                    a = txl.local_scalar("float32")
                    b = txl.local_scalar("float32")
                    txl.ptx["sub.f32"](a, lse_log2, m)
                    txl.ptx["sub.f32"](b, sink_log2, m)
                    ea = txl.local_scalar("float32")
                    eb = txl.local_scalar("float32")
                    txl.ptx["ex2.approx.f32"](ea, a)
                    txl.ptx["ex2.approx.f32"](eb, b)
                    ssum = txl.local_scalar("float32")
                    txl.ptx["add.f32"](ssum, ea, eb)
                    lg = _log2_soft(ssum)
                    with_sink = txl.local_scalar("float32")
                    txl.ptx["add.f32"](with_sink, m, lg)
                    scaled = txl.local_scalar("float32")
                    txl.ptx["neg.f32"](scaled, with_sink)

                    is_inf = txl.local_scalar("uint32")
                    txl.ptx["setp.eq.f32"](is_inf, lse_v, txl.float32(float("inf")))
                    out_lse = txl.local_scalar("float32")
                    txl.ptx["selp.f32"](
                        out_lse, txl.float32(float("-inf")), scaled, txl.ptx.pred(is_inf)
                    )

                    scaled_odo = txl.local_scalar("float32")
                    txl.ptx["mul.f32"](scaled_odo, sum_odo_scale, total)
                    txl.ptx["st.global.b32"](ws.ptr_to([slot]), scaled_odo)
                    txl.ptx["st.global.b32"](ws.ptr_to([plane + slot]), out_lse)
        task.__exit__(None, None, None)

    return sum_odo


def make_convert_kernel(*, head_dim, dtype, max_topk, backend_config=None):
    """The dKV conversion (the original's ``make_convert_kernel``) with the plan's markers."""
    elem = _ELEM[dtype]
    head_dim_main = (head_dim // 128) * 128
    has_tail = head_dim_main != head_dim
    block_seq = 4 if max_topk == 2048 else 32
    threads_seq = 4 if max_topk == 2048 else block_seq
    threads_d = 32

    @txl.kernel()
    def convert(
        ws_dkv: txl.Tensor((txl.int64(),), "float32"),
        dkv: txl.Tensor((txl.int64(),), elem),
        seqlen_kv: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=[(seqlen_kv + block_seq - 1) // block_seq, 1, 1],
                block=threads_d * threads_seq // 32 * 32,
            ),
            backend_config=backend_config,
        )

        seq_block, _y, _z = txl.cta_id()
        # One Task per CTA (a block of KV rows).
        launcher = mk.link()
        task = mk.task("convert", seq_block)
        task.__enter__()
        tid = txl.thread_id()
        tidx = tid % threads_d
        tidy = tid // threads_d

        seq_id = block_seq * seq_block + tidy
        with txl.if_(seq_id < seqlen_kv), txl.then_():
            row = seq_id * head_dim
            # The row of the workspace and of dKV.
            mk.take(launcher, 0, owns=(R(ws_dkv[row : row + head_dim]), W(dkv[row : row + head_dim])))
            for i in range(head_dim_main // 64):
                for j in range(2):
                    src = tidx + j * 32 + i * 64
                    v = txl.local_scalar("float32")
                    txl.ptx["ld.global.b32"](v, ws_dkv.ptr_to([row + src]))
                    dim = tidx // 4 + (tidx % 4) * 8 + j * 32 + i * 64
                    nv = txl.local_scalar("uint16")
                    txl.ptx[_CVT_NARROW[dtype]](nv, v)
                    txl.ptx["st.global.b16"](dkv.ptr_to([row + dim]), nv)
            if has_tail:
                for j in range(2):
                    src = tidx + j * 32 + head_dim_main
                    v = txl.local_scalar("float32")
                    txl.ptx["ld.global.b32"](v, ws_dkv.ptr_to([row + src]))
                    kk = tidx // 2 + j * 16
                    dim = head_dim_main + (kk // 8) * 16 + kk % 8 + (tidx % 2) * 8
                    nv = txl.local_scalar("uint16")
                    txl.ptx[_CVT_NARROW[dtype]](nv, v)
                    txl.ptx["st.global.b16"](dkv.ptr_to([row + dim]), nv)
        task.__exit__(None, None, None)

    return convert


def make_sum_dsink_kernel(*, num_head, backend_config=None):
    """The sink gradient (the original's ``make_sum_dsink_kernel``) with the plan's markers."""

    @txl.kernel()
    def sum_dsink(
        ws: txl.Tensor((txl.int64(),), "float32"),
        attn_sink: txl.Tensor((txl.int64(),), "float32"),
        d_sink: txl.Tensor((txl.int64(),), "float32"),
        seqlen_q: "int32",
        plane: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=[(seqlen_q + DSINK_BLOCK_Q - 1) // DSINK_BLOCK_Q, num_head, 1],
                block=DSINK_THREADS // 32 * 32,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        q_block, head, _b = txl.cta_id()
        # One Task per CTA (256 queries of one head).
        launcher = mk.link()
        task = mk.task("sink_gradient", q_block * num_head + head)
        task.__enter__()
        tid = txl.thread_id()
        mk.take(launcher, 0, owns=R(attn_sink[head : head + 1]))

        log2_e = txl.float32(1.4426950408889634)
        sink_v = txl.local_scalar("float32")
        txl.ptx["ld.global.b32"](sink_v, attn_sink.ptr_to([head]))
        sink_log2 = txl.local_scalar("float32")
        txl.ptx["mul.f32"](sink_log2, sink_v, log2_e)

        q_end = txl.local_scalar("int32", init=(q_block + 1) * DSINK_BLOCK_Q)
        with txl.if_(q_end > seqlen_q), txl.then_():
            txl.assign(q_end, seqlen_q)

        acc = txl.local_scalar("float32", init=txl.float32(0.0))
        q_idx = txl.local_scalar("int32", init=q_block * DSINK_BLOCK_Q + tid)
        with txl.while_(q_idx < q_end):
            slot = q_idx * num_head + head
            # The query's two workspace slots.
            mk.take(launcher, 1, owns=(R(ws[plane + slot : plane + slot + 1]), R(ws[slot : slot + 1])))
            sl = txl.local_scalar("float32")
            txl.ptx["ld.global.b32"](sl, ws.ptr_to([plane + slot]))
            arg = txl.local_scalar("float32")
            txl.ptx["add.f32"](arg, sink_log2, sl)
            p_sink = txl.local_scalar("float32")
            txl.ptx["ex2.approx.f32"](p_sink, arg)
            odo = txl.local_scalar("float32")
            txl.ptx["ld.global.b32"](odo, ws.ptr_to([slot]))
            txl.ptx["fma.rn.f32"](acc, p_sink, odo, acc)
            txl.assign(q_idx, q_idx + DSINK_THREADS)

        total = _butterfly_sum_f32(acc, (1, 2, 4, 8, 16))

        with txl.if_(tid == 0), txl.then_():
            # The head's sink gradient (atomic adds from every query block's CTA).
            mk.take(launcher, 2, owns=ADD(d_sink[head : head + 1]))
            prev = txl.local_scalar("float32")
            txl.ptx.atom.global_.add.f32(prev, d_sink.ptr_to([head]), total)
        task.__exit__(None, None, None)

    return sum_dsink


def get_kernel(*, backend_config=None, **config):
    """The four device functions in the upstream launch order."""
    head_dim = config["head_dim"]
    num_head = config["num_head"]
    dtype = config["dtype"]
    max_topk = config["max_topk"]
    has_topk_length = config["has_topk_length"]
    return [
        make_sum_odo_kernel(
            head_dim=head_dim,
            num_head=num_head,
            dtype=dtype,
            max_topk=max_topk,
            backend_config=backend_config,
        ).func,
        make_bwd_kernel(
            head_dim=head_dim,
            num_head=num_head,
            dtype=dtype,
            max_topk=max_topk,
            has_topk_length=has_topk_length,
            backend_config=backend_config,
        ).func,
        make_convert_kernel(
            head_dim=head_dim, dtype=dtype, max_topk=max_topk, backend_config=backend_config
        ).func,
        make_sum_dsink_kernel(num_head=num_head, backend_config=backend_config).func,
    ]
