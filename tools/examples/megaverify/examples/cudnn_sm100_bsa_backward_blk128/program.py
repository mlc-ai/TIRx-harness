# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 blk128 block-sparse attention backward (row statistics, main backward, conversions) decomposed into
Tasks; see records/cudnn_sm100_bsa_backward_blk128/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_backward_sm100_blk128.kernel import (
    BAR_COMPUTE,
    BAR_REDUCE,
    BAR_TMEM,
    TMA_CACHE,
    TMA_S2G,
    TMEM_ALLOC,
    TMEM_COLUMNS,
    TMEM_DEALLOC,
    TMEM_DV,
    TMEM_RELINQUISH,
    TMEM_S,
    WARPS,
    _PipelinePair,
    _desc_at,
    _desc_base,
    _epi_bf16_byte,
    _issue_tma_tile,
    _load_i32,
    _mma_chain,
    _mma_tmem_chain,
    _packed_binary,
    _packed_fma,
    _publish_pipeline_init,
    _shfl_bfly_f32,
    _tile_byte,
    _tmem_load32,
    _tmem_store16,
)

R, W, ADD = mk.permission.R, mk.permission.W, mk.permission.ADD


def _bulk_copy(arena, dst, src, barrier):
    """``_bulk_stats``'s copy; its arming arrive is the link's give (records/cudnn_sm100_bsa_backward_blk128/plan.md)."""
    txl.ptx["cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"](
        arena.ptr_to([dst]),
        src,
        txl.uint32(512),
        txl.cuda.cvta_generic_to_shared(barrier),
        pred=txl.bool(True),
    )


def get_kernel(*, backend_config=None, **config):
    batch = int(config["batch"])
    heads = int(config["num_heads"])
    seqlen_q = int(config["seqlen_q"])
    seqlen_kv = int(config["seqlen_kv"])
    head_dim = int(config["head_dim"])
    bshd = config["tensor_layout"] == "bshd"
    assert head_dim in (64, 128)
    q_blocks = (seqlen_q + 127) // 128
    bucket = config.get("bucket_size_blocks")
    if bucket is None:
        bucket = 256 if q_blocks >= 4096 and heads <= 1 else (512 if q_blocks >= 2048 else 384)
    groups = (q_blocks + int(bucket) - 1) // int(bucket)
    tasks = (seqlen_kv + 127) // 128
    q128 = q_blocks * 128
    k128 = tasks * 128
    bh_count = batch * heads
    sum_plane = bh_count * q128
    dq_base = 2 * sum_plane
    dk_base = dq_base + bh_count * q128 * head_dim
    dv_base = dk_base + bh_count * k128 * head_dim

    direct_dkv = groups == 1
    off_sq = 1024
    if head_dim == 64:
        off_sk, off_sv, off_sdo = 33792, 50176, 66560
        off_sds = 82944 if direct_dkv else 99328
        off_slse = 115712 if direct_dkv else 132096
        off_ssum, off_sdq = off_slse + 1024, off_slse + 2048
        shared_bytes = 150528 if direct_dkv else 166912
    else:
        off_sk, off_sv, off_sdo = 66560, 99328, 132096
        off_sds, off_slse, off_ssum, off_sdq = 164864, 197632, 198656, 199680
        shared_bytes = 232448
    tmem_dp = 128 + head_dim
    tmem_dq = tmem_dp
    tmem_ds = tmem_dp
    tmem_dk = 256 + head_dim
    id_qk = 0x08200490
    id_dkdv = 0x08110490 if head_dim == 64 else 0x08210490
    id_dq = 0x08118490 if head_dim == 64 else 0x08218490

    def rows_of(tensor, seq_len, first, last, batch_idx, head):
        """Rows ``first:last`` of one (batch, head) of a (B, S, H, D) or (B, H, S, D) tensor."""
        if bshd:
            view = txl.decl_tensor((batch, seq_len, heads, head_dim), "bfloat16", data=tensor.data)
            return view[batch_idx, first:last, head, :]
        view = txl.decl_tensor((batch, heads, seq_len, head_dim), "bfloat16", data=tensor.data)
        return view[batch_idx, head, first:last, :]

    @txl.kernel()
    def preprocess(
        o: txl.Tensor((txl.int64(),), "bfloat16"),
        do: txl.Tensor((txl.int64(),), "bfloat16"),
        lse: txl.Tensor((txl.int64(),), "float32"),
        workspace: txl.Tensor((txl.int64(),), "float32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=((seqlen_q + 127) // 128, heads, batch), block=8 * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1, required_block_size=True),
            backend_config=backend_config,
        )

        txl.ptx.griddepcontrol.wait()
        q_tile, head, batch_idx = txl.cta_id()
        # One Task per CTA (128 query rows): its warps' shuffles stay inside it.
        launcher = mk.link()
        item = (batch_idx * heads + head) * q_blocks + q_tile
        task = mk.task("row_statistics", item)
        task.__enter__()
        first, last = q_tile * 128, txl.min(q_tile * 128 + 128, seqlen_q)
        bh_index = batch_idx * heads + head
        plane = bh_index * q128 + q_tile * 128
        dq_tile = dq_base + bh_index * (q128 * head_dim) + q_tile * (128 * head_dim)
        mk.take(launcher, item, owns=(
            R(rows_of(o, seqlen_q, first, last, batch_idx, head)),
            R(rows_of(do, seqlen_q, first, last, batch_idx, head)),
            R(lse[bh_index * seqlen_q + first : bh_index * seqlen_q + last]),
            W(workspace[plane : plane + 128]), W(workspace[sum_plane + plane : sum_plane + plane + 128]),
            W(workspace[dq_tile : dq_tile + 128 * head_dim]),
        ))
        tid = txl.thread_id()
        threads_per_row = head_dim // 8
        rows_per_wave = 256 // threads_per_row
        row_lane = tid // txl.int32(threads_per_row)
        dim8 = (tid % txl.int32(threads_per_row)) * txl.int32(8)
        membermask = txl.local_scalar("uint32", init=txl.gpu_warp_activemask())
        for row_repeat in range(128 // rows_per_wave):
            q_idx = q_tile * txl.int32(128) + row_lane + txl.int32(row_repeat * rows_per_wave)
            acc = txl.local_scalar("float32", init=txl.float32(0.0))
            with txl.if_(q_idx < txl.int32(seqlen_q)), txl.then_():
                row = (
                    (
                        (
                            txl.cast(batch_idx, "int64") * txl.int64(seqlen_q)
                            + txl.cast(q_idx, "int64")
                        )
                        * txl.int64(heads)
                        + txl.cast(head, "int64")
                    )
                    if bshd
                    else (
                        (txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64"))
                        * txl.int64(seqlen_q)
                        + txl.cast(q_idx, "int64")
                    )
                ) * txl.int64(head_dim)
                o_words = txl.alloc_local((4,), "uint32")
                do_words = txl.alloc_local((4,), "uint32")
                offset = row + txl.cast(dim8, "int64")
                txl.ptx.ld.global_.v4.b32(
                    o_words[0], o_words[1], o_words[2], o_words[3], o.ptr_to([offset])
                )
                txl.ptx.ld.global_.v4.b32(
                    do_words[0], do_words[1], do_words[2], do_words[3], do.ptr_to([offset])
                )
                for pair in range(4):
                    o_lo = txl.local_scalar("uint16")
                    o_hi = txl.local_scalar("uint16")
                    d_lo = txl.local_scalar("uint16")
                    d_hi = txl.local_scalar("uint16")
                    txl.ptx.mov.b32(o_lo, o_hi, o_words[pair])
                    txl.ptx.mov.b32(d_lo, d_hi, do_words[pair])
                    o0 = txl.local_scalar("float32")
                    o1 = txl.local_scalar("float32")
                    d0 = txl.local_scalar("float32")
                    d1 = txl.local_scalar("float32")
                    txl.ptx["cvt.f32.bf16"](o0, o_lo)
                    txl.ptx["cvt.f32.bf16"](o1, o_hi)
                    txl.ptx["cvt.f32.bf16"](d0, d_lo)
                    txl.ptx["cvt.f32.bf16"](d1, d_hi)
                    p0, p1 = _packed_binary("mul.f32x2", o0, o1, d0, d1)
                    fragment = txl.local_scalar("float32")
                    txl.ptx.add.f32(fragment, p0, p1)
                    txl.ptx.add.f32(acc, acc, fragment)
            total = acc
            for lane_xor in (1, 2, 4):
                peer = _shfl_bfly_f32(total, lane_xor, membermask)
                combined = txl.local_scalar("float32")
                txl.ptx.add.f32(combined, total, peer)
                txl.assign(total, combined)
            if threads_per_row == 16:
                peer = _shfl_bfly_f32(total, 8, membermask)
                combined = txl.local_scalar("float32")
                txl.ptx.add.f32(combined, total, peer)
                txl.assign(total, combined)
            with txl.if_((tid % txl.int32(threads_per_row)) == txl.int32(0)), txl.then_():
                bhq = (
                    txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
                ) * txl.int64(q128) + txl.cast(q_idx, "int64")
                txl.ptx.st.global_.b32(workspace.ptr_to([bhq]), total)
                scaled = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.if_(q_idx < txl.int32(seqlen_q)), txl.then_():
                    lse_value = txl.local_scalar("float32")
                    lse_index = (
                        txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
                    ) * txl.int64(seqlen_q) + txl.cast(q_idx, "int64")
                    txl.ptx.ld.global_.b32(lse_value, lse.ptr_to([lse_index]))
                    txl.ptx.mul.f32(scaled, lse_value, txl.float32(1.4426950408889634))
                    with txl.if_(lse_value == txl.float32(float("-inf"))), txl.then_():
                        txl.assign(scaled, txl.float32(0.0))
                txl.ptx.st.global_.b32(workspace.ptr_to([txl.int64(sum_plane) + bhq]), scaled)
        txl.ptx.griddepcontrol.launch_dependents()
        bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
        for vec in range(head_dim // 8):
            elem = tid * txl.int32(4) + txl.int32(vec * 1024)
            dst = (
                txl.int64(dq_base)
                + bh * txl.int64(q128 * head_dim)
                + txl.cast(q_tile, "int64") * txl.int64(128 * head_dim)
                + txl.cast(elem, "int64")
            )
            txl.ptx.st.global_.v4.b32(
                workspace.ptr_to([dst]), txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0)
            )
        task.__exit__(None, None, None)

    @txl.kernel()
    def bwd(
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        do_map: txl.Ptr(txl.TensorMap),
        dv_map: txl.Ptr(txl.TensorMap),
        dk_map: txl.Ptr(txl.TensorMap),
        dk_output: txl.Tensor((txl.int64(),), "bfloat16"),
        dv_output: txl.Tensor((txl.int64(),), "bfloat16"),
        bucketed_offsets: txl.Tensor((txl.int64(),), "int32"),
        bucketed_indices: txl.Tensor((txl.int64(),), "int32"),
        workspace: txl.Tensor((txl.int64(),), "float32"),
        edge_stride: "int64",
        softmax_scale: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(tasks * groups, heads, batch), block=WARPS * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1, required_block_size=True),
            backend_config=backend_config,
        )

        block, head, batch_idx = txl.cta_id()
        warp = txl.warp_id()
        with txl.if_(warp == txl.int32(13)), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(q_map))
                txl.ptx.prefetch.tensormap(txl.address_of(k_map))
                txl.ptx.prefetch.tensormap(txl.address_of(v_map))
                txl.ptx.prefetch.tensormap(txl.address_of(do_map))
                if direct_dkv:
                    txl.ptx.prefetch.tensormap(txl.address_of(dv_map))
                    txl.ptx.prefetch.tensormap(txl.address_of(dk_map))

        arena = txl.alloc_tensor((shared_bytes,), "uint8", scope="shared.dyn", align=1024)
        pool = txl.smem_pool(base=arena).pool
        q_pipe = _PipelinePair(txl.TMABar(pool, 2), txl.TCGen05Bar(pool, 2))
        do_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.TCGen05Bar(pool, 1))
        lse_pipe = _PipelinePair(txl.TMABar(pool, 2), txl.MBarrier(pool, 2))
        sum_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.MBarrier(pool, 1))
        s_pipe = _PipelinePair(txl.TCGen05Bar(pool, 1), txl.MBarrier(pool, 1))
        dp_pipe = _PipelinePair(txl.TCGen05Bar(pool, 1), txl.MBarrier(pool, 1))
        ds_pipe = _PipelinePair(txl.MBarrier(pool, 1), txl.TCGen05Bar(pool, 1))
        dkdv_pipe = _PipelinePair(txl.TCGen05Bar(pool, 2), txl.MBarrier(pool, 2))
        dq_pipe = _PipelinePair(txl.TCGen05Bar(pool, 1), txl.MBarrier(pool, 1))

        s_pipe.full.init(1)
        s_pipe.empty.init(8)
        _publish_pipeline_init()
        dp_pipe.full.init(1)
        dp_pipe.empty.init(8)
        _publish_pipeline_init()
        dkdv_pipe.full.init(1)
        dkdv_pipe.empty.init(8)
        _publish_pipeline_init()
        dq_pipe.full.init(1)
        dq_pipe.empty.init(4)
        _publish_pipeline_init()
        ds_pipe.full.init(8)
        ds_pipe.empty.init(1)
        _publish_pipeline_init()
        lse_pipe.full.init(1)
        lse_pipe.empty.init(8)
        sum_pipe.full.init(1)
        sum_pipe.empty.init(8)
        q_pipe.full.init(1)
        q_pipe.empty.init(1)
        do_pipe.full.init(1)
        do_pipe.empty.init(1)
        _publish_pipeline_init()
        tmem_mailbox = pool.alloc((1,), "uint32", align=4)
        assert pool.offset == 196

        # The Q and dO rings are links between the roles of one Task per CTA (records/cudnn_sm100_bsa_backward_blk128/plan.md); K travels with the first Q
        # fill, V with the first dO fill.
        launcher = mk.link()
        q_full_link = mk.link(mk.contracts.Mbarrier, q_pipe.full)
        q_empty_link = mk.link(mk.contracts.Mbarrier, q_pipe.empty)
        do_full_link = mk.link(mk.contracts.Mbarrier, do_pipe.full)
        do_empty_link = mk.link(mk.contracts.Mbarrier, do_pipe.empty)
        # The accumulator commits also hand the alias regions to the compute warps' epilogues (records/cudnn_sm100_bsa_backward_blk128/plan.md).
        dkdv_full_link = mk.link(mk.contracts.Mbarrier, dkdv_pipe.full)
        lse_full_link = mk.link(mk.contracts.Mbarrier, lse_pipe.full)
        lse_empty_link = mk.link(mk.contracts.Mbarrier, lse_pipe.empty)
        sum_full_link = mk.link(mk.contracts.Mbarrier, sum_pipe.full)
        sum_empty_link = mk.link(mk.contracts.Mbarrier, sum_pipe.empty)
        # The roles' TMEM and shared hand-offs (records/cudnn_sm100_bsa_backward_blk128/plan.md).
        s_full_link = mk.link(mk.contracts.Mbarrier, s_pipe.full)
        s_empty_link = mk.link(mk.contracts.Mbarrier, s_pipe.empty)
        dp_full_link = mk.link(mk.contracts.Mbarrier, dp_pipe.full)
        dp_empty_link = mk.link(mk.contracts.Mbarrier, dp_pipe.empty)
        dq_full_link = mk.link(mk.contracts.Mbarrier, dq_pipe.full)
        dq_empty_link = mk.link(mk.contracts.Mbarrier, dq_pipe.empty)
        ds_full_link = mk.link(mk.contracts.Mbarrier, ds_pipe.full)
        ds_empty_link = mk.link(mk.contracts.Mbarrier, ds_pipe.empty)
        dkdv_empty_link = mk.link(mk.contracts.Mbarrier, dkdv_pipe.empty)
        # The dK and dV epilogues stage their tiles in the Q stages and the dO buffer (from their start): the
        # alias regions, which the Task keeps (records/cudnn_sm100_bsa_backward_blk128/plan.md).
        stage_bytes = 128 * head_dim * 2
        epi_bytes = stage_bytes if direct_dkv else 32768
        alias_stages = epi_bytes // stage_bytes

        def smem(offset, size):
            return W(arena[offset : offset + size])

        def q_stage(stage):
            return smem(off_sq + stage * stage_bytes, stage_bytes)

        def q_rest(stage, cut):
            """Q stage ``stage``, less its alias part when ``cut``."""
            cells = txl.if_then_else(cut & (stage < alias_stages), stage_bytes, 0)
            return W(arena[off_sq + stage * stage_bytes + cells : off_sq + (stage + 1) * stage_bytes])

        def do_rest(cut):
            """The dO buffer, less its alias part (all of it) when ``cut``."""
            return W(arena[off_sdo + txl.if_then_else(cut, stage_bytes, 0) : off_sdo + stage_bytes])

        for stage in range(2):
            if stage >= alias_stages:
                mk.give(q_empty_link, stage, at=(stage, 1), completion="init", owns=q_stage(stage))
            else:
                mk.give(q_empty_link, stage, at=(stage, 1), completion="init", owns=())
        mk.give(do_empty_link, 0, at=(0, 1), completion="init", owns=())

        def lse_cells(stage):
            return arena[off_slse + stage * 512 : off_slse + stage * 512 + 512]

        sum_cells = arena[off_ssum : off_ssum + 512]
        for stage in range(2):
            mk.give(lse_empty_link, stage, at=(stage, 1), completion="init", owns=W(lse_cells(stage)))
        mk.give(sum_empty_link, 0, at=(0, 1), completion="init", owns=W(sum_cells))

        def tmem(first, last):
            return (W((tmem_mailbox, 0, 128, first, last)),) if first < last else ()

        # S (P in its first 64 columns); dP's columns, dS in their first 64 and dQ in their first head_dim.
        s_cols, dp_cols, dq_cols = tmem(TMEM_S, TMEM_S + 128), tmem(tmem_dp, tmem_dp + 128), tmem(tmem_dq, tmem_dq + head_dim)
        ds_smem = smem(off_sds, off_slse - off_sds)
        mk.give(s_empty_link, 0, at=(0, 1), completion="init", owns=s_cols)
        mk.give(dp_empty_link, 0, at=(0, 1), completion="init", owns=tmem(tmem_dq + head_dim, tmem_dp + 128))
        mk.give(dq_empty_link, 0, at=(0, 1), completion="init", owns=dq_cols)
        mk.give(ds_empty_link, 0, at=(0, 1), completion="init", owns=ds_smem)
        for stage in range(2):
            mk.give(dkdv_empty_link, stage, at=(stage, 1), completion="init", owns=())

        cta_index = (batch_idx * heads + head) * (tasks * groups) + block
        # Launcher take ids, unique in the launch: the CTA's own takes (slots 0-16), then 5 per edge.
        ids_per_cta = 17 + 5 * int(bucket)

        def take_id(slot):
            return cta_index * ids_per_cta + slot

        def edge_id(edge, kind):
            return take_id(17 + edge * 5 + kind)

        backward = mk.task("backward", cta_index)
        backward.__enter__()
        q_group = block // txl.int32(tasks)
        task = block - q_group * txl.int32(tasks)
        offsets_base = (
            (batch_idx * txl.int32(heads) + head) * txl.int32(groups) + q_group
        ) * txl.int32(tasks + 1)
        mk.take(launcher, take_id(1), owns=R(bucketed_offsets[offsets_base + task : offsets_base + task + 2]))
        begin = _load_i32(bucketed_offsets, offsets_base + task)
        end = _load_i32(bucketed_offsets, offsets_base + task + txl.int32(1))
        count = end - begin
        work = (count > txl.int32(0)) & (task * txl.int32(128) < txl.int32(seqlen_kv))
        bh_index = batch_idx * heads + head
        # The task's edges: the query blocks the load and reduce roles read (bucketed_indices).
        edges_at = txl.cast(bh_index, "int64") * edge_stride + txl.cast(begin, "int64")
        edges_end = edges_at + txl.cast(txl.max(count, 0), "int64")
        mk.take(launcher, take_id(2), owns=R(bucketed_indices[edges_at:edges_end]))

        def filled(offset, index):
            """Stage ``index`` at ``offset`` up to where the load warp fills it (all when edge ``index`` exists)."""
            return offset + index * stage_bytes + txl.if_then_else(index < count, stage_bytes, 0)

        def dkdv(is_dk):
            """What dkdv_full carries to the epilogue: the dK (dV) columns and the alias parts the loads filled."""
            columns = tmem_dk if is_dk else TMEM_DV
            tmem = W((tmem_mailbox, 0, 128, columns, columns + head_dim))
            if is_dk:
                return (tmem, *(W(arena[off_sq + s * stage_bytes : filled(off_sq, s)]) for s in range(alias_stages)))
            return (tmem, W(arena[off_sdo : filled(off_sdo, 0)]))
        backward.__exit__(None, None, None)

        def box(tensor_map, row, rows, columns=(0, head_dim)):
            """A 128-row box of a (head_dim, rows, heads, batch) TensorMap at ``row``."""
            return (tensor_map, columns, (txl.min(row, rows), txl.min(row + 128, rows)), (head, head + 1),
                    (batch_idx, batch_idx + 1))

        smem_base = txl.local_scalar("uint32")
        txl.assign(smem_base, txl.cuda.cvta_generic_to_shared(arena.ptr_to([0])))
        sp = txl.specialize(chain_dispatch=True)
        # Roles 12-15 share physical warpgroup 3, so all four must execute the
        # collective setmaxnreg transition with the same target.
        r_load = sp.role("load", warps=[13], regs=88)
        r_mma = sp.role("mma", warps=[12], regs=88)
        r_compute = sp.role("compute", warps=list(range(4, 12)), regs=136)
        r_reduce = sp.role("reduce", warps=list(range(4)), regs=152)
        r_idle = sp.role("idle", warps=[14], regs=88)
        r_empty = sp.role("empty", warps=[15], regs=88)

        with r_load, mk.task("load", cta_index):
            # K, V, the alias parts it fills, and the task's edges.
            mk.take(launcher, take_id(14), owns=(
                smem(off_sk, off_sdo - off_sk), W(arena[off_sdo : filled(off_sdo, 0)]),
                *(W(arena[off_sq + s * stage_bytes : filled(off_sq, s)]) for s in range(alias_stages)),
            ))
            mk.take(launcher, take_id(15), owns=R(bucketed_indices[edges_at:edges_end]))
            leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
            q_prod = txl.PipelineState(2, phase=0)
            do_prod = txl.PipelineState(1, phase=0)
            edge = txl.local_scalar("int32", init=txl.int32(0))
            bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
            bh_edge = bh * edge_stride
            bh_q = bh * txl.int64(q128)

            with txl.while_(edge < count):
                q_block = _load_i32(bucketed_indices, bh_edge + txl.cast(begin + edge, "int64"))
                q_block_safe = txl.Select(
                    q_block < txl.int32(q_blocks), q_block, txl.int32(q_blocks - 1)
                )
                first = edge == txl.int32(0)

                # A stage's first fill takes the stage less its alias part (records/cudnn_sm100_bsa_backward_blk128/plan.md).
                mk.take(q_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=q_rest(q_prod.stage, edge < 2))
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    q_bar = q_pipe.full.buf.ptr_to([q_prod.stage])
                    q_tx = txl.local_scalar("uint32", init=txl.uint32(head_dim * 256))
                    with txl.if_(first), txl.then_():
                        txl.assign(q_tx, txl.uint32(head_dim * 512))
                    # The edge's Q box.
                    mk.take(launcher, edge_id(edge, 0), owns=R(box(q_map, q_block_safe * 128, seqlen_q)))
                    with txl.if_(first), txl.then_():
                        # The task's K box.
                        mk.take(launcher, take_id(3), owns=R(box(k_map, task * 128, seqlen_kv)))
                        _issue_tma_tile(
                            k_map,
                            arena,
                            off_sk,
                            task * txl.int32(128),
                            head,
                            batch_idx,
                            q_bar,
                            head_dim,
                        )
                    _issue_tma_tile(
                        q_map,
                        arena,
                        off_sq + q_prod.stage * txl.int32(128 * head_dim * 2),
                        q_block_safe * txl.int32(128),
                        head,
                        batch_idx,
                        q_bar,
                        head_dim,
                    )
                    # Port: the source arms q_full (arrive.expect_tx) before its copies (records/cudnn_sm100_bsa_backward_blk128/plan.md).
                    mk.give(q_full_link, q_prod.stage, at=(q_prod.stage,), completion="target", tx=q_tx,
                            owns=(q_stage(q_prod.stage), smem(off_sk, txl.if_then_else(first, stage_bytes, 0))))
                mk.take(lse_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=W(lse_cells(q_prod.stage)))
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    lse_bar = lse_pipe.full.buf.ptr_to([q_prod.stage])
                    lse_at = sum_plane + bh_index * q128 + q_block_safe * 128
                    mk.take(launcher, edge_id(edge, 1), owns=R(workspace[lse_at : lse_at + 128]))
                    # Port: repair: the compute warps read the previous LSE rows in the generic proxy (records/cudnn_sm100_bsa_backward_blk128/plan.md).
                    txl.ptx.fence.proxy.async_.shared__cta()
                    _bulk_copy(
                        arena,
                        off_slse + q_prod.stage * txl.int32(512),
                        workspace.ptr_to(
                            [
                                txl.int64(sum_plane)
                                + bh_q
                                + txl.cast(q_block_safe, "int64") * txl.int64(128)
                            ]
                        ),
                        lse_bar,
                    )
                    mk.give(lse_full_link, q_prod.stage, at=(q_prod.stage,), completion="target", tx=txl.uint32(512),
                            owns=W(lse_cells(q_prod.stage)))
                q_prod.advance()

                mk.take(do_empty_link, do_prod.stage, at=(do_prod.stage, do_prod.phase ^ 1),
                        owns=do_rest(edge < 1))
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    do_bar = do_pipe.full.buf.ptr_to([do_prod.stage])
                    do_tx = txl.local_scalar("uint32", init=txl.uint32(head_dim * 256))
                    with txl.if_(first), txl.then_():
                        txl.assign(do_tx, txl.uint32(head_dim * 512))
                    # The edge's dO box.
                    mk.take(launcher, edge_id(edge, 2), owns=R(box(do_map, q_block_safe * 128, seqlen_q)))
                    with txl.if_(first), txl.then_():
                        # The task's V box.
                        mk.take(launcher, take_id(4), owns=R(box(v_map, task * 128, seqlen_kv)))
                        _issue_tma_tile(
                            v_map,
                            arena,
                            off_sv,
                            task * txl.int32(128),
                            head,
                            batch_idx,
                            do_bar,
                            head_dim,
                        )
                    _issue_tma_tile(
                        do_map,
                        arena,
                        off_sdo,
                        q_block_safe * txl.int32(128),
                        head,
                        batch_idx,
                        do_bar,
                        head_dim,
                    )
                    # Port: the source arms do_full (arrive.expect_tx) before its copies (records/cudnn_sm100_bsa_backward_blk128/plan.md).
                    mk.give(do_full_link, do_prod.stage, at=(do_prod.stage,), completion="target", tx=do_tx,
                            owns=(smem(off_sdo, stage_bytes), smem(off_sv, txl.if_then_else(first, stage_bytes, 0))))
                mk.take(sum_empty_link, do_prod.stage, at=(do_prod.stage, do_prod.phase ^ 1), owns=W(sum_cells))
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    sum_bar = sum_pipe.full.buf.ptr_to([do_prod.stage])
                    sum_at = bh_index * q128 + q_block_safe * 128
                    mk.take(launcher, edge_id(edge, 3), owns=R(workspace[sum_at : sum_at + 128]))
                    _bulk_copy(
                        arena,
                        off_ssum,
                        workspace.ptr_to([bh_q + txl.cast(q_block_safe, "int64") * txl.int64(128)]),
                        sum_bar,
                    )
                    mk.give(sum_full_link, do_prod.stage, at=(do_prod.stage,), completion="target", tx=txl.uint32(512),
                            owns=W(sum_cells))
                do_prod.advance()
                txl.assign(edge, edge + txl.int32(1))

            with txl.if_(work), txl.then_():
                # Source producer_tail drains both Q/LSE ring stages and the
                # single dO/dPsum stage only for a processed tile.
                # The last releases keep the alias parts (records/cudnn_sm100_bsa_backward_blk128/plan.md).
                mk.take(q_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=q_rest(q_prod.stage, txl.bool(True)))
                mk.take(lse_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=W(lse_cells(q_prod.stage)))
                q_prod.advance()
                mk.take(q_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=q_rest(q_prod.stage, txl.bool(True)))
                mk.take(lse_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=W(lse_cells(q_prod.stage)))
                mk.take(do_empty_link, do_prod.stage, at=(do_prod.stage, do_prod.phase ^ 1),
                        owns=do_rest(txl.bool(True)))
                mk.take(sum_empty_link, do_prod.stage, at=(do_prod.stage, do_prod.phase ^ 1), owns=W(sum_cells))

        with r_mma:
            # TMEM is allocated, published and deallocated outside the roles' Tasks (records/cudnn_sm100_bsa_backward_blk128/plan.md).
            txl.ptx[TMEM_ALLOC](
                txl.cuda.cvta_generic_to_shared(tmem_mailbox.ptr_to([0])), txl.uint32(TMEM_COLUMNS)
            )
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tcol = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tcol, tmem_mailbox.ptr_to([0]))
            mma = mk.task("mma", cta_index)
            mma.__enter__()
            # dV and dK, which the MMA accumulates until the end.
            mk.take(launcher, take_id(0), owns=tmem(TMEM_DV, TMEM_DV + head_dim) + tmem(tmem_dk, tmem_dk + head_dim))
            t_s = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_S))
            t_dv = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_DV))
            t_dp = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(tmem_dp))
            t_dq = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(tmem_dq))
            t_ds = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(tmem_ds))
            t_dk = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(tmem_dk))
            elected = txl.local_scalar("uint32", init=txl.cuda.elect_sync())

            desc = _desc_base(512)
            d_k = _desc_at(desc, smem_base + txl.uint32(off_sk))
            d_v = _desc_at(desc, smem_base + txl.uint32(off_sv))
            d_do = _desc_at(desc, smem_base + txl.uint32(off_sdo))
            d_ds = _desc_at(desc, smem_base + txl.uint32(off_sds))
            k_offsets = (0, 2, 4, 6)
            if head_dim == 128:
                k_offsets = (0, 2, 4, 6, 1024, 1026, 1028, 1030)
            reduce_offsets = (0, 128, 256, 384, 512, 640, 768, 896)

            q_cons = txl.PipelineState(2, phase=0)
            q_release = txl.PipelineState(2, phase=0)
            do_cons = txl.PipelineState(1, phase=0)
            s_prod = txl.PipelineState(1, phase=0)
            dp_prod = txl.PipelineState(1, phase=0)
            dq_prod = txl.PipelineState(1, phase=0)
            ds_cons = txl.PipelineState(1, phase=0)
            dkdv_prod = txl.PipelineState(2, phase=0)

            def q_desc(state):
                return _desc_at(
                    desc,
                    smem_base + txl.uint32(off_sq) + state.stage * txl.uint32(128 * head_dim * 2),
                )

            def issue_qk(state):
                _mma_chain(
                    t_s, d_k, q_desc(state), id_qk, k_offsets, k_offsets, txl.uint32(0), elected
                )

            def issue_dp():
                _mma_chain(t_dp, d_v, d_do, id_qk, k_offsets, k_offsets, txl.uint32(0), elected)

            def issue_dq():
                _mma_chain(
                    t_dq, d_ds, d_k, id_dq, reduce_offsets, reduce_offsets, txl.uint32(0), elected
                )

            def release_q(released):
                """The commit to q_empty after edge ``released``'s dK: without a later fill of the stage it keeps
                the alias part (records/cudnn_sm100_bsa_backward_blk128/plan.md)."""
                mk.give(q_empty_link, q_release.stage, at=(q_release.stage,), completion="tcgen05", pred=elected,
                        owns=q_rest(q_release.stage, released + 2 >= count))

            def release_do(released):
                mk.give(do_empty_link, do_cons.stage, at=(do_cons.stage,), completion="tcgen05", pred=elected,
                        owns=do_rest(released + 1 >= count))

            with txl.if_(work), txl.then_():
                mk.take(q_full_link, q_cons.stage, at=(q_cons.stage, q_cons.phase),
                        owns=(q_stage(q_cons.stage), smem(off_sk, stage_bytes)))
                mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)
                issue_qk(q_cons)
                q_cons.advance()
                mk.give(s_full_link, s_prod.stage, at=(s_prod.stage,), completion="tcgen05", pred=elected, owns=s_cols)
                s_prod.advance()

                mk.take(do_full_link, do_cons.stage, at=(do_cons.stage, do_cons.phase),
                        owns=(smem(off_sdo, stage_bytes), smem(off_sv, stage_bytes)))
                mk.take(dp_empty_link, dp_prod.stage, at=(dp_prod.stage, dp_prod.phase ^ 1),
                        owns=tmem(tmem_dq + head_dim, tmem_dp + 128))
                mk.take(dq_empty_link, dq_prod.stage, at=(dq_prod.stage, dq_prod.phase ^ 1), owns=dq_cols)
                issue_dp()
                mk.give(dp_full_link, dp_prod.stage, at=(dp_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dp_cols)
                dp_prod.advance()

                mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                _mma_tmem_chain(t_dv, t_s, d_do, id_dkdv, txl.uint32(0), elected)
                release_do(0)
                do_cons.advance()

                edge = txl.local_scalar("int32", init=txl.int32(1))
                dk_accumulate = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.while_(edge < count):
                    mk.take(q_full_link, q_cons.stage, at=(q_cons.stage, q_cons.phase),
                            owns=q_stage(q_cons.stage))
                    issue_qk(q_cons)
                    q_cons.advance()
                    mk.give(s_full_link, s_prod.stage, at=(s_prod.stage,), completion="tcgen05", pred=elected,
                            owns=s_cols)
                    s_prod.advance()

                    # dS comes with dP's columns, in TMEM and shared memory (records/cudnn_sm100_bsa_backward_blk128/plan.md).
                    mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    _mma_tmem_chain(t_dk, t_ds, q_desc(q_release), id_dkdv, dk_accumulate, elected)
                    txl.assign(dk_accumulate, txl.uint32(1))
                    release_q(edge - 1)
                    q_release.advance()

                    issue_dq()
                    mk.give(dq_full_link, dq_prod.stage, at=(dq_prod.stage,), completion="tcgen05", pred=elected,
                            owns=dq_cols)
                    dq_prod.advance()
                    mk.give(ds_empty_link, ds_cons.stage, at=(ds_cons.stage,), completion="tcgen05", pred=elected,
                            owns=ds_smem)
                    ds_cons.advance()

                    mk.take(do_full_link, do_cons.stage, at=(do_cons.stage, do_cons.phase),
                            owns=smem(off_sdo, stage_bytes))
                    mk.take(dq_empty_link, dq_prod.stage, at=(dq_prod.stage, dq_prod.phase ^ 1), owns=dq_cols)
                    mk.take(dp_empty_link, dp_prod.stage, at=(dp_prod.stage, dp_prod.phase ^ 1), owns=())
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    issue_dp()
                    mk.give(dp_full_link, dp_prod.stage, at=(dp_prod.stage,), completion="tcgen05", pred=elected,
                            owns=dp_cols)
                    dp_prod.advance()

                    mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    _mma_tmem_chain(t_dv, t_s, d_do, id_dkdv, txl.uint32(1), elected)
                    release_do(edge)
                    do_cons.advance()
                    txl.assign(edge, edge + txl.int32(1))

                # The source's extra commit after the last dV: no wait takes it.
                mk.give(s_full_link, s_prod.stage, at=(s_prod.stage,), completion="tcgen05", pred=elected, owns=())
                mk.take(dkdv_empty_link, dkdv_prod.stage, at=(dkdv_prod.stage, dkdv_prod.phase ^ 1), owns=())
                mk.give(dkdv_full_link, dkdv_prod.stage, at=(dkdv_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dkdv(False))
                dkdv_prod.advance()
                mk.take(dkdv_empty_link, dkdv_prod.stage, at=(dkdv_prod.stage, dkdv_prod.phase ^ 1), owns=())

                # dS comes with dP's columns, in TMEM and shared memory (records/cudnn_sm100_bsa_backward_blk128/plan.md).
                mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                _mma_tmem_chain(t_dk, t_ds, q_desc(q_release), id_dkdv, dk_accumulate, elected)
                mk.give(dkdv_full_link, dkdv_prod.stage, at=(dkdv_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dkdv(True))
                dkdv_prod.advance()

                issue_dq()
                mk.give(dq_full_link, dq_prod.stage, at=(dq_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dq_cols)
                dq_prod.advance()
                release_q(count - 1)
                q_release.advance()
                mk.give(ds_empty_link, ds_cons.stage, at=(ds_cons.stage,), completion="tcgen05", pred=elected,
                        owns=ds_smem)
                ds_cons.advance()
            mma.__exit__(None, None, None)

            txl.ptx[TMEM_RELINQUISH]()
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            txl.ptx[TMEM_DEALLOC](tcol, txl.uint32(TMEM_COLUMNS))
        with r_compute:
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tcol = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tcol, tmem_mailbox.ptr_to([0]))
            compute = mk.task("compute", cta_index)
            compute.__enter__()
            ctid = txl.tid_in_role()
            crow = ctid % txl.int32(128)
            # tid_in_role retains the physical CTA thread id.  Source maps
            # physical compute warpgroups 1 and 2 through bit 7, yielding
            # the required logical half order 1, 0.
            wg = txl.bitwise_and(ctid, txl.int32(128)) // txl.int32(128)
            row_group = (crow // txl.int32(32)) * txl.int32(32)
            scale_log2 = txl.local_scalar("float32")
            txl.ptx.mul.f32(scale_log2, softmax_scale, txl.float32(1.4426950408889634))

            s_cons = txl.PipelineState(1, phase=0)
            lse_cons = txl.PipelineState(2, phase=0)
            sum_cons = txl.PipelineState(1, phase=0)
            dp_cons = txl.PipelineState(1, phase=0)
            ds_prod = txl.PipelineState(1, phase=0)
            dkdv_cons = txl.PipelineState(2, phase=0)
            edge = txl.local_scalar("int32", init=txl.int32(0))
            with txl.while_(edge < count):
                mk.take(lse_full_link, lse_cons.stage, at=(lse_cons.stage, lse_cons.phase),
                        owns=R(lse_cells(lse_cons.stage)))
                mk.take(s_full_link, s_cons.stage, at=(s_cons.stage, s_cons.phase), owns=s_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                scores = txl.alloc_local((64,), "float32")
                for rep in range(2):
                    address = txl.cuda.get_tmem_addr(
                        tcol, row_group, txl.int32(TMEM_S + wg * 32 + rep * 64)
                    )
                    _tmem_load32(scores, rep * 32, address)
                kv_live = task * txl.int32(128) + crow < txl.int32(seqlen_kv)
                for j in range(64):
                    with txl.if_(kv_live == txl.bool(False)), txl.then_():
                        txl.assign(scores[j], txl.reinterpret(txl.uint32(0xFF800000), ty="float32"))
                for rep in range(2):
                    for pair in range(16):
                        j = rep * 32 + pair * 2
                        qcol = wg * txl.int32(32) + txl.int32(rep * 64 + pair * 2)
                        lse0 = txl.local_scalar("float32")
                        lse1 = txl.local_scalar("float32")
                        txl.ptx.ld.shared_.b32(
                            lse0,
                            arena.ptr_to(
                                [off_slse + lse_cons.stage * txl.int32(512) + qcol * txl.int32(4)]
                            ),
                        )
                        txl.ptx.ld.shared_.b32(
                            lse1,
                            arena.ptr_to(
                                [
                                    off_slse
                                    + lse_cons.stage * txl.int32(512)
                                    + (qcol + txl.int32(1)) * txl.int32(4)
                                ]
                            ),
                        )
                        neg0 = txl.local_scalar("float32")
                        neg1 = txl.local_scalar("float32")
                        txl.ptx.neg.f32(neg0, lse0)
                        txl.ptx.neg.f32(neg1, lse1)
                        lo, hi = _packed_fma(
                            scores[j], scores[j + 1], scale_log2, scale_log2, neg0, neg1
                        )
                        txl.ptx.ex2.approx.ftz.f32(scores[j], lo)
                        txl.ptx.ex2.approx.ftz.f32(scores[j + 1], hi)
                packed_p = txl.alloc_local((32,), "uint32")
                for j in range(32):
                    txl.ptx["cvt.rn.bf16x2.f32"](packed_p[j], scores[2 * j + 1], scores[2 * j])
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                txl.ptx.tcgen05.fence__after_thread_sync()
                for rep in range(2):
                    _tmem_store16(
                        packed_p,
                        rep * 16,
                        txl.cuda.get_tmem_addr(
                            tcol, row_group, txl.int32(TMEM_S + wg * 16 + rep * 32)
                        ),
                    )
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(s_empty_link, s_cons.stage, at=(s_cons.stage,), owns=s_cols)
                s_cons.advance()
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(lse_empty_link, lse_cons.stage, at=(lse_cons.stage,), owns=R(lse_cells(lse_cons.stage)))
                lse_cons.advance()

                mk.take(sum_full_link, sum_cons.stage, at=(sum_cons.stage, sum_cons.phase), owns=R(sum_cells))
                mk.take(dp_full_link, dp_cons.stage, at=(dp_cons.stage, dp_cons.phase), owns=dp_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                for rep in range(2):
                    dp_values = txl.alloc_local((32,), "float32")
                    address = txl.cuda.get_tmem_addr(
                        tcol, row_group, txl.int32(tmem_dp + wg * 32 + rep * 64)
                    )
                    _tmem_load32(dp_values, 0, address)
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                    for pair in range(16):
                        j = pair * 2
                        qcol = wg * txl.int32(32) + txl.int32(rep * 64 + pair * 2)
                        sum0 = txl.local_scalar("float32")
                        sum1 = txl.local_scalar("float32")
                        txl.ptx.ld.shared_.b32(sum0, arena.ptr_to([off_ssum + qcol * txl.int32(4)]))
                        txl.ptx.ld.shared_.b32(
                            sum1, arena.ptr_to([off_ssum + (qcol + txl.int32(1)) * txl.int32(4)])
                        )
                        lo, hi = _packed_binary(
                            "sub.rn.f32x2", dp_values[j], dp_values[j + 1], sum0, sum1
                        )
                        lo, hi = _packed_binary(
                            "mul.rn.f32x2", lo, hi, scores[rep * 32 + j], scores[rep * 32 + j + 1]
                        )
                        txl.assign(dp_values[j], lo)
                        txl.assign(dp_values[j + 1], hi)
                    packed_ds = txl.alloc_local((16,), "uint32")
                    for j in range(16):
                        txl.ptx["cvt.rn.bf16x2.f32"](
                            packed_ds[j], dp_values[2 * j + 1], dp_values[2 * j]
                        )
                    if rep == 0:
                        mk.take(ds_empty_link, ds_prod.stage, at=(ds_prod.stage, ds_prod.phase ^ 1), owns=ds_smem)
                        txl.ptx.tcgen05.fence__after_thread_sync()
                    _tmem_store16(
                        packed_ds,
                        0,
                        txl.cuda.get_tmem_addr(
                            tcol, row_group, txl.int32(tmem_ds + wg * 16 + rep * 32)
                        ),
                    )
                    for group in range(4):
                        qcol = wg * txl.int32(32) + txl.int32(rep * 64 + group * 8)
                        base = group * 4
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to([_tile_byte(off_sds, crow, qcol)]),
                            packed_ds[base],
                            packed_ds[base + 1],
                            packed_ds[base + 2],
                            packed_ds[base + 3],
                        )
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(dp_empty_link, dp_cons.stage, at=(dp_cons.stage,), owns=())
                dp_cons.advance()
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(sum_empty_link, sum_cons.stage, at=(sum_cons.stage,), owns=R(sum_cells))
                sum_cons.advance()
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(ds_full_link, ds_prod.stage, at=(ds_prod.stage,), owns=(ds_smem,) + dp_cols)
                ds_prod.advance()
                txl.assign(edge, edge + txl.int32(1))
            compute.__exit__(None, None, None)

            epilogue = mk.task("epilogue", cta_index)
            epilogue.__enter__()
            # The alias parts no load fills.
            mk.take(launcher, take_id(16), owns=(
                *(W(arena[filled(off_sq, s) : off_sq + (s + 1) * stage_bytes]) for s in range(alias_stages)),
                W(arena[filled(off_sdo, 0) : off_sdo + epi_bytes]),
            ))
            with txl.if_(work), txl.then_():
                bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
                for is_dk in (False, True):
                    mk.take(dkdv_full_link, dkdv_cons.stage, at=(dkdv_cons.stage, dkdv_cons.phase),
                            owns=dkdv(is_dk))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    # The completion wait orders TCGen's async shared-memory
                    # reads.  Bridge that proxy before the compute warps reuse
                    # the same Q/dO storage through generic shared stores.
                    txl.ptx.fence.proxy.async_.shared__cta()
                    tmem_offset = tmem_dk if is_dk else TMEM_DV
                    epi_base = off_sq if is_dk else off_sdo
                    if direct_dkv:
                        values = txl.alloc_local((head_dim // 2,), "float32")
                        for stage in range(head_dim // 64):
                            address = txl.cuda.get_tmem_addr(
                                tcol,
                                row_group,
                                txl.int32(tmem_offset + wg * (head_dim // 2) + stage * 32),
                            )
                            _tmem_load32(values, stage * 32, address)
                        txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                        if is_dk:
                            for pair in range(head_dim // 4):
                                j = pair * 2
                                lo, hi = _packed_binary(
                                    "mul.rn.f32x2",
                                    values[j],
                                    values[j + 1],
                                    softmax_scale,
                                    softmax_scale,
                                )
                                txl.assign(values[j], lo)
                                txl.assign(values[j + 1], hi)
                        packed = txl.alloc_local((head_dim // 4,), "uint32")
                        for pair in range(head_dim // 4):
                            txl.ptx["cvt.rn.bf16x2.f32"](
                                packed[pair], values[pair * 2 + 1], values[pair * 2]
                            )
                        for group in range(head_dim // 16):
                            base = group * 4
                            txl.ptx.st.shared.v4.b32(
                                arena.ptr_to(
                                    [_epi_bf16_byte(epi_base, wg, crow, group * 8, head_dim // 2)]
                                ),
                                packed[base],
                                packed[base + 1],
                                packed[base + 2],
                                packed[base + 3],
                            )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(128))
                        with txl.if_(crow < txl.int32(32)), txl.then_():
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                target_map = dk_map if is_dk else dv_map
                                # The workgroup's half of the task's dK or dV rows.
                                mk.take(launcher, take_id(6 + 2 * int(is_dk)) + wg, owns=W(box(
                                    target_map, task * 128, seqlen_kv,
                                    (wg * (head_dim // 2), wg * (head_dim // 2) + head_dim // 2))))
                                txl.ptx[TMA_S2G](
                                    txl.address_of(target_map),
                                    wg * txl.int32(head_dim // 2),
                                    task * txl.int32(128),
                                    head,
                                    batch_idx,
                                    arena.ptr_to(
                                        [epi_base + wg * txl.int32(128 * (head_dim // 2) * 2)]
                                    ),
                                    TMA_CACHE,
                                )
                            txl.ptx.bar.arrive(
                                txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160)
                            )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160))
                    else:
                        for stage in range(head_dim // 64):
                            values = txl.alloc_local((32,), "float32")
                            address = txl.cuda.get_tmem_addr(
                                tcol,
                                row_group,
                                txl.int32(tmem_offset + wg * (head_dim // 2) + stage * 32),
                            )
                            _tmem_load32(values, 0, address)
                            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                            for vec in range(8):
                                base = vec * 4
                                txl.ptx.st.shared.v4.b32(
                                    arena.ptr_to(
                                        [
                                            epi_base
                                            + wg * txl.int32(16384)
                                            + txl.int32(vec * 2048)
                                            + crow * txl.int32(16)
                                        ]
                                    ),
                                    values[base],
                                    values[base + 1],
                                    values[base + 2],
                                    values[base + 3],
                                )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(128))
                            with txl.if_(crow < txl.int32(32)), txl.then_():
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    base = dk_base if is_dk else dv_base
                                    dst = (
                                        txl.int64(base)
                                        + bh * txl.int64(k128 * head_dim)
                                        + txl.cast(task, "int64") * txl.int64(128 * head_dim)
                                        + txl.cast(wg, "int64") * txl.int64(128 * head_dim // 2)
                                        + txl.int64(stage * 4096)
                                    )
                                    # The workgroup's 32 columns of the task's dK or dV accumulator rows.
                                    at = (base + bh_index * (k128 * head_dim) + task * (128 * head_dim)
                                          + wg * (128 * head_dim // 2) + stage * 4096)
                                    mk.take(launcher, take_id(6 + 4 * int(is_dk) + 2 * stage) + wg,
                                            owns=ADD(workspace[at : at + 4096]))
                                    txl.ptx[
                                        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32"
                                    ](
                                        workspace.ptr_to([dst]),
                                        arena.ptr_to([epi_base + wg * txl.int32(16384)]),
                                        txl.uint32(16384),
                                    )
                                if stage < head_dim // 64 - 1:
                                    txl.ptx.cp.async_.bulk.commit_group()
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                txl.ptx.bar.arrive(
                                    txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160)
                                )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160))
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                        mk.give(dkdv_empty_link, dkdv_cons.stage, at=(dkdv_cons.stage,), owns=dkdv(is_dk)[:1])
                    dkdv_cons.advance()
            if direct_dkv:
                tile_live = task * txl.int32(128) < txl.int32(seqlen_kv)
                with txl.if_((work == txl.bool(False)) & tile_live), txl.then_():
                    # The task's dK and dV rows (zero without edges).
                    kv_first, kv_last = task * 128, txl.min(task * 128 + 128, seqlen_kv)
                    mk.take(launcher, take_id(5), owns=(
                        W(rows_of(dk_output, seqlen_kv, kv_first, kv_last, batch_idx, head)),
                        W(rows_of(dv_output, seqlen_kv, kv_first, kv_last, batch_idx, head))))
                    row = ctid % txl.int32(128)
                    seq = task * txl.int32(128) + row
                    compute_half = ctid // txl.int32(128) - txl.int32(1)
                    destination = (
                        (
                            (
                                txl.cast(batch_idx, "int64") * txl.int64(seqlen_kv)
                                + txl.cast(seq, "int64")
                            )
                            * txl.int64(heads)
                            + txl.cast(head, "int64")
                        )
                        if bshd
                        else (
                            (
                                txl.cast(batch_idx, "int64") * txl.int64(heads)
                                + txl.cast(head, "int64")
                            )
                            * txl.int64(seqlen_kv)
                            + txl.cast(seq, "int64")
                        )
                    ) * txl.int64(head_dim)
                    with txl.if_(seq < txl.int32(seqlen_kv)), txl.then_():
                        with txl.if_(compute_half == txl.int32(0)), txl.then_():
                            for vec in range(head_dim // 8):
                                txl.ptx.st.global_.v4.b32(
                                    dk_output.ptr_to([destination + txl.int64(vec * 8)]),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
                        with txl.if_(compute_half == txl.int32(1)), txl.then_():
                            for vec in range(head_dim // 8):
                                txl.ptx.st.global_.v4.b32(
                                    dv_output.ptr_to([destination + txl.int64(vec * 8)]),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
            epilogue.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
        with r_reduce:
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tcol = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tcol, tmem_mailbox.ptr_to([0]))
            reduce = mk.task("reduce", cta_index)
            reduce.__enter__()
            # The dQ staging and the task's edges.
            mk.take(launcher, take_id(3), owns=(smem(off_sdq, shared_bytes - off_sdq),
                                                R(bucketed_indices[edges_at:edges_end])))
            rtid = txl.tid_in_role()
            row_group = (rtid // txl.int32(32)) * txl.int32(32)
            dq_cons = txl.PipelineState(1, phase=0)
            store_stage = txl.local_scalar("int32", init=txl.int32(0))
            edge = txl.local_scalar("int32", init=txl.int32(0))
            bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
            bh_edge = bh * edge_stride
            with txl.while_(edge < count):
                mk.take(dq_full_link, dq_cons.stage, at=(dq_cons.stage, dq_cons.phase), owns=dq_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                q_block = _load_i32(bucketed_indices, bh_edge + txl.cast(begin + edge, "int64"))
                q_block_safe = txl.Select(
                    q_block < txl.int32(q_blocks), q_block, txl.int32(q_blocks - 1)
                )
                # The edge's dQ accumulator rows (bulk reduce-adds).
                dq_at = dq_base + bh_index * (q128 * head_dim) + q_block_safe * (128 * head_dim)
                mk.take(launcher, edge_id(edge, 4), owns=ADD(workspace[dq_at : dq_at + 128 * head_dim]))
                values = txl.alloc_local((head_dim,), "float32")
                for chunk in range(head_dim // 32):
                    address = txl.cuda.get_tmem_addr(
                        tcol, row_group, txl.int32(tmem_dq + chunk * 32)
                    )
                    _tmem_load32(values, chunk * 32, address)
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(dq_empty_link, dq_cons.stage, at=(dq_cons.stage,), owns=dq_cols)
                dq_cons.advance()

                for chunk in range(head_dim // 32):
                    for vec in range(8):
                        base = chunk * 32 + vec * 4
                        address = (
                            off_sdq
                            + store_stage * txl.int32(16384)
                            + txl.int32(vec * 2048)
                            + rtid * txl.int32(16)
                        )
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to([address]),
                            values[base],
                            values[base + 1],
                            values[base + 2],
                            values[base + 3],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                    with txl.if_(txl.warp_id() == txl.int32(0)), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            dst = (
                                txl.int64(dq_base)
                                + bh * txl.int64(q128 * head_dim)
                                + txl.cast(q_block_safe, "int64") * txl.int64(128 * head_dim)
                                + txl.int64(chunk * 4096)
                            )
                            txl.ptx["cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32"](
                                workspace.ptr_to([dst]),
                                arena.ptr_to([off_sdq + store_stage * txl.int32(16384)]),
                                txl.uint32(16384),
                            )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group.read(1)
                    txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                    txl.assign(store_stage, txl.Select(store_stage == txl.int32(1), 0, 1))
                txl.assign(edge, edge + txl.int32(1))
            with txl.if_(work), txl.then_():
                with txl.if_(txl.warp_id() == txl.int32(0)), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
            txl.ptx.cp.async_.bulk.wait_group.read(0)
            reduce.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))

        with r_idle:
            pass
        with r_empty:
            pass

    def make_postprocess(seq_len, padded_len, source_base):
        @txl.kernel()
        def postprocess(
            workspace: txl.Tensor((txl.int64(),), "float32"),
            output: txl.Tensor((txl.int64(),), "bfloat16"),
            output_scale: "float32",
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(
                    grid=((seq_len + 127) // 128, heads, batch), block=4 * 32
                ),
                kernel_attrs=txl.cuda.KernelAttributes(
                    min_blocks_per_sm=1, required_block_size=True
                ),
                backend_config=backend_config,
            )

            seq_tile, head, batch_idx = txl.cta_id()
            # One Task per CTA (128 rows of one accumulator).
            launcher = mk.link()
            item = (batch_idx * heads + head) * ((seq_len + 127) // 128) + seq_tile
            task = mk.task("convert", item)
            task.__enter__()
            tile_at = source_base + (batch_idx * heads + head) * (padded_len * head_dim) + seq_tile * (128 * head_dim)
            out_first, out_last = seq_tile * 128, txl.min(seq_tile * 128 + 128, seq_len)
            tid = txl.thread_id()
            seq = seq_tile * txl.int32(128) + tid
            bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
            arena = txl.alloc_tensor((128 * head_dim * 4,), "uint8", scope="shared.dyn", align=1024)
            mk.take(launcher, item, owns=(
                R(workspace[tile_at : tile_at + 128 * head_dim]),
                W(rows_of(output, seq_len, out_first, out_last, batch_idx, head)), W(arena[:]),
            ))
            source = (
                txl.int64(source_base)
                + bh * txl.int64(padded_len * head_dim)
                + txl.cast(seq_tile, "int64") * txl.int64(128 * head_dim)
            )
            for vec in range(head_dim // 4):
                element = tid * txl.int32(4) + txl.int32(vec * 512)
                txl.ptx["cp.async.cg.shared.global"](
                    arena.ptr_to([element * txl.int32(4)]),
                    workspace.ptr_to([source + txl.cast(element, "int64")]),
                    16,
                    16,
                )
            txl.ptx.cp.async_.commit_group()
            txl.ptx.cp.async_.wait_group(0)
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(128))

            values = txl.alloc_local((head_dim,), "float32")
            for vec in range(head_dim // 4):
                element = tid * txl.int32(4) + txl.int32(vec * 512)
                txl.ptx.ld.shared_.v4.b32(
                    values[vec * 4],
                    values[vec * 4 + 1],
                    values[vec * 4 + 2],
                    values[vec * 4 + 3],
                    arena.ptr_to([element * txl.int32(4)]),
                )
            scaled = txl.alloc_local((head_dim,), "float32")
            for pair in range(head_dim // 2):
                lo, hi = _packed_binary(
                    "mul.f32x2", values[pair * 2], values[pair * 2 + 1], output_scale, output_scale
                )
                txl.assign(scaled[pair * 2], lo)
                txl.assign(scaled[pair * 2 + 1], hi)
            packed = txl.alloc_local((head_dim // 2,), "uint32")
            for pair in range(head_dim // 2):
                txl.ptx["cvt.rn.bf16x2.f32"](packed[pair], scaled[pair * 2 + 1], scaled[pair * 2])
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(128))
            for group in range(head_dim // 8):
                base = group * 4
                byte = _tile_byte(0, tid, txl.int32(group * 8))
                txl.ptx.st.shared.v4.b32(
                    arena.ptr_to([byte]),
                    packed[base],
                    packed[base + 1],
                    packed[base + 2],
                    packed[base + 3],
                )
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(128))
            threads_per_row = txl.int32(head_dim // 8)
            row_step = txl.int32(128 // (head_dim // 8))
            row_base = tid // threads_per_row
            feature = (tid % threads_per_row) * txl.int32(8)
            for rep in range(head_dim // 8):
                row = row_base + txl.int32(rep) * row_step
                seq = seq_tile * txl.int32(128) + row
                with txl.if_(seq < txl.int32(seq_len)), txl.then_():
                    words = txl.alloc_local((4,), "uint32")
                    byte = _tile_byte(0, row, feature)
                    txl.ptx.ld.shared_.v4.b32(
                        words[0], words[1], words[2], words[3], arena.ptr_to([byte])
                    )
                    destination = (
                        (
                            (
                                txl.cast(batch_idx, "int64") * txl.int64(seq_len)
                                + txl.cast(seq, "int64")
                            )
                            * txl.int64(heads)
                            + txl.cast(head, "int64")
                        )
                        if bshd
                        else (
                            (
                                txl.cast(batch_idx, "int64") * txl.int64(heads)
                                + txl.cast(head, "int64")
                            )
                            * txl.int64(seq_len)
                            + txl.cast(seq, "int64")
                        )
                    ) * txl.int64(head_dim)
                    txl.ptx.st.global_.v4.b32(
                        output.ptr_to([destination + txl.cast(feature, "int64")]),
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                    )
            task.__exit__(None, None, None)

        return postprocess.func

    kernels = [preprocess.func, bwd.func]
    kernels.append(make_postprocess(seqlen_q, q128, dq_base))
    if not direct_dkv:
        kernels.append(make_postprocess(seqlen_kv, k128, dk_base))
        kernels.append(make_postprocess(seqlen_kv, k128, dv_base))
    return tuple(kernels)
