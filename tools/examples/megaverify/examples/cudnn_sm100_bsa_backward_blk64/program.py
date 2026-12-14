# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 blk64 block-sparse attention backward (row statistics, main backward, conversion) decomposed into
Tasks; see records/cudnn_sm100_bsa_backward_blk64/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_backward_sm100_blk64.kernel import (
    BAR_COMPUTE,
    BAR_CTA,
    BAR_DEALLOC,
    BAR_REDUCE,
    BAR_TMEM,
    ID_DKDV,
    ID_DQ,
    ID_QK,
    OFF_SDO,
    OFF_SDQ,
    OFF_SDS,
    OFF_SK,
    OFF_SLSE,
    OFF_SP,
    OFF_SQ,
    OFF_SSUM,
    OFF_SV,
    SHARED_BYTES,
    TMA_CACHE,
    TMA_REDUCE,
    TMEM_ALLOC,
    TMEM_COLUMNS,
    TMEM_DEALLOC,
    TMEM_DK,
    TMEM_DP,
    TMEM_DQ,
    TMEM_DV,
    TMEM_S,
    WARPS,
    _butterfly_sum_f32,
    _desc_at,
    _desc_base,
    _issue_tma_pair_tile,
    _issue_tma_tile,
    _load_i32,
    _mma_chain,
    _packed_binary,
    _packed_fma,
    _publish_pipeline_init,
    _tile_byte,
    _tmem_load16,
    _tmem_load32,
)

R, W, ADD = mk.permission.R, mk.permission.W, mk.permission.ADD

# Port: the four reduction warps join the deallocation barrier (records/cudnn_sm100_bsa_backward_blk64/plan.md).
DEALLOC_JOIN = (BAR_DEALLOC[0], BAR_DEALLOC[1] + 128)


def get_kernel(*, backend_config=None, **config):
    batch = int(config["batch"])
    heads = int(config["num_heads"])
    seqlen_q = int(config["seqlen_q"])
    seqlen_kv = int(config["seqlen_kv"])
    has_block_sizes = bool(config["has_block_sizes"])
    q_blocks = (seqlen_q + 63) // 64
    bucket = config.get("bucket_size_blocks")
    if bucket is None:
        bucket = 1024 if q_blocks >= 3000 else (1088 if q_blocks < 2048 else 1152)
    groups = (q_blocks + int(bucket) - 1) // int(bucket)
    tasks = (seqlen_kv + 63) // 64
    q8 = (seqlen_q + 7) // 8 * 8
    k8 = (seqlen_kv + 7) // 8 * 8
    bh_count = batch * heads
    sum_plane = bh_count * q8
    dq_base = 2 * sum_plane
    dk_base = dq_base + bh_count * q8 * 128
    dv_base = dk_base + bh_count * k8 * 128

    @txl.kernel()
    def sum_odo(
        o: txl.Tensor((txl.int64(),), "bfloat16"),
        do: txl.Tensor((txl.int64(),), "bfloat16"),
        lse: txl.Tensor((txl.int64(),), "float32"),
        workspace: txl.Tensor((txl.int64(),), "float32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=((seqlen_q + 15) // 16, heads, batch), block=4 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1, required_block_size=True),
            backend_config=backend_config,
        )

        q_tile, head, batch_idx = txl.cta_id()
        # One Task per CTA (16 query rows): its warps' shuffles stay inside it.
        launcher = mk.link()
        item = (batch_idx * heads + head) * ((seqlen_q + 15) // 16) + q_tile
        task = mk.task("row_statistics", item)
        task.__enter__()
        rows = (batch_idx * heads + head) * seqlen_q
        first, last = q_tile * 16, txl.min(q_tile * 16 + 16, seqlen_q)
        plane = (batch_idx * heads + head) * q8
        mk.take(launcher, item, owns=(
            R(o[(rows + first) * 128 : (rows + last) * 128]), R(do[(rows + first) * 128 : (rows + last) * 128]),
            R(lse[rows + first : rows + last]), W(workspace[plane + first : plane + last]),
            W(workspace[sum_plane + plane + first : sum_plane + plane + last]),
        ))
        tid = txl.thread_id()
        tidx = tid % txl.int32(8)
        tidy = tid // txl.int32(8)
        q_idx = q_tile * txl.int32(16) + tidy
        with txl.if_(q_idx < txl.int32(seqlen_q)), txl.then_():
            acc = txl.local_scalar("float32", init=txl.float32(0.0))
            row = txl.cast(
                ((batch_idx * txl.int32(heads) + head) * txl.int32(seqlen_q) + q_idx)
                * txl.int32(128),
                "int64",
            )
            for step in range(8):
                dim = (tidx + txl.int32(step * 8)) * txl.int32(2)
                ow = txl.local_scalar("uint32")
                dw = txl.local_scalar("uint32")
                txl.ptx.ld.global_.b32(ow, o.ptr_to([row + txl.cast(dim, "int64")]))
                txl.ptx.ld.global_.b32(dw, do.ptr_to([row + txl.cast(dim, "int64")]))
                product = txl.local_scalar("uint32")
                txl.ptx["mul.bf16x2"](product, ow, dw)
                lo = txl.local_scalar("uint16")
                hi = txl.local_scalar("uint16")
                txl.ptx.mov.b32(lo, hi, product)
                fragment = txl.local_scalar("float32")
                txl.ptx["cvt.f32.bf16"](fragment, lo)
                txl.ptx["add.rn.f32.bf16"](fragment, hi, fragment)
                txl.ptx.add.f32(acc, acc, fragment)
            total = _butterfly_sum_f32(acc)
            with txl.if_(tidx == txl.int32(0)), txl.then_():
                value = txl.local_scalar("float32")
                txl.ptx.neg.f32(value, total)
                bhq = txl.cast(
                    (batch_idx * txl.int32(heads) + head) * txl.int32(q8) + q_idx, "int64"
                )
                txl.ptx.st.global_.b32(workspace.ptr_to([bhq]), value)
                lse_value = txl.local_scalar("float32")
                lse_index = txl.cast(
                    (batch_idx * txl.int32(heads) + head) * txl.int32(seqlen_q) + q_idx, "int64"
                )
                txl.ptx.ld.global_.b32(lse_value, lse.ptr_to([lse_index]))
                scaled = txl.local_scalar("float32")
                txl.ptx.mul.f32(scaled, lse_value, txl.float32(-1.4426950408889634))
                txl.ptx.st.global_.b32(workspace.ptr_to([txl.int64(sum_plane) + bhq]), scaled)
        task.__exit__(None, None, None)

    @txl.kernel()
    def bwd(
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        do_map: txl.Ptr(txl.TensorMap),
        dq_map: txl.Ptr(txl.TensorMap),
        bucketed_offsets: txl.Tensor((txl.int64(),), "int32"),
        bucketed_indices: txl.Tensor((txl.int64(),), "int32"),
        block_sizes: txl.Tensor((txl.int64(),), "int32"),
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
            txl.ptx.prefetch.tensormap(txl.address_of(q_map))
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))
            txl.ptx.prefetch.tensormap(txl.address_of(do_map))

        arena = txl.alloc_tensor((SHARED_BYTES,), "uint8", scope="shared.dyn", align=1024)
        pool = txl.smem_pool(base=arena).pool
        q_pipe = txl.Pipeline(pool, 2, full="tma", empty="tcgen05", init_full=1, init_empty=1)
        _publish_pipeline_init()
        do_pipe = txl.Pipeline(pool, 1, full="tma", empty="tcgen05", init_full=1, init_empty=1)
        _publish_pipeline_init()
        lse_pipe = txl.Pipeline(pool, 1, full="mbar", empty="mbar", init_full=32, init_empty=256)
        _publish_pipeline_init()
        sum_pipe = txl.Pipeline(pool, 1, full="mbar", empty="mbar", init_full=32, init_empty=256)
        _publish_pipeline_init()
        s_pipe = txl.Pipeline(pool, 1, full="tcgen05", empty="mbar", init_full=1, init_empty=256)
        _publish_pipeline_init()
        dp_pipe = txl.Pipeline(pool, 1, full="tcgen05", empty="mbar", init_full=1, init_empty=256)
        _publish_pipeline_init()
        dq_pipe = txl.Pipeline(pool, 1, full="tcgen05", empty="mbar", init_full=1, init_empty=128)
        _publish_pipeline_init()
        p_pipe = txl.Pipeline(pool, 1, full="mbar", empty="tcgen05", init_full=256, init_empty=1)
        _publish_pipeline_init()
        ds_pipe = txl.Pipeline(pool, 1, full="mbar", empty="tcgen05", init_full=256, init_empty=1)
        _publish_pipeline_init()
        dkdv_pipe = txl.Pipeline(pool, 2, full="tcgen05", empty="mbar", init_full=1, init_empty=256)
        _publish_pipeline_init()
        tmem_mailbox = pool.alloc((1,), "uint32", align=4)
        assert pool.offset == 196
        # The load warp's rings to the backward Task (records/cudnn_sm100_bsa_backward_blk64/plan.md); K travels with the first Q fill, V with the first dO
        # fill.
        launcher = mk.link()
        q_full_link = mk.link(mk.contracts.Mbarrier, q_pipe.full)
        q_empty_link = mk.link(mk.contracts.Mbarrier, q_pipe.empty)
        do_full_link = mk.link(mk.contracts.Mbarrier, do_pipe.full)
        do_empty_link = mk.link(mk.contracts.Mbarrier, do_pipe.empty)
        lse_full_link = mk.link(mk.contracts.Mbarrier, lse_pipe.full)
        lse_empty_link = mk.link(mk.contracts.Mbarrier, lse_pipe.empty)
        sum_full_link = mk.link(mk.contracts.Mbarrier, sum_pipe.full)
        sum_empty_link = mk.link(mk.contracts.Mbarrier, sum_pipe.empty)
        # The roles' TMEM and shared hand-offs (records/cudnn_sm100_bsa_backward_blk64/plan.md).
        s_full_link = mk.link(mk.contracts.Mbarrier, s_pipe.full)
        s_empty_link = mk.link(mk.contracts.Mbarrier, s_pipe.empty)
        dp_full_link = mk.link(mk.contracts.Mbarrier, dp_pipe.full)
        dp_empty_link = mk.link(mk.contracts.Mbarrier, dp_pipe.empty)
        dq_full_link = mk.link(mk.contracts.Mbarrier, dq_pipe.full)
        dq_empty_link = mk.link(mk.contracts.Mbarrier, dq_pipe.empty)
        p_full_link = mk.link(mk.contracts.Mbarrier, p_pipe.full)
        p_empty_link = mk.link(mk.contracts.Mbarrier, p_pipe.empty)
        ds_full_link = mk.link(mk.contracts.Mbarrier, ds_pipe.full)
        ds_empty_link = mk.link(mk.contracts.Mbarrier, ds_pipe.empty)
        dkdv_full_link = mk.link(mk.contracts.Mbarrier, dkdv_pipe.full)
        dkdv_empty_link = mk.link(mk.contracts.Mbarrier, dkdv_pipe.empty)

        def smem(offset, size):
            return W(arena[offset : offset + size])

        def q_stage_of(stage):
            return smem(OFF_SQ + stage * 32768, 32768)

        for stage in range(2):
            mk.give(q_empty_link, stage, at=(stage, 1), completion="init", owns=q_stage_of(stage))
        mk.give(do_empty_link, 0, at=(0, 1), completion="init", owns=smem(OFF_SDO, 32768))
        lse_cells, sum_cells = arena[OFF_SLSE:OFF_SSUM], arena[OFF_SSUM:SHARED_BYTES]
        lse_buffer, sum_buffer = W(lse_cells), W(sum_cells)
        mk.give(lse_empty_link, 0, at=(0, 1), completion="init", owns=lse_buffer)
        mk.give(sum_empty_link, 0, at=(0, 1), completion="init", owns=sum_buffer)

        def tmem(first, last):
            return (W((tmem_mailbox, 0, 128, first, last)),)

        s_cols, dp_cols, dq_cols = tmem(TMEM_S, TMEM_S + 64), tmem(TMEM_DP, TMEM_DP + 64), tmem(TMEM_DQ, TMEM_DQ + 128)
        # dQ's columns past dP's: the MMA holds them while the compute warps read dP.
        dq_rest = tmem(TMEM_DP + 64, TMEM_DQ + 128)
        dk_cols, dv_cols = tmem(TMEM_DK, TMEM_DK + 64), tmem(TMEM_DV, TMEM_DV + 64)
        p_smem, ds_smem = smem(OFF_SP, OFF_SDO - OFF_SP), smem(OFF_SDS, OFF_SDQ - OFF_SDS)
        mk.give(s_empty_link, 0, at=(0, 1), completion="init", owns=s_cols)
        mk.give(dp_empty_link, 0, at=(0, 1), completion="init", owns=dp_cols)
        mk.give(dq_empty_link, 0, at=(0, 1), completion="init", owns=dq_rest)
        mk.give(p_empty_link, 0, at=(0, 1), completion="init", owns=p_smem)
        mk.give(ds_empty_link, 0, at=(0, 1), completion="init", owns=ds_smem)
        for stage in range(2):
            mk.give(dkdv_empty_link, stage, at=(stage, 1), completion="init", owns=())
        txl.ptx.bar.sync(txl.uint32(BAR_CTA[0]), txl.uint32(BAR_CTA[1]))

        cta_index = (batch_idx * heads + head) * (tasks * groups) + block
        # Launcher take ids, unique in the launch: the CTA's own takes (slots 0-7), then 8 per pair of edges.
        ids_per_cta = 8 + 8 * ((int(bucket) + 1) // 2)

        def take_id(slot):
            return cta_index * ids_per_cta + slot

        def pair_id(pair, kind):
            return take_id(8 + pair * 8 + kind)

        # Every thread reads the task's offsets; each role then works in its own Task (records/cudnn_sm100_bsa_backward_blk64/plan.md).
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
        work = (count > txl.int32(0)) & (task * txl.int32(64) < txl.int32(seqlen_kv))
        bh_index = batch_idx * heads + head
        # The task's edges: the query blocks the source reads (bucketed_indices), as each role reads them.
        edges_at = txl.cast(bh_index, "int64") * edge_stride + txl.cast(begin, "int64")
        edges_end = edges_at + txl.cast(txl.max(count, 0), "int64")
        mk.take(launcher, take_id(2), owns=R(bucketed_indices[edges_at:edges_end]))
        backward.__exit__(None, None, None)

        def q_rows(q_block):
            """A query block's rows, clipped to the queries."""
            return txl.min(q_block * 64, seqlen_q), txl.min(q_block * 64 + 64, seqlen_q)

        def box(tensor_map, row, rows):
            """A 64-row box of a (128, rows, heads, batch) TensorMap at ``row``."""
            return (tensor_map, (0, 128), (txl.min(row, rows), txl.min(row + 64, rows)), (head, head + 1),
                    (batch_idx, batch_idx + 1))

        with txl.if_(work), txl.then_():
            smem_base = txl.local_scalar("uint32")
            txl.assign(smem_base, txl.cuda.cvta_generic_to_shared(arena.ptr_to([0])))
            sp = txl.specialize(chain_dispatch=True)
            r_load = sp.role("load", warps=[13], regs=96)
            r_mma = sp.role("mma", warps=[12], regs=96)
            r_compute = sp.role("compute", warps=list(range(4, 12)))
            r_reduce = sp.role("reduce", warps=list(range(4)), regs=152)
            r_empty = sp.role("empty", warps=[14, 15], regs=96)

            with r_load, mk.task("load", cta_index):
                # K and V (the first pair's fills) and the task's edges.
                mk.take(launcher, take_id(5), owns=smem(OFF_SK, OFF_SQ - OFF_SK))
                mk.take(launcher, take_id(6), owns=R(bucketed_indices[edges_at:edges_end]))
                lane = txl.tid_in_role()
                leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
                q_prod = txl.PipelineState(2, phase=0)
                do_prod = txl.PipelineState(1, phase=0)
                lse_prod = txl.PipelineState(1, phase=0)
                sum_prod = txl.PipelineState(1, phase=0)
                remaining = txl.local_scalar("int32", init=count)
                edge = txl.local_scalar("int32", init=0)
                bh_edge = txl.cast(batch_idx * txl.int32(heads) + head, "int64") * edge_stride
                bh_q = txl.cast(batch_idx * txl.int32(heads) + head, "int64") * txl.int64(q8)

                def load_pair(first):
                    q0 = _load_i32(bucketed_indices, bh_edge + txl.cast(begin + edge, "int64"))
                    txl.assign(edge, edge + txl.int32(1))
                    # Use the first out-of-range query block as the pair sentinel.
                    # ``seqlen_q // 64`` aliases the last valid block whenever
                    # the query length is not a multiple of 64, duplicating
                    # its contribution in the odd-edge pair.
                    q1 = txl.local_scalar("int32", init=txl.int32((seqlen_q + 63) // 64))
                    with txl.if_(edge < count), txl.then_():
                        txl.assign(
                            q1,
                            _load_i32(bucketed_indices, bh_edge + txl.cast(begin + edge, "int64")),
                        )
                    txl.assign(edge, edge + txl.int32(1))
                    pair = edge // 2 - 1

                    mk.take(q_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                            owns=q_stage_of(q_prod.stage))
                    with txl.if_(leader != txl.uint32(0)), txl.then_():
                        q_bar = q_pipe.full.buf.ptr_to([q_prod.stage])
                        # The pair's Q boxes (and, first, the task's K box).
                        mk.take(launcher, pair_id(pair, 0), owns=(
                            R(box(q_map, q0 * 64, seqlen_q)), R(box(q_map, q1 * 64, seqlen_q)),
                        ) + ((R(box(k_map, task * 64, seqlen_kv)),) if first else ()))
                        # Port: the source arms q_full (arrive.expect_tx) before its copies (records/cudnn_sm100_bsa_backward_blk64/plan.md).
                        mk.arm(q_full_link, q_prod.stage, at=(q_prod.stage,), tx=32768 if first else 16384)
                        if first:
                            _issue_tma_tile(
                                k_map, arena, OFF_SK, task * txl.int32(64), head, batch_idx, q_bar
                            )
                        q_stage = OFF_SQ + q_prod.stage * txl.int32(32768)
                        q_stage_owns = q_stage_of(q_prod.stage)
                        _issue_tma_pair_tile(
                            q_map, arena, q_stage, q0 * txl.int32(64), head, batch_idx, q_bar
                        )
                        _issue_tma_pair_tile(
                            q_map,
                            arena,
                            q_stage + txl.int32(8192),
                            q1 * txl.int32(64),
                            head,
                            batch_idx,
                            q_bar,
                        )
                        mk.give(q_full_link, q_prod.stage, at=(q_prod.stage,), completion="target", tx=16384,
                                owns=(q_stage_owns,) + ((smem(OFF_SK, 16384),) if first else ()))
                    q_prod.advance()

                    lse_stage = lse_prod.stage
                    mk.take(lse_empty_link, lse_stage, at=(lse_stage, lse_prod.phase ^ 1), owns=lse_buffer)
                    # The pair's scaled LSE rows.
                    mk.take(launcher, pair_id(pair, 1), owns=tuple(
                        R(workspace[sum_plane + bh_q + a : sum_plane + bh_q + b])
                        for a, b in (q_rows(q0), q_rows(q1))))
                    for pair_slot in range(2):
                        q_block = q0 if pair_slot == 0 else q1
                        for item in range(2):
                            q_row = q_block * txl.int32(64) + lane * txl.int32(2) + txl.int32(item)
                            dst = OFF_SLSE + pair_slot * 256 + lane * txl.int32(8) + item * 4
                            txl.ptx["cp.async.ca.shared.global"](
                                arena.ptr_to([dst]),
                                workspace.ptr_to(
                                    [txl.int64(sum_plane) + bh_q + txl.cast(q_row, "int64")]
                                ),
                                4,
                                txl.Select(
                                    q_row < txl.int32(seqlen_q), txl.uint32(4), txl.uint32(0)
                                ),
                            )
                    mk.give(lse_full_link, lse_stage, at=(lse_stage,), completion="cp_async", owns=lse_buffer)
                    lse_prod.advance()

                    mk.take(do_empty_link, do_prod.stage, at=(do_prod.stage, do_prod.phase ^ 1),
                            owns=smem(OFF_SDO, 32768))
                    with txl.if_(leader != txl.uint32(0)), txl.then_():
                        do_bar = do_pipe.full.buf.ptr_to([do_prod.stage])
                        # The pair's dO boxes (and, first, the task's V box).
                        mk.take(launcher, pair_id(pair, 2), owns=(
                            R(box(do_map, q0 * 64, seqlen_q)), R(box(do_map, q1 * 64, seqlen_q)),
                        ) + ((R(box(v_map, task * 64, seqlen_kv)),) if first else ()))
                        # Port: the source arms do_full (arrive.expect_tx) before its copies (records/cudnn_sm100_bsa_backward_blk64/plan.md).
                        mk.arm(do_full_link, do_prod.stage, at=(do_prod.stage,), tx=32768 if first else 16384)
                        if first:
                            _issue_tma_tile(
                                v_map, arena, OFF_SV, task * txl.int32(64), head, batch_idx, do_bar
                            )
                        _issue_tma_pair_tile(
                            do_map, arena, OFF_SDO, q0 * txl.int32(64), head, batch_idx, do_bar
                        )
                        _issue_tma_pair_tile(
                            do_map,
                            arena,
                            OFF_SDO + 8192,
                            q1 * txl.int32(64),
                            head,
                            batch_idx,
                            do_bar,
                        )
                        mk.give(do_full_link, do_prod.stage, at=(do_prod.stage,), completion="target", tx=16384,
                                owns=(smem(OFF_SDO, 32768),) + ((smem(OFF_SV, 16384),) if first else ()))
                    do_prod.advance()

                    sum_stage = sum_prod.stage
                    mk.take(sum_empty_link, sum_stage, at=(sum_stage, sum_prod.phase ^ 1), owns=sum_buffer)
                    # The pair's row sums.
                    mk.take(launcher, pair_id(pair, 3), owns=tuple(
                        R(workspace[bh_q + a : bh_q + b]) for a, b in (q_rows(q0), q_rows(q1))))
                    for pair_slot in range(2):
                        q_block = q0 if pair_slot == 0 else q1
                        for item in range(2):
                            q_row = q_block * txl.int32(64) + lane * txl.int32(2) + txl.int32(item)
                            dst = OFF_SSUM + pair_slot * 256 + lane * txl.int32(8) + item * 4
                            txl.ptx["cp.async.ca.shared.global"](
                                arena.ptr_to([dst]),
                                workspace.ptr_to([bh_q + txl.cast(q_row, "int64")]),
                                4,
                                txl.Select(
                                    q_row < txl.int32(seqlen_q), txl.uint32(4), txl.uint32(0)
                                ),
                            )
                    mk.give(sum_full_link, sum_stage, at=(sum_stage,), completion="cp_async", owns=sum_buffer)
                    sum_prod.advance()
                    txl.assign(remaining, remaining - txl.int32(2))

                load_pair(True)
                with txl.while_(remaining > txl.int32(0)):
                    load_pair(False)

            with r_mma:
                # TMEM is allocated, published and deallocated outside the roles' Tasks (records/cudnn_sm100_bsa_backward_blk64/plan.md).
                txl.ptx[TMEM_ALLOC](
                    txl.cuda.cvta_generic_to_shared(tmem_mailbox.ptr_to([0])),
                    txl.uint32(TMEM_COLUMNS),
                )
                txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
                tcol = txl.local_scalar("uint32")
                txl.ptx.ld.shared.b32(tcol, tmem_mailbox.ptr_to([0]))
                mma_task = mk.task("mma", cta_index)
                mma_task.__enter__()
                # dK and dV, which the MMA accumulates until the end.
                mk.take(launcher, take_id(0), owns=dk_cols + dv_cols)
                t_dk = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_DK))
                t_dv = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_DV))
                t_dp = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_DP))
                t_s = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_S))
                elected = txl.local_scalar("uint32", init=txl.cuda.elect_sync())

                desc_k = _desc_base(1)
                desc_mn_wide = _desc_base(1024)
                desc_mn_k = _desc_base(512)
                desc_mn_narrow = _desc_base(0)
                d_k_k = _desc_at(desc_k, smem_base + txl.uint32(OFF_SK))
                d_v_k = _desc_at(desc_k, smem_base + txl.uint32(OFF_SV))
                d_do_k = _desc_at(desc_k, smem_base + txl.uint32(OFF_SDO))
                d_do_mn = _desc_at(desc_mn_wide, smem_base + txl.uint32(OFF_SDO))
                d_p_mn = _desc_at(desc_mn_narrow, smem_base + txl.uint32(OFF_SP))
                d_ds_k = _desc_at(desc_k, smem_base + txl.uint32(OFF_SDS))
                d_ds_mn = _desc_at(desc_mn_narrow, smem_base + txl.uint32(OFF_SDS))
                d_k_mn = _desc_at(desc_mn_k, smem_base + txl.uint32(OFF_SK))

                q_cons = txl.PipelineState(2, phase=0)
                q_release = txl.PipelineState(2, phase=0)
                do_cons = txl.PipelineState(1, phase=0)
                s_prod = txl.PipelineState(1, phase=0)
                dp_prod = txl.PipelineState(1, phase=0)
                dq_prod = txl.PipelineState(1, phase=0)
                p_cons = txl.PipelineState(1, phase=0)
                ds_cons = txl.PipelineState(1, phase=0)
                dkdv_prod = txl.PipelineState(2, phase=0)

                mk.take(q_full_link, q_cons.stage, at=(q_cons.stage, q_cons.phase),
                        owns=(q_stage_of(q_cons.stage), smem(OFF_SK, 16384)))
                mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)
                d_q_k = _desc_at(
                    desc_k, smem_base + txl.uint32(OFF_SQ) + q_cons.stage * txl.uint32(32768)
                )
                _mma_chain(
                    t_s,
                    d_q_k,
                    d_k_k,
                    ID_QK,
                    (0, 2, 4, 6, 1024, 1026, 1028, 1030),
                    (0, 2, 4, 6, 512, 514, 516, 518),
                    txl.uint32(0),
                    elected,
                )
                q_cons.advance()
                mk.give(s_full_link, s_prod.stage, at=(s_prod.stage,), completion="tcgen05", pred=elected, owns=s_cols)
                s_prod.advance()

                mk.take(do_full_link, do_cons.stage, at=(do_cons.stage, do_cons.phase),
                        owns=(smem(OFF_SDO, 32768), smem(OFF_SV, 16384)))
                mk.take(dp_empty_link, dp_prod.stage, at=(dp_prod.stage, dp_prod.phase ^ 1), owns=dp_cols)
                mk.take(dq_empty_link, dq_prod.stage, at=(dq_prod.stage, dq_prod.phase ^ 1), owns=dq_rest)
                _mma_chain(
                    t_dp,
                    d_do_k,
                    d_v_k,
                    ID_QK,
                    (0, 2, 4, 6, 1024, 1026, 1028, 1030),
                    (0, 2, 4, 6, 512, 514, 516, 518),
                    txl.uint32(0),
                    elected,
                )
                mk.give(dp_full_link, dp_prod.stage, at=(dp_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dp_cols)
                dp_prod.advance()
                mk.take(p_full_link, p_cons.stage, at=(p_cons.stage, p_cons.phase), owns=p_smem)
                _mma_chain(
                    t_dv,
                    d_do_mn,
                    d_p_mn,
                    ID_DKDV,
                    (0, 128, 256, 384, 512, 640, 768, 896),
                    (0, 128, 256, 384, 512, 640, 768, 896),
                    txl.uint32(0),
                    elected,
                )
                mk.give(p_empty_link, p_cons.stage, at=(p_cons.stage,), completion="tcgen05", pred=elected,
                        owns=p_smem)
                p_cons.advance()
                mk.give(do_empty_link, do_cons.stage, at=(do_cons.stage,), completion="tcgen05",
                        pred=elected, owns=smem(OFF_SDO, 32768))
                do_cons.advance()

                pairs = (count + txl.int32(1)) // txl.int32(2)
                pair = txl.local_scalar("int32", init=txl.int32(1))
                dk_accumulate = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.while_(pair < pairs):
                    mk.take(q_full_link, q_cons.stage, at=(q_cons.stage, q_cons.phase),
                            owns=q_stage_of(q_cons.stage))
                    mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    d_q_k = _desc_at(
                        desc_k, smem_base + txl.uint32(OFF_SQ) + q_cons.stage * txl.uint32(32768)
                    )
                    _mma_chain(
                        t_s,
                        d_q_k,
                        d_k_k,
                        ID_QK,
                        (0, 2, 4, 6, 1024, 1026, 1028, 1030),
                        (0, 2, 4, 6, 512, 514, 516, 518),
                        txl.uint32(0),
                        elected,
                    )
                    q_cons.advance()
                    mk.give(s_full_link, s_prod.stage, at=(s_prod.stage,), completion="tcgen05", pred=elected, owns=s_cols)
                    s_prod.advance()

                    # dS comes with dP's columns: the compute warps arrive on ds_full after their dP loads.
                    mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)
                    mk.take(dp_empty_link, dp_prod.stage, at=(dp_prod.stage, dp_prod.phase ^ 1), owns=())
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    _mma_chain(
                        txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_DQ)),
                        d_ds_k,
                        d_k_mn,
                        ID_DQ,
                        (0, 2, 4, 6),
                        (0, 128, 256, 384),
                        txl.uint32(0),
                        elected,
                    )
                    mk.give(dq_full_link, dq_prod.stage, at=(dq_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dq_cols)
                    dq_prod.advance()

                    d_q_mn = _desc_at(
                        desc_mn_wide,
                        smem_base + txl.uint32(OFF_SQ) + q_release.stage * txl.uint32(32768),
                    )
                    _mma_chain(
                        t_dk,
                        d_q_mn,
                        d_ds_mn,
                        ID_DKDV,
                        (0, 128, 256, 384, 512, 640, 768, 896),
                        (0, 128, 256, 384, 512, 640, 768, 896),
                        dk_accumulate,
                        elected,
                    )
                    txl.assign(dk_accumulate, txl.uint32(1))
                    mk.give(q_empty_link, q_release.stage, at=(q_release.stage,), completion="tcgen05",
                            pred=elected, owns=q_stage_of(q_release.stage))
                    q_release.advance()
                    mk.give(ds_empty_link, ds_cons.stage, at=(ds_cons.stage,), completion="tcgen05", pred=elected,
                        owns=ds_smem)
                    ds_cons.advance()

                    mk.take(dq_empty_link, dq_prod.stage, at=(dq_prod.stage, dq_prod.phase ^ 1), owns=dq_cols)
                    mk.take(do_full_link, do_cons.stage, at=(do_cons.stage, do_cons.phase),
                            owns=smem(OFF_SDO, 32768))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    _mma_chain(
                        t_dp,
                        d_do_k,
                        d_v_k,
                        ID_QK,
                        (0, 2, 4, 6, 1024, 1026, 1028, 1030),
                        (0, 2, 4, 6, 512, 514, 516, 518),
                        txl.uint32(0),
                        elected,
                    )
                    mk.give(dp_full_link, dp_prod.stage, at=(dp_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dp_cols)
                    dp_prod.advance()
                    mk.take(p_full_link, p_cons.stage, at=(p_cons.stage, p_cons.phase), owns=p_smem)
                    _mma_chain(
                        t_dv,
                        d_do_mn,
                        d_p_mn,
                        ID_DKDV,
                        (0, 128, 256, 384, 512, 640, 768, 896),
                        (0, 128, 256, 384, 512, 640, 768, 896),
                        txl.uint32(1),
                        elected,
                    )
                    mk.give(p_empty_link, p_cons.stage, at=(p_cons.stage,), completion="tcgen05", pred=elected,
                        owns=p_smem)
                    p_cons.advance()
                    mk.give(do_empty_link, do_cons.stage, at=(do_cons.stage,), completion="tcgen05",
                            pred=elected, owns=smem(OFF_SDO, 32768))
                    do_cons.advance()
                    txl.assign(pair, pair + txl.int32(1))

                mk.take(dkdv_empty_link, dkdv_prod.stage, at=(dkdv_prod.stage, dkdv_prod.phase ^ 1), owns=())
                mk.give(dkdv_full_link, dkdv_prod.stage, at=(dkdv_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dv_cols)
                dkdv_prod.advance()
                mk.take(dkdv_empty_link, dkdv_prod.stage, at=(dkdv_prod.stage, dkdv_prod.phase ^ 1), owns=())
                mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                d_q_mn = _desc_at(
                    desc_mn_wide,
                    smem_base + txl.uint32(OFF_SQ) + q_release.stage * txl.uint32(32768),
                )
                _mma_chain(
                    t_dk,
                    d_q_mn,
                    d_ds_mn,
                    ID_DKDV,
                    (0, 128, 256, 384, 512, 640, 768, 896),
                    (0, 128, 256, 384, 512, 640, 768, 896),
                    dk_accumulate,
                    elected,
                )
                mk.give(dkdv_full_link, dkdv_prod.stage, at=(dkdv_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dk_cols)
                dkdv_prod.advance()
                _mma_chain(
                    txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_DQ)),
                    d_ds_k,
                    d_k_mn,
                    ID_DQ,
                    (0, 2, 4, 6),
                    (0, 128, 256, 384),
                    txl.uint32(0),
                    elected,
                )
                mk.give(dq_full_link, dq_prod.stage, at=(dq_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dq_cols)
                dq_prod.advance()
                mk.give(q_empty_link, q_release.stage, at=(q_release.stage,), completion="tcgen05",
                        pred=elected, owns=q_stage_of(q_release.stage))
                q_release.advance()
                mk.give(ds_empty_link, ds_cons.stage, at=(ds_cons.stage,), completion="tcgen05", pred=elected,
                        owns=ds_smem)
                ds_cons.advance()
                mma_task.__exit__(None, None, None)

            with r_compute:
                txl.ptx.setmaxnreg.inc.sync.aligned.u32(txl.uint32(128))
                txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
                tcol = txl.local_scalar("uint32")
                txl.ptx.ld.shared.b32(tcol, tmem_mailbox.ptr_to([0]))
                compute_task = mk.task("compute", cta_index)
                compute_task.__enter__()
                ctid = txl.tid_in_role()
                crow = ctid % txl.int32(128)
                wg = ctid // txl.int32(128)
                row_group = (crow // txl.int32(32)) * txl.int32(32)
                scale_log2 = txl.local_scalar("float32")
                txl.ptx.mul.f32(scale_log2, softmax_scale, txl.float32(1.4426950408889634))
                block_size = txl.local_scalar("int32", init=txl.int32(64))
                if has_block_sizes:
                    size_at = batch_idx * tasks + task
                    mk.take(launcher, take_id(3), owns=R(block_sizes[size_at : size_at + 1]))
                    txl.ptx.ld.global_.s32(
                        block_size, block_sizes.ptr_to([batch_idx * txl.int32(tasks) + task])
                    )

                s_cons = txl.PipelineState(1, phase=0)
                lse_cons = txl.PipelineState(1, phase=0)
                p_prod = txl.PipelineState(1, phase=0)
                sum_cons = txl.PipelineState(1, phase=0)
                dp_cons = txl.PipelineState(1, phase=0)
                ds_prod = txl.PipelineState(1, phase=0)
                dkdv_cons = txl.PipelineState(2, phase=0)
                pair = txl.local_scalar("int32", init=txl.int32(0))
                pairs = (count + txl.int32(1)) // txl.int32(2)
                with txl.while_(pair < pairs):
                    mk.take(s_full_link, s_cons.stage, at=(s_cons.stage, s_cons.phase), owns=s_cols)
                    mk.take(lse_full_link, lse_cons.stage, at=(lse_cons.stage, lse_cons.phase), owns=R(lse_cells))
                    mk.take(p_empty_link, p_prod.stage, at=(p_prod.stage, p_prod.phase ^ 1), owns=p_smem)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    scores = txl.alloc_local((32,), "float32")
                    for issue in range(2):
                        address = txl.cuda.get_tmem_addr(
                            tcol, row_group, txl.int32(TMEM_S + issue * 32) + wg * txl.int32(16)
                        )
                        _tmem_load16(scores, issue * 16, address)
                    if has_block_sizes:
                        for j in range(32):
                            col = wg * txl.int32(16) + txl.int32((j // 16) * 32 + j % 16)
                            live = txl.local_scalar("uint32")
                            txl.ptx["setp.lt.s32"](live, col, block_size)
                            bits = txl.local_scalar("uint32")
                            txl.ptx.selp.b32(
                                bits,
                                txl.reinterpret(scores[j], ty="uint32"),
                                txl.uint32(0xFF800000),
                                txl.ptx.pred(live),
                            )
                            txl.assign(scores[j], txl.reinterpret(bits, ty="float32"))
                    lse_value = txl.local_scalar("float32")
                    txl.ptx.ld.shared_.b32(
                        lse_value, arena.ptr_to([OFF_SLSE + crow * txl.int32(4)])
                    )
                    for j in range(0, 32, 2):
                        lo, hi = _packed_fma(
                            scores[j], scores[j + 1], scale_log2, scale_log2, lse_value, lse_value
                        )
                        txl.ptx.ex2.approx.ftz.f32(scores[j], lo)
                        txl.ptx.ex2.approx.ftz.f32(scores[j + 1], hi)
                    packed_p = txl.alloc_local((16,), "uint32")
                    for j in range(16):
                        txl.ptx["cvt.rn.bf16x2.f32"](packed_p[j], scores[2 * j + 1], scores[2 * j])
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    for group in range(4):
                        col = wg * txl.int32(16) + txl.int32((group // 2) * 32 + (group % 2) * 8)
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to([_tile_byte(OFF_SP, crow, col)]),
                            packed_p[group * 4],
                            packed_p[group * 4 + 1],
                            packed_p[group * 4 + 2],
                            packed_p[group * 4 + 3],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(p_full_link, p_prod.stage, at=(p_prod.stage,), owns=p_smem)
                    p_prod.advance()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(s_empty_link, s_cons.stage, at=(s_cons.stage,), owns=s_cols)
                    s_cons.advance()
                    mk.give(lse_empty_link, lse_cons.stage, at=(lse_cons.stage,), owns=R(lse_cells))
                    lse_cons.advance()

                    mk.take(sum_full_link, sum_cons.stage, at=(sum_cons.stage, sum_cons.phase), owns=R(sum_cells))
                    mk.take(dp_full_link, dp_cons.stage, at=(dp_cons.stage, dp_cons.phase), owns=dp_cols)
                    mk.take(ds_empty_link, ds_prod.stage, at=(ds_prod.stage, ds_prod.phase ^ 1), owns=ds_smem)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    dp_values = txl.alloc_local((32,), "float32")
                    for issue in range(2):
                        address = txl.cuda.get_tmem_addr(
                            tcol, row_group, txl.int32(TMEM_DP + issue * 32) + wg * txl.int32(16)
                        )
                        _tmem_load16(dp_values, issue * 16, address)
                    sum_value = txl.local_scalar("float32")
                    txl.ptx.ld.shared_.b32(
                        sum_value, arena.ptr_to([OFF_SSUM + crow * txl.int32(4)])
                    )
                    for j in range(0, 32, 2):
                        lo, hi = _packed_binary(
                            "add.rn.f32x2", dp_values[j], dp_values[j + 1], sum_value, sum_value
                        )
                        lo, hi = _packed_binary("mul.rn.f32x2", lo, hi, scores[j], scores[j + 1])
                        txl.assign(dp_values[j], lo)
                        txl.assign(dp_values[j + 1], hi)
                    packed_ds = txl.alloc_local((16,), "uint32")
                    for j in range(16):
                        txl.ptx["cvt.rn.bf16x2.f32"](
                            packed_ds[j], dp_values[2 * j + 1], dp_values[2 * j]
                        )
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(dp_empty_link, dp_cons.stage, at=(dp_cons.stage,), owns=())
                    dp_cons.advance()
                    for group in range(4):
                        col = wg * txl.int32(16) + txl.int32((group // 2) * 32 + (group % 2) * 8)
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to([_tile_byte(OFF_SDS, crow, col)]),
                            packed_ds[group * 4],
                            packed_ds[group * 4 + 1],
                            packed_ds[group * 4 + 2],
                            packed_ds[group * 4 + 3],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(ds_full_link, ds_prod.stage, at=(ds_prod.stage,), owns=(ds_smem,) + dp_cols)
                    ds_prod.advance()
                    mk.give(sum_empty_link, sum_cons.stage, at=(sum_cons.stage,), owns=R(sum_cells))
                    sum_cons.advance()
                    txl.assign(pair, pair + txl.int32(1))

                bh = txl.cast(batch_idx * txl.int32(heads) + head, "int64")
                # The task's dK and dV rows (atomic adds).
                kv_rows = (task * 64 * 128, txl.min(task * 64 + 64, seqlen_kv) * 128)
                mk.take(launcher, take_id(4), owns=tuple(
                    ADD(workspace[base + bh_index * k8 * 128 + kv_rows[0] : base + bh_index * k8 * 128 + kv_rows[1]])
                    for base in (dk_base, dv_base)))
                for is_dk in (False, True):
                    mk.take(dkdv_full_link, dkdv_cons.stage, at=(dkdv_cons.stage, dkdv_cons.phase),
                            owns=dk_cols if is_dk else dv_cols)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    values = txl.alloc_local((32,), "float32")
                    tmem_offset = TMEM_DK if is_dk else TMEM_DV
                    for issue in range(2):
                        address = txl.cuda.get_tmem_addr(
                            tcol,
                            row_group,
                            txl.int32(tmem_offset + issue * 32) + wg * txl.int32(16),
                        )
                        _tmem_load16(values, issue * 16, address)
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    for j in range(32):
                        col = wg * txl.int32(16) + txl.int32((j // 16) * 32 + j % 16)
                        seq = task * txl.int32(64) + col
                        with txl.if_(seq < txl.int32(seqlen_kv)), txl.then_():
                            base = dk_base if is_dk else dv_base
                            index = (
                                txl.int64(base)
                                + bh * txl.int64(k8 * 128)
                                + txl.cast(seq, "int64") * txl.int64(128)
                                + txl.cast(crow, "int64")
                            )
                            old = txl.local_scalar("float32")
                            txl.ptx.atom.global_.add.f32(old, workspace.ptr_to([index]), values[j])
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(dkdv_empty_link, dkdv_cons.stage, at=(dkdv_cons.stage,), owns=dk_cols if is_dk else dv_cols)
                    dkdv_cons.advance()
                compute_task.__exit__(None, None, None)
                txl.ptx.bar.sync(txl.uint32(DEALLOC_JOIN[0]), txl.uint32(DEALLOC_JOIN[1]))
                with txl.if_(txl.warp_id() == txl.int32(8)), txl.then_():
                    txl.ptx[TMEM_DEALLOC](tcol, txl.uint32(TMEM_COLUMNS))

            with r_reduce:
                txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
                tcol = txl.local_scalar("uint32")
                txl.ptx.ld.shared.b32(tcol, tmem_mailbox.ptr_to([0]))
                reduce_task = mk.task("reduce", cta_index)
                reduce_task.__enter__()
                # The dQ staging and the task's edges.
                mk.take(launcher, take_id(7), owns=(smem(OFF_SDQ, OFF_SLSE - OFF_SDQ),
                                                    R(bucketed_indices[edges_at:edges_end])))
                rtid = txl.tid_in_role()
                row_group = (rtid // txl.int32(32)) * txl.int32(32)
                dq_cons = txl.PipelineState(1, phase=0)
                store_stage = txl.local_scalar("int32", init=txl.int32(0))
                edge = txl.local_scalar("int32", init=txl.int32(0))
                bh_edge = txl.cast(batch_idx * txl.int32(heads) + head, "int64") * edge_stride
                remaining = txl.local_scalar("int32", init=count)
                with txl.while_(remaining > txl.int32(0)):
                    mk.take(dq_full_link, dq_cons.stage, at=(dq_cons.stage, dq_cons.phase), owns=dq_cols)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    q0 = _load_i32(bucketed_indices, bh_edge + txl.cast(begin + edge, "int64"))
                    txl.assign(edge, edge + txl.int32(1))
                    q1 = txl.local_scalar("int32", init=txl.int32((seqlen_q + 63) // 64))
                    with txl.if_(edge < count), txl.then_():
                        txl.assign(
                            q1,
                            _load_i32(bucketed_indices, bh_edge + txl.cast(begin + edge, "int64")),
                        )
                    txl.assign(edge, edge + txl.int32(1))
                    # The pair's dQ rows (TMA reduce-add).
                    mk.take(launcher, pair_id(edge // 2 - 1, 4), owns=tuple(
                        ADD((dq_map, (0, 128), (txl.min(q * 64, q8), txl.min(q * 64 + 64, q8)), (head, head + 1),
                             (batch_idx, batch_idx + 1))) for q in (q0, q1)))
                    values = txl.alloc_local((128,), "float32")
                    for issue in range(4):
                        address = txl.cuda.get_tmem_addr(
                            tcol, row_group, txl.int32(TMEM_DQ + issue * 32)
                        )
                        _tmem_load32(values, issue * 32, address)
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(dq_empty_link, dq_cons.stage, at=(dq_cons.stage,), owns=dq_cols)
                    dq_cons.advance()
                    for chunk in range(4):
                        with txl.if_(txl.warp_id() == txl.int32(0)), txl.then_():
                            txl.ptx.cp.async_.bulk.wait_group.read(1)
                        txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                        pair_slot = rtid // txl.int32(64)
                        row = rtid % txl.int32(64)
                        for vec in range(8):
                            raw = (
                                txl.int32(OFF_SDQ)
                                + store_stage * txl.int32(16384)
                                + pair_slot * txl.int32(8192)
                                + row * txl.int32(128)
                                + txl.int32(16 * (7 - vec))
                            )
                            address = txl.bitwise_xor(
                                raw,
                                txl.bitwise_and(
                                    txl.shift_right(raw, txl.int32(3)), txl.int32(0x70)
                                ),
                            )
                            # The source fragment and its shared CopyAtom both
                            # walk the eight vectors in reverse.  Reversing the
                            # register vector together with the address keeps
                            # logical dQ dimensions in ascending order.
                            base = chunk * 32 + (7 - vec) * 4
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
                            leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
                            with txl.if_(leader != txl.uint32(0)), txl.then_():
                                txl.ptx[TMA_REDUCE](
                                    txl.address_of(dq_map),
                                    txl.int32(chunk * 32),
                                    q0 * txl.int32(64),
                                    head,
                                    batch_idx,
                                    arena.ptr_to([OFF_SDQ + store_stage * txl.int32(16384)]),
                                    TMA_CACHE,
                                )
                                txl.ptx[TMA_REDUCE](
                                    txl.address_of(dq_map),
                                    txl.int32(chunk * 32),
                                    q1 * txl.int32(64),
                                    head,
                                    batch_idx,
                                    arena.ptr_to([OFF_SDQ + store_stage * txl.int32(16384) + 8192]),
                                    TMA_CACHE,
                                )
                            txl.ptx.cp.async_.bulk.commit_group()
                        txl.assign(store_stage, txl.Select(store_stage == txl.int32(1), 0, 1))
                    txl.assign(remaining, remaining - txl.int32(2))
                # Port: their last dQ loads are complete; the deallocation may follow (records/cudnn_sm100_bsa_backward_blk64/plan.md).
                if DEALLOC_JOIN[1] > BAR_DEALLOC[1]:
                    txl.ptx.bar.arrive(txl.uint32(DEALLOC_JOIN[0]), txl.uint32(DEALLOC_JOIN[1]))
                txl.ptx.cp.async_.bulk.wait_group.read(0)
                reduce_task.__exit__(None, None, None)

            with r_empty:
                pass

    @txl.kernel()
    def convert(
        workspace: txl.Tensor((txl.int64(),), "float32"),
        dq: txl.Tensor((txl.int64(),), "bfloat16"),
        dk: txl.Tensor((txl.int64(),), "bfloat16"),
        dv: txl.Tensor((txl.int64(),), "bfloat16"),
        softmax_scale: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=((max(seqlen_q, seqlen_kv) + 7) // 8, heads, batch), block=4 * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1, required_block_size=True),
            backend_config=backend_config,
        )

        seq_tile, head, batch_idx = txl.cta_id()
        # One Task per CTA (8 rows of dQ, dK and dV).
        launcher = mk.link()
        item = (batch_idx * heads + head) * ((max(seqlen_q, seqlen_kv) + 7) // 8) + seq_tile
        task = mk.task("convert", item)
        task.__enter__()
        bh_index = batch_idx * heads + head

        def rows(base, plane, length):
            """The tile's rows (of ``length``) of a 128-wide tensor: ``base + plane * bh + row * 128``."""
            first, last = txl.min(seq_tile * 8, length), txl.min(seq_tile * 8 + 8, length)
            at = base + bh_index * plane
            return at + first * 128, at + last * 128

        owns = ()
        for acc_base, plane, length, out in ((dq_base, q8 * 128, seqlen_q, dq), (dk_base, k8 * 128, seqlen_kv, dk),
                                             (dv_base, k8 * 128, seqlen_kv, dv)):
            a, b = rows(acc_base, plane, length)
            c, d = rows(0, length * 128, length)
            owns += (R(workspace[a:b]), W(out[c:d]))
        mk.take(launcher, item, owns=owns)
        tid = txl.thread_id()
        tidx = tid % txl.int32(16)
        tidy = tid // txl.int32(16)
        seq = seq_tile * txl.int32(8) + tidy
        bh = txl.cast(batch_idx * txl.int32(heads) + head, "int64")
        for group in range(2):
            dim = (tidx + txl.int32(group * 16)) * txl.int32(4)
            with txl.if_(seq < txl.int32(seqlen_q)), txl.then_():
                source = (
                    txl.int64(dq_base)
                    + bh * txl.int64(q8 * 128)
                    + txl.cast(seq, "int64") * txl.int64(128)
                    + txl.cast(dim, "int64")
                )
                values = txl.alloc_local((4,), "float32")
                txl.ptx.ld.global_.v4.b32(
                    values[0], values[1], values[2], values[3], workspace.ptr_to([source])
                )
                scaled = txl.alloc_local((4,), "float32")
                for pair in range(2):
                    lo, hi = _packed_binary(
                        "mul.rn.f32x2",
                        values[pair * 2],
                        values[pair * 2 + 1],
                        softmax_scale,
                        softmax_scale,
                    )
                    txl.assign(scaled[pair * 2], lo)
                    txl.assign(scaled[pair * 2 + 1], hi)
                out0 = txl.local_scalar("uint32")
                out1 = txl.local_scalar("uint32")
                txl.ptx["cvt.rn.bf16x2.f32"](out0, scaled[1], scaled[0])
                txl.ptx["cvt.rn.bf16x2.f32"](out1, scaled[3], scaled[2])
                output = (bh * txl.int64(seqlen_q) + txl.cast(seq, "int64")) * txl.int64(
                    128
                ) + txl.cast(dim, "int64")
                txl.ptx.st.global_.v2.b32(dq.ptr_to([output]), out0, out1)
            with txl.if_(seq < txl.int32(seqlen_kv)), txl.then_():
                dk_source = (
                    txl.int64(dk_base)
                    + bh * txl.int64(k8 * 128)
                    + txl.cast(seq, "int64") * txl.int64(128)
                    + txl.cast(dim, "int64")
                )
                dv_source = (
                    txl.int64(dv_base)
                    + bh * txl.int64(k8 * 128)
                    + txl.cast(seq, "int64") * txl.int64(128)
                    + txl.cast(dim, "int64")
                )
                kvals = txl.alloc_local((4,), "float32")
                vvals = txl.alloc_local((4,), "float32")
                txl.ptx.ld.global_.v4.b32(
                    kvals[0], kvals[1], kvals[2], kvals[3], workspace.ptr_to([dk_source])
                )
                txl.ptx.ld.global_.v4.b32(
                    vvals[0], vvals[1], vvals[2], vvals[3], workspace.ptr_to([dv_source])
                )
                kscaled = txl.alloc_local((4,), "float32")
                for pair in range(2):
                    lo, hi = _packed_binary(
                        "mul.rn.f32x2",
                        kvals[pair * 2],
                        kvals[pair * 2 + 1],
                        softmax_scale,
                        softmax_scale,
                    )
                    txl.assign(kscaled[pair * 2], lo)
                    txl.assign(kscaled[pair * 2 + 1], hi)
                k0 = txl.local_scalar("uint32")
                k1 = txl.local_scalar("uint32")
                v0 = txl.local_scalar("uint32")
                v1 = txl.local_scalar("uint32")
                txl.ptx["cvt.rn.bf16x2.f32"](k0, kscaled[1], kscaled[0])
                txl.ptx["cvt.rn.bf16x2.f32"](k1, kscaled[3], kscaled[2])
                txl.ptx["cvt.rn.bf16x2.f32"](v0, vvals[1], vvals[0])
                txl.ptx["cvt.rn.bf16x2.f32"](v1, vvals[3], vvals[2])
                output = (bh * txl.int64(seqlen_kv) + txl.cast(seq, "int64")) * txl.int64(
                    128
                ) + txl.cast(dim, "int64")
                txl.ptx.st.global_.v2.b32(dk.ptr_to([output]), k0, k1)
                txl.ptx.st.global_.v2.b32(dv.ptr_to([output]), v0, v1)
        task.__exit__(None, None, None)

    return sum_odo.func, bwd.func, convert.func
