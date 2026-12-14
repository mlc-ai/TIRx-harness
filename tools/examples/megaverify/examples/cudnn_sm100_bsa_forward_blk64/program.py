# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 blk64 block-sparse attention forward (and its split combine) decomposed into Tasks; see records/cudnn_sm100_bsa_forward_blk64/plan.md."""

import tirx_kernels.tirx_lite as txl
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_forward_sm100_blk64 import kernel as _combine_source

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_forward_sm100_blk64.source_kernel import (
    KV_STAGES,
    LN2,
    MMA_WS_F16,
    NEG_INF,
    TMA_CACHE,
    TMA_G2S_4D,
    TMA_G2S_5D,
    TMA_S2G_4D,
    TMEM_ALLOC,
    TMEM_COLS,
    TMEM_DEALLOC,
    TMEM_RELINQUISH,
    WARPS,
    ID_PV,
    ID_QK,
    _apply_mask64,
    _exchange_reduce_store,
    _exchange_store,
    _exp2,
    _kv_head,
    _ld_shared_f32,
    _load_i32,
    _log2,
    _packed,
    _query_cancel_response,
    _rcp,
    _resolve_splits,
    _reduce_max_128,
    _st_shared_f32,
    _tmem_load32,
    _tmem_rescale,
    _tmem_store16,
)

R, W = mk.permission.R, mk.permission.W


class _DirectWait:
    """The source's ``_wait``: ``txl.cuda.mbarrier_wait(bar, phase)``, without the barrier's ``phase ^ offset`` term."""

    def _wait(self, stage, phase):
        txl.cuda.mbarrier_wait(self.buf.ptr_to([stage]), phase)


_DIRECT = {}


def _wait_directly(bar):
    """Make a linked barrier's takes wait as the source does (its phase offset is 0)."""
    assert bar.phase_offset == 0
    base = type(bar)
    if base not in _DIRECT:
        _DIRECT[base] = type(f"Direct{base.__name__}", (_DirectWait, base), {})
    bar.__class__ = _DIRECT[base]


def make_forward_kernel(*, backend_config=None, **config):
    batch = int(config["batch"])
    heads = int(config["num_q_heads"])
    kv_heads = int(config["num_kv_heads"])
    if heads % kv_heads != 0:
        raise ValueError("num_q_heads must be a multiple of num_kv_heads")
    head_ratio = heads // kv_heads
    seqlen_q = int(config["seqlen_q"])
    seqlen_kv = int(config["seqlen_kv"])
    max_blocks = int(config["kv_blocks"])
    splits = _resolve_splits(config["kv_splits"])
    use_clc = bool(config["use_clc"])
    has_sizes = bool(config["has_block_sizes"])
    has_nums = config["block_count_mode"] != "fixed"
    allow_empty = config["block_count_mode"] == "variable_empty"
    split_output = splits > 1
    fixed_unsplit = not has_nums and not split_output
    q_blocks = (seqlen_q + 63) // 64
    grid = (q_blocks, heads if use_clc else heads * splits, batch)

    @txl.kernel()
    def forward(
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        o_map: txl.Ptr(txl.TensorMap),
        lse: txl.Tensor((txl.int64(),), "float32"),
        block_index: txl.Tensor((txl.int64(),), "int32"),
        block_sizes: txl.Tensor((txl.int64(),), "int32"),
        block_nums: txl.Tensor((txl.int64(),), "int32"),
        split_offsets: txl.Tensor((txl.int64(),), "int32"),
        softmax_scale_log2: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=grid, block=WARPS * 32, cluster=(1, 1, 1) if use_clc else None
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        if use_clc:
            # CLC requires cluster-launch semantics, but its work coordinates
            # are the global CTA ids.  The source launches singleton clusters;
            # keep that explicit contract independently from the grid shape.
            initial_q_block, initial_head, initial_batch = (
                txl.cuda.block_idx("x"),
                txl.cuda.block_idx("y"),
                txl.cuda.block_idx("z"),
            )
            initial_split = txl.int32(0)
        else:
            initial_q_block, initial_head_split, initial_batch = (
                txl.cuda.block_idx("x"),
                txl.cuda.block_idx("y"),
                txl.cuda.block_idx("z"),
            )
            initial_split = initial_head_split // heads
            initial_head = initial_head_split - initial_split * heads

        q_block = txl.local_scalar("int32", init=initial_q_block)
        head = txl.local_scalar("int32", init=initial_head)
        batch_idx = txl.local_scalar("int32", init=initial_batch)
        split = txl.local_scalar("int32", init=initial_split)
        work_valid = txl.local_scalar("int32", init=1)
        clc_consumer_phase = txl.local_scalar("int32", init=0)

        warp = txl.warp_id()
        lane = txl.thread_id() & 31
        tid = txl.thread_id()

        arena = txl.alloc_tensor((217088,), "uint8", scope="shared.dyn", align=1024)
        smem = txl.smem_pool(base=arena)
        pool = smem.pool
        # Exact generated SharedStorage prefix, in declaration order.
        q_full = txl.TMABar(pool, 1)
        q_empty = txl.TCGen05Bar(pool, 1)
        kv_full = txl.TMABar(pool, 3)
        kv_empty = txl.TCGen05Bar(pool, 3)
        spo_full = txl.TCGen05Bar(pool, 2)
        spo_empty = txl.MBarrier(pool, 2)
        plast_full = txl.MBarrier(pool, 2)
        plast_empty = txl.TCGen05Bar(pool, 2)
        oacc_full = txl.TCGen05Bar(pool, 2)
        oacc_empty = txl.MBarrier(pool, 2)
        stats_full = txl.MBarrier(pool, 2)
        stats_empty = txl.MBarrier(pool, 2)
        oepi_full = txl.MBarrier(pool, 2)
        oepi_empty = txl.MBarrier(pool, 2)
        tmem_mailbox = pool.alloc((1,), "uint32", align=4)
        pool.alloc((4,), "uint8")
        reduce_bar = txl.MBarrier(
            pool, 2, leader=(warp == 15) & (txl.cuda.elect_sync() != txl.uint32(0))
        )
        stats_smem = pool.alloc((512,), "float32", align=8)
        pair_smem = pool.alloc((256,), "float32", align=8)
        if use_clc:
            clc_full = txl.TMABar(pool, 1)
            clc_empty = txl.MBarrier(pool, 1)
            pool.alloc((8,), "uint8")
            clc_response = pool.alloc((4,), "uint32", align=16)
        if allow_empty:
            # Port: the load warp's hand-off of the alias region to the correction warps for an item without work
            # (records/cudnn_sm100_bsa_forward_blk64/plan.md).
            alias_pass = txl.MBarrier(pool, 1)
        pool.alloc((4096 - pool.offset,), "uint8")
        q_smem = pool.alloc((8192,), "bfloat16", align=1024)
        kv_smem = pool.alloc((98304,), "bfloat16", align=1024)
        assert pool.offset == 217088

        # Arena-relative offsets: exchange (64 KiB) and then O alias kv_smem from its start.
        exchange = txl.decl_tensor(
            (16384,),
            "float32",
            data=txl.ptr_byte_offset(arena.data, 20480, ty=txl.Ptr("float32", "shared.dyn")),
            scope="shared.dyn",
            align=1024,
        )
        if split_output:
            o_smem = txl.decl_tensor(
                (16384,),
                "float32",
                data=txl.ptr_byte_offset(arena.data, 86016, ty=txl.Ptr("float32", "shared.dyn")),
                scope="shared.dyn",
                align=1024,
            )
        else:
            o_smem = txl.decl_tensor(
                (16384,),
                "bfloat16",
                data=txl.ptr_byte_offset(arena.data, 86016, ty=txl.Ptr("bfloat16", "shared.dyn")),
                scope="shared.dyn",
                align=1024,
            )

        # The source initializes each protocol from thread 0, except the two
        # correction reduction barriers (warp 15's elected lane).
        q_full.init(1)
        q_empty.init(1)
        kv_full.init(1)
        kv_empty.init(1)
        spo_full.init(1)
        spo_empty.init(256)
        plast_full.init(4)
        plast_empty.init(1)
        oacc_full.init(1)
        oacc_empty.init(128)
        stats_full.init(128)
        stats_empty.init(128)
        oepi_full.init(128)
        oepi_empty.init(32)
        reduce_bar.init(64)
        if allow_empty:
            alias_pass.init(32)

        with txl.if_(warp == 0), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(q_map))
                txl.ptx.prefetch.tensormap(txl.address_of(k_map))
                txl.ptx.prefetch.tensormap(txl.address_of(v_map))
                txl.ptx.prefetch.tensormap(txl.address_of(o_map))

        txl.ptx.fence.mbarrier_init.release.cluster()
        if use_clc:
            clc_full.init(1)
            clc_empty.init(512)
            txl.ptx.fence.mbarrier_init.release.cluster()
            txl.cuda.cta_sync()
        txl.cuda.cta_sync()
        # The roles' Tiles meet only through these links (records/cudnn_sm100_bsa_forward_blk64/plan.md).
        launcher = mk.link()
        linked = (q_full, q_empty, kv_full, kv_empty, spo_full, spo_empty, plast_full, oacc_full, stats_empty, oepi_full,
                  oepi_empty) + ((alias_pass,) if allow_empty else ())
        for bar in linked + ((clc_full, clc_empty) if use_clc else ()):
            _wait_directly(bar)
        q_full_link = mk.link(mk.contracts.Mbarrier, q_full)
        q_empty_link = mk.link(mk.contracts.Mbarrier, q_empty)
        kv_full_link = mk.link(mk.contracts.Mbarrier, kv_full)
        kv_empty_link = mk.link(mk.contracts.Mbarrier, kv_empty)
        # The item's last accumulator commit also hands the alias region to the correction warps (records/cudnn_sm100_bsa_forward_blk64/plan.md).
        oacc_full_link = mk.link(mk.contracts.Mbarrier, oacc_full)
        score_full_link = mk.link(mk.contracts.Mbarrier, spo_full)
        p_first_link = mk.link(mk.contracts.Mbarrier, spo_empty)
        p_last_link = mk.link(mk.contracts.Mbarrier, plast_full)
        # The statistics barriers 3 + 4 s + w: a softmax warp's bar.arrive, its correction partner's bar.sync.
        stats_link = mk.link(mk.contracts.NamedBarrier, count=64)
        stats_free_link = mk.link(mk.contracts.Mbarrier, stats_empty)
        # The output staging between the correction warps and the epilogue warp.
        staged_link = mk.link(mk.contracts.Mbarrier, oepi_full)
        staged_free_link = mk.link(mk.contracts.Mbarrier, oepi_empty)
        if allow_empty:
            alias_pass_link = mk.link(mk.contracts.Mbarrier, alias_pass)
        if use_clc:
            # Between items: the correction and epilogue warps give the alias region to the load warp at bar 0.
            boundary_link = mk.link(mk.contracts.NamedBarrier, count=WARPS * 32)
        if use_clc:
            # The CLC response: try_cancel writes it (clc_full's target), every thread reads it, clc_empty frees it.
            clc_full_link = mk.link(mk.contracts.Mbarrier, clc_full, remote=0)
            clc_empty_link = mk.link(mk.contracts.Mbarrier, clc_empty, remote=0)
            mk.give(clc_empty_link, 0, at=(0, 1), completion="init", owns=W(clc_response[:]))
        cta_index = ((initial_split * batch + initial_batch) * heads + initial_head) * q_blocks + initial_q_block
        # exchange (all of KV stage 0) and o_smem's bytes (the start of stage 1), in kv_smem elements.
        alias_end = 32768 + (16384 if split_output else 8192)

        def alias_cells(stage):
            return txl.if_then_else(stage == 0, 32768, txl.if_then_else(stage == 1, alias_end - 32768, 0))

        def stage_rest(stage, cut):
            """The stage, less its alias part when ``cut``."""
            return W(kv_smem[stage * 32768 + txl.if_then_else(cut, alias_cells(stage), 0) : (stage + 1) * 32768])

        def whole_stage(stage):
            return W(kv_smem[stage * 32768 : (stage + 1) * 32768])

        def tm(first, last, quarter=None):
            """Tensor Memory columns [first, last) of every lane quarter, or of one warp's quarter."""
            if quarter is None:
                return tuple(W((tmem_mailbox, r, r + 32, first, last)) for r in range(0, 128, 32))
            return (W((tmem_mailbox, quarter * 32, quarter * 32 + 32, first, last)),)

        def score(stage, quarter=None):
            return tm(stage * 128, stage * 128 + 128, quarter)

        def p_head(stage, quarter=None):
            """P's first fragment, which the softmax's spo_empty arrive publishes."""
            return tm(stage * 128, stage * 128 + 16, quarter)

        def score_rest(stage, quarter=None):
            return tm(stage * 128 + 16, stage * 128 + 128, quarter)

        def output(stage, quarter=None, held=True):
            """O[stage]; none where ``held`` is false (a runtime condition)."""
            width = 128 if held is True else txl.if_then_else(held, 128, 0)
            return tm(256 + stage * 128, 256 + stage * 128 + width, quarter)

        def stats_cells(stage, quarter=None):
            """The stage's statistics cells (a warp's rows): the rescale factor or row sum, and the row maximum."""
            lo, hi = (0, 128) if quarter is None else (quarter * 32, quarter * 32 + 32)
            return (W(stats_smem[stage * 128 + lo : stage * 128 + hi]),
                    W(stats_smem[256 + stage * 128 + lo : 256 + stage * 128 + hi]))

        mk.give(q_empty_link, 0, at=(0, 1), completion="init", owns=W(q_smem[:]))
        for stage in range(KV_STAGES):
            first = stage * 32768 + {0: 32768, 1: alias_end - 32768}.get(stage, 0)
            mk.give(kv_empty_link, stage, at=(stage, 1), completion="init",
                    owns=W(kv_smem[first : (stage + 1) * 32768]) if first < (stage + 1) * 32768 else ())
        # The softmax warps' first statistics wait is the barrier's initial phase.
        for stage in range(2):
            mk.give(stats_free_link, stage, at=(stage, 1), completion="init", owns=stats_cells(stage))
        mk.give(staged_free_link, 0, at=(0, 1), completion="init", owns=())
        alias_cells_all = (W(kv_smem[0:alias_end]),)
        exchange_part = (W(kv_smem[0:32768]),)
        staging_part = (W(kv_smem[32768:alias_end]),)

        def metadata():
            return (R(block_index[:]), R(block_sizes[:]), R(block_nums[:]), R(split_offsets[:]))

        def work_id():
            return ((split * batch + batch_idx) * heads + head) * q_blocks + q_block

        def work_rows():
            """The work item's queries."""
            return q_block * 64, txl.min(q_block * 64 + 64, seqlen_q)

        raw_count = txl.local_scalar("int32")
        split_start = txl.local_scalar("int32", init=0)
        count_index = (batch_idx * heads + head) * q_blocks + q_block
        # The K/V TensorMap fuses (batch, KV head) into its outermost dimension,
        # so a Q head selects its group's KV tile here. Both operands read the
        # live work-item scalars, which is what a persistent CLC producer needs:
        # the coordinate follows `head` as the scheduler advances it.
        kv_slot = batch_idx * kv_heads + _kv_head(head, head_ratio)

        def load_tile_metadata():
            txl.assign(split_start, 0)
            if split_output:
                split_base = count_index * (splits + 1)
                txl.assign(split_start, _load_i32(split_offsets, split_base + split))
                split_end = _load_i32(split_offsets, split_base + split + 1)
                txl.assign(raw_count, split_end - split_start)
            elif has_nums:
                txl.assign(raw_count, _load_i32(block_nums, count_index))
            else:
                txl.assign(raw_count, txl.int32(max_blocks))

        def advance_work(alias_give=None, alias_take=None):
            if use_clc:
                if alias_give is not None:
                    # Port: this warp's bar 0 is the arrive of the alias region's hand-off (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                    mk.give(boundary_link, 0, at=(0,), owns=alias_give)
                elif alias_take is not None:
                    mk.take(boundary_link, 0, at=(0,), owns=alias_take)
                else:
                    # Port: every warp names bar 0's thread count, as the link's arrive and sync must (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                    txl.ptx.bar.sync(txl.uint32(0), txl.uint32(WARPS * 32))
                mk.take(clc_full_link, 0, at=(0, clc_consumer_phase), owns=R(clc_response[:]))
                _query_cancel_response(clc_response, q_block, head, batch_idx, work_valid)
                mk.give(clc_empty_link, 0, at=(0,), pred=txl.bool(True), owns=R(clc_response[:]))
                txl.assign(clc_consumer_phase, clc_consumer_phase ^ 1)
            else:
                txl.assign(work_valid, 0)

        has_work = raw_count > 0 if allow_empty else txl.bool(True)
        n_iter = ((raw_count + 7) & -8) // 4

        def sparse_id(logical):
            clamped = txl.min(logical, txl.max(raw_count - 1, 0))
            return _load_i32(block_index, count_index * max_blocks + split_start + clamped)

        sp = txl.specialize(chain_dispatch=True)
        r_softmax = sp.role("softmax", warps=range(0, 8), regs=192 if fixed_unsplit else 184)
        r_correction = sp.role("correction", warps=range(8, 12), regs=88)
        r_mma = sp.role("mma", warps=[12], regs=40 if fixed_unsplit else 48)
        r_epilogue = sp.role("epilogue", warps=[13], regs=40 if fixed_unsplit else 48)
        r_load = sp.role("load", warps=[14], regs=40 if fixed_unsplit else 48)
        r_idle = sp.role("idle", warps=[15], regs=40 if fixed_unsplit else 48)

        # Source dispatch order: idle/CLC, load, MMA, epilogue, softmax,
        # correction. Static and split specializations own one work item.
        with r_idle:
            if use_clc:
                clc_producer_phase = txl.local_scalar("int32", init=1)
                # Warp 15 writes the response and reads it: two Tiles a round (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                rnd = txl.local_scalar("int32", init=0)
                with txl.while_(work_valid != 0):
                    with mk.task("clc_request", rnd):
                        mk.take(clc_empty_link, 0, at=(0, clc_producer_phase), owns=W(clc_response[:]))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            txl.ptx[
                                "clusterlaunchcontrol.try_cancel.async.shared::cta"
                                ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                            ](txl.address_of(clc_response[0]), txl.address_of(clc_full.buf[0]))
                            # Port: the source arms clc_full before its try_cancel (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                            mk.give(clc_full_link, 0, at=(0,), completion="target", tx=16, owns=W(clc_response[:]))
                        txl.assign(clc_producer_phase, clc_producer_phase ^ 1)
                    with mk.task("clc_read", rnd):
                        advance_work()
                    txl.assign(rnd, rnd + 1)
                with mk.task("clc_request", rnd):
                    mk.take(clc_empty_link, 0, at=(0, clc_producer_phase), owns=W(clc_response[:]))

        with r_load, mk.task("load", cta_index):
            # The alias region: the load warp fills it first, and takes it back at every item boundary (records/cudnn_sm100_bsa_forward_blk64/plan.md).
            mk.take(launcher, -1 - 4 * cta_index, owns=alias_cells_all + metadata())
            q_prod_phase = txl.local_scalar("int32", init=1)
            kv_stage = txl.local_scalar("int32", init=0)
            kv_phase = txl.local_scalar("int32", init=1)

            def advance_kv():
                txl.assign(kv_stage, kv_stage + 1)
                with txl.if_(kv_stage == 3), txl.then_():
                    txl.assign(kv_stage, 0)
                    txl.assign(kv_phase, kv_phase ^ 1)

            def load_group(kind, reverse_group, ordinal):
                # The task keeps the alias part between items: an item's first three loads take the rest (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                mk.take(kv_empty_link, kv_stage, at=(kv_stage, kv_phase), owns=stage_rest(kv_stage, ordinal < 3))
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    with txl.unroll(4) as sub:
                        sid = sparse_id(reverse_group * 4 + sub)
                        # The sparse block's 64 keys or values.
                        mk.take(launcher, 4 * work_id() + 3, owns=R((k_map if kind == 0 else v_map, (0, 64), (0, 64),
                                                                     (0, 2), (sid, sid + 1), (kv_slot, kv_slot + 1))))
                        if kind == 0:
                            slot = txl.if_then_else(
                                sub == 0,
                                0,
                                txl.if_then_else(sub == 1, 2, txl.if_then_else(sub == 2, 1, 3)),
                            )
                            with txl.unroll(2) as half:
                                dst_elem = kv_stage * 32768 + slot * 4096 + half * 16384
                                txl.ptx[TMA_G2S_5D](
                                    kv_smem.ptr_to([dst_elem]),
                                    txl.address_of(k_map),
                                    txl.int32(0),
                                    txl.int32(0),
                                    txl.cast(half, "int32"),
                                    sid,
                                    kv_slot,
                                    txl.cuda.cvta_generic_to_shared(kv_full.ptr_to([kv_stage])),
                                    TMA_CACHE,
                                )
                        else:
                            dst_elem = kv_stage * 32768 + sub * 8192
                            txl.ptx[TMA_G2S_5D](
                                kv_smem.ptr_to([dst_elem]),
                                txl.address_of(v_map),
                                txl.int32(0),
                                txl.int32(0),
                                txl.int32(0),
                                sid,
                                kv_slot,
                                txl.cuda.cvta_generic_to_shared(kv_full.ptr_to([kv_stage])),
                                TMA_CACHE,
                            )
                    # Port: the source arms kv_full before its copies (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                    mk.give(kv_full_link, kv_stage, at=(kv_stage,), completion="target", tx=65536,
                            owns=whole_stage(kv_stage))
                advance_kv()

            with txl.while_(work_valid != 0):
                t0, _ = work_rows()
                mk.take(launcher, 4 * work_id() + 2, owns=R((q_map, (0, 128), (t0, t0 + 64), (head, head + 1),
                                                              (batch_idx, batch_idx + 1))))
                load_tile_metadata()
                with txl.if_(has_work), txl.then_():
                    mk.take(q_empty_link, 0, at=(0, q_prod_phase), owns=W(q_smem[:]))
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        with txl.unroll(2) as half:
                            txl.ptx[TMA_G2S_4D](
                                q_smem.ptr_to([half * 4096]),
                                txl.address_of(q_map),
                                txl.cast(half * 64, "int32"),
                                q_block * 64,
                                head,
                                batch_idx,
                                txl.cuda.cvta_generic_to_shared(q_full.ptr_to([0])),
                                TMA_CACHE,
                            )
                        # Port: the source arms q_full before its copies (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                        mk.give(q_full_link, 0, at=(0,), completion="target", tx=16384, owns=W(q_smem[:]))
                    txl.assign(q_prod_phase, q_prod_phase ^ 1)
                    # A load's ordinal in the item: K, K, then V and K alternately, then V, V (2 n_iter loads).
                    load_group(0, n_iter - 1, 0)
                    load_group(0, n_iter - 2, 1)
                    i = txl.local_scalar("int32", init=0)
                    with txl.while_(i < n_iter - 2):
                        load_group(1, n_iter - 1 - i, 2 + 2 * i)
                        load_group(0, n_iter - 3 - i, 3 + 2 * i)
                        txl.assign(i, i + 1)
                    load_group(1, 1, 2 * n_iter - 2)
                    load_group(1, 0, 2 * n_iter - 1)
                if allow_empty:
                    with txl.if_(has_work == txl.bool(False)), txl.then_():
                        # Port: an item without work: the correction warps write the alias region next (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                        mk.give(alias_pass_link, 0, at=(0,), owns=alias_cells_all)
                advance_work(alias_take=alias_cells_all)
            # The oldest of the last item's last three releases (or an init give): the stage less its alias part.
            mk.take(kv_empty_link, kv_stage, at=(kv_stage, kv_phase), owns=stage_rest(kv_stage, txl.bool(True)))
            mk.take(q_empty_link, 0, at=(0, q_prod_phase), owns=W(q_smem[:]))

        with r_mma:
            txl.ptx[TMEM_ALLOC](txl.address_of(tmem_mailbox[0]), txl.uint32(TMEM_COLS))
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            with mk.task("mma", cta_index):
                mk.take(launcher, -2 - 4 * cta_index, owns=score(0) + score(1) + metadata())
                q_desc = txl.SmemDescriptor()
                q_desc.init(q_smem.ptr_to([0]), ldo=1024, sdo=64, swizzle=3)
                q_desc.make_lo_uniform()
                q_phase = txl.local_scalar("int32", init=0)
                kv_stage = txl.local_scalar("int32", init=0)
                kv_phase = txl.local_scalar("int32", init=0)
                spo_phase0 = txl.local_scalar("int32", init=0)
                spo_phase1 = txl.local_scalar("int32", init=0)
                acc0 = txl.local_scalar("int32", init=0)
                acc1 = txl.local_scalar("int32", init=0)

                def release_kv(ordinal):
                    """The commit to kv_empty of the item's ``ordinal``-th load: its last three keep the alias part."""
                    mk.give(kv_empty_link, kv_stage, at=(kv_stage,), completion="tcgen05",
                            owns=stage_rest(kv_stage, ordinal >= 2 * n_iter - 3))

                def advance_kv_cons():
                    txl.assign(kv_stage, kv_stage + 1)
                    with txl.if_(kv_stage == 3), txl.then_():
                        txl.assign(kv_stage, 0)
                        txl.assign(kv_phase, kv_phase ^ 1)

                def issue_qk(stage, o_held):
                    k_stage_desc = txl.SmemDescriptor()
                    k_stage_desc.init(kv_smem.ptr_to([kv_stage * 32768]), ldo=1024, sdo=64, swizzle=3)
                    k_stage_desc.make_lo_uniform()
                    for ki in range(8):
                        q_off = (ki & 3) * 2 + (ki // 4) * 512
                        k_off = (ki & 3) * 2 + (ki // 4) * 2048
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            txl.ptx[MMA_WS_F16](
                                txl.cast(tmem_base + stage * 128, "uint32"),
                                q_desc.add_16B_offset(q_off),
                                k_stage_desc.add_16B_offset(k_off),
                                txl.uint32(ID_QK),
                                txl.cast(ki != 0, "bool"),
                                txl.uint64(0),
                            )
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        # The commit also covers the PV before it: O travels with S (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                        mk.give(score_full_link, stage, at=(stage,), completion="tcgen05",
                                owns=score(stage) + (output(stage) if o_held else ()))

                def issue_pv(stage, accumulate, phase):
                    v_stage_desc = txl.SmemDescriptor()
                    v_stage_desc.init(kv_smem.ptr_to([kv_stage * 32768]), ldo=512, sdo=64, swizzle=3)
                    v_stage_desc.make_lo_uniform()
                    for ki, v_offset in enumerate(
                        (0x000, 0x080, 0x100, 0x180, 0x800, 0x880, 0x900, 0x980)
                    ):
                        if ki == 2:
                            mk.take(p_last_link, stage, at=(stage, phase), owns=score_rest(stage))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            txl.ptx[MMA_WS_F16](
                                txl.uint32(256 + stage * 128),
                                txl.uint32(stage * 128 + ki * 8),
                                v_stage_desc.add_16B_offset(v_offset),
                                txl.uint32(ID_PV),
                                txl.cast(accumulate != 0 if ki == 0 else True, "bool"),
                                txl.uint64(0),
                            )

                with txl.while_(work_valid != 0):
                    load_tile_metadata()
                    txl.assign(acc0, 0)
                    txl.assign(acc1, 0)
                    with txl.if_(has_work), txl.then_():
                        mk.take(q_full_link, 0, at=(0, q_phase), owns=W(q_smem[:]))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.unroll(2) as stage:
                            mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=whole_stage(kv_stage))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            issue_qk(stage, False)
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                release_kv(stage)
                            advance_kv_cons()

                        pairs = (n_iter - 2) // 2
                        pair = txl.local_scalar("int32", init=0)
                        with txl.while_(pair < pairs):
                            for stage in range(2):
                                phase = txl.if_then_else(stage == 0, spo_phase0, spo_phase1)
                                mk.take(p_first_link, stage, at=(stage, phase), owns=p_head(stage) + output(stage))
                                mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=whole_stage(kv_stage))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                issue_pv(stage, txl.if_then_else(stage == 0, acc0, acc1), phase)
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    release_kv(2 + 4 * pair + 2 * stage)
                                advance_kv_cons()
                                mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=whole_stage(kv_stage))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                issue_qk(stage, True)
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    release_kv(3 + 4 * pair + 2 * stage)
                                advance_kv_cons()
                                if stage == 0:
                                    txl.assign(spo_phase0, spo_phase0 ^ 1)
                                    txl.assign(acc0, 1)
                                else:
                                    txl.assign(spo_phase1, spo_phase1 ^ 1)
                                    txl.assign(acc1, 1)
                            txl.assign(pair, pair + 1)
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(q_empty_link, 0, at=(0,), completion="tcgen05", owns=W(q_smem[:]))

                        for stage in range(2):
                            phase = txl.if_then_else(stage == 0, spo_phase0, spo_phase1)
                            mk.take(p_first_link, stage, at=(stage, phase), owns=p_head(stage) + output(stage))
                            mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=whole_stage(kv_stage))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            issue_pv(stage, txl.if_then_else(stage == 0, acc0, acc1), phase)
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                mk.give(oacc_full_link, stage, at=(stage,), completion="tcgen05",
                                        owns=output(stage) + ((W(kv_smem[0:alias_end]),) if stage == 1 else ()))
                                release_kv(2 * n_iter - 2 + stage)
                            advance_kv_cons()
                            if stage == 0:
                                txl.assign(spo_phase0, spo_phase0 ^ 1)
                            else:
                                txl.assign(spo_phase1, spo_phase1 ^ 1)
                        txl.assign(q_phase, q_phase ^ 1)
                    advance_work()

            txl.ptx[TMEM_RELINQUISH]()
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(allocated, tmem_mailbox.ptr_to([0]))
            txl.ptx[TMEM_DEALLOC](allocated, txl.uint32(TMEM_COLS))

        with r_epilogue, mk.task("epilogue", cta_index):
            mk.take(launcher, -1 - 4 * cta_index, owns=metadata())
            oepi_phase = txl.local_scalar("int32", init=0)
            with txl.while_(work_valid != 0):
                load_tile_metadata()
                mk.take(staged_link, 0, at=(0, oepi_phase), owns=staging_part)
                t0, t1 = work_rows()
                box_head = split * heads + head if split_output else head
                mk.take(launcher, 4 * work_id(), owns=W((o_map, (0, 128), (t0, t1), (box_head, box_head + 1),
                                                         (batch_idx, batch_idx + 1))))
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    out_head = split * heads + head if split_output else head
                    if split_output:
                        with txl.unroll(4) as quarter:
                            txl.ptx[TMA_S2G_4D](
                                txl.address_of(o_map),
                                txl.cast(quarter * 32, "int32"),
                                q_block * 64,
                                out_head,
                                batch_idx,
                                o_smem.ptr_to([quarter * 2048]),
                                TMA_CACHE,
                            )
                    else:
                        with txl.unroll(2) as half:
                            txl.ptx[TMA_S2G_4D](
                                txl.address_of(o_map),
                                txl.cast(half * 64, "int32"),
                                q_block * 64,
                                out_head,
                                batch_idx,
                                o_smem.ptr_to([half * 4096]),
                                TMA_CACHE,
                            )
                    txl.ptx.cp.async_.bulk.commit_group()
                txl.ptx.cp.async_.bulk.wait_group.read(0)
                mk.give(staged_free_link, 0, at=(0,), owns=())
                txl.assign(oepi_phase, oepi_phase ^ 1)
                advance_work(alias_give=staging_part)

        with r_softmax:
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            stage = txl.if_then_else(warp < 4, 0, 1)
            local_warp = warp & 3
            tid128 = tid & 127
            with mk.task("softmax", (cta_index, stage)):
                mk.take(launcher, -3 - 4 * cta_index, owns=metadata())
                score_phase = txl.local_scalar("int32", init=0)
                stats_phase = txl.local_scalar("int32", init=1)
                row_max = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                row_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.while_(work_valid != 0):
                    load_tile_metadata()
                    txl.assign(row_max, txl.float32(NEG_INF))
                    txl.assign(row_sum, txl.float32(0.0))
                    mk.take(stats_free_link, stage, at=(stage, stats_phase), owns=stats_cells(stage, local_warp))
                    txl.assign(stats_phase, stats_phase ^ 1)

                    with txl.if_(has_work), txl.then_():
                        wg_count = n_iter // 2
                        iteration = txl.local_scalar("int32", init=0)
                        with txl.while_(iteration < wg_count):
                            # The score commit carries O once a PV preceded it (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                            mk.take(score_full_link, stage, at=(stage, score_phase),
                                    owns=score(stage, local_warp) + output(stage, local_warp, iteration != 0))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            score = txl.alloc_local((128,), "float32")
                            with txl.unroll(4) as chunk:
                                _tmem_load32(score, chunk * 32, tmem_base + stage * 128 + chunk * 32)

                            reverse_group = n_iter - 1 - (iteration * 2 + stage)
                            warp_col = local_warp // 2
                            logical_lo = reverse_group * 4 + warp_col
                            logical_hi = logical_lo + 2
                            bs_lo = txl.local_scalar("int32")
                            bs_hi = txl.local_scalar("int32")
                            if has_sizes:
                                txl.assign(
                                    bs_lo,
                                    txl.if_then_else(
                                        logical_lo < raw_count,
                                        _load_i32(block_sizes, sparse_id(logical_lo)),
                                        0,
                                    ),
                                )
                                txl.assign(
                                    bs_hi,
                                    txl.if_then_else(
                                        logical_hi < raw_count,
                                        _load_i32(block_sizes, sparse_id(logical_hi)),
                                        0,
                                    ),
                                )
                            else:
                                txl.assign(bs_lo, txl.if_then_else(logical_lo < raw_count, 64, 0))
                                txl.assign(bs_hi, txl.if_then_else(logical_hi < raw_count, 64, 0))
                            _apply_mask64(score, 0, bs_lo)
                            _apply_mask64(score, 64, bs_hi)

                            tile_max = _reduce_max_128(score)
                            first = iteration == 0
                            old_scale = txl.local_scalar("float32")
                            new_max = txl.local_scalar("float32")
                            row_max_safe = txl.local_scalar("float32")
                            with txl.if_(first):
                                with txl.then_():
                                    txl.assign(new_max, tile_max)
                                    txl.assign(
                                        row_max_safe,
                                        txl.if_then_else(
                                            tile_max != txl.float32(NEG_INF), tile_max, 0.0
                                        ),
                                    )
                                    txl.assign(old_scale, txl.float32(0.0))
                                with txl.else_():
                                    txl.ptx.max.f32(new_max, row_max, tile_max)
                                    txl.assign(
                                        row_max_safe,
                                        txl.if_then_else(new_max != txl.float32(NEG_INF), new_max, 0.0),
                                    )
                                    delta = txl.local_scalar("float32")
                                    txl.ptx.sub.f32(delta, row_max, row_max_safe)
                                    delta_scaled = txl.local_scalar("float32")
                                    txl.ptx.mul.f32(delta_scaled, delta, softmax_scale_log2)
                                    txl.assign(old_scale, _exp2(delta_scaled))
                                    with txl.if_(delta_scaled >= txl.float32(-8.0)), txl.then_():
                                        txl.assign(new_max, row_max)
                                        txl.assign(row_max_safe, row_max)
                                        txl.assign(old_scale, txl.float32(1.0))
                            with txl.if_(first == txl.bool(False)), txl.then_():
                                _st_shared_f32(stats_smem, stage * 128 + tid128, old_scale)
                            mk.give(stats_link, stage * 4 + local_warp, at=(3 + stage * 4 + local_warp,),
                                    owns=stats_cells(stage, local_warp) + output(stage, local_warp, iteration != 0))

                            negative_scale = txl.local_scalar("float32")
                            txl.ptx.neg.f32(negative_scale, softmax_scale_log2)
                            negative_rowmax = txl.local_scalar("float32")
                            txl.ptx.mul.f32(negative_rowmax, row_max_safe, negative_scale)
                            sum_acc = txl.alloc_local((8,), "float32")
                            scaled_old_sum = txl.local_scalar("float32")
                            txl.ptx.mul.f32(scaled_old_sum, row_sum, old_scale)
                            txl.assign(sum_acc[0], scaled_old_sum)
                            with txl.unroll(1, 8) as acc_idx:
                                txl.assign(sum_acc[acc_idx], txl.float32(0.0))
                            packed_p = txl.alloc_local((16,), "uint32")
                            for chunk in range(4):
                                for subgroup in range(4):
                                    with txl.unroll(4) as acc_pair:
                                        pair = subgroup * 4 + acc_pair
                                        score_base = chunk * 32 + pair * 2
                                        scaled = txl.alloc_local((2,), "float32")
                                        _packed(
                                            "fma.rn.f32x2",
                                            scaled,
                                            0,
                                            score[score_base],
                                            score[score_base + 1],
                                            softmax_scale_log2,
                                            softmax_scale_log2,
                                            negative_rowmax,
                                            negative_rowmax,
                                        )
                                        exp0 = _exp2(scaled[0])
                                        exp1 = _exp2(scaled[1])
                                        txl.ptx.cvt.rn.satfinite.bf16x2.f32(packed_p[pair], exp1, exp0)
                                        _packed(
                                            "add.rn.f32x2",
                                            sum_acc,
                                            acc_pair * 2,
                                            sum_acc[acc_pair * 2],
                                            sum_acc[acc_pair * 2 + 1],
                                            exp0,
                                            exp1,
                                        )
                                _tmem_store16(packed_p, 0, tmem_base + stage * 128 + chunk * 16)
                                if chunk == 0:
                                    txl.ptx.tcgen05.wait__st.sync.aligned()
                                    txl.ptx.tcgen05.fence__before_thread_sync()
                                    mk.give(p_first_link, stage, at=(stage,), owns=p_head(stage, local_warp))
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            txl.cuda.warp_sync()
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                mk.give(p_last_link, stage, at=(stage,), owns=score_rest(stage, local_warp))
                            for lo, hi in ((0, 2), (4, 6), (0, 4)):
                                _packed(
                                    "add.rn.f32x2",
                                    sum_acc,
                                    lo,
                                    sum_acc[lo],
                                    sum_acc[lo + 1],
                                    sum_acc[hi],
                                    sum_acc[hi + 1],
                                )
                            txl.assign(row_sum, sum_acc[0] + sum_acc[1])
                            txl.assign(row_max, new_max)
                            mk.take(stats_free_link, stage, at=(stage, stats_phase), owns=stats_cells(stage, local_warp))
                            txl.assign(stats_phase, stats_phase ^ 1)
                            txl.assign(score_phase, score_phase ^ 1)
                            txl.assign(iteration, iteration + 1)

                        _st_shared_f32(stats_smem, stage * 128 + tid128, row_sum)
                        _st_shared_f32(stats_smem, 256 + stage * 128 + tid128, row_max)
                        mk.give(stats_link, stage * 4 + local_warp, at=(3 + stage * 4 + local_warp,),
                                owns=stats_cells(stage, local_warp))
                    with txl.if_(has_work == txl.bool(False)), txl.then_():
                        mk.give(stats_link, stage * 4 + local_warp, at=(3 + stage * 4 + local_warp,),
                                owns=stats_cells(stage, local_warp))
                    advance_work()

                mk.take(stats_free_link, stage, at=(stage, stats_phase), owns=stats_cells(stage, local_warp))
            txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))

        with r_correction:
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            corr_warp = warp - 8
            tid128 = tid & 127
            lane_corr = tid & 31

            def pair_sync(round_):
                """Port: partner warps w and w ^ 2 meet on named barrier 11 + (w & 1) (64 threads) instead of the
                source's reduce_bar arrive and wait: inside one Task an mbarrier is a link's, and a give and its take
                belong to different Tasks (records/cudnn_sm100_bsa_forward_blk64/plan.md)."""
                txl.ptx.bar.sync(txl.cast(11 + (corr_warp & 1), "uint32"), txl.uint32(64))

            with mk.task("correction", cta_index):
                # The accumulators, which the first spo_empty arrivals give the MMA (records/cudnn_sm100_bsa_forward_blk64/plan.md), and the exchange cells.
                mk.take(launcher, -4 - 4 * cta_index, owns=output(0, corr_warp) + output(1, corr_warp)
                        + (W(pair_smem[:]),) + metadata())
                oacc_phase = txl.local_scalar("int32", init=0)
                oepi_phase = txl.local_scalar("int32", init=1)
                alias_phase = txl.local_scalar("int32", init=0)
                scale0 = txl.local_scalar("float32", init=txl.float32(0.0))
                scale1 = txl.local_scalar("float32", init=txl.float32(0.0))
                sum_local = txl.local_scalar("float32", init=txl.float32(0.0))
                max_safe = txl.local_scalar("float32", init=txl.float32(0.0))
                mk.give(p_first_link, 0, at=(0,), owns=output(0, corr_warp))
                mk.give(p_first_link, 1, at=(1,), owns=output(1, corr_warp))
                with txl.while_(work_valid != 0):
                    load_tile_metadata()
                    txl.assign(scale0, txl.float32(0.0))
                    txl.assign(scale1, txl.float32(0.0))
                    txl.assign(sum_local, txl.float32(0.0))
                    txl.assign(max_safe, txl.float32(0.0))
                    with txl.if_(has_work), txl.then_():
                        mk.take(stats_link, 0 * 4 + corr_warp, at=(3 + 0 * 4 + corr_warp,), owns=stats_cells(0, corr_warp))
                        mk.give(stats_free_link, 0, at=(0,), owns=stats_cells(0, corr_warp))
                        mk.take(stats_link, 1 * 4 + corr_warp, at=(3 + 1 * 4 + corr_warp,), owns=stats_cells(1, corr_warp))
                        corr_pairs = (n_iter - 2) // 2
                        pair = txl.local_scalar("int32", init=0)
                        with txl.while_(pair < corr_pairs):
                            with txl.unroll(2) as stage:
                                # O comes with the statistics from the second score on (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                                mk.take(stats_link, stage * 4 + corr_warp, at=(3 + stage * 4 + corr_warp,), owns=stats_cells(stage, corr_warp) + output(stage, corr_warp))
                                scale = _ld_shared_f32(stats_smem, stage * 128 + tid128)
                                ballot = txl.local_scalar("uint32")
                                txl.ptx.vote_sync.ballot.b32(
                                    ballot,
                                    txl.ptx.pred(scale < txl.float32(1.0)),
                                    txl.uint32(0xFFFFFFFF),
                                )
                                with txl.if_(ballot != 0), txl.then_():
                                    txl.ptx.tcgen05.fence__after_thread_sync()
                                    _tmem_rescale(tmem_base + 256 + stage * 128, scale)
                                    txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(p_first_link, stage, at=(stage,), owns=output(stage, corr_warp))
                                mk.give(stats_free_link, 1 - stage, at=(1 - stage,), owns=stats_cells(1 - stage, corr_warp))
                            txl.assign(pair, pair + 1)
                        mk.give(stats_free_link, 1, at=(1,), owns=stats_cells(1, corr_warp))

                        sum0 = txl.local_scalar("float32", init=txl.float32(0.0))
                        sum1 = txl.local_scalar("float32", init=txl.float32(0.0))
                        maximum0 = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                        maximum1 = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                        for stage in range(2):
                            mk.take(stats_link, stage * 4 + corr_warp, at=(3 + stage * 4 + corr_warp,), owns=stats_cells(stage, corr_warp))
                            if stage == 0:
                                txl.assign(sum0, _ld_shared_f32(stats_smem, tid128))
                                txl.assign(maximum0, _ld_shared_f32(stats_smem, 256 + tid128))
                            else:
                                txl.assign(sum1, _ld_shared_f32(stats_smem, 128 + tid128))
                                txl.assign(maximum1, _ld_shared_f32(stats_smem, 384 + tid128))
                            mk.give(stats_free_link, stage, at=(stage,), owns=stats_cells(stage, corr_warp))
                        valid0 = sum0 > 0
                        valid1 = sum1 > 0
                        rm0 = txl.if_then_else(valid0, maximum0, txl.float32(NEG_INF))
                        rm1 = txl.if_then_else(valid1, maximum1, txl.float32(NEG_INF))
                        max_local = txl.local_scalar("float32")
                        txl.ptx.max.f32(max_local, rm0, rm1)
                        txl.assign(
                            max_safe, txl.if_then_else(max_local > txl.float32(NEG_INF), max_local, 0.0)
                        )
                        txl.assign(
                            scale0,
                            txl.if_then_else(valid0, _exp2((rm0 - max_safe) * softmax_scale_log2), 0.0),
                        )
                        txl.assign(
                            scale1,
                            txl.if_then_else(valid1, _exp2((rm1 - max_safe) * softmax_scale_log2), 0.0),
                        )
                        txl.assign(sum_local, sum0 * scale0 + sum1 * scale1)
                        for stage in range(2):
                            mk.take(oacc_full_link, stage, at=(stage, oacc_phase),
                                    owns=output(stage, corr_warp) + ((W(kv_smem[0:alias_end]),) if stage == 1 else ()))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.take(staged_free_link, 0, at=(0, oepi_phase), owns=())
                    with txl.if_(has_work == txl.bool(False)), txl.then_():
                        for stage in range(2):
                            mk.take(stats_link, stage * 4 + corr_warp, at=(3 + stage * 4 + corr_warp,), owns=stats_cells(stage, corr_warp))
                            mk.give(stats_free_link, stage, at=(stage,), owns=stats_cells(stage, corr_warp))
                        txl.assign(scale0, txl.float32(0.0))
                        txl.assign(scale1, txl.float32(0.0))
                        txl.assign(sum_local, txl.float32(0.0))
                        txl.assign(max_safe, txl.float32(0.0))
                        mk.take(staged_free_link, 0, at=(0, oepi_phase), owns=())
                        if allow_empty:
                            # Port: the alias region from the load warp (records/cudnn_sm100_bsa_forward_blk64/plan.md).
                            mk.take(alias_pass_link, 0, at=(0, alias_phase), owns=alias_cells_all)
                            txl.assign(alias_phase, alias_phase ^ 1)

                    partner = corr_warp ^ 2
                    _st_shared_f32(pair_smem, partner * 64 + lane_corr * 2, sum_local)
                    _st_shared_f32(pair_smem, partner * 64 + lane_corr * 2 + 1, max_safe)
                    pair_sync(0)
                    peer_sum = _ld_shared_f32(pair_smem, corr_warp * 64 + lane_corr * 2)
                    peer_max = _ld_shared_f32(pair_smem, corr_warp * 64 + lane_corr * 2 + 1)
                    max_total = txl.local_scalar("float32")
                    txl.ptx.max.f32(max_total, max_safe, peer_max)
                    max_total_safe = txl.if_then_else(max_total > txl.float32(NEG_INF), max_total, 0.0)
                    own_rescale = txl.if_then_else(
                        sum_local > 0, _exp2((max_safe - max_total_safe) * softmax_scale_log2), 0.0
                    )
                    peer_rescale = txl.if_then_else(
                        peer_sum > 0, _exp2((peer_max - max_total_safe) * softmax_scale_log2), 0.0
                    )
                    total_sum = sum_local * own_rescale + peer_sum * peer_rescale
                    inv_total = txl.if_then_else(total_sum > 0, _rcp(total_sum), 0.0)
                    own_weight = own_rescale * inv_total
                    own_scale0 = scale0 * own_weight
                    own_scale1 = scale1 * own_weight
                    zero = allow_empty and ((own_scale0 == 0) & (own_scale1 == 0))
                    if allow_empty:
                        with txl.if_(zero):
                            with txl.then_():
                                _exchange_store(
                                    exchange,
                                    corr_warp,
                                    lane_corr,
                                    tmem_base + 256,
                                    tmem_base + 384,
                                    own_scale0,
                                    own_scale1,
                                    True,
                                )
                            with txl.else_():
                                _exchange_store(
                                    exchange,
                                    corr_warp,
                                    lane_corr,
                                    tmem_base + 256,
                                    tmem_base + 384,
                                    own_scale0,
                                    own_scale1,
                                    False,
                                )
                    else:
                        _exchange_store(
                            exchange,
                            corr_warp,
                            lane_corr,
                            tmem_base + 256,
                            tmem_base + 384,
                            own_scale0,
                            own_scale1,
                            False,
                        )
                    pair_sync(1)
                    with txl.if_(corr_warp < 2), txl.then_():
                        _exchange_reduce_store(exchange, o_smem, corr_warp, lane_corr, split_output)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    out_row = (corr_warp & 1) * 32 + lane_corr
                    t0, t1 = work_rows()
                    lse_head = split * heads + head if split_output else head
                    lse_base = (batch_idx * (heads * splits) + lse_head) * seqlen_q
                    mk.take(launcher, 4 * work_id() + 1, owns=W(lse[lse_base + t0 : lse_base + t1]))
                    with txl.if_((corr_warp < 2) & (q_block * 64 + out_row < seqlen_q)), txl.then_():
                        out_head = split * heads + head if split_output else head
                        lse_index = (
                            (batch_idx * (heads * splits) + out_head) * seqlen_q
                            + q_block * 64
                            + out_row
                        )
                        lse_value = txl.if_then_else(
                            total_sum > 0,
                            (max_total_safe * softmax_scale_log2 + _log2(total_sum)) * txl.float32(LN2),
                            txl.float32(NEG_INF),
                        )
                        txl.ptx.st.global_.f32(lse.ptr_to([lse_index]), lse_value)
                    with txl.if_(has_work), txl.then_():
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(p_first_link, 0, at=(0,), owns=output(0, corr_warp))
                        mk.give(p_first_link, 1, at=(1,), owns=output(1, corr_warp))
                    mk.give(staged_link, 0, at=(0,), owns=staging_part)
                    txl.assign(oepi_phase, oepi_phase ^ 1)
                    with txl.if_(has_work), txl.then_():
                        txl.assign(oacc_phase, oacc_phase ^ 1)
                    advance_work(alias_give=exchange_part)
                mk.take(staged_free_link, 0, at=(0, oepi_phase), owns=())
            txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))

    return forward


def make_combine_kernel(*, backend_config=None, **config):
    batch = int(config["batch"])
    num_heads = int(config["num_q_heads"])
    seqlen_q = int(config["seqlen_q"])
    num_splits = _combine_source._resolve_splits(config["kv_splits"])
    max_splits = 1 << (num_splits - 1).bit_length()
    lse_split_storage = max(8, max_splits)
    lse_slots_per_thread = lse_split_storage // 8
    lse_bytes = lse_split_storage * 16 * 4
    max_split_offset = (lse_bytes + 127) // 128 * 128
    o_ring_offset = (max_split_offset + 16 * 4 + 127) // 128 * 128
    smem_bytes = o_ring_offset + 4 * 16 * 64 * 4
    row_tiles = (seqlen_q * num_heads + 15) // 16

    @txl.kernel()
    def combine(
        out_partial: txl.Tensor((txl.int64(),), "float32"),
        lse_partial: txl.Tensor((txl.int64(),), "float32"),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        lse: txl.Tensor((txl.int64(),), "float32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(row_tiles, 2, batch), block=4 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        row_tile, dim_tile, batch_idx = (
            txl.cuda.block_idx("x"),
            txl.cuda.block_idx("y"),
            txl.cuda.block_idx("z"),
        )
        tid = txl.thread_id()
        raw = txl.alloc_tensor((smem_bytes,), "uint8", scope="shared.dyn", align=1024)

        def view(shape, dtype, byte_offset):
            return txl.decl_tensor(
                shape,
                dtype,
                data=txl.ptr_byte_offset(raw.data, byte_offset, ty=txl.Ptr(dtype, "shared.dyn")),
                scope="shared.dyn",
                align=128,
            )

        s_lse = view((lse_split_storage * 16,), "float32", 0)
        s_max_split = view((16,), "int32", max_split_offset)
        s_o = view((4 * 16 * 64,), "float32", o_ring_offset)

        def lse_smem_index(split, row):
            linear = split * 16 + row
            return txl.bitwise_xor(linear, txl.bitwise_and(txl.shift_right(linear, 4), 15))

        def partial_lse_index(split, flat_row):
            query = flat_row - (flat_row // seqlen_q) * seqlen_q
            head = flat_row // seqlen_q
            return (
                batch_idx * (num_splits * num_heads) + split * num_heads + head
            ) * seqlen_q + query

        def load_o_stage(split, stage, row0, row1, col):
            for row in (row0, row1):
                flat_row = row_tile * 16 + row
                with txl.if_(flat_row < seqlen_q * num_heads), txl.then_():
                    lidx = partial_lse_index(split, flat_row)
                    txl.ptx["cp.async.cg.shared.global"](
                        s_o.ptr_to([stage * 1024 + row * 64 + col]),
                        out_partial.ptr_to([lidx * 128 + dim_tile * 64 + col]),
                        16,
                        16,
                    )

        # One Task per CTA (row tile, column half, batch): its cp.async groups and CTA barriers stay inside it.
        launcher = mk.link()
        item = (batch_idx * 2 + dim_tile) * row_tiles + row_tile
        task = mk.task("combine", item)
        task.__enter__()
        rows = seqlen_q * num_heads

        def output_index(flat_row):
            query = flat_row - (flat_row // seqlen_q) * seqlen_q
            head = flat_row // seqlen_q
            return (batch_idx * num_heads + head) * seqlen_q + query

        owns = (R(out_partial[:]), R(lse_partial[:]), W(raw[:]))
        for row in (tid >> 4, (tid >> 4) + 8):
            flat_row = row_tile * 16 + row
            at = txl.if_then_else(flat_row < rows, output_index(flat_row) * 128 + dim_tile * 64 + (tid & 15) * 4, 0)
            owns += (W(out[at : at + txl.if_then_else(flat_row < rows, 4, 0)]),)
        # A stats thread of the first column half writes its row's LSE.
        stats_flat_row = row_tile * 16 + (tid >> 3)
        writes_lse = ((tid & 7) == 0) & (dim_tile == 0) & (stats_flat_row < rows)
        at = txl.if_then_else(writes_lse, output_index(stats_flat_row), 0)
        mk.take(launcher, item, owns=owns + (W(lse[at : at + txl.if_then_else(writes_lse, 1, 0)]),))

        # LSE staging map: contiguous row lanes and eight split lanes.  Slots
        # beyond the logical split count remain physical -inf entries because
        # the source always allocates at least eight split rows.
        lse_row = tid & 15
        lse_split0 = tid >> 4
        lse_flat_row = row_tile * 16 + lse_row
        with txl.unroll(lse_slots_per_thread) as slot:
            split = lse_split0 + slot * 8
            dst = s_lse.ptr_to([lse_smem_index(split, lse_row)])
            with txl.if_((lse_flat_row < seqlen_q * num_heads) & (split < num_splits)):
                with txl.then_():
                    txl.ptx["cp.async.ca.shared.global"](
                        dst, lse_partial.ptr_to([partial_lse_index(split, lse_flat_row)]), 4, 4
                    )
                with txl.else_():
                    txl.ptx.st.shared.u32(dst, txl.uint32(0xFF800000))
        txl.ptx.cp.async_.commit_group()

        row0 = tid >> 4
        row1 = row0 + 8
        col = (tid & 15) * 4
        for stage in range(3):
            if stage < num_splits:
                load_o_stage(stage, stage, row0, row1, col)
            txl.ptx.cp.async_.commit_group()

        txl.ptx.cp.async_.wait_group(3)
        txl.ptx.bar.sync(txl.uint32(0))

        # Transposed LSE readback: eight lanes cooperate on one row, and each
        # lane owns split indices separated by eight.
        stats_row = tid >> 3
        stats_split0 = tid & 7
        lse_regs = txl.alloc_local((lse_slots_per_thread,), "float32")
        with txl.unroll(lse_slots_per_thread) as slot:
            txl.ptx.ld.shared.f32(
                lse_regs[slot], s_lse.ptr_to([lse_smem_index(stats_split0 + slot * 8, stats_row)])
            )

        local_max = txl.local_scalar("float32", init=txl.float32(-float("inf")))
        local_last = txl.local_scalar("int32", init=txl.int32(-1))
        with txl.unroll(lse_slots_per_thread) as slot:
            txl.ptx.max.f32(local_max, local_max, lse_regs[slot])
            with txl.if_(lse_regs[slot] != txl.float32(-float("inf"))), txl.then_():
                txl.assign(local_last, stats_split0 + slot * 8)
        for lane_xor in (4, 2, 1):
            other_max = _combine_source._shfl_xor_f32(local_max, lane_xor)
            txl.ptx.max.f32(local_max, local_max, other_max)
            other_last = _combine_source._shfl_xor_i32(local_last, lane_xor)
            txl.ptx.max.s32(local_last, local_last, other_last)

        safe_max = txl.if_then_else(
            local_max == txl.float32(-float("inf")), txl.float32(0.0), local_max
        )
        local_sum = txl.local_scalar("float32", init=txl.float32(0.0))
        with txl.unroll(lse_slots_per_thread) as slot:
            txl.assign(
                lse_regs[slot],
                _combine_source._exp2((lse_regs[slot] - safe_max) * txl.float32(_combine_source.LOG2_E)),
            )
            txl.assign(local_sum, local_sum + lse_regs[slot])
        for lane_xor in (4, 2, 1):
            txl.assign(local_sum, local_sum + _combine_source._shfl_xor_f32(local_sum, lane_xor))

        inv_sum = txl.local_scalar("float32", init=txl.float32(0.0))
        with txl.if_((local_last >= 0) & (local_sum > txl.float32(0.0))), txl.then_():
            txl.ptx.rcp.rn.f32(inv_sum, local_sum)
        with txl.unroll(lse_slots_per_thread) as slot:
            txl.ptx.mul.f32(lse_regs[slot], lse_regs[slot], inv_sum)
            txl.ptx.st.shared.f32(
                s_lse.ptr_to([lse_smem_index(stats_split0 + slot * 8, stats_row)]), lse_regs[slot]
            )
        with txl.if_(stats_split0 == 0), txl.then_():
            txl.ptx.st.shared.u32(
                s_max_split.ptr_to([stats_row]), txl.reinterpret(local_last, ty="uint32")
            )
            flat_row = row_tile * 16 + stats_row
            with txl.if_((dim_tile == 0) & (flat_row < seqlen_q * num_heads)), txl.then_():
                final_lse = txl.local_scalar("float32", init=txl.float32(-float("inf")))
                with txl.if_(local_last >= 0), txl.then_():
                    lg = _combine_source._log2(local_sum)
                    txl.ptx.fma.rn.f32(final_lse, lg, txl.float32(_combine_source.LN_2), local_max)
                query = flat_row - (flat_row // seqlen_q) * seqlen_q
                head = flat_row // seqlen_q
                txl.ptx.st.global_.f32(
                    lse.ptr_to([(batch_idx * num_heads + head) * seqlen_q + query]), final_lse
                )

        txl.ptx.bar.sync(txl.uint32(0))

        max0_bits = txl.local_scalar("uint32")
        max1_bits = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(max0_bits, s_max_split.ptr_to([row0]))
        txl.ptx.ld.shared.u32(max1_bits, s_max_split.ptr_to([row1]))
        max_split = txl.local_scalar("int32")
        txl.ptx.max.s32(
            max_split,
            txl.reinterpret(max0_bits, ty="int32"),
            txl.reinterpret(max1_bits, ty="int32"),
        )
        acc0 = txl.alloc_local((4,), "float32")
        acc1 = txl.alloc_local((4,), "float32")
        with txl.unroll(4) as j:
            txl.assign(acc0[j], txl.float32(0.0))
            txl.assign(acc1[j], txl.float32(0.0))
        load_stage = txl.local_scalar("int32", init=3)
        compute_stage = txl.local_scalar("int32", init=0)
        split = txl.local_scalar("int32", init=0)
        with txl.while_(split <= max_split):
            with txl.if_(split + 3 <= max_split), txl.then_():
                load_o_stage(split + 3, load_stage, row0, row1, col)
            txl.ptx.cp.async_.commit_group()
            weight0 = txl.local_scalar("float32")
            weight1 = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(weight0, s_lse.ptr_to([lse_smem_index(split, row0)]))
            txl.ptx.ld.shared.f32(weight1, s_lse.ptr_to([lse_smem_index(split, row1)]))
            txl.assign(load_stage, txl.bitwise_and(load_stage + 1, 3))
            txl.ptx.cp.async_.wait_group(3)
            part0 = txl.alloc_local((4,), "float32")
            part1 = txl.alloc_local((4,), "float32")
            part0_lo = txl.local_scalar("uint64")
            part0_hi = txl.local_scalar("uint64")
            part1_lo = txl.local_scalar("uint64")
            part1_hi = txl.local_scalar("uint64")
            txl.ptx["ld.shared.v2.b64"](
                part0_lo, part0_hi, s_o.ptr_to([compute_stage * 1024 + row0 * 64 + col])
            )
            txl.ptx.mov.b64(part0[0], part0[1], part0_lo)
            txl.ptx.mov.b64(part0[2], part0[3], part0_hi)
            txl.ptx["ld.shared.v2.b64"](
                part1_lo, part1_hi, s_o.ptr_to([compute_stage * 1024 + row1 * 64 + col])
            )
            txl.ptx.mov.b64(part1[0], part1[1], part1_lo)
            txl.ptx.mov.b64(part1[2], part1[3], part1_hi)
            txl.assign(compute_stage, txl.bitwise_and(compute_stage + 1, 3))
            for row_acc, part, weight, row in (
                (acc0, part0, weight0, row0),
                (acc1, part1, weight1, row1),
            ):
                with (
                    txl.if_(
                        (row_tile * 16 + row < seqlen_q * num_heads) & (weight > txl.float32(0.0))
                    ),
                    txl.then_(),
                ):
                    with txl.unroll(2) as pair:
                        weighted = txl.alloc_local((2,), "float32")
                        packed_weight = txl.local_scalar("uint64")
                        packed_part = txl.local_scalar("uint64")
                        packed_result = txl.local_scalar("uint64")
                        packed_acc = txl.local_scalar("uint64")
                        txl.ptx.mov.b64(packed_weight, weight, weight)
                        txl.ptx.mov.b64(packed_part, part[pair * 2], part[pair * 2 + 1])
                        txl.ptx.mul.rn.f32x2(packed_result, packed_part, packed_weight)
                        txl.ptx.mov.b64(weighted[0], weighted[1], packed_result)
                        txl.ptx.mov.b64(packed_acc, row_acc[pair * 2], row_acc[pair * 2 + 1])
                        txl.ptx.mov.b64(packed_part, weighted[0], weighted[1])
                        txl.ptx.add.rn.f32x2(packed_result, packed_acc, packed_part)
                        txl.ptx.mov.b64(row_acc[pair * 2], row_acc[pair * 2 + 1], packed_result)
            txl.assign(split, split + 1)

        for row_acc, row in ((acc0, row0), (acc1, row1)):
            flat_row = row_tile * 16 + row
            with txl.if_(flat_row < seqlen_q * num_heads), txl.then_():
                packed0 = txl.local_scalar("uint32")
                packed1 = txl.local_scalar("uint32")
                txl.ptx.cvt.rn.bf16x2.f32(packed0, row_acc[1], row_acc[0])
                txl.ptx.cvt.rn.bf16x2.f32(packed1, row_acc[3], row_acc[2])
                query = flat_row - (flat_row // seqlen_q) * seqlen_q
                head = flat_row // seqlen_q
                out_index = (
                    ((batch_idx * num_heads + head) * seqlen_q + query) * 128 + dim_tile * 64 + col
                )
                txl.ptx.st.global_.v2.b32(out.ptr_to([out_index]), packed0, packed1)
        task.__exit__(None, None, None)

    return combine


def get_kernel(*, backend_config=None, **config):
    forward = make_forward_kernel(**config, backend_config=backend_config).func
    if _combine_source._resolve_splits(config["kv_splits"]) == 1:
        return [forward]
    return [forward, make_combine_kernel(**config, backend_config=backend_config).func]
