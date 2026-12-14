# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 blk128 block-sparse attention forward decomposed into Tasks; see records/cudnn_sm100_bsa_forward_blk128/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.bsa.block_sparse_attention_forward_sm100_blk128 import (
    _LN2,
    _MMA_F16,
    _NEG_INF,
    _TMA_CACHE,
    _TMA_G2S_4D,
    _TMA_G2S_5D,
    _TMA_S2G_4D,
    _TMA_S2G_5D,
    _TMEM_ALLOC,
    _TMEM_COLS,
    _TMEM_DEALLOC,
    _TMEM_RELINQUISH,
    _WARPS,
    _apply_mask128,
    _ex2_emulation_2,
    _exp2,
    _ld_shared_f32,
    _load_i32,
    _log2,
    _make_kernel,
    _packed,
    _packed_sum_128,
    _query_cancel_response,
    _rcp,
    _reduce_max_128,
    _st_shared_f32,
    _tmem_load16,
    _tmem_load32,
    _tmem_store16,
    get_kernel,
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


def _make_kernel(*, backend_config=None, **config):
    batch = int(config["batch"])
    hq = int(config["num_q_heads"])
    hkv = int(config["num_kv_heads"])
    seqlen_q = int(config["seqlen_q"])
    seqlen_kv = int(config["seqlen_kv"])
    d = int(config["head_dim"])
    dtype = config["dtype"]
    max_blocks = int(config["kv_blocks"])
    has_sizes = bool(config["has_block_sizes"])
    has_nums = config["block_count_mode"] != "fixed"
    allow_empty = config["block_count_mode"] == "variable_empty"
    return_lse = bool(config["return_lse"])
    use_i64_kv = bool(config["use_int64_kv_strides"])
    if hq <= 0 or hkv <= 0 or hq % hkv:
        raise ValueError("num_q_heads must be a positive multiple of num_kv_heads")
    if d not in (64, 96, 128):
        raise ValueError("head_dim must be 64, 96, or 128")
    if dtype not in ("bfloat16", "float16"):
        raise ValueError("dtype must be bfloat16 or float16")
    if config["block_count_mode"] == "fixed" and (max_blocks < 2 or max_blocks % 2):
        raise ValueError("fixed block count must be even and at least two")

    ratio = hq // hkv
    requested_pack = config["pack_gqa"]
    pack = (ratio > 1 if requested_pack == "auto" else bool(requested_pack)) and 128 % ratio == 0
    scheduled_heads = hkv if pack else hq
    q_rows = seqlen_q * ratio if pack else seqlen_q
    q_blocks = (q_rows + 127) // 128
    kv_stages = {64: 11, 96: 6, 128: 4}[d]
    smem_bytes = {64: 232448, 96: 224256, 128: 232448}[d]
    offsets = {
        64: dict(
            q=0,
            kv=16,
            spo=192,
            plast=224,
            oacc=256,
            stats=288,
            oepi=320,
            tmem=352,
            scale=356,
            clc=2408,
            response=2432,
            prefix=2456,
            so=3072,
            sq=35840,
            skv=52224,
        ),
        96: dict(
            q=0,
            kv=16,
            spo=112,
            plast=144,
            oacc=176,
            stats=208,
            oepi=240,
            tmem=272,
            scale=276,
            clc=2328,
            response=2352,
            prefix=2376,
            so=3072,
            sq=52224,
            skv=76800,
        ),
        128: dict(
            q=0,
            kv=16,
            spo=80,
            plast=112,
            oacc=144,
            stats=176,
            oepi=208,
            tmem=240,
            scale=244,
            clc=2296,
            response=2320,
            prefix=2344,
            so=3072,
            sq=68608,
            skv=101376,
        ),
    }[d]
    band_width = 32 if d == 96 else 64
    num_bands = d // band_width
    smem_swizzle = 2 if d == 96 else 3
    elem_dtype = "bfloat16" if dtype == "bfloat16" else "float16"
    elem_dtype_name = "bfloat16" if dtype == "bfloat16" else "float16"
    qk_idesc = 0x08200490 if dtype == "bfloat16" else 0x08200010
    pv_idesc = {
        (64, "bfloat16"): 0x08110490,
        (64, "float16"): 0x08110010,
        (96, "bfloat16"): 0x08190490,
        (96, "float16"): 0x08190010,
        (128, "bfloat16"): 0x08210490,
        (128, "float16"): 0x08210010,
    }[(d, dtype)]
    regs_other = 48 if d == 64 else 56
    regs_softmax = 200 if d == 64 else 184
    regs_correction = 64 if d == 64 else 88
    physical_blocks = (seqlen_kv + 127) // 128

    def prepare_host(params):
        def encode(name, tensor, dims, strides, box):
            descriptor = txl.stack_alloca("tensormap", 1)
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                descriptor,
                elem_dtype_name,
                len(dims),
                tensor.data,
                *dims,
                *strides,
                *box,
                *((1,) * len(dims)),
                0,
                smem_swizzle,
                2,
                0,
            )
            return descriptor

        q = params["q"]
        k = params["k"]
        v = params["v"]
        out = params["out"]
        elem_bytes = 2
        if pack:
            qo_dims = (d, ratio, seqlen_q, hkv, batch)
            qo_strides = (
                seqlen_q * d * elem_bytes,
                d * elem_bytes,
                ratio * seqlen_q * d * elem_bytes,
                hq * seqlen_q * d * elem_bytes,
            )
            qo_box = (band_width, ratio, 128 // ratio, 1, 1)
        else:
            qo_dims = (d, seqlen_q, hq, batch)
            qo_strides = (d * elem_bytes, seqlen_q * d * elem_bytes, hq * seqlen_q * d * elem_bytes)
            qo_box = (band_width, 128, 1, 1)
        kv_batch_stride = (2**31 if use_i64_kv else hkv * seqlen_kv * d) * elem_bytes
        kv_dims = (d, seqlen_kv, hkv, batch)
        kv_strides = (d * elem_bytes, seqlen_kv * d * elem_bytes, kv_batch_stride)
        kv_box = (band_width, 128, 1, 1)
        return (
            encode("q", q, qo_dims, qo_strides, qo_box),
            encode("k", k, kv_dims, kv_strides, kv_box),
            encode("v", v, kv_dims, kv_strides, kv_box),
            encode("o", out, qo_dims, qo_strides, qo_box),
        )

    def kernel_body(
        q,
        k,
        v,
        out,
        lse,
        block_index,
        block_sizes,
        block_nums,
        block_sparse_num,
        softmax_scale_log2,
        host,
    ):
        del q, k, v, out
        q_map, k_map, v_map, o_map = host
        _cluster_x, _cluster_y, _cluster_z = (
            txl.cuda.cluster_cta_id("x"),
            txl.cuda.cluster_cta_id("y"),
            txl.cuda.cluster_cta_id("z"),
        )
        initial_q_block, initial_head, initial_batch = (
            txl.cuda.block_idx("x"),
            txl.cuda.block_idx("y"),
            txl.cuda.block_idx("z"),
        )
        q_block = txl.local_scalar("int32", init=initial_q_block)
        head = txl.local_scalar("int32", init=initial_head)
        batch_idx = txl.local_scalar("int32", init=initial_batch)
        work_valid = txl.local_scalar("int32", init=1)
        clc_consumer_phase = txl.local_scalar("int32", init=0)
        warp = txl.warp_id()
        lane = txl.thread_id() & 31
        tid = txl.thread_id()

        with txl.if_(warp == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(q_map))
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))
            txl.ptx.prefetch.tensormap(txl.address_of(o_map))

        arena = txl.alloc_tensor((smem_bytes,), "uint8", scope="shared.dyn", align=1024)
        smem = txl.smem_pool(base=arena)
        pool = smem.pool
        q_full = txl.TMABar(pool, 1)
        q_empty = txl.TCGen05Bar(pool, 1)
        kv_full = txl.TMABar(pool, kv_stages)
        kv_empty = txl.TCGen05Bar(pool, kv_stages)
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
        stats_smem = pool.alloc((512,), "float32", align=4)
        clc_full = txl.TMABar(pool, 1)
        clc_empty = txl.MBarrier(pool, 1)
        pool.alloc((8,), "uint8")
        clc_response = pool.alloc((4,), "uint32", align=16)
        pool.alloc((8,), "uint8")
        if pool.offset != offsets["prefix"]:
            raise AssertionError("shared protocol prefix changed")
        pool.alloc((3072 - pool.offset,), "uint8")
        if pool.offset != 3072:
            raise AssertionError("shared payload alignment changed")
        pool.alloc((smem_bytes - pool.offset,), "uint8")
        if pool.offset != smem_bytes:
            raise AssertionError("shared arena size changed")

        q_smem = txl.decl_tensor(
            (128 * d,),
            elem_dtype_name,
            data=txl.ptr_byte_offset(
                arena.data, offsets["sq"], ty=txl.Ptr(elem_dtype_name, "shared.dyn")
            ),
            scope="shared.dyn",
            align=1024,
        )
        kv_smem = txl.decl_tensor(
            (kv_stages * 128 * d,),
            elem_dtype_name,
            data=txl.ptr_byte_offset(
                arena.data, offsets["skv"], ty=txl.Ptr(elem_dtype_name, "shared.dyn")
            ),
            scope="shared.dyn",
            align=1024,
        )
        o_smem = txl.decl_tensor(
            (2 * 128 * d,),
            elem_dtype_name,
            data=txl.ptr_byte_offset(
                arena.data, offsets["so"], ty=txl.Ptr(elem_dtype_name, "shared.dyn")
            ),
            scope="shared.dyn",
            align=1024,
        )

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
        txl.ptx.fence.mbarrier_init.release.cluster()
        clc_full.init(1)
        clc_empty.init(512)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        txl.cuda.cta_sync()
        # Each role works in its own Tasks; they meet only through these links (records/cudnn_sm100_bsa_forward_blk128/plan.md).
        launcher = mk.link()
        for bar in (q_full, q_empty, kv_full, kv_empty, clc_full, clc_empty, spo_full, spo_empty, plast_full,
                    oacc_full, stats_empty, oepi_full, oepi_empty):
            _wait_directly(bar)
        q_full_link = mk.link(mk.contracts.Mbarrier, q_full)
        q_empty_link = mk.link(mk.contracts.Mbarrier, q_empty)
        kv_full_link = mk.link(mk.contracts.Mbarrier, kv_full)
        kv_empty_link = mk.link(mk.contracts.Mbarrier, kv_empty)
        # The CLC response: try_cancel writes it (clc_full's target), every thread reads it, clc_empty frees it.
        clc_full_link = mk.link(mk.contracts.Mbarrier, clc_full, remote=0)
        clc_empty_link = mk.link(mk.contracts.Mbarrier, clc_empty, remote=0)
        mk.give(clc_empty_link, 0, at=(0, 1), completion="init", owns=W(clc_response[:]))
        # The score commit also carries O[s] once a PV preceded it (records/cudnn_sm100_bsa_forward_blk128/plan.md).
        score_full_link = mk.link(mk.contracts.Mbarrier, spo_full)
        p_first_link = mk.link(mk.contracts.Mbarrier, spo_empty)
        p_last_link = mk.link(mk.contracts.Mbarrier, plast_full)
        oacc_full_link = mk.link(mk.contracts.Mbarrier, oacc_full)
        # The statistics barriers 3 + 4 s + w: a softmax warp's bar.arrive, its correction partner's bar.sync.
        stats_link = mk.link(mk.contracts.NamedBarrier, count=64)
        stats_free_link = mk.link(mk.contracts.Mbarrier, stats_empty)
        staged_link = mk.link(mk.contracts.Mbarrier, oepi_full)
        staged_free_link = mk.link(mk.contracts.Mbarrier, oepi_empty)
        cta_index =(initial_batch * scheduled_heads + initial_head) * q_blocks + initial_q_block
        rows_per_head = ratio if pack else 1

        def q_slot():
            return W(q_smem[:])

        def kv_slot(stage):
            return W(kv_smem[stage * 128 * d : (stage + 1) * 128 * d])

        def tm(first, last, quarter=None):
            """Tensor Memory columns [first, last) of every lane quarter, or of one warp's quarter."""
            if quarter is None:
                return tuple(W((tmem_mailbox, r, r + 32, first, last)) for r in range(0, 128, 32))
            return (W((tmem_mailbox, quarter * 32, quarter * 32 + 32, first, last)),)

        def s_cols(stage, quarter=None):
            return tm(stage * 128, stage * 128 + 128, quarter)

        def p_head(stage, quarter=None):
            """P's first three fragments, which the softmax's spo_empty arrive publishes."""
            return tm(stage * 128 + 64, stage * 128 + 112, quarter)

        def score_rest(stage, quarter=None):
            return tm(stage * 128, stage * 128 + 64, quarter) + tm(stage * 128 + 112, stage * 128 + 128, quarter)

        def output(stage, quarter=None):
            return tm(256 + stage * d, 256 + stage * d + d, quarter)

        def stats_cells(stage, quarter=None):
            """The stage's statistics cells (a warp's rows): the rescale factor or row sum, and the row maximum."""
            lo, hi = (0, 128) if quarter is None else (quarter * 32, quarter * 32 + 32)
            return (W(stats_smem[stage * 128 + lo : stage * 128 + hi]),
                    W(stats_smem[256 + stage * 128 + lo : 256 + stage * 128 + hi]))

        mk.give(q_empty_link, 0, at=(0, 1), completion="init", owns=q_slot())
        for stage in range(kv_stages):
            mk.give(kv_empty_link, stage, at=(stage, 1), completion="init", owns=kv_slot(stage))
        # The softmax warps' first statistics wait and the correction warps' first staging wait are initial phases.
        for stage in range(2):
            mk.give(stats_free_link, stage, at=(stage, 1), completion="init", owns=stats_cells(stage))
        mk.give(staged_free_link, 0, at=(0, 1), completion="init", owns=W(o_smem[:]))

        def metadata():
            return (R(block_index[:]), R(block_sizes[:]), R(block_nums[:]))

        def query_box():
            """The work item's Q box (a TMA read box owns its part inside the tensor)."""
            t0 = q_block * 128 // rows_per_head
            if pack:
                return R((q_map, (0, d), (0, ratio), (t0, t0 + 128 // ratio), (head, head + 1),
                          (batch_idx, batch_idx + 1)))
            return R((q_map, (0, d), (t0, t0 + 128), (head, head + 1), (batch_idx, batch_idx + 1)))

        def work_rows():
            """The work item's tokens (of each of its heads)."""
            t0 = q_block * 128 // rows_per_head
            return t0, txl.min(t0 + 128 // rows_per_head, seqlen_q)

        def work_id():
            return (batch_idx * scheduled_heads + head) * q_blocks + q_block

        raw_count = txl.local_scalar("int32")

        def load_tile_metadata():
            count_index = (batch_idx * scheduled_heads + head) * q_blocks + q_block
            if has_nums:
                txl.assign(raw_count, _load_i32(block_nums, count_index))
            else:
                txl.assign(raw_count, block_sparse_num)

        def advance_work():
            txl.cuda.cta_sync()
            mk.take(clc_full_link, 0, at=(0, clc_consumer_phase), owns=R(clc_response[:]))
            _query_cancel_response(clc_response, q_block, head, batch_idx, work_valid)
            mk.give(clc_empty_link, 0, at=(0,), pred=txl.bool(True), owns=R(clc_response[:]))
            txl.assign(clc_consumer_phase, clc_consumer_phase ^ 1)

        def sparse_id(logical):
            count_index = (batch_idx * scheduled_heads + head) * q_blocks + q_block
            if has_nums:
                logical = txl.min(logical, txl.max(raw_count - 1, 0))
            return _load_i32(block_index, count_index * max_blocks + logical)

        def advance_ring(stage, phase):
            txl.assign(stage, stage + 1)
            with txl.if_(stage == kv_stages), txl.then_():
                txl.assign(stage, 0)
                txl.assign(phase, phase ^ 1)

        has_work = raw_count > 0 if allow_empty else txl.bool(True)
        block_iter_count = (raw_count + 1) & -2 if has_nums else raw_count

        roles = txl.specialize(chain_dispatch=True)
        r_softmax = roles.role("softmax", warps=range(0, 8), regs=regs_softmax)
        r_correction = roles.role("correction", warps=range(8, 12), regs=regs_correction)
        r_mma = roles.role("mma", warps=[12], regs=regs_other)
        r_epilogue = roles.role("epilogue", warps=[13], regs=regs_other)
        r_load = roles.role("load", warps=[14], regs=regs_other)
        r_idle = roles.role("idle", warps=[15], regs=regs_other)

        with r_idle:
            clc_producer_phase = txl.local_scalar("int32", init=1)
            # Warp 15 writes the response and reads it: two Tiles a round (records/cudnn_sm100_bsa_forward_blk128/plan.md).
            rnd = txl.local_scalar("int32", init=0)
            with txl.while_(work_valid != 0):
                with mk.task("clc_request", rnd):
                    mk.take(clc_empty_link, 0, at=(0, clc_producer_phase), owns=W(clc_response[:]))
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        txl.ptx[
                            "clusterlaunchcontrol.try_cancel.async.shared::cta"
                            ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                        ](txl.address_of(clc_response[0]), txl.address_of(clc_full.buf[0]))
                        # Port: the source arms clc_full before its try_cancel (records/cudnn_sm100_bsa_forward_blk128/plan.md).
                        mk.give(clc_full_link, 0, at=(0,), completion="target", tx=16, owns=W(clc_response[:]))
                    txl.assign(clc_producer_phase, clc_producer_phase ^ 1)
                with mk.task("clc_read", rnd):
                    advance_work()
                txl.assign(rnd, rnd + 1)
            with mk.task("clc_request", rnd):
                mk.take(clc_empty_link, 0, at=(0, clc_producer_phase), owns=W(clc_response[:]))

        with r_load:
            q_producer_phase = txl.local_scalar("int32", init=1)
            kv_stage = txl.local_scalar("int32", init=0)
            kv_phase = txl.local_scalar("int32", init=1)

            def load_kv(kind, logical, do_advance=True):
                tma_leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
                mk.take(kv_empty_link, kv_stage, at=(kv_stage, kv_phase), owns=kv_slot(kv_stage))
                count_index = (batch_idx * scheduled_heads + head) * q_blocks + q_block
                logical_index = txl.min(logical, txl.max(raw_count - 1, 0)) if has_nums else logical
                sid = txl.local_scalar("int32", init=0)
                txl.ptx["ld.global.b32"](
                    sid,
                    block_index.ptr_to([count_index * max_blocks + logical_index]),
                    pred=tma_leader,
                )
                # The sparse block's 128 keys or values the stage loads.
                kv_head = head if pack else head // ratio
                mk.take(launcher, 4 * work_id() + 3, owns=R((k_map if kind == 0 else v_map, (0, d),
                                                             (sid * 128, sid * 128 + 128), (kv_head, kv_head + 1),
                                                             (batch_idx, batch_idx + 1))))
                with txl.unroll(num_bands) as band:
                    destination = kv_stage * 128 * d + band * 128 * band_width
                    descriptor = txl.address_of(k_map) if kind == 0 else txl.address_of(v_map)
                    txl.ptx[_TMA_G2S_4D](
                        kv_smem.ptr_to([destination]),
                        descriptor,
                        txl.cast(band * band_width, "int32"),
                        sid * 128,
                        head if pack else head // ratio,
                        batch_idx,
                        txl.cuda.cvta_generic_to_shared(kv_full.ptr_to([kv_stage])),
                        _TMA_CACHE,
                        pred=tma_leader,
                    )
                # Port: the source arms kv_full before its copies (records/cudnn_sm100_bsa_forward_blk128/plan.md).
                mk.give(kv_full_link, kv_stage, at=(kv_stage,), completion="target", tx=128 * d * 2,
                        pred=tma_leader, owns=kv_slot(kv_stage))
                if do_advance:
                    advance_ring(kv_stage, kv_phase)

            with txl.while_(work_valid != 0):
                load_task = mk.task("load", work_id())
                load_task.__enter__()
                mk.take(launcher, 4 * work_id() + 2, owns=(query_box(),) + metadata())
                load_tile_metadata()
                with txl.if_(has_work), txl.then_():
                    load_kv(0, block_iter_count - 1, False)
                    mk.take(q_empty_link, 0, at=(0, q_producer_phase), owns=q_slot())
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        with txl.unroll(num_bands) as band:
                            if pack:
                                txl.ptx[_TMA_G2S_5D](
                                    q_smem.ptr_to([band * 128 * band_width]),
                                    txl.address_of(q_map),
                                    txl.cast(band * band_width, "int32"),
                                    txl.int32(0),
                                    (q_block * 128) // ratio,
                                    head,
                                    batch_idx,
                                    txl.cuda.cvta_generic_to_shared(q_full.ptr_to([0])),
                                    _TMA_CACHE,
                                )
                            else:
                                txl.ptx[_TMA_G2S_4D](
                                    q_smem.ptr_to([band * 128 * band_width]),
                                    txl.address_of(q_map),
                                    txl.cast(band * band_width, "int32"),
                                    q_block * 128,
                                    head,
                                    batch_idx,
                                    txl.cuda.cvta_generic_to_shared(q_full.ptr_to([0])),
                                    _TMA_CACHE,
                                )
                        # Port: the source arms q_full before its copies (records/cudnn_sm100_bsa_forward_blk128/plan.md).
                        mk.give(q_full_link, 0, at=(0,), completion="target", tx=128 * d * 2, owns=q_slot())
                    advance_ring(kv_stage, kv_phase)
                    txl.assign(q_producer_phase, q_producer_phase ^ 1)
                    load_kv(0, block_iter_count - 2)
                    i = txl.local_scalar("int32", init=0)
                    with txl.while_(i < block_iter_count - 2):
                        load_kv(1, block_iter_count - 1 - i)
                        load_kv(0, block_iter_count - 3 - i)
                        txl.assign(i, i + 1)
                    load_kv(1, 1)
                    load_kv(1, 0)
                advance_work()
                load_task.__exit__(None, None, None)
            drain = mk.task("load_drain", cta_index)
            drain.__enter__()
            tail_stage = txl.local_scalar("int32", init=kv_stage)
            tail_phase = txl.local_scalar("int32", init=kv_phase)
            with txl.unroll(kv_stages) as _tail:
                mk.take(kv_empty_link, tail_stage, at=(tail_stage, tail_phase), owns=kv_slot(tail_stage))
                advance_ring(tail_stage, tail_phase)
            mk.take(q_empty_link, 0, at=(0, q_producer_phase), owns=q_slot())
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                mk.give(q_full_link, 0, at=(0,), completion="target", tx=128 * d * 2, owns=())
            drain.__exit__(None, None, None)

        with r_mma:
            # TMEM is allocated, published and deallocated outside the roles' Tasks (records/cudnn_sm100_bsa_forward_blk128/plan.md).
            txl.ptx[_TMEM_ALLOC](txl.address_of(tmem_mailbox[0]), txl.uint32(_TMEM_COLS))
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            mma = mk.task("mma", cta_index)
            mma.__enter__()
            mk.take(launcher, -1 - 8 * cta_index - 1, owns=s_cols(0) + s_cols(1) + (R(block_nums[:]),))
            q_desc = txl.SmemDescriptor()
            q_desc.init(
                q_smem.ptr_to([0]), ldo=1 if d == 96 else 1024, sdo=band_width, swizzle=smem_swizzle
            )
            q_desc.make_lo_uniform()
            q_consumer_phase = txl.local_scalar("int32", init=0)
            kv_stage = txl.local_scalar("int32", init=0)
            kv_phase = txl.local_scalar("int32", init=0)
            spo_phase0 = txl.local_scalar("int32", init=0)
            spo_phase1 = txl.local_scalar("int32", init=0)
            acc0 = txl.local_scalar("int32", init=0)
            acc1 = txl.local_scalar("int32", init=0)

            def descriptor_offset(k16):
                per_band = band_width // 16
                return (k16 % per_band) * 2 + (k16 // per_band) * (128 * band_width * 2 // 16)

            def issue_qk(score_stage, k_stage):
                k_desc = txl.SmemDescriptor()
                k_desc.init(
                    kv_smem.ptr_to([k_stage * 128 * d]),
                    ldo=1 if d == 96 else 1024,
                    sdo=band_width,
                    swizzle=smem_swizzle,
                )
                k_desc.make_lo_uniform()
                for k16 in range(d // 16):
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        txl.ptx[_MMA_F16](
                            txl.cast(tmem_base + score_stage * 128, "uint32"),
                            q_desc.add_16B_offset(descriptor_offset(k16)),
                            k_desc.add_16B_offset(descriptor_offset(k16)),
                            txl.uint32(qk_idesc),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.cast(k16 != 0, "bool"),
                        )

            def issue_pv(score_stage, v_stage, accumulate, phase):
                v_desc = txl.SmemDescriptor()
                v_desc.init(
                    kv_smem.ptr_to([v_stage * 128 * d]),
                    ldo=512 if d == 96 else 1024,
                    sdo=band_width,
                    swizzle=smem_swizzle,
                )
                v_desc.make_lo_uniform()
                for k16 in range(8):
                    if k16 == 6:
                        mk.take(p_last_link, score_stage, at=(score_stage, phase), owns=score_rest(score_stage))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        txl.ptx[_MMA_F16](
                            txl.cast(tmem_base + 256 + score_stage * d, "uint32"),
                            txl.cast(tmem_base + 64 + score_stage * 128 + k16 * 8, "uint32"),
                            v_desc.add_16B_offset(k16 * 2 * band_width),
                            txl.uint32(pv_idesc),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.cast(accumulate != 0 if k16 == 0 else True, "bool"),
                        )

            with txl.while_(work_valid != 0):
                load_tile_metadata()
                txl.assign(acc0, 0)
                txl.assign(acc1, 0)
                with txl.if_(has_work), txl.then_():
                    mk.take(q_full_link, 0, at=(0, q_consumer_phase), owns=q_slot())
                    txl.assign(q_consumer_phase, q_consumer_phase ^ 1)
                    for score_stage in range(2):
                        mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=kv_slot(kv_stage))
                        issue_qk(score_stage, kv_stage)
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(score_full_link, score_stage, at=(score_stage,), completion="tcgen05",
                                    owns=s_cols(score_stage))
                            mk.give(kv_empty_link, kv_stage, at=(kv_stage,), completion="tcgen05",
                                    owns=kv_slot(kv_stage))
                        advance_ring(kv_stage, kv_phase)

                    pair_count = (block_iter_count - 2) // 2
                    pair = txl.local_scalar("int32", init=0)
                    with txl.while_(pair < pair_count):
                        for score_stage in range(2):
                            phase = txl.if_then_else(score_stage == 0, spo_phase0, spo_phase1)
                            mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=kv_slot(kv_stage))
                            v_release_stage = txl.local_scalar("int32", init=kv_stage)
                            advance_ring(kv_stage, kv_phase)
                            mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=kv_slot(kv_stage))
                            mk.take(p_first_link, score_stage, at=(score_stage, phase),
                                    owns=p_head(score_stage) + output(score_stage))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            issue_pv(
                                score_stage,
                                v_release_stage,
                                txl.if_then_else(score_stage == 0, acc0, acc1),
                                phase,
                            )
                            issue_qk(score_stage, kv_stage)
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                # The commit also covers the PV before it: O travels with S (records/cudnn_sm100_bsa_forward_blk128/plan.md).
                                mk.give(score_full_link, score_stage, at=(score_stage,), completion="tcgen05",
                                        owns=s_cols(score_stage) + output(score_stage))
                            if score_stage == 0:
                                txl.assign(spo_phase0, spo_phase0 ^ 1)
                                txl.assign(acc0, 1)
                            else:
                                txl.assign(spo_phase1, spo_phase1 ^ 1)
                                txl.assign(acc1, 1)
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                mk.give(kv_empty_link, v_release_stage, at=(v_release_stage,),
                                        completion="tcgen05", owns=kv_slot(v_release_stage))
                                mk.give(kv_empty_link, kv_stage, at=(kv_stage,), completion="tcgen05",
                                        owns=kv_slot(kv_stage))
                            advance_ring(kv_stage, kv_phase)
                        txl.assign(pair, pair + 1)
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        mk.give(q_empty_link, 0, at=(0,), completion="tcgen05", owns=q_slot())

                    for score_stage in range(2):
                        phase = txl.if_then_else(score_stage == 0, spo_phase0, spo_phase1)
                        mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=kv_slot(kv_stage))
                        mk.take(p_first_link, score_stage, at=(score_stage, phase),
                                owns=p_head(score_stage) + output(score_stage))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        issue_pv(
                            score_stage,
                            kv_stage,
                            txl.if_then_else(score_stage == 0, acc0, acc1),
                            phase,
                        )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(oacc_full_link, score_stage, at=(score_stage,), completion="tcgen05",
                                    owns=output(score_stage))
                            mk.give(kv_empty_link, kv_stage, at=(kv_stage,), completion="tcgen05",
                                    owns=kv_slot(kv_stage))
                        advance_ring(kv_stage, kv_phase)
                    txl.assign(spo_phase0, spo_phase0 ^ 1)
                    txl.assign(spo_phase1, spo_phase1 ^ 1)
                advance_work()
            mma.__exit__(None, None, None)

            txl.ptx[_TMEM_RELINQUISH]()
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(allocated, tmem_mailbox.ptr_to([0]))
            txl.ptx[_TMEM_DEALLOC](allocated, txl.uint32(_TMEM_COLS))

        with r_epilogue:
            epilogue = mk.task("epilogue", cta_index)
            epilogue.__enter__()
            mk.take(launcher, -1 - 8 * cta_index - 2, owns=(R(block_nums[:]),))
            oepi_consumer_phase = txl.local_scalar("int32", init=0)
            with txl.while_(work_valid != 0):
                load_tile_metadata()
                mk.take(staged_link, 0, at=(0, oepi_consumer_phase), owns=W(o_smem[:]))
                t0, t1 = work_rows()
                if pack:
                    out_box = (o_map, (0, d), (0, ratio), (t0, t1), (head, head + 1), (batch_idx, batch_idx + 1))
                else:
                    out_box = (o_map, (0, d), (t0, t1), (head, head + 1), (batch_idx, batch_idx + 1))
                mk.take(launcher, 4 * work_id(), owns=W(out_box))
                with txl.unroll(num_bands) as band:
                    if pack:
                        txl.ptx[_TMA_S2G_5D](
                            txl.address_of(o_map),
                            txl.cast(band * band_width, "int32"),
                            txl.int32(0),
                            (q_block * 128) // ratio,
                            head,
                            batch_idx,
                            o_smem.ptr_to([band * 128 * band_width]),
                            _TMA_CACHE,
                            pred=txl.cast(lane == 0, "bool"),
                        )
                    else:
                        txl.ptx[_TMA_S2G_4D](
                            txl.address_of(o_map),
                            txl.cast(band * band_width, "int32"),
                            q_block * 128,
                            head,
                            batch_idx,
                            o_smem.ptr_to([band * 128 * band_width]),
                            _TMA_CACHE,
                            pred=txl.cast(lane == 0, "bool"),
                        )
                txl.ptx.cp.async_.bulk.commit_group()
                txl.ptx.cp.async_.bulk.wait_group.read(0)
                mk.give(staged_free_link, 0, at=(0,), owns=W(o_smem[:]))
                txl.assign(oepi_consumer_phase, oepi_consumer_phase ^ 1)
                advance_work()
            epilogue.__exit__(None, None, None)

        with r_softmax:
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            score_stage = txl.if_then_else(warp < 4, 0, 1)
            softmax = mk.task("softmax", (cta_index, score_stage))
            softmax.__enter__()
            mk.take(launcher, -1 - 8 * cta_index - 3, owns=metadata())
            local_warp = warp & 3
            tid128 = tid & 127
            row_hi = txl.shift_left(txl.cast(local_warp * 32, "uint32"), txl.uint32(16))
            score_phase = txl.local_scalar("int32", init=0)
            stats_producer_phase = txl.local_scalar("int32", init=1)
            row_max = txl.local_scalar("float32", init=txl.float32(_NEG_INF))
            row_sum = txl.local_scalar("float32", init=txl.float32(0.0))
            with txl.while_(work_valid != 0):
                load_tile_metadata()
                txl.assign(row_max, txl.float32(_NEG_INF))
                txl.assign(row_sum, txl.float32(0.0))
                mk.take(stats_free_link, score_stage, at=(score_stage, stats_producer_phase),
                        owns=stats_cells(score_stage, local_warp))
                txl.assign(stats_producer_phase, stats_producer_phase ^ 1)
                with txl.if_(has_work), txl.then_():
                    work_groups = block_iter_count // 2

                    def consume_score(logical, first):
                        # The score commit carries O once a PV preceded it (records/cudnn_sm100_bsa_forward_blk128/plan.md).
                        carried = () if first else output(score_stage, local_warp)
                        mk.take(score_full_link, score_stage, at=(score_stage, score_phase),
                                owns=s_cols(score_stage, local_warp) + carried)
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        score = txl.alloc_local((128,), "float32")
                        with txl.unroll(4) as chunk:
                            regs = txl.alloc_local((32,), "float32")
                            _tmem_load32(regs, tmem_base + score_stage * 128 + chunk * 32 + row_hi)
                            with txl.unroll(32) as j:
                                txl.assign(score[chunk * 32 + j], regs[j])

                        if first and (has_sizes or has_nums):
                            block_size = txl.local_scalar("int32")
                            if has_sizes:
                                txl.assign(
                                    block_size,
                                    txl.if_then_else(
                                        (logical < raw_count) if has_nums else txl.bool(True),
                                        _load_i32(block_sizes, sparse_id(logical)),
                                        0,
                                    ),
                                )
                            else:
                                txl.assign(
                                    block_size, txl.if_then_else(logical < raw_count, 128, 0)
                                )
                            _apply_mask128(score, block_size)
                        elif has_sizes:
                            _apply_mask128(score, _load_i32(block_sizes, sparse_id(logical)))

                        old_scale = txl.local_scalar("float32", init=txl.float32(0.0))
                        new_max = txl.local_scalar("float32")
                        max_safe = txl.local_scalar("float32")
                        if first:
                            tile_max = _reduce_max_128(score)
                            txl.assign(new_max, tile_max)
                            txl.assign(
                                max_safe,
                                txl.if_then_else(tile_max != txl.float32(_NEG_INF), tile_max, 0.0),
                            )
                        else:
                            tile_max = _reduce_max_128(score, row_max)
                            txl.assign(new_max, tile_max)
                            txl.assign(
                                max_safe,
                                txl.if_then_else(new_max != txl.float32(_NEG_INF), new_max, 0.0),
                            )
                            delta = txl.local_scalar("float32")
                            txl.ptx.sub.f32(delta, row_max, max_safe)
                            delta_scaled = txl.local_scalar("float32")
                            txl.ptx.mul.f32(delta_scaled, delta, softmax_scale_log2)
                            txl.assign(old_scale, _exp2(delta_scaled))
                            with txl.if_(delta_scaled >= txl.float32(-8.0)), txl.then_():
                                txl.assign(new_max, row_max)
                                txl.assign(max_safe, row_max)
                                txl.assign(old_scale, txl.float32(1.0))
                            _st_shared_f32(stats_smem, score_stage * 128 + tid128, old_scale)
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(stats_link, score_stage * 4 + local_warp, at=(3 + score_stage * 4 + local_warp,),
                                owns=stats_cells(score_stage, local_warp) + carried)

                        negative_max = txl.local_scalar("float32")
                        txl.ptx.mul.f32(negative_max, max_safe, -softmax_scale_log2)
                        with txl.unroll(64 if d == 64 else 48) as pair:
                            base = pair * 2
                            _packed(
                                "fma.rn.f32x2",
                                score,
                                base,
                                score[base],
                                score[base + 1],
                                softmax_scale_log2,
                                softmax_scale_log2,
                                negative_max,
                                negative_max,
                            )

                        for fragment in range(4):
                            for pair in range(16):
                                base = fragment * 32 + pair * 2
                                if (pair * 2) % 10 >= 6 and fragment < 3:
                                    _ex2_emulation_2(score, base)
                                else:
                                    txl.assign(score[base], _exp2(score[base]))
                                    txl.assign(score[base + 1], _exp2(score[base + 1]))
                            packed_p = txl.alloc_local((16,), "uint32")
                            with txl.unroll(16) as pair:
                                base = fragment * 32 + pair * 2
                                if dtype == "bfloat16":
                                    txl.ptx.cvt.rn.bf16x2.f32(
                                        packed_p[pair], score[base + 1], score[base]
                                    )
                                else:
                                    txl.ptx.cvt.rn.f16x2.f32(
                                        packed_p[pair], score[base + 1], score[base]
                                    )
                            _tmem_store16(
                                packed_p,
                                tmem_base + 64 + score_stage * 128 + fragment * 16 + row_hi,
                            )
                            if fragment == 2:
                                txl.ptx.tcgen05.wait__st.sync.aligned()
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(p_first_link, score_stage, at=(score_stage,),
                                        owns=p_head(score_stage, local_warp))
                                if d != 64:
                                    # Port: the source adds the sign bit of this arrive's state (a zero) to the
                                    # maximum; a link's arrive returns no state (records/cudnn_sm100_bsa_forward_blk128/plan.md).
                                    last_negative_max = txl.local_scalar("float32", init=negative_max)
                                    with txl.unroll(16) as pair:
                                        base = 96 + pair * 2
                                        _packed(
                                            "fma.rn.f32x2",
                                            score,
                                            base,
                                            score[base],
                                            score[base + 1],
                                            softmax_scale_log2,
                                            softmax_scale_log2,
                                            last_negative_max,
                                            last_negative_max,
                                        )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        txl.cuda.warp_sync()
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(p_last_link, score_stage, at=(score_stage,),
                                    owns=score_rest(score_stage, local_warp))

                        mk.take(stats_free_link, score_stage, at=(score_stage, stats_producer_phase),
                                owns=stats_cells(score_stage, local_warp))
                        txl.assign(row_sum, _packed_sum_128(score, row_sum, old_scale, first))
                        txl.assign(row_max, new_max)
                        txl.assign(stats_producer_phase, stats_producer_phase ^ 1)
                        txl.assign(score_phase, score_phase ^ 1)

                    consume_score(block_iter_count - 1 - score_stage, True)
                    iteration = txl.local_scalar("int32", init=1)
                    with txl.while_(iteration < work_groups):
                        consume_score(block_iter_count - 1 - (iteration * 2 + score_stage), False)
                        txl.assign(iteration, iteration + 1)

                    _st_shared_f32(stats_smem, score_stage * 128 + tid128, row_sum)
                    _st_shared_f32(stats_smem, 256 + score_stage * 128 + tid128, row_max)
                    mk.give(stats_link, score_stage * 4 + local_warp, at=(3 + score_stage * 4 + local_warp,),
                            owns=stats_cells(score_stage, local_warp))
                with txl.if_(has_work == txl.bool(False)), txl.then_():
                    mk.give(stats_link, score_stage * 4 + local_warp, at=(3 + score_stage * 4 + local_warp,),
                            owns=stats_cells(score_stage, local_warp))
                advance_work()
            mk.take(stats_free_link, score_stage, at=(score_stage, stats_producer_phase),
                    owns=stats_cells(score_stage, local_warp))
            softmax.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))

        with r_correction:
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            corr_warp = warp - 8
            correction = mk.task("correction", cta_index)
            correction.__enter__()
            # The accumulators, which the first spo_empty arrivals give the MMA (records/cudnn_sm100_bsa_forward_blk128/plan.md).
            mk.take(launcher, -1 - 8 * cta_index - 4, owns=output(0, corr_warp) + output(1, corr_warp)
                    + (R(block_nums[:]),))
            tid128 = tid & 127
            row_hi = txl.shift_left(txl.cast(corr_warp * 32, "uint32"), txl.uint32(16))
            oacc_consumer_phase = txl.local_scalar("int32", init=0)
            oepi_producer_phase = txl.local_scalar("int32", init=1)
            mk.give(p_first_link, 0, at=(0,), owns=output(0, corr_warp))
            mk.give(p_first_link, 1, at=(1,), owns=output(1, corr_warp))

            def rescale_o(score_stage, scale):
                with txl.unroll(d // 16) as chunk:
                    values = txl.alloc_local((16,), "float32")
                    _tmem_load16(values, tmem_base + 256 + score_stage * d + chunk * 16 + row_hi)
                    with txl.unroll(8) as pair:
                        base = pair * 2
                        _packed(
                            "mul.rn.f32x2",
                            values,
                            base,
                            values[base],
                            values[base + 1],
                            scale,
                            scale,
                        )
                    _tmem_store16(values, tmem_base + 256 + score_stage * d + chunk * 16 + row_hi)
                txl.ptx.tcgen05.wait__st.sync.aligned()

            def output_addresses(chunk):
                chunks_per_band = band_width // 16
                band = chunk // chunks_per_band
                local_chunk = chunk - band * chunks_per_band
                raw_byte = offsets["so"] + band * 128 * band_width * 2 + tid128 * band_width * 2
                xor_mask = 48 if band_width == 32 else 112
                first_byte = txl.bitwise_xor(
                    raw_byte, txl.bitwise_and(txl.shift_right(raw_byte, txl.uint32(3)), xor_mask)
                )
                if band_width == 32:
                    sign16 = txl.if_then_else(txl.bitwise_and(tid128, 2) == 0, 16, -16)
                    sign32 = txl.if_then_else(txl.bitwise_and(tid128, 4) == 0, 32, -32)
                    if local_chunk == 1:
                        first_byte = first_byte + sign32
                else:
                    sign16 = txl.if_then_else(txl.bitwise_and(tid128, 1) == 0, 16, -16)
                    sign32 = txl.if_then_else(txl.bitwise_and(tid128, 2) == 0, 32, -32)
                    sign64 = txl.if_then_else(txl.bitwise_and(tid128, 4) == 0, 64, -64)
                    if local_chunk & 1:
                        first_byte = first_byte + sign32
                    if local_chunk & 2:
                        first_byte = first_byte + sign64
                return first_byte, first_byte + sign16

            def store_combined(scale0, scale1):
                for chunk in range(d // 16):
                    values0 = txl.alloc_local((16,), "float32")
                    values1 = txl.alloc_local((16,), "float32")
                    combined = txl.alloc_local((16,), "float32")
                    _tmem_load16(values0, tmem_base + 256 + chunk * 16 + row_hi)
                    _tmem_load16(values1, tmem_base + 256 + d + chunk * 16 + row_hi)
                    with txl.unroll(8) as pair:
                        base = pair * 2
                        scaled0 = txl.alloc_local((2,), "float32")
                        scaled1 = txl.alloc_local((2,), "float32")
                        _packed(
                            "mul.rn.f32x2",
                            scaled0,
                            0,
                            values0[base],
                            values0[base + 1],
                            scale0,
                            scale0,
                        )
                        _packed(
                            "mul.rn.f32x2",
                            scaled1,
                            0,
                            values1[base],
                            values1[base + 1],
                            scale1,
                            scale1,
                        )
                        _packed(
                            "add.rn.f32x2",
                            combined,
                            base,
                            scaled0[0],
                            scaled0[1],
                            scaled1[0],
                            scaled1[1],
                        )
                    words = txl.alloc_local((8,), "uint32")
                    with txl.unroll(8) as pair:
                        if dtype == "bfloat16":
                            txl.ptx.cvt.rn.bf16x2.f32(
                                words[pair], combined[pair * 2 + 1], combined[pair * 2]
                            )
                        else:
                            txl.ptx.cvt.rn.f16x2.f32(
                                words[pair], combined[pair * 2 + 1], combined[pair * 2]
                            )
                    first_byte, second_byte = output_addresses(chunk)
                    txl.ptx.st.shared.v4.u32(
                        arena.ptr_to([first_byte]), words[0], words[1], words[2], words[3]
                    )
                    txl.ptx.st.shared.v4.u32(
                        arena.ptr_to([second_byte]), words[4], words[5], words[6], words[7]
                    )

            def store_zero():
                for chunk in range(d // 16):
                    first_byte, second_byte = output_addresses(chunk)
                    txl.ptx.st.shared.v4.u32(
                        arena.ptr_to([first_byte]),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                    )
                    txl.ptx.st.shared.v4.u32(
                        arena.ptr_to([second_byte]),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                    )

            with txl.while_(work_valid != 0):
                load_tile_metadata()
                total_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                safe_max = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.if_(has_work):
                    with txl.then_():
                        mk.take(stats_link, 0 * 4 + corr_warp, at=(3 + 0 * 4 + corr_warp,), owns=stats_cells(0, corr_warp))
                        mk.give(stats_free_link, 0, at=(0,), owns=stats_cells(0, corr_warp))
                        mk.take(stats_link, 1 * 4 + corr_warp, at=(3 + 1 * 4 + corr_warp,), owns=stats_cells(1, corr_warp))
                        pair_count = (block_iter_count - 2) // 2
                        pair = txl.local_scalar("int32", init=0)
                        with txl.while_(pair < pair_count):
                            for score_stage in range(2):
                                # O comes with the statistics from the second score on (records/cudnn_sm100_bsa_forward_blk128/plan.md).
                                mk.take(stats_link, score_stage * 4 + corr_warp, at=(3 + score_stage * 4 + corr_warp,),
                                        owns=stats_cells(score_stage, corr_warp) + output(score_stage, corr_warp))
                                scale = _ld_shared_f32(stats_smem, score_stage * 128 + tid128)
                                ballot = txl.local_scalar("uint32")
                                txl.ptx.vote_sync.ballot.b32(
                                    ballot,
                                    txl.ptx.pred(scale < txl.float32(1.0)),
                                    txl.uint32(0xFFFFFFFF),
                                )
                                with txl.if_(ballot != 0), txl.then_():
                                    txl.ptx.tcgen05.fence__after_thread_sync()
                                    rescale_o(score_stage, scale)
                                    txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(p_first_link, score_stage, at=(score_stage,), owns=output(score_stage, corr_warp))
                                mk.give(stats_free_link, 1 - score_stage, at=(1 - score_stage,),
                                        owns=stats_cells(1 - score_stage, corr_warp))
                            txl.assign(pair, pair + 1)
                        mk.give(stats_free_link, 1, at=(1,), owns=stats_cells(1, corr_warp))

                        sum0 = txl.local_scalar("float32")
                        sum1 = txl.local_scalar("float32")
                        maximum0 = txl.local_scalar("float32")
                        maximum1 = txl.local_scalar("float32")
                        for score_stage in range(2):
                            mk.take(stats_link, score_stage * 4 + corr_warp, at=(3 + score_stage * 4 + corr_warp,),
                                    owns=stats_cells(score_stage, corr_warp))
                            if score_stage == 0:
                                txl.assign(sum0, _ld_shared_f32(stats_smem, tid128))
                                txl.assign(maximum0, _ld_shared_f32(stats_smem, 256 + tid128))
                            else:
                                txl.assign(sum1, _ld_shared_f32(stats_smem, 128 + tid128))
                                txl.assign(maximum1, _ld_shared_f32(stats_smem, 384 + tid128))
                            mk.give(stats_free_link, score_stage, at=(score_stage,),
                                    owns=stats_cells(score_stage, corr_warp))
                        valid0 = (sum0 != txl.float32(0.0)) & (sum0 == sum0)
                        valid1 = (sum1 != txl.float32(0.0)) & (sum1 == sum1)
                        rm0 = txl.if_then_else(valid0, maximum0, txl.float32(_NEG_INF))
                        rm1 = txl.if_then_else(valid1, maximum1, txl.float32(_NEG_INF))
                        maximum = txl.local_scalar("float32")
                        txl.ptx.max.f32(maximum, rm0, rm1)
                        txl.assign(
                            safe_max,
                            txl.if_then_else(maximum != txl.float32(_NEG_INF), maximum, 0.0),
                        )
                        scale0 = txl.local_scalar("float32")
                        scale1 = txl.local_scalar("float32")
                        txl.assign(
                            scale0,
                            txl.if_then_else(
                                valid0, _exp2((rm0 - safe_max) * softmax_scale_log2), 0.0
                            ),
                        )
                        txl.assign(
                            scale1,
                            txl.if_then_else(
                                valid1, _exp2((rm1 - safe_max) * softmax_scale_log2), 0.0
                            ),
                        )
                        txl.assign(total_sum, sum0 * scale0 + sum1 * scale1)
                        valid_total = (total_sum != txl.float32(0.0)) & (total_sum == total_sum)
                        inv_sum = _rcp(txl.if_then_else(valid_total, total_sum, 1.0))
                        final_scale0 = scale0 * inv_sum
                        final_scale1 = scale1 * inv_sum
                        mk.take(oacc_full_link, 0, at=(0, oacc_consumer_phase), owns=output(0, corr_warp))
                        mk.take(oacc_full_link, 1, at=(1, oacc_consumer_phase), owns=output(1, corr_warp))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mk.take(staged_free_link, 0, at=(0, oepi_producer_phase), owns=W(o_smem[:]))
                        store_combined(final_scale0, final_scale1)
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(p_first_link, 0, at=(0,), owns=output(0, corr_warp))
                        mk.give(p_first_link, 1, at=(1,), owns=output(1, corr_warp))
                        txl.assign(oacc_consumer_phase, oacc_consumer_phase ^ 1)
                    with txl.else_():
                        mk.take(stats_link, 0 * 4 + corr_warp, at=(3 + 0 * 4 + corr_warp,), owns=stats_cells(0, corr_warp))
                        mk.give(stats_free_link, 0, at=(0,), owns=stats_cells(0, corr_warp))
                        mk.take(stats_link, 1 * 4 + corr_warp, at=(3 + 1 * 4 + corr_warp,), owns=stats_cells(1, corr_warp))
                        mk.give(stats_free_link, 1, at=(1,), owns=stats_cells(1, corr_warp))
                        mk.take(staged_free_link, 0, at=(0, oepi_producer_phase), owns=W(o_smem[:]))
                        store_zero()
                        txl.ptx.fence.proxy.async_.shared__cta()

                mk.give(staged_link, 0, at=(0,), owns=W(o_smem[:]))
                txl.assign(oepi_producer_phase, oepi_producer_phase ^ 1)
                if return_lse:
                    t0, t1 = work_rows()
                    mk.take(launcher, 4 * work_id() + 1, owns=W(lse.view(batch, hq, seqlen_q)[
                        batch_idx, head * rows_per_head : (head + 1) * rows_per_head, t0:t1]))
                    packed_row = q_block * 128 + tid128
                    if pack:
                        token = packed_row // ratio
                        local_head = packed_row - token * ratio
                        q_head = head * ratio + local_head
                    else:
                        token = packed_row
                        q_head = head
                    with txl.if_(token < seqlen_q), txl.then_():
                        lse_value = txl.local_scalar("float32", init=txl.float32(_NEG_INF))
                        with txl.if_(total_sum > txl.float32(0.0)), txl.then_():
                            txl.assign(
                                lse_value,
                                (safe_max * softmax_scale_log2 + _log2(total_sum))
                                * txl.float32(_LN2),
                            )
                        lse_index = (batch_idx * hq + q_head) * seqlen_q + token
                        txl.ptx.st.global_.f32(lse.ptr_to([lse_index]), lse_value)
                advance_work()
            mk.take(staged_free_link, 0, at=(0, oepi_producer_phase), owns=W(o_smem[:]))
            correction.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))

    def kernel(
        q,
        k,
        v,
        out,
        lse,
        block_index,
        block_sizes,
        block_nums,
        block_sparse_num,
        softmax_scale_log2,
    ):
        host = prepare_host(
            {
                "q": q,
                "k": k,
                "v": v,
                "out": out,
                "lse": lse,
                "block_index": block_index,
                "block_sizes": block_sizes,
                "block_nums": block_nums,
                "block_sparse_num": block_sparse_num,
                "softmax_scale_log2": softmax_scale_log2,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                block=_WARPS * 32, grid=(q_blocks, scheduled_heads, batch), cluster=1
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1, required_block_size=True),
            backend_config=backend_config,
        )

        kernel_body(
            q,
            k,
            v,
            out,
            lse,
            block_index,
            block_sizes,
            block_nums,
            block_sparse_num,
            softmax_scale_log2,
            host,
        )

    kernel.__annotations__ = {
        "q": txl.Tensor((batch * hq * seqlen_q * d,), elem_dtype),
        "k": txl.Tensor((batch * hkv * seqlen_kv * d,), elem_dtype),
        "v": txl.Tensor((batch * hkv * seqlen_kv * d,), elem_dtype),
        "out": txl.Tensor((batch * hq * seqlen_q * d,), elem_dtype),
        "lse": txl.Tensor((batch * hq * seqlen_q,), "float32"),
        "block_index": txl.Tensor((batch * scheduled_heads * q_blocks * max_blocks,), "int32"),
        "block_sizes": txl.Tensor((physical_blocks,), "int32"),
        "block_nums": txl.Tensor((batch * scheduled_heads * q_blocks,), "int32"),
        "block_sparse_num": "int32",
        "softmax_scale_log2": "float32",
    }
    return txl.kernel()(kernel)


def get_kernel(*, backend_config=None, **config):
    return _make_kernel(**config, backend_config=backend_config).func
