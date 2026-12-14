# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""VSA multishape forward (blk128 and blk64 factories) decomposed into one Task per CTA; see records/vsa_multishape/plan.md."""

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_kernels.vsa.vsa_multishape import (
    D,
    EARLY_ISSUE,
    EARLY_TMEM_RELEASE,
    K_SLOT_OF_BLOCK,
    KV_STAGES,
    MMA_F16,
    MMA_WS_F16,
    NEG_INF,
    POLICY_EVICT_FIRST,
    POLICY_EVICT_LAST,
    PREFETCH_IDS,
    PV_IDESC,
    PV_WS_IDESC,
    QK_IDESC,
    QK_WS_IDESC,
    REGS_CORRECTION,
    REGS_OTHER,
    REGS_SOFTMAX,
    STAGE16,
    TILE_BYTES,
    TILE_KEYS,
    TILE_ROWS,
    TMA_G2S,
    TMA_PREFETCH_L2,
    TMA_S2G,
    TMEM_ALLOC,
    TMEM_COLS,
    TMEM_DEALLOC,
    TMEM_LD16,
    TMEM_LD32,
    TMEM_ST16,
    TMEM_RELINQUISH,
    WS_BLOCK16,
    WS_GROUP,
    WS_PIECE16,
    WS_PIECE_BYTES,
    WS_PIECES,
    WS_Q_BYTES,
    apply_column_mask,
    desc_at,
    emulate_pair,
    encode,
    ENTRY_ID_BITS,
    ENTRY_LEN_SHIFT,
    ENTRY_MASK_SHIFT,
    ex2_emulation_2,
    exp2,
    iket_end,
    iket_range,
    packed,
    packed_sum_128,
    rcp,
    reduce_max_128,
    tmem_load16,
    tmem_load32,
    tmem_load32_at,
    tmem_store16,
)

R, W = mk.permission.R, mk.permission.W


def make_attention_kernel_blk128(
    arch,
    static_grid=None,
    complete_pairs=False,
    sid_fifo=False,
    static_shape=None,
    *,
    backend_config=None,
):
    """``static_grid`` pins the blockIdx extent for the pre-GPU checkers; production uses
    the ``num_ctas`` parameter as the grid."""
    HALF = False

    def body(
        q_map,
        k_map,
        v_map,
        o_map,
        blocks,
        counts,
        num_tasks,
        tiles_per_head,
        topk,
        entry_stride,
        num_ctas,
        scale_log2,
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_ctas if static_grid is None else int(static_grid), block=512
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=resolve_backend_config(backend_config),
        )
        if static_shape is None:
            task_count = num_tasks
            tile_count = tiles_per_head
            list_topk = topk
            cta_stride = num_ctas
        else:
            task_count, tile_count, list_topk, cta_stride = (int(value) for value in static_shape)
        cta = txl.cta_id()
        warp = txl.warp_id()
        tid = txl.thread_id()
        lane = tid & 31

        with txl.if_(warp == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(q_map))
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))
            txl.ptx.prefetch.tensormap(txl.address_of(o_map))
        if PREFETCH_IDS and not HALF:
            with txl.if_((warp == 14) & (cta < task_count)), txl.then_():
                first_line = txl.local_scalar("int32", init=lane)
                with txl.while_(first_line * 32 < list_topk + 32):
                    txl.ptx.prefetch.global_.L2(blocks.ptr_to([cta * list_topk + first_line * 32]))
                    txl.assign(first_line, first_line + 32)

        smem = txl.smem_pool()
        q_smem = smem.alloc((TILE_ROWS, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        kv_smem = smem.alloc((KV_STAGES, TILE_KEYS, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        o_smem = smem.alloc((TILE_ROWS, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        stats_smem = smem.alloc((512,), "float32", align=16)
        tmem_mailbox = smem.alloc((1,), "uint32", align=8)
        pool = smem.pool
        pre_leader = tid == 14 * 32
        pre_leader_u = txl.local_scalar(
            "uint32", init=txl.if_then_else(tid == 14 * 32, txl.uint32(1), txl.uint32(0))
        )
        q_full = txl.TMABar(pool, 1, leader=pre_leader)
        q_empty = txl.TCGen05Bar(pool, 1, leader=pre_leader)
        kv_full = txl.TMABar(pool, KV_STAGES, leader=pre_leader)
        kv_empty = txl.TCGen05Bar(pool, KV_STAGES, leader=pre_leader)
        spo_full = txl.TCGen05Bar(pool, 2, leader=pre_leader)
        spo_empty = txl.MBarrier(pool, 2, leader=pre_leader)
        plast_full = txl.MBarrier(pool, 2, leader=pre_leader)
        s_consumed = txl.MBarrier(pool, 4, leader=pre_leader)
        pv_done = txl.TCGen05Bar(pool, 2, leader=pre_leader)
        oacc_full = txl.TCGen05Bar(pool, 2, leader=pre_leader)
        stats_empty = txl.MBarrier(pool, 2, leader=pre_leader)
        oepi_full = txl.MBarrier(pool, 1, leader=pre_leader)
        oepi_empty = txl.MBarrier(pool, 1, leader=pre_leader)

        q_full.init(1)
        q_empty.init(1)
        kv_full.init(1)
        kv_empty.init(1)
        spo_full.init(1)
        spo_empty.init(256)
        plast_full.init(4)
        s_consumed.init(128)
        pv_done.init(1)
        oacc_full.init(1)
        stats_empty.init(128)
        oepi_full.init(128)
        oepi_empty.init(1)
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        # The Q and K/V rings are links between the load warp's Task and the attention Task (records/vsa_multishape/plan.md).
        launcher = mk.link()
        q_full_link = mk.link(mk.contracts.Mbarrier, q_full)
        q_empty_link = mk.link(mk.contracts.Mbarrier, q_empty)
        kv_full_link = mk.link(mk.contracts.Mbarrier, kv_full)
        kv_empty_link = mk.link(mk.contracts.Mbarrier, kv_empty)
        for stage in range(KV_STAGES):
            mk.give(kv_empty_link, stage, at=(stage, 1), completion="init", owns=W(kv_smem[stage]))
        if not (EARLY_ISSUE and not HALF):
            mk.give(q_empty_link, 0, at=(0, 1), completion="init", owns=W(q_smem))
        # The roles' Tensor Memory and shared hand-offs (records/vsa_multishape/plan.md).
        score_full_link = mk.link(mk.contracts.Mbarrier, spo_full)
        p_first_link = mk.link(mk.contracts.Mbarrier, spo_empty)
        p_last_link = mk.link(mk.contracts.Mbarrier, plast_full)
        s_free_link = mk.link(mk.contracts.Mbarrier, s_consumed)
        pv_done_link = mk.link(mk.contracts.Mbarrier, pv_done)
        oacc_full_link = mk.link(mk.contracts.Mbarrier, oacc_full)
        stats_link = mk.link(mk.contracts.NamedBarrier, count=64)
        stats_free_link = mk.link(mk.contracts.Mbarrier, stats_empty)
        staged_link = mk.link(mk.contracts.Mbarrier, oepi_full)
        staged_free_link = mk.link(mk.contracts.Mbarrier, oepi_empty)

        def tm(first, width, quarter=None):
            """Tensor Memory columns [first, first + width) of every lane quarter, or of one warp's quarter."""
            if quarter is None:
                return (W((tmem_mailbox, 0, 128, first, first + width)),)
            return (W((tmem_mailbox, quarter * 32, quarter * 32 + 32, first, first + width)),)

        # S[s]: columns [128 s, 128 s + 128), its lower half L and upper half U; P of stream s lives in U of the
        # other stream (its first three fragments, then the last); O[s]: columns [256 + 128 s, 384 + 128 s).
        def s_lower(s_, quarter=None, when=True):
            return tm(s_ * 128, 64 if when is True else txl.if_then_else(when, 64, 0), quarter)

        def s_upper(s_, quarter=None, when=True):
            return tm(s_ * 128 + 64, 64 if when is True else txl.if_then_else(when, 64, 0), quarter)

        def p_head(s_, quarter=None):
            return tm((1 - s_) * 128 + 64, 48, quarter)

        def p_tail(s_, quarter=None):
            return tm((1 - s_) * 128 + 112, 16, quarter)

        def o_cols(s_, quarter=None):
            return tm(256 + s_ * 128, 128, quarter)

        def stats_cells(s_, quarter):
            return (W(stats_smem[s_ * 128 + quarter * 32 : s_ * 128 + quarter * 32 + 32]),
                    W(stats_smem[256 + s_ * 128 + quarter * 32 : 256 + s_ * 128 + quarter * 32 + 32]))

        for stage in range(2):
            mk.give(stats_free_link, stage, at=(stage, 1), completion="init",
                    owns=sum((stats_cells(stage, quarter) for quarter in range(4)), ()))
            mk.give(pv_done_link, stage, at=(stage, 1), completion="init", owns=())
        mk.give(staged_free_link, 0, at=(0, 1), completion="init", owns=(W(o_smem),))

        def role_id(k):
            """A role's launcher take (the CTA's own)."""
            return -1 - (2 + k) * num_ctas - cta

        def q_box(head, tile):
            return R((q_map, (0, 64), (tile * TILE_ROWS, tile * TILE_ROWS + TILE_ROWS), (head * 2, head * 2 + 2)))

        def load_takes():
            mk.take(launcher, -1 - num_ctas - cta, owns=(R(blocks[:]),) + ((W(q_smem),) if EARLY_ISSUE and not HALF else ()))
        if EARLY_ISSUE and not HALF:
            sid0_pre = txl.local_scalar("int32", init=0)
            with txl.if_(warp == 14), txl.then_():
                prologue = mk.task("load", cta)
                prologue.__enter__()
                load_takes()
                txl.cuda.warp_sync()
                with txl.if_(cta < task_count), txl.then_():
                    head_pre = cta // tile_count
                    tile_pre = cta - head_pre * tile_count
                    mk.take(launcher, 3 * cta, owns=q_box(head_pre, tile_pre))
                    for band in range(2):
                        txl.ptx[TMA_G2S](
                            q_smem.ptr_to(0, band * 64),
                            txl.address_of(q_map),
                            txl.int32(0),
                            tile_pre * TILE_ROWS,
                            head_pre * 2 + band,
                            txl.cuda.cvta_generic_to_shared(q_full.ptr_to([0])),
                            txl.uint64(POLICY_EVICT_FIRST),
                            pred=pre_leader_u,
                        )
                    # Port: the source arms q_full before its copies (records/vsa_multishape/plan.md).
                    mk.give(q_full_link, 0, at=(0,), completion="target", tx=TILE_BYTES, pred=pre_leader_u,
                            owns=W(q_smem))
                    txl.ptx.ld.global_.s32(sid0_pre, blocks.ptr_to([cta * list_topk]))
                prologue.__exit__(None, None, None)
        txl.cuda.cta_sync()

        roles = txl.specialize(chain_dispatch=True)
        r_softmax = roles.role("softmax", warps=range(0, 8), regs=REGS_SOFTMAX)
        r_correction = roles.role("correction", warps=range(8, 12), regs=REGS_CORRECTION)
        r_mma = roles.role("mma", warps=[12], regs=REGS_OTHER)
        r_epilogue = roles.role("epilogue", warps=[13], regs=REGS_OTHER)
        r_load = roles.role("load", warps=[14], regs=REGS_OTHER)
        r_idle = roles.role("idle", warps=[15], regs=REGS_OTHER)

        def exp2(value):
            out = txl.local_scalar("float32")
            txl.ptx.ex2.approx.ftz.f32(out, value)
            return out

        def rcp(value):
            out = txl.local_scalar("float32")
            txl.ptx.rcp.approx.ftz.f32(out, value)
            return out

        def packed(op, dst, base, a0, a1, b0, b1, c0=None, c1=None):
            lhs = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            result = txl.local_scalar("uint64")
            txl.ptx.mov.b64(lhs, a0, a1)
            txl.ptx.mov.b64(rhs, b0, b1)
            if c0 is None:
                txl.ptx[op](result, lhs, rhs)
            else:
                addend = txl.local_scalar("uint64")
                txl.ptx.mov.b64(addend, c0, c1)
                txl.ptx[op](result, lhs, rhs, addend)
            txl.ptx.mov.b64(dst[base], dst[base + 1], result)

        def reduce_max_128(values, initial=None):
            acc = txl.alloc_local((4,), "float32")
            if initial is None:
                txl.ptx.max.f32(acc[0], values[0], values[1])
            else:
                txl.ptx.max.f32(acc[0], initial, values[0], values[1])
            txl.ptx.max.f32(acc[1], values[2], values[3])
            txl.ptx.max.f32(acc[2], values[4], values[5])
            txl.ptx.max.f32(acc[3], values[6], values[7])
            for group in range(1, 16):
                base = group * 8
                txl.ptx.max.f32(acc[0], acc[0], values[base], values[base + 1])
                txl.ptx.max.f32(acc[1], acc[1], values[base + 2], values[base + 3])
                txl.ptx.max.f32(acc[2], acc[2], values[base + 4], values[base + 5])
                txl.ptx.max.f32(acc[3], acc[3], values[base + 6], values[base + 7])
            txl.ptx.max.f32(acc[0], acc[0], acc[1])
            txl.ptx.max.f32(acc[0], acc[0], acc[2], acc[3])
            return acc[0]

        def packed_sum_128(values, old_sum, old_scale, first):
            acc = txl.alloc_local((8,), "float32")
            for j in range(8):
                txl.assign(acc[j], values[j])
            if not first:
                scaled_old = txl.local_scalar("float32", init=old_sum * old_scale)
                packed("add.rn.f32x2", acc, 0, values[0], values[1], scaled_old, txl.float32(0.0))
            for group in range(1, 16):
                base = group * 8
                for pair in range(4):
                    packed(
                        "add.rn.f32x2",
                        acc,
                        pair * 2,
                        acc[pair * 2],
                        acc[pair * 2 + 1],
                        values[base + pair * 2],
                        values[base + pair * 2 + 1],
                    )
            for lo, hi in ((0, 2), (4, 6), (0, 4)):
                packed("add.rn.f32x2", acc, lo, acc[lo], acc[lo + 1], acc[hi], acc[hi + 1])
            return acc[0] + acc[1]

        def tmem_load32(dst, address):
            txl.ptx[TMEM_LD32](*(dst[i] for i in range(32)), txl.cast(address, "uint32"))

        def tmem_load16(dst, address):
            txl.ptx[TMEM_LD16](*(dst[i] for i in range(16)), txl.cast(address, "uint32"))

        def tmem_store16(src, address):
            txl.ptx[TMEM_ST16](txl.cast(address, "uint32"), *(src[i] for i in range(16)))

        def stats_arrive(stage, warp_in_group):
            txl.ptx.bar.arrive(txl.cast(3 + stage * 4 + warp_in_group, "uint32"), txl.uint32(64))

        def stats_sync(stage, warp_in_group):
            txl.ptx.bar.sync(txl.cast(3 + stage * 4 + warp_in_group, "uint32"), txl.uint32(64))

        def ld_stats(index):
            value = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(value, stats_smem.ptr_to([index]))
            return value

        def st_stats(index, value):
            txl.ptx.st.shared.f32(stats_smem.ptr_to([index]), value)

        def encode(view, major):
            desc, off16 = view.encode(major=major, mma_k=16)
            lo = txl.alloc_local((1,), "uint32")
            hi = txl.alloc_local((1,), "uint32")
            txl.assign(lo[0], txl.uniform(txl.cast(desc.value, "uint32")))
            txl.assign(hi[0], txl.cast(txl.shift_right(desc.value, txl.uint64(32)), "uint32"))
            return (lo, hi), off16

        def desc_at(desc, off16):
            lo, hi = desc
            low = (
                lo[0]
                if isinstance(off16, int) and off16 == 0
                else lo[0] + txl.cast(off16, "uint32")
            )
            packed_desc = txl.alloc_local((1,), "uint64")
            txl.assign(
                packed_desc[0],
                txl.bitwise_or(
                    txl.shift_left(txl.cast(hi[0], "uint64"), txl.uint64(32)),
                    txl.cast(low, "uint64"),
                ),
            )
            return packed_desc[0]

        def iket_range(name):
            token = txl.alloc_local([1], "uint32")
            txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        def iket_end(token):
            txl.cuda.iket.range_end(token[0])

        def ld_i32(buffer, index, pred=None):
            value = txl.local_scalar("int32", init=0)
            if pred is None:
                txl.ptx.ld.global_.s32(value, buffer.ptr_to([index]))
            else:
                txl.ptx.ld.global_.s32(value, buffer.ptr_to([index]), pred=pred)
            return value

        def task_coords(task):
            head = txl.local_scalar("int32", init=task // tile_count)
            tile = txl.local_scalar("int32", init=task - head * tile_count)
            return head, tile

        def task_iters(task, head, tile):
            """Even number of 128-key stages for this task."""
            if HALF:
                return txl.local_scalar("int32", init=ld_i32(counts, task))
            if complete_pairs:
                return txl.local_scalar("int32", init=list_topk)
            return txl.local_scalar("int32", init=((list_topk + 1) >> 1) * 2)

        def list_base(task, head, tile):
            if HALF:
                return txl.local_scalar("int32", init=task * entry_stride)
            return txl.local_scalar("int32", init=(head * tile_count + tile) * list_topk)

        with r_idle:
            pass

        with r_load, mk.task("load", cta):
            if not (EARLY_ISSUE and not HALF):
                load_takes()
            leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
            q_phase = txl.local_scalar("int32", init=1)
            kv_stage = txl.local_scalar("int32", init=0)
            kv_phase = txl.local_scalar("int32", init=1)
            task = txl.local_scalar("int32", init=cta)

            def advance_kv():
                txl.assign(kv_stage, kv_stage + 1)
                with txl.if_(kv_stage == KV_STAGES), txl.then_():
                    txl.assign(kv_stage, 0)
                    txl.assign(kv_phase, kv_phase ^ 1)

            with txl.while_(task < task_count):
                head, tile = task_coords(task)
                n_iter = task_iters(task, head, tile)
                base = list_base(task, head, tile)
                head2 = head * 2

                def load_sid(i):
                    if complete_pairs:
                        return ld_i32(blocks, base + i, pred=leader)
                    return ld_i32(blocks, base + txl.min(i, list_topk - 1), pred=leader)

                def load_kv(is_v, i, sid=None):
                    tok = iket_range("load-wait-empty")
                    mk.take(kv_empty_link, kv_stage, at=(kv_stage, kv_phase), owns=W(kv_smem[kv_stage]))
                    iket_end(tok)
                    tmap = v_map if is_v else k_map
                    bar = txl.cuda.cvta_generic_to_shared(kv_full.ptr_to([kv_stage]))
                    if HALF:
                        for c in range(2):
                            entry = ld_i32(blocks, base + i * 2 + c, pred=leader)
                            sid = txl.bitwise_and(entry, (1 << ENTRY_ID_BITS) - 1)
                            for band in range(2):
                                txl.ptx[TMA_G2S](
                                    kv_smem[kv_stage].ptr_to(c * 64, band * 64),
                                    txl.address_of(tmap),
                                    txl.int32(0),
                                    sid * 64,
                                    head2 + band,
                                    bar,
                                    txl.uint64(POLICY_EVICT_LAST),
                                    pred=leader,
                                )
                    else:
                        if not sid_fifo:
                            sid = load_sid(i)
                        # The block's 128 keys or values.
                        mk.take(launcher, 3 * task + 1, owns=R((tmap, (0, 64), (sid * 128, sid * 128 + 128),
                                                                 (head2, head2 + 2))))
                        for band in range(2):
                            txl.ptx[TMA_G2S](
                                kv_smem[kv_stage].ptr_to(0, band * 64),
                                txl.address_of(tmap),
                                txl.int32(0),
                                sid * 128,
                                head2 + band,
                                bar,
                                txl.uint64(POLICY_EVICT_LAST),
                                pred=leader,
                            )
                    # Port: the source arms kv_full before its copies (records/vsa_multishape/plan.md).
                    mk.give(kv_full_link, kv_stage, at=(kv_stage,), completion="target", tx=TILE_BYTES, pred=leader,
                            owns=W(kv_smem[kv_stage]))
                    advance_kv()

                def issue_q():
                    mk.take(q_empty_link, 0, at=(0, q_phase), owns=W(q_smem))
                    mk.take(launcher, 3 * task, owns=q_box(head, tile))
                    for band in range(2):
                        txl.ptx[TMA_G2S](
                            q_smem.ptr_to(0, band * 64),
                            txl.address_of(q_map),
                            txl.int32(0),
                            tile * TILE_ROWS,
                            head2 + band,
                            txl.cuda.cvta_generic_to_shared(q_full.ptr_to([0])),
                            txl.uint64(POLICY_EVICT_FIRST),
                            pred=leader,
                        )
                    # Port: the source arms q_full before its copies (records/vsa_multishape/plan.md).
                    mk.give(q_full_link, 0, at=(0,), completion="target", tx=TILE_BYTES, pred=leader, owns=W(q_smem))

                if EARLY_ISSUE and not HALF:
                    with txl.if_(task != cta), txl.then_():
                        issue_q()
                    txl.assign(q_phase, q_phase ^ 1)
                    if sid_fifo:
                        sid0 = txl.local_scalar("int32", init=0)
                        with txl.if_(task == cta):
                            with txl.then_():
                                txl.assign(sid0, sid0_pre)
                            with txl.else_():
                                txl.assign(sid0, load_sid(txl.int32(0)))
                        load_kv(False, txl.int32(0), sid0)
                    else:
                        with txl.if_(task == cta):
                            with txl.then_():
                                load_kv(False, txl.int32(0), sid0_pre)
                            with txl.else_():
                                load_kv(False, txl.int32(0))
                else:
                    issue_q()
                    txl.assign(q_phase, q_phase ^ 1)
                    if sid_fifo:
                        sid0 = load_sid(txl.int32(0))
                        load_kv(False, txl.int32(0), sid0)
                    else:
                        load_kv(False, txl.int32(0))

                next_task = txl.local_scalar("int32", init=task + cta_stride)
                with txl.if_((next_task < task_count) & (leader != txl.uint32(0))), txl.then_():
                    next_head, next_tile = task_coords(next_task)
                    for band in range(2):
                        txl.ptx[TMA_PREFETCH_L2](
                            txl.address_of(q_map),
                            txl.int32(0),
                            next_tile * TILE_ROWS,
                            next_head * 2 + band,
                        )
                    if PREFETCH_IDS and not HALF:
                        line = txl.local_scalar("int32", init=0)
                        with txl.while_(line * 32 < list_topk + 32):
                            txl.ptx.prefetch.global_.L2(
                                blocks.ptr_to([next_task * list_topk + line * 32])
                            )
                            txl.assign(line, line + 1)
                if sid_fifo:
                    sid1 = load_sid(txl.int32(1))
                    load_kv(False, txl.int32(1), sid1)
                    i = txl.local_scalar("int32", init=0)
                    with txl.while_(i < n_iter - 2):
                        load_kv(True, i, sid0)
                        next_sid0 = load_sid(i + 2)
                        load_kv(False, i + 2, next_sid0)
                        txl.assign(sid0, next_sid0)
                        load_kv(True, i + 1, sid1)
                        next_sid1 = load_sid(i + 3)
                        load_kv(False, i + 3, next_sid1)
                        txl.assign(sid1, next_sid1)
                        txl.assign(i, i + 2)
                    load_kv(True, n_iter - 2, sid0)
                    load_kv(True, n_iter - 1, sid1)
                else:
                    load_kv(False, txl.int32(1))
                    i = txl.local_scalar("int32", init=0)
                    with txl.while_(i < n_iter - 2):
                        load_kv(True, i)
                        load_kv(False, i + 2)
                        txl.assign(i, i + 1)
                    load_kv(True, n_iter - 2)
                    load_kv(True, n_iter - 1)
                txl.assign(task, task + cta_stride)

        with r_mma:
            # TMEM is allocated, published and deallocated outside the roles' Tasks (records/vsa_multishape/plan.md).
            txl.ptx[TMEM_ALLOC](txl.address_of(tmem_mailbox[0]), txl.uint32(TMEM_COLS))
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            mma_task = mk.task("mma", cta)
            mma_task.__enter__()
            mk.take(launcher, role_id(0), owns=tm(0, 256) + (R(blocks[:]),))
            leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
            q_desc, qoff = encode(q_smem, "k")
            k_desc, koff = encode(kv_smem[0], "k")
            v_desc, voff = encode(kv_smem[0], "mn")
            q_phase = txl.local_scalar("int32", init=0)
            kv_stage = txl.local_scalar("int32", init=0)
            kv_phase = txl.local_scalar("int32", init=0)
            spo_phase0 = txl.local_scalar("int32", init=0)
            spo_phase1 = txl.local_scalar("int32", init=0)

            cbase = [txl.local_scalar("int32", init=0) for _ in range(4)]
            acc0 = txl.local_scalar("int32", init=0)
            acc1 = txl.local_scalar("int32", init=0)
            task = txl.local_scalar("int32", init=cta)

            def advance_kv():
                txl.assign(kv_stage, kv_stage + 1)
                with txl.if_(kv_stage == KV_STAGES), txl.then_():
                    txl.assign(kv_stage, 0)
                    txl.assign(kv_phase, kv_phase ^ 1)

            def commit(link, stage, owns):
                mk.give(link, stage, at=(stage,), completion="tcgen05", pred=leader, owns=owns)

            def release_kv(stage):
                mk.give(kv_empty_link, stage, at=(stage,), completion="tcgen05", pred=leader, owns=W(kv_smem[stage]))

            def issue_qk(s, k_stage):
                for k16 in range(D // 16):
                    txl.ptx[MMA_F16](
                        txl.cast(tmem_base + s * 128, "uint32"),
                        desc_at(q_desc, qoff(k16)),
                        desc_at(k_desc, k_stage * STAGE16 + koff(k16)),
                        txl.uint32(QK_IDESC),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.cast(k16 != 0, "bool"),
                        pred=leader,
                    )

            def issue_pv(s, v_stage, accumulate, phase, last=False):
                for k16 in range(TILE_KEYS // 16):
                    if k16 == 6:
                        # P's last fragment; after the task's last P also S[s]'s lower half (records/vsa_multishape/plan.md).
                        mk.take(p_last_link, s, at=(s, phase), owns=p_tail(s) + (s_lower(s) if last else ()))
                        # Port (b128.mma_plast): the last P fragment came from the softmax threads' tcgen05.st (records/vsa_multishape/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                    txl.ptx[MMA_F16](
                        txl.cast(tmem_base + 256 + s * 128, "uint32"),
                        txl.cast(tmem_base + 64 + (1 - s) * 128 + k16 * 8, "uint32"),
                        desc_at(v_desc, v_stage * STAGE16 + voff(k16)),
                        txl.uint32(PV_IDESC),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.uint32(0),
                        txl.cast(accumulate != 0 if k16 == 0 else True, "bool"),
                        pred=leader,
                    )

            with txl.while_(task < task_count):
                head, tile = task_coords(task)
                n_iter = task_iters(task, head, tile)
                txl.assign(acc0, 0)
                txl.assign(acc1, 0)
                tok = iket_range("mma-wait-q")
                mk.take(q_full_link, 0, at=(0, q_phase), owns=W(q_smem))
                iket_end(tok)
                txl.assign(q_phase, q_phase ^ 1)
                for s in range(2):
                    tok = iket_range("mma-wait-kv")
                    mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=W(kv_smem[kv_stage]))
                    iket_end(tok)
                    issue_qk(s, kv_stage)
                    commit(score_full_link, s, s_lower(s) + s_upper(s))
                    release_kv(kv_stage)
                    advance_kv()
                pair_count = (n_iter - 2) >> 1
                pair = txl.local_scalar("int32", init=0)
                with txl.while_(pair < pair_count):
                    for s in range(2):
                        phase = spo_phase0 if s == 0 else spo_phase1
                        acc = acc0 if s == 0 else acc1
                        tok = iket_range("mma-wait-kv")
                        mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=W(kv_smem[kv_stage]))
                        v_stage = txl.local_scalar("int32", init=kv_stage)
                        advance_kv()
                        mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=W(kv_smem[kv_stage]))
                        iket_end(tok)

                        # S[s]'s lower half; stream 0's first also its upper half, which no P of stream 1 uses.
                        mk.take(s_free_link, s * 2 + (pair & 1), at=(s * 2 + (pair & 1), (txl.if_then_else((pair & 1) == 0, cbase[s * 2], cbase[s * 2 + 1]) + (pair >> 1)) & 1), owns=s_lower(s) + (s_upper(s, when=pair == 0) if s == 0 else ()))
                        # Port (b128.mma_s_free): the softmax threads loaded S with tcgen05.ld (records/vsa_multishape/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        tok = iket_range("mma-issue-qk")
                        issue_qk(s, kv_stage)
                        commit(score_full_link, s, s_lower(s) + s_upper(s))
                        release_kv(kv_stage)
                        iket_end(tok)
                        advance_kv()
                        tok = iket_range("mma-wait-p")
                        mk.take(p_first_link, s, at=(s, phase), owns=p_head(s) + o_cols(s))
                        iket_end(tok)
                        # Port (b128.mma_p): P and the rescaled O came from the softmax and correction threads (records/vsa_multishape/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        tok = iket_range("mma-issue-pv")
                        issue_pv(s, v_stage, acc, phase)
                        # O; after stream 1's second-to-last PV also U[0], where its last P goes (records/vsa_multishape/plan.md).
                        commit(pv_done_link, s, o_cols(s) + (s_upper(0, when=pair == pair_count - 1) if s == 1 else ()))
                        iket_end(tok)
                        txl.assign(phase, phase ^ 1)
                        txl.assign(acc, 1)
                        release_kv(v_stage)
                    txl.assign(pair, pair + 1)
                mk.give(q_empty_link, 0, at=(0,), completion="tcgen05", pred=leader, owns=W(q_smem))
                for s in range(2):
                    phase = spo_phase0 if s == 0 else spo_phase1
                    acc = acc0 if s == 0 else acc1
                    mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=W(kv_smem[kv_stage]))
                    mk.take(p_first_link, s, at=(s, phase), owns=p_head(s) + o_cols(s))
                    # Port (b128.mma_p2): P and the rescaled O came from the softmax and correction threads (records/vsa_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    issue_pv(s, kv_stage, acc, phase, last=True)
                    commit(pv_done_link, s, ())
                    commit(oacc_full_link, s, o_cols(s))
                    release_kv(kv_stage)
                    advance_kv()
                txl.assign(spo_phase0, spo_phase0 ^ 1)
                txl.assign(spo_phase1, spo_phase1 ^ 1)

                gens = n_iter >> 1
                for s in range(2):
                    txl.assign(cbase[s * 2], cbase[s * 2] + ((gens + 1) >> 1))
                    txl.assign(cbase[s * 2 + 1], cbase[s * 2 + 1] + (gens >> 1))
                txl.assign(task, task + cta_stride)
            mma_task.__exit__(None, None, None)

            txl.ptx[TMEM_RELINQUISH]()
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(allocated, tmem_mailbox.ptr_to([0]))
            txl.ptx[TMEM_DEALLOC](allocated, txl.uint32(TMEM_COLS))

        with r_epilogue, mk.task("epilogue", cta):
            mk.take(launcher, role_id(1), owns=(R(blocks[:]),))
            leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
            oepi_phase = txl.local_scalar("int32", init=0)
            task = txl.local_scalar("int32", init=cta)
            with txl.while_(task < task_count):
                head, tile = task_coords(task)
                tok = iket_range("epi-wait-full")
                mk.take(staged_link, 0, at=(0, oepi_phase), owns=(W(o_smem),))
                iket_end(tok)
                # The task's output rows.
                mk.take(launcher, 3 * task + 2, owns=W((o_map, (0, 64), (tile * TILE_ROWS, tile * TILE_ROWS + TILE_ROWS),
                                                        (head * 2, head * 2 + 2))))
                for band in range(2):
                    txl.ptx[TMA_S2G](
                        txl.address_of(o_map),
                        txl.int32(0),
                        tile * TILE_ROWS,
                        head * 2 + band,
                        o_smem.ptr_to(0, band * 64),
                        txl.uint64(POLICY_EVICT_FIRST),
                        pred=leader,
                    )
                txl.ptx.cp.async_.bulk.commit_group()
                txl.ptx.cp.async_.bulk.wait_group.read(0)
                mk.give(staged_free_link, 0, at=(0,), pred=leader, owns=(W(o_smem),))
                txl.assign(oepi_phase, oepi_phase ^ 1)
                txl.assign(task, task + cta_stride)

        with r_softmax:
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            s = txl.if_then_else(warp < 4, 0, 1)
            softmax_task = mk.task("softmax", (cta, s))
            softmax_task.__enter__()
            mk.take(launcher, role_id(2), owns=(R(blocks[:]),))
            local_warp = warp & 3
            row_half = local_warp >> 1
            tid128 = tid & 127
            row_hi = txl.shift_left(txl.cast(local_warp * 32, "uint32"), txl.uint32(16))
            score_phase = txl.local_scalar("int32", init=0)
            stats_phase = txl.local_scalar("int32", init=1)

            pv_phase = txl.local_scalar("int32", init=1)

            pbase = [txl.local_scalar("int32", init=0) for _ in range(2)]
            row_max = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            row_sum = txl.local_scalar("float32", init=txl.float32(0.0))
            task = txl.local_scalar("int32", init=cta)

            def apply_column_mask(score, len0, len1):
                """Keep column c iff c - 64*half < len_half; the rest become -inf."""
                for quarter in range(4):
                    length = len0 if quarter < 2 else len1
                    shift = txl.max((quarter % 2 + 1) * 32 - length, 0)
                    mask = txl.local_scalar("uint32")
                    txl.ptx.shr.u32(mask, txl.uint32(0xFFFFFFFF), txl.cast(shift, "uint32"))
                    for bit in range(32):
                        live = txl.bitwise_and(
                            mask, txl.shift_left(txl.uint32(1), txl.uint32(bit))
                        ) != txl.uint32(0)
                        index = quarter * 32 + bit
                        txl.assign(
                            score[index], txl.if_then_else(live, score[index], txl.float32(NEG_INF))
                        )

            def consume(i, first, base, n_iter):
                tok = iket_range("sm-wait-s")
                mk.take(score_full_link, s, at=(s, score_phase), owns=s_lower(s, local_warp) + s_upper(s, local_warp))
                iket_end(tok)
                # The task's last stage of this stream: its lower half goes to the MMA with the last P (records/vsa_multishape/plan.md).
                last = (i >> 1) == (n_iter >> 1) - 1
                # Stream 1's last P reuses U[0] from its previous PV (pv_done), not from a further S load.
                reuse = (s == 1) & last & (n_iter >= 4)
                # Port (b128.s_full): S was written by the QK the commit tracks (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                tok_c = iket_range("sm-compute")
                score = txl.alloc_local((128,), "float32")
                for chunk in range(4):
                    tmem_load32_at(score, chunk * 32, tmem_base + s * 128 + chunk * 32 + row_hi)
                if HALF:
                    lens = []
                    for c in range(2):
                        entry = ld_i32(blocks, base + i * 2 + c)
                        member = (
                            txl.bitwise_and(
                                txl.shift_right(entry, ENTRY_MASK_SHIFT + row_half), txl.int32(1)
                            )
                            != 0
                        )
                        length = txl.bitwise_and(
                            txl.shift_right(entry, ENTRY_LEN_SHIFT), txl.int32(0x7F)
                        )
                        lens.append(
                            txl.local_scalar("int32", init=txl.if_then_else(member, length, 0))
                        )
                    with txl.if_((lens[0] < 64) | (lens[1] < 64)), txl.then_():
                        apply_column_mask(score, lens[0], lens[1])
                else:
                    if not complete_pairs:
                        with txl.if_(i >= list_topk), txl.then_():
                            for j in range(128):
                                txl.assign(score[j], txl.float32(NEG_INF))

                old_scale = txl.local_scalar("float32", init=txl.float32(0.0))
                new_max = txl.local_scalar("float32")
                max_safe = txl.local_scalar("float32")
                if first:
                    tile_max = reduce_max_128(score)
                    txl.assign(new_max, tile_max)
                    txl.assign(
                        max_safe, txl.if_then_else(tile_max != txl.float32(NEG_INF), tile_max, 0.0)
                    )
                else:
                    tile_max = reduce_max_128(score, row_max)
                    txl.assign(new_max, tile_max)
                    txl.assign(
                        max_safe, txl.if_then_else(new_max != txl.float32(NEG_INF), new_max, 0.0)
                    )
                    delta = txl.local_scalar("float32")
                    txl.ptx.sub.f32(delta, row_max, max_safe)
                    delta_scaled = txl.local_scalar("float32")
                    txl.ptx.mul.f32(delta_scaled, delta, scale_log2)
                    txl.assign(old_scale, exp2(delta_scaled))
                    with txl.if_(delta_scaled >= txl.float32(-8.0)), txl.then_():
                        txl.assign(new_max, row_max)
                        txl.assign(max_safe, row_max)
                        txl.assign(old_scale, txl.float32(1.0))

                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # Port (b128.s_free): the S loads are ordered before S is freed (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(s_free_link, s * 2 + ((i >> 1) & 1), at=(s * 2 + ((i >> 1) & 1),), owns=s_lower(s, local_warp, last == txl.bool(False)) + s_upper(s, local_warp))
                tok = iket_range("sm-wait-stats")
                mk.take(stats_free_link, s, at=(s, stats_phase), owns=stats_cells(s, local_warp))
                iket_end(tok)
                txl.assign(stats_phase, stats_phase ^ 1)
                if not first:
                    st_stats(s * 128 + tid128, old_scale)
                mk.give(stats_link, s * 4 + local_warp, at=(3 + s * 4 + local_warp,), owns=stats_cells(s, local_warp))

                negative_max = txl.local_scalar("float32")
                txl.ptx.mul.f32(negative_max, max_safe, -scale_log2)
                for pair in range(64):
                    base_idx = pair * 2
                    packed(
                        "fma.rn.f32x2",
                        score,
                        base_idx,
                        score[base_idx],
                        score[base_idx + 1],
                        scale_log2,
                        scale_log2,
                        negative_max,
                        negative_max,
                    )
                for fragment in range(4):
                    for pair in range(16):
                        base_idx = fragment * 32 + pair * 2
                        if emulate_pair(fragment, pair):
                            ex2_emulation_2(score, base_idx)
                        else:
                            txl.assign(score[base_idx], exp2(score[base_idx]))
                            txl.assign(score[base_idx + 1], exp2(score[base_idx + 1]))

                new_row_sum = packed_sum_128(score, row_sum, old_scale, first)

                for fragment in range(4):
                    packed_p = txl.alloc_local((16,), "uint32")
                    for pair in range(16):
                        base_idx = fragment * 32 + pair * 2
                        txl.ptx.cvt.rn.bf16x2.f32(
                            packed_p[pair], score[base_idx + 1], score[base_idx]
                        )
                    if fragment == 0:
                        mk.take(pv_done_link, s, at=(s, pv_phase), owns=s_upper(1 - s, local_warp, reuse))
                        txl.assign(pv_phase, pv_phase ^ 1)

                        peer_gen = txl.local_scalar(
                            "int32",
                            init=txl.if_then_else(
                                (s == 0) | (i + 2 >= n_iter), i >> 1, (i >> 1) + 1
                            ),
                        )
                        peer_par = peer_gen & 1
                        mk.take(s_free_link, (1 - s) * 2 + peer_par, at=((1 - s) * 2 + peer_par, (txl.if_then_else(peer_par == 0, pbase[0], pbase[1]) + (peer_gen >> 1)) & 1), owns=s_upper(1 - s, local_warp, reuse == txl.bool(False)))
                        # Port (b128.p_wait): the previous PV read P, the peer stream loaded its S (records/vsa_multishape/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                    tmem_store16(packed_p, tmem_base + 64 + (1 - s) * 128 + fragment * 16 + row_hi)
                    if fragment == 2:
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        # Port (b128.p_publish): the stores are ordered before P is published (records/vsa_multishape/plan.md).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(p_first_link, s, at=(s,), owns=p_head(s, local_warp))
                txl.ptx.tcgen05.wait__st.sync.aligned()
                # Port (b128.p_last): likewise for the last fragment (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.cuda.warp_sync()
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    mk.give(p_last_link, s, at=(s,), owns=p_tail(s, local_warp) + s_lower(s, local_warp, last))
                iket_end(tok_c)
                txl.assign(row_sum, new_row_sum)
                txl.assign(row_max, new_max)
                txl.assign(score_phase, score_phase ^ 1)

            with txl.while_(task < task_count):
                head, tile = task_coords(task)
                n_iter = task_iters(task, head, tile)
                base = list_base(task, head, tile)
                txl.assign(row_max, txl.float32(NEG_INF))
                txl.assign(row_sum, txl.float32(0.0))
                consume(txl.local_scalar("int32", init=s), True, base, n_iter)
                iteration = txl.local_scalar("int32", init=1)
                with txl.while_(iteration < (n_iter >> 1)):
                    consume(txl.local_scalar("int32", init=iteration * 2 + s), False, base, n_iter)
                    txl.assign(iteration, iteration + 1)
                mk.take(stats_free_link, s, at=(s, stats_phase), owns=stats_cells(s, local_warp))
                txl.assign(stats_phase, stats_phase ^ 1)
                st_stats(s * 128 + tid128, row_sum)
                st_stats(256 + s * 128 + tid128, row_max)
                mk.give(stats_link, s * 4 + local_warp, at=(3 + s * 4 + local_warp,), owns=stats_cells(s, local_warp))
                gens = n_iter >> 1
                txl.assign(pbase[0], pbase[0] + ((gens + 1) >> 1))
                txl.assign(pbase[1], pbase[1] + (gens >> 1))
                txl.assign(task, task + cta_stride)
            softmax_task.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))

        with r_correction:
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            corr_warp = warp - 8
            correction_task = mk.task("correction", cta)
            correction_task.__enter__()
            # The accumulators, which the first spo_empty arrivals give the MMA (records/vsa_multishape/plan.md).
            mk.take(launcher, role_id(3), owns=o_cols(0, corr_warp) + o_cols(1, corr_warp) + (R(blocks[:]),))
            tid128 = tid & 127
            row_hi = txl.shift_left(txl.cast(corr_warp * 32, "uint32"), txl.uint32(16))
            oacc_phase = txl.local_scalar("int32", init=0)
            oepi_phase = txl.local_scalar("int32", init=1)
            pv_corr_phase0 = txl.local_scalar("int32", init=0)
            pv_corr_phase1 = txl.local_scalar("int32", init=0)
            task = txl.local_scalar("int32", init=cta)
            mk.give(p_first_link, 0, at=(0,), owns=o_cols(0, corr_warp))
            mk.give(p_first_link, 1, at=(1,), owns=o_cols(1, corr_warp))

            def rescale_o(s, scale):
                for chunk in range(D // 16):
                    values = txl.alloc_local((16,), "float32")
                    address = tmem_base + 256 + s * 128 + chunk * 16 + row_hi
                    tmem_load16(values, address)
                    for pair in range(8):
                        base_idx = pair * 2
                        packed(
                            "mul.rn.f32x2",
                            values,
                            base_idx,
                            values[base_idx],
                            values[base_idx + 1],
                            scale,
                            scale,
                        )
                    tmem_store16(values, address)
                txl.ptx.tcgen05.wait__st.sync.aligned()

            def store_combined(scale0, scale1):
                for chunk in range(D // 16):
                    values0 = txl.alloc_local((16,), "float32")
                    values1 = txl.alloc_local((16,), "float32")
                    combined = txl.alloc_local((16,), "float32")
                    tmem_load16(values0, tmem_base + 256 + chunk * 16 + row_hi)
                    tmem_load16(values1, tmem_base + 384 + chunk * 16 + row_hi)
                    for pair in range(8):
                        base_idx = pair * 2
                        scaled0 = txl.alloc_local((2,), "float32")
                        scaled1 = txl.alloc_local((2,), "float32")
                        packed(
                            "mul.rn.f32x2",
                            scaled0,
                            0,
                            values0[base_idx],
                            values0[base_idx + 1],
                            scale0,
                            scale0,
                        )
                        packed(
                            "mul.rn.f32x2",
                            scaled1,
                            0,
                            values1[base_idx],
                            values1[base_idx + 1],
                            scale1,
                            scale1,
                        )
                        packed(
                            "add.rn.f32x2",
                            combined,
                            base_idx,
                            scaled0[0],
                            scaled0[1],
                            scaled1[0],
                            scaled1[1],
                        )
                    words = txl.alloc_local((8,), "uint32")
                    for pair in range(8):
                        txl.ptx.cvt.rn.bf16x2.f32(
                            words[pair], combined[pair * 2 + 1], combined[pair * 2]
                        )
                    txl.ptx.st.shared.v4.u32(
                        o_smem.ptr_to(tid128, chunk * 16), words[0], words[1], words[2], words[3]
                    )
                    txl.ptx.st.shared.v4.u32(
                        o_smem.ptr_to(tid128, chunk * 16 + 8),
                        words[4],
                        words[5],
                        words[6],
                        words[7],
                    )

            with txl.while_(task < task_count):
                head, tile = task_coords(task)
                n_iter = task_iters(task, head, tile)
                for s in range(2):
                    mk.take(stats_link, s * 4 + corr_warp, at=(3 + s * 4 + corr_warp,), owns=stats_cells(s, corr_warp))
                    mk.give(stats_free_link, s, at=(s,), owns=stats_cells(s, corr_warp))
                pair_count = (n_iter - 2) >> 1
                pair = txl.local_scalar("int32", init=0)
                with txl.while_(pair < pair_count):
                    for s in range(2):
                        pv_corr_phase = pv_corr_phase0 if s == 0 else pv_corr_phase1
                        mk.take(stats_link, s * 4 + corr_warp, at=(3 + s * 4 + corr_warp,), owns=stats_cells(s, corr_warp))
                        scale = ld_stats(s * 128 + tid128)

                        mk.take(pv_done_link, s, at=(s, pv_corr_phase), owns=o_cols(s, corr_warp))
                        txl.assign(pv_corr_phase, pv_corr_phase ^ 1)
                        # Port (b128.corr_pv): O was written by the PV the commit tracks (records/vsa_multishape/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        ballot = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(
                            ballot, txl.ptx.pred(scale < txl.float32(1.0)), txl.uint32(0xFFFFFFFF)
                        )
                        with txl.if_(ballot != 0), txl.then_():
                            tok = iket_range("corr-rescale")
                            rescale_o(s, scale)
                            # Port (b128.corr_rescale): the rescale is ordered before O is freed (records/vsa_multishape/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            iket_end(tok)
                        mk.give(p_first_link, s, at=(s,), owns=o_cols(s, corr_warp))
                        mk.give(stats_free_link, s, at=(s,), owns=stats_cells(s, corr_warp))
                    txl.assign(pair, pair + 1)

                sum0 = txl.local_scalar("float32")
                sum1 = txl.local_scalar("float32")
                maximum0 = txl.local_scalar("float32")
                maximum1 = txl.local_scalar("float32")
                for s in range(2):
                    mk.take(stats_link, s * 4 + corr_warp, at=(3 + s * 4 + corr_warp,), owns=stats_cells(s, corr_warp))
                    if s == 0:
                        txl.assign(sum0, ld_stats(tid128))
                        txl.assign(maximum0, ld_stats(256 + tid128))
                    else:
                        txl.assign(sum1, ld_stats(128 + tid128))
                        txl.assign(maximum1, ld_stats(384 + tid128))
                    mk.give(stats_free_link, s, at=(s,), owns=stats_cells(s, corr_warp))
                valid0 = (sum0 != txl.float32(0.0)) & (sum0 == sum0)
                valid1 = (sum1 != txl.float32(0.0)) & (sum1 == sum1)
                rm0 = txl.if_then_else(valid0, maximum0, txl.float32(NEG_INF))
                rm1 = txl.if_then_else(valid1, maximum1, txl.float32(NEG_INF))
                maximum = txl.local_scalar("float32")
                txl.ptx.max.f32(maximum, rm0, rm1)
                safe_max = txl.local_scalar("float32")
                txl.assign(
                    safe_max, txl.if_then_else(maximum != txl.float32(NEG_INF), maximum, 0.0)
                )
                scale0 = txl.local_scalar("float32")
                scale1 = txl.local_scalar("float32")
                txl.assign(
                    scale0, txl.if_then_else(valid0, exp2((rm0 - safe_max) * scale_log2), 0.0)
                )
                txl.assign(
                    scale1, txl.if_then_else(valid1, exp2((rm1 - safe_max) * scale_log2), 0.0)
                )
                total_sum = txl.local_scalar("float32", init=sum0 * scale0 + sum1 * scale1)
                valid_total = (total_sum != txl.float32(0.0)) & (total_sum == total_sum)
                inv_sum = rcp(txl.if_then_else(valid_total, total_sum, 1.0))
                final_scale0 = txl.local_scalar("float32", init=scale0 * inv_sum)
                final_scale1 = txl.local_scalar("float32", init=scale1 * inv_sum)
                tok = iket_range("corr-wait-oacc")
                mk.take(oacc_full_link, 0, at=(0, oacc_phase), owns=o_cols(0, corr_warp))
                mk.take(oacc_full_link, 1, at=(1, oacc_phase), owns=o_cols(1, corr_warp))
                mk.take(staged_free_link, 0, at=(0, oepi_phase), owns=(W(o_smem),))
                iket_end(tok)
                # Port (b128.corr_oacc): O was written by the PVs the commits track (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                tok = iket_range("corr-store")
                store_combined(final_scale0, final_scale1)
                iket_end(tok)
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # Port (b128.corr_free): the O loads are ordered before O is freed (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                if EARLY_TMEM_RELEASE:
                    with txl.if_(task + cta_stride >= task_count), txl.then_():
                        txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))
                mk.give(p_first_link, 0, at=(0,), owns=o_cols(0, corr_warp))
                mk.give(p_first_link, 1, at=(1,), owns=o_cols(1, corr_warp))
                mk.give(staged_link, 0, at=(0,), owns=(W(o_smem),))
                txl.assign(oacc_phase, oacc_phase ^ 1)
                txl.assign(oepi_phase, oepi_phase ^ 1)

                txl.assign(pv_corr_phase0, pv_corr_phase0 ^ 1)
                txl.assign(pv_corr_phase1, pv_corr_phase1 ^ 1)
                txl.assign(task, task + cta_stride)
            mk.take(staged_free_link, 0, at=(0, oepi_phase), owns=(W(o_smem),))
            correction_task.__exit__(None, None, None)
            if EARLY_TMEM_RELEASE:
                with txl.if_(cta >= task_count), txl.then_():
                    txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))
            else:
                txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))

    if HALF:

        def vsa_attn_blk64(
            q_map: txl.Ptr(txl.TensorMap),
            k_map: txl.Ptr(txl.TensorMap),
            v_map: txl.Ptr(txl.TensorMap),
            o_map: txl.Ptr(txl.TensorMap),
            blocks: txl.Tensor((txl.int64(),), "int32"),
            counts: txl.Tensor((txl.int64(),), "int32"),
            num_tasks: "int32",
            tiles_per_head: "int32",
            topk: "int32",
            entry_stride: "int32",
            num_ctas: "int32",
            scale_log2: "float32",
        ):
            body(
                q_map,
                k_map,
                v_map,
                o_map,
                blocks,
                counts,
                num_tasks,
                tiles_per_head,
                topk,
                entry_stride,
                num_ctas,
                scale_log2,
            )

        fn = vsa_attn_blk64
    else:

        def vsa_attn_blk128(
            q_map: txl.Ptr(txl.TensorMap),
            k_map: txl.Ptr(txl.TensorMap),
            v_map: txl.Ptr(txl.TensorMap),
            o_map: txl.Ptr(txl.TensorMap),
            blocks: txl.Tensor((txl.int64(),), "int32"),
            num_tasks: "int32",
            tiles_per_head: "int32",
            topk: "int32",
            num_ctas: "int32",
            scale_log2: "float32",
        ):
            body(
                q_map,
                k_map,
                v_map,
                o_map,
                blocks,
                None,
                num_tasks,
                tiles_per_head,
                topk,
                None,
                num_ctas,
                scale_log2,
            )

        fn = vsa_attn_blk128
    return txl.kernel()(fn)


def make_attention_kernel_blk64(
    arch,
    static_grid=None,
    cross_alias=True,
    full_blocks=False,
    complete_groups=False,
    static_shape=None,
    *,
    backend_config=None,
):
    """One 64-row query block per task; each stage covers four 64-key KV blocks.

    Tensor-memory layout E (M=64 .ws): lanes 0-63 hold rows 0-63 of the first
    N half, lanes 64-127 the second N half.  K blocks are placed in slots
    (0,2,1,3) so that lane half ``h`` sees list blocks ``4g+h`` (columns 0-63)
    and ``4g+h+2`` (columns 64-127); V blocks stay in list order because the
    MN-major descriptor's leading offset (one 8 KB band) walks block pairs the
    same way.  Every 64-lane half runs an independent online softmax; the two
    halves' partial outputs are combined at the end of the task through a
    shared-memory exchange between partner correction warps ``c`` and ``c^2``.

    ``full_blocks`` specializes away kv_block_lens traffic when setup receives
    ``kv_block_lens=None``.  ``complete_groups`` additionally proves that topk
    is a multiple of four, eliminating the padded-tail column mask entirely.
    """
    if complete_groups and not full_blocks:
        raise ValueError("complete_groups requires full_blocks")
    grid = "num_ctas" if static_grid is None else int(static_grid)

    def body(
        q_map,
        k_map,
        v_map,
        out,
        q2k,
        lens,
        num_tasks,
        num_blocks,
        num_heads,
        topk,
        num_ctas,
        scale_log2,
    ):
        if static_shape is None:
            task_count = num_tasks
            block_count = num_blocks
            head_count = num_heads
            list_topk = topk
            cta_stride = num_ctas
        else:
            task_count, block_count, head_count, list_topk, cta_stride = (
                int(value) for value in static_shape
            )
        cta = txl.cta_id()
        warp = txl.warp_id()
        tid = txl.thread_id()
        lane = tid & 31
        n_groups = (list_topk + 3) >> 2
        n_stream0 = (n_groups + 1) >> 1
        n_stream1 = n_groups >> 1

        with txl.if_(warp == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(q_map))
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))
        if PREFETCH_IDS:
            with txl.if_((warp == 14) & (cta < task_count)), txl.then_():
                first_line = txl.local_scalar("int32", init=lane)
                with txl.while_(first_line * 32 < list_topk + 32):
                    txl.ptx.prefetch.global_.L2(q2k.ptr_to([cta * list_topk + first_line * 32]))
                    txl.assign(first_line, first_line + 32)

        smem = txl.smem_pool()
        q_smem = smem.alloc((64, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        kv_base = smem.pool.offset
        k_smem = smem.alloc((WS_PIECES // 2, WS_GROUP * 64, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        smem.pool.move_base_to(kv_base)
        v_smem = smem.alloc((WS_PIECES * 2, 64, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        smem.pool.move_base_to(kv_base + WS_PIECES * WS_PIECE_BYTES)
        xchg = smem.alloc((4 * 32 * 32,), "float32", align=16)
        stats_smem = smem.alloc((512,), "float32", align=16)
        tmem_mailbox = smem.alloc((1,), "uint32", align=8)
        pool = smem.pool

        pre_leader = tid == 14 * 32
        pre_leader_u = txl.local_scalar(
            "uint32", init=txl.if_then_else(tid == 14 * 32, txl.uint32(1), txl.uint32(0))
        )
        q_full = txl.TMABar(pool, 1, leader=pre_leader)
        q_empty = txl.TCGen05Bar(pool, 1, leader=pre_leader)
        kv_full = txl.TMABar(pool, WS_PIECES, leader=pre_leader)
        kv_empty = txl.TCGen05Bar(pool, WS_PIECES, leader=pre_leader)
        spo_full = txl.TCGen05Bar(pool, 2, leader=pre_leader)
        spo_empty = txl.MBarrier(pool, 2, leader=pre_leader)
        plast_full = txl.MBarrier(pool, 2, leader=pre_leader)
        if cross_alias:
            s_consumed = txl.MBarrier(pool, 4, leader=pre_leader)
            pv_done = txl.TCGen05Bar(pool, 2, leader=pre_leader)
        oacc_full = txl.TCGen05Bar(pool, 2, leader=pre_leader)
        stats_empty = txl.MBarrier(pool, 2, leader=pre_leader)
        q_full.init(1)
        q_empty.init(1)
        kv_full.init(1)
        kv_empty.init(1)
        spo_full.init(1)
        spo_empty.init(256)
        plast_full.init(4)
        if cross_alias:
            s_consumed.init(128)
            pv_done.init(1)
        oacc_full.init(1)
        stats_empty.init(128)
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        # The Q and K/V rings are links between the load warp's Task and the attention Task (records/vsa_multishape/plan.md).
        launcher = mk.link()
        q_full_link = mk.link(mk.contracts.Mbarrier, q_full)
        q_empty_link = mk.link(mk.contracts.Mbarrier, q_empty)
        kv_full_link = mk.link(mk.contracts.Mbarrier, kv_full)
        kv_empty_link = mk.link(mk.contracts.Mbarrier, kv_empty)

        def piece_of(index):
            """A 32 KiB piece of the K/V region: one band of a K stage, or two V blocks (records/vsa_multishape/plan.md)."""
            return (W(v_smem[index * 2]), W(v_smem[index * 2 + 1]))

        for index in range(WS_PIECES):
            mk.give(kv_empty_link, index, at=(index, 1), completion="init", owns=piece_of(index))
        if not EARLY_ISSUE:
            mk.give(q_empty_link, 0, at=(0, 1), completion="init", owns=W(q_smem))
        # The roles' Tensor Memory and shared hand-offs (records/vsa_multishape/plan.md).
        score_full_link = mk.link(mk.contracts.Mbarrier, spo_full)
        p_first_link = mk.link(mk.contracts.Mbarrier, spo_empty)
        p_last_link = mk.link(mk.contracts.Mbarrier, plast_full)
        if cross_alias:
            s_free_link = mk.link(mk.contracts.Mbarrier, s_consumed)
            pv_done_link = mk.link(mk.contracts.Mbarrier, pv_done)
        oacc_full_link = mk.link(mk.contracts.Mbarrier, oacc_full)
        stats_link = mk.link(mk.contracts.NamedBarrier, count=64)
        stats_free_link = mk.link(mk.contracts.Mbarrier, stats_empty)

        def tm(first, width, quarter=None, when=True):
            """Tensor Memory columns [first, first + width) of every lane quarter, or of one warp's quarter; none
            where ``when`` is false."""
            if when is False:
                return ()
            if when is not True:
                width = txl.if_then_else(when, width, 0)
            if quarter is None:
                return (W((tmem_mailbox, 0, 128, first, first + width)),)
            return (W((tmem_mailbox, quarter * 32, quarter * 32 + 32, first, first + width)),)

        # S[s]: columns [128 s, 128 s + 128), lower half L, upper half U. With cross aliasing P of stream s lives in
        # U of the other stream, else in S[s]'s first 64 columns; O[s]: columns [256 + 128 s, 384 + 128 s).
        def s_lower(s_, quarter=None, when=True):
            return tm(s_ * 128, 64, quarter, when)

        def s_upper(s_, quarter=None, when=True):
            return tm(s_ * 128 + 64, 64, quarter, when)

        def p_head(s_, quarter=None):
            return tm((1 - s_) * 128 + 64 if cross_alias else s_ * 128, 48, quarter)

        def p_tail(s_, quarter=None):
            """P's last fragment; without cross aliasing the rest of S[s] (its loads are complete)."""
            return tm((1 - s_) * 128 + 112, 16, quarter) if cross_alias else tm(s_ * 128 + 48, 80, quarter)

        def o_cols(s_, quarter=None, when=True):
            return tm(256 + s_ * 128, 128, quarter, when)

        def stats_cells(s_, quarter):
            return (W(stats_smem[s_ * 128 + quarter * 32 : s_ * 128 + quarter * 32 + 32]),
                    W(stats_smem[256 + s_ * 128 + quarter * 32 : 256 + s_ * 128 + quarter * 32 + 32]))

        def reuse_peer(s_):
            """Stream s_'s last P reuses the other stream's U from its previous PV (pv_done), not from a further S
            load: stream 0 when the group count is odd (with one group, every task's P; the tail's pv_done then
            returns U[1]), stream 1 when it is even and stream 1 has at least two groups."""
            return txl.if_then_else(s_ == 0, (n_groups & 1) == 1, ((n_groups & 1) == 0) & (n_stream1 >= 2))

        for stage in range(2):
            mk.give(stats_free_link, stage, at=(stage, 1), completion="init",
                    owns=sum((stats_cells(stage, quarter) for quarter in range(4)), ()))
            if cross_alias:
                # With one group only stream 0 runs: U[1] holds its P from the first task on.
                mk.give(pv_done_link, stage, at=(stage, 1), completion="init",
                        owns=s_upper(1, when=n_stream1 == 0) if stage == 0 else ())

        def role_id(k):
            """A role's launcher take (the CTA's own)."""
            return -1 - (2 + k) * num_ctas - cta

        def q_box(head, qblock):
            return R((q_map, (0, 64), (qblock * 64, qblock * 64 + 64), (head * 2, head * 2 + 2)))

        def load_takes():
            mk.take(launcher, -1 - num_ctas - cta, owns=(R(q2k[:]), R(lens[:]),) + ((W(q_smem),) if EARLY_ISSUE else ()))
        if EARLY_ISSUE:
            sids0 = [txl.local_scalar("int32", init=0) for _ in range(WS_GROUP)]
            with txl.if_(warp == 14), txl.then_():
                prologue = mk.task("load", cta)
                prologue.__enter__()
                load_takes()
                txl.cuda.warp_sync()
                with txl.if_(cta < task_count), txl.then_():
                    head_pre = cta // block_count
                    qb_pre = cta - head_pre * block_count
                    mk.take(launcher, 3 * cta, owns=q_box(head_pre, qb_pre))
                    txl.ptx[TMA_G2S](
                        q_smem.ptr_to(0, 0),
                        txl.address_of(q_map),
                        txl.int32(0),
                        qb_pre * 64,
                        head_pre * 2,
                        txl.cuda.cvta_generic_to_shared(q_full.ptr_to([0])),
                        txl.uint64(POLICY_EVICT_FIRST),
                        pred=pre_leader_u,
                    )
                    # Port: the source arms q_full before its copy (records/vsa_multishape/plan.md).
                    mk.give(q_full_link, 0, at=(0,), completion="target", tx=WS_Q_BYTES, pred=pre_leader_u,
                            owns=W(q_smem))
                    for b in range(WS_GROUP):
                        txl.ptx.ld.global_.s32(
                            sids0[b], q2k.ptr_to([cta * list_topk + txl.min(b, list_topk - 1)])
                        )
                prologue.__exit__(None, None, None)
        txl.cuda.cta_sync()

        roles = txl.specialize(chain_dispatch=True)
        r_softmax = roles.role("softmax", warps=range(0, 8), regs=REGS_SOFTMAX)
        r_correction = roles.role("correction", warps=range(8, 12), regs=80)
        r_mma = roles.role("mma", warps=[12], regs=64)
        r_idle0 = roles.role("idle0", warps=[13], regs=64)
        r_load = roles.role("load", warps=[14], regs=64)
        r_idle1 = roles.role("idle1", warps=[15], regs=64)

        def ld_i32(buffer, index, pred=None):
            value = txl.local_scalar("int32", init=0)
            if pred is None:
                txl.ptx.ld.global_.s32(value, buffer.ptr_to([index]))
            else:
                txl.ptx.ld.global_.s32(value, buffer.ptr_to([index]), pred=pred)
            return value

        def stats_arrive(stage, warp_in_group):
            txl.ptx.bar.arrive(txl.cast(3 + stage * 4 + warp_in_group, "uint32"), txl.uint32(64))

        def stats_sync(stage, warp_in_group):
            txl.ptx.bar.sync(txl.cast(3 + stage * 4 + warp_in_group, "uint32"), txl.uint32(64))

        def ld_stats(index):
            value = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(value, stats_smem.ptr_to([index]))
            return value

        def st_stats(index, value):
            txl.ptx.st.shared.f32(stats_smem.ptr_to([index]), value)

        def task_coords(task):
            head = txl.local_scalar("int32", init=task // block_count)
            qblock = txl.local_scalar("int32", init=task - head * block_count)
            return head, qblock

        with r_idle0:
            pass

        with r_idle1:
            pass

        with r_load, mk.task("load", cta):
            if not (EARLY_ISSUE):
                load_takes()
            leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
            q_phase = txl.local_scalar("int32", init=1)
            piece = txl.local_scalar("int32", init=0)
            piece_phase = txl.local_scalar("int32", init=1)
            task = txl.local_scalar("int32", init=cta)

            def advance_pieces():
                txl.assign(piece, piece + 2)
                with txl.if_(piece == WS_PIECES), txl.then_():
                    txl.assign(piece, 0)
                    txl.assign(piece_phase, piece_phase ^ 1)

            def wait_pair_empty():
                tok = iket_range("load-wait-empty")
                kv_empty.wait(piece, piece_phase)
                kv_empty.wait(piece + 1, piece_phase)
                iket_end(tok)

            def expect_piece(idx):
                # Port: the source arms kv_full here, before the copies; the give after them arms it (records/vsa_multishape/plan.md).
                return txl.cuda.cvta_generic_to_shared(kv_full.ptr_to([idx]))

            def fill_piece(idx):
                mk.give(kv_full_link, idx, at=(idx,), completion="target", tx=WS_PIECE_BYTES, pred=leader,
                        owns=piece_of(idx))

            with txl.while_(task < task_count):
                head, qblock = task_coords(task)
                head2 = head * 2
                list_base = txl.local_scalar("int32", init=task * list_topk)

                def block_id(i):
                    return ld_i32(q2k, list_base + txl.min(i, list_topk - 1), pred=leader)

                def load_k_group(g, sids=None):
                    if sids is None:
                        sids = [block_id(g * WS_GROUP + b) for b in range(WS_GROUP)]
                    stage_view = k_smem[txl.shift_right(piece, 1)]
                    for band in range(2):
                        tok = iket_range("load-wait-empty")
                        mk.take(kv_empty_link, piece + band, at=(piece + band, piece_phase),
                                owns=piece_of(piece + band))
                        iket_end(tok)
                        bar = expect_piece(piece + band)
                        # The band of the group's four blocks of keys.
                        mk.take(launcher, 3 * task + 1, owns=tuple(
                            R((k_map, (0, 64), (sids[b] * 64, sids[b] * 64 + 64), (head2 + band, head2 + band + 1)))
                            for b in range(WS_GROUP)))
                        for b in range(WS_GROUP):
                            slot = K_SLOT_OF_BLOCK[b]
                            txl.ptx[TMA_G2S](
                                stage_view.ptr_to(slot * 64, band * 64),
                                txl.address_of(k_map),
                                txl.int32(0),
                                sids[b] * 64,
                                head2 + band,
                                bar,
                                txl.uint64(POLICY_EVICT_LAST),
                                pred=leader,
                            )
                        fill_piece(piece + band)
                    advance_pieces()

                def load_v_group(g):
                    sids = [block_id(g * WS_GROUP + b) for b in range(WS_GROUP)]
                    for half in range(2):
                        tok = iket_range("load-wait-empty")
                        mk.take(kv_empty_link, piece + half, at=(piece + half, piece_phase),
                                owns=piece_of(piece + half))
                        iket_end(tok)
                        bar = expect_piece(piece + half)
                        # The half's two blocks of values.
                        mk.take(launcher, 3 * task + 1, owns=tuple(
                            R((v_map, (0, 64), (sids[b] * 64, sids[b] * 64 + 64), (head2, head2 + 2)))
                            for b in (2 * half, 2 * half + 1)))
                        for b in (2 * half, 2 * half + 1):
                            txl.ptx[TMA_G2S](
                                v_smem[piece * 2 + b].ptr_to(0, 0),
                                txl.address_of(v_map),
                                txl.int32(0),
                                sids[b] * 64,
                                head2,
                                bar,
                                txl.uint64(POLICY_EVICT_LAST),
                                pred=leader,
                            )
                        fill_piece(piece + half)
                    advance_pieces()

                def issue_q():
                    mk.take(q_empty_link, 0, at=(0, q_phase), owns=W(q_smem))
                    mk.take(launcher, 3 * task, owns=q_box(head, qblock))
                    txl.ptx[TMA_G2S](
                        q_smem.ptr_to(0, 0),
                        txl.address_of(q_map),
                        txl.int32(0),
                        qblock * 64,
                        head2,
                        txl.cuda.cvta_generic_to_shared(q_full.ptr_to([0])),
                        txl.uint64(POLICY_EVICT_FIRST),
                        pred=leader,
                    )
                    # Port: the source arms q_full before its copy (records/vsa_multishape/plan.md).
                    mk.give(q_full_link, 0, at=(0,), completion="target", tx=WS_Q_BYTES, pred=leader, owns=W(q_smem))

                if EARLY_ISSUE:
                    with txl.if_(task != cta), txl.then_():
                        issue_q()
                    txl.assign(q_phase, q_phase ^ 1)
                    with txl.if_(task == cta):
                        with txl.then_():
                            load_k_group(txl.int32(0), sids0)
                        with txl.else_():
                            load_k_group(txl.int32(0))
                else:
                    issue_q()
                    txl.assign(q_phase, q_phase ^ 1)
                    load_k_group(txl.int32(0))

                next_task = txl.local_scalar("int32", init=task + cta_stride)
                with txl.if_((next_task < task_count) & (leader != txl.uint32(0))), txl.then_():
                    next_head, next_qblock = task_coords(next_task)
                    txl.ptx[TMA_PREFETCH_L2](
                        txl.address_of(q_map), txl.int32(0), next_qblock * 64, next_head * 2
                    )
                    if PREFETCH_IDS:
                        line = txl.local_scalar("int32", init=0)
                        with txl.while_(line * 32 < list_topk + 32):
                            txl.ptx.prefetch.global_.L2(
                                q2k.ptr_to([next_task * list_topk + line * 32])
                            )
                            txl.assign(line, line + 1)
                with txl.if_(n_groups >= 2), txl.then_():
                    load_k_group(txl.int32(1))
                g = txl.local_scalar("int32", init=2)
                with txl.while_(g < n_groups):
                    if cross_alias:
                        load_k_group(g)
                        load_v_group(g - 2)
                    else:
                        load_v_group(g - 2)
                        load_k_group(g)
                    txl.assign(g, g + 1)
                with txl.if_(n_groups >= 2), txl.then_():
                    load_v_group(n_groups - 2)
                load_v_group(n_groups - 1)
                txl.assign(task, task + cta_stride)

        with r_mma:
            # TMEM is allocated, published and deallocated outside the roles' Tasks (records/vsa_multishape/plan.md).
            txl.ptx[TMEM_ALLOC](txl.address_of(tmem_mailbox[0]), txl.uint32(TMEM_COLS))
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            mma_task = mk.task("mma", cta)
            mma_task.__enter__()
            mk.take(launcher, role_id(0), owns=tm(0, 192) + s_upper(1, when=(n_stream1 > 0) if cross_alias else True)
                    + (R(q2k[:]), R(lens[:])))
            leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
            q_desc, qoff = encode(q_smem, "k")
            k_desc, koff = encode(k_smem[0], "k")
            v_desc, voff = encode(v_smem[0], "mn")
            q_phase = txl.local_scalar("int32", init=0)
            piece = txl.local_scalar("int32", init=0)
            piece_phase = txl.local_scalar("int32", init=0)
            spo_phase = [txl.local_scalar("int32", init=0), txl.local_scalar("int32", init=0)]
            if cross_alias:
                cbase = [txl.local_scalar("int32", init=0) for _ in range(4)]
                qk_gen = [txl.local_scalar("int32", init=0), txl.local_scalar("int32", init=0)]
            acc = [txl.local_scalar("int32", init=0), txl.local_scalar("int32", init=0)]
            task = txl.local_scalar("int32", init=cta)

            def piece_at(k):
                """(index, phase) of the piece k positions ahead of the current one (k < 4)."""
                ahead = piece + k
                wrapped = ahead >= WS_PIECES
                idx = txl.local_scalar(
                    "int32", init=txl.if_then_else(wrapped, ahead - WS_PIECES, ahead)
                )
                ph = txl.local_scalar(
                    "int32", init=txl.if_then_else(wrapped, piece_phase ^ 1, piece_phase)
                )
                return idx, ph

            def advance_pieces(n):
                txl.assign(piece, piece + n)
                with txl.if_(piece >= WS_PIECES), txl.then_():
                    txl.assign(piece, piece - WS_PIECES)
                    txl.assign(piece_phase, piece_phase ^ 1)

            def commit(link, stage, owns):
                mk.give(link, stage, at=(stage,), completion="tcgen05", pred=leader, owns=owns)

            def release_piece(index):
                mk.give(kv_empty_link, index, at=(index,), completion="tcgen05", pred=leader, owns=piece_of(index))

            def v_off(k16):
                return voff(k16 % 4) + (k16 // 4) * 2 * WS_BLOCK16

            def issue_qk_half(s, k_piece, lo, hi):
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    for k16 in range(lo, hi):
                        txl.ptx[MMA_WS_F16](
                            txl.cast(tmem_base + s * 128, "uint32"),
                            desc_at(q_desc, qoff(k16)),
                            desc_at(k_desc, k_piece * WS_PIECE16 + koff(k16)),
                            txl.uint32(QK_WS_IDESC),
                            txl.cast(k16 != 0, "bool"),
                            txl.uint64(0),
                        )

            def issue_pv_part(s, v_piece, lo, hi, accumulate):
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    for k16 in range(lo, hi):
                        p_addr = (
                            tmem_base + 64 + (1 - s) * 128 + k16 * 8
                            if cross_alias
                            else tmem_base + s * 128 + k16 * 8
                        )
                        txl.ptx[MMA_WS_F16](
                            txl.cast(tmem_base + 256 + s * 128, "uint32"),
                            txl.cast(p_addr, "uint32"),
                            desc_at(v_desc, v_piece * WS_PIECE16 + v_off(k16)),
                            txl.uint32(PV_WS_IDESC),
                            txl.cast(accumulate != 0 if k16 == 0 else True, "bool"),
                            txl.uint64(0),
                        )

            def issue_qk(s, k0, k0p, k1, k1p, o_held=False):
                """QK over the K group in pieces k0 (band 0) and k1 (band 1).  Each band is
                waited for right before its four k-steps, so band 0's MMAs run while band 1
                is still landing, and each piece is released as soon as its k-steps issue."""
                tok = iket_range("mma-wait-kv")
                mk.take(kv_full_link, k0, at=(k0, k0p), owns=piece_of(k0))
                iket_end(tok)
                issue_qk_half(s, k0, 0, 4)
                release_piece(k0)
                tok = iket_range("mma-wait-kv")
                mk.take(kv_full_link, k1, at=(k1, k1p), owns=piece_of(k1))
                iket_end(tok)
                issue_qk_half(s, k0, 4, 8)
                # Without cross aliasing the commit also covers the PV before it: O travels with S (records/vsa_multishape/plan.md).
                commit(score_full_link, s, s_lower(s) + s_upper(s) + (o_cols(s) if o_held else ()))
                release_piece(k1)

            def issue_pv(s, v0, v0p, v1, v1p, phase, last=False):
                """PV over the V group in pieces v0 (blocks 0/1) and v1 (blocks 2/3)."""
                issue_pv_part(s, v0, 0, 4, acc[s])
                release_piece(v0)
                tok = iket_range("mma-wait-kv")
                mk.take(kv_full_link, v1, at=(v1, v1p), owns=piece_of(v1))
                iket_end(tok)
                issue_pv_part(s, v0, 4, 6, acc[s])
                # P's last fragment; with cross aliasing after the task's last P also S[s]'s lower half (records/vsa_multishape/plan.md).
                mk.take(p_last_link, s, at=(s, phase), owns=p_tail(s) + (
                    s_lower(s) + (s_upper(0, when=n_stream1 == 0) if s == 0 else ()) if cross_alias and last else ()))
                # Port (b64.mma_plast): the last P fragment came from the softmax threads' tcgen05.st (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                issue_pv_part(s, v0, 6, 8, acc[s])

            def prologue_qk(s):
                k0, k0p = piece_at(0)
                k1, k1p = piece_at(1)
                issue_qk(s, k0, k0p, k1, k1p)
                advance_pieces(2)

            if cross_alias:

                def step(s):
                    """QK for stream s's next stage, then its pending PV."""
                    k0, k0p = piece_at(0)
                    k1, k1p = piece_at(1)
                    v0, v0p = piece_at(2)
                    v1, v1p = piece_at(3)
                    k = qk_gen[s]
                    # S[s]'s lower half; stream 0's first also its upper half, which no P of stream 1 uses.
                    mk.take(s_free_link, s * 2 + (k & 1), at=(s * 2 + (k & 1), (txl.if_then_else((k & 1) == 0, cbase[s * 2], cbase[s * 2 + 1]) + (k >> 1)) & 1), owns=s_lower(s) + (s_upper(s, when=k == 0) if s == 0 else ()))
                    # Port (b64.mma_s_free): the softmax threads loaded S with tcgen05.ld (records/vsa_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    tok = iket_range("mma-issue-qk")
                    issue_qk(s, k0, k0p, k1, k1p)
                    iket_end(tok)
                    txl.assign(qk_gen[s], qk_gen[s] + 1)
                    tok = iket_range("mma-wait-kv")
                    mk.take(kv_full_link, v0, at=(v0, v0p), owns=piece_of(v0))
                    iket_end(tok)
                    tok = iket_range("mma-wait-p")
                    mk.take(p_first_link, s, at=(s, spo_phase[s]), owns=p_head(s) + o_cols(s))
                    iket_end(tok)
                    # Port (b64.mma_p): P and the rescaled O came from the softmax and correction threads (records/vsa_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    tok = iket_range("mma-issue-pv")
                    issue_pv(s, v0, v0p, v1, v1p, spo_phase[s])
                    # O; after the stream's second-to-last PV also the other stream's U, where its last P goes
                    # (records/vsa_multishape/plan.md).
                    commit(pv_done_link, s, o_cols(s) + s_upper(1 - s, when=(qk_gen[s] == txl.if_then_else(s == 0, n_stream0, n_stream1) - 1) & reuse_peer(s)))
                    release_piece(v1)
                    iket_end(tok)
                    txl.assign(spo_phase[s], spo_phase[s] ^ 1)
                    txl.assign(acc[s], 1)
                    advance_pieces(4)
            else:

                def step(s):
                    """PV for stream s's pending stage, then QK for its next stage."""
                    v0, v0p = piece_at(0)
                    v1, v1p = piece_at(1)
                    k0, k0p = piece_at(2)
                    k1, k1p = piece_at(3)
                    tok = iket_range("mma-wait-kv")
                    mk.take(kv_full_link, v0, at=(v0, v0p), owns=piece_of(v0))
                    iket_end(tok)
                    tok = iket_range("mma-wait-p")
                    mk.take(p_first_link, s, at=(s, spo_phase[s]), owns=p_head(s) + o_cols(s))
                    iket_end(tok)
                    # Port (b64.mma_p2): P and the rescaled O came from the softmax and correction threads (records/vsa_multishape/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    tok = iket_range("mma-issue")
                    issue_pv(s, v0, v0p, v1, v1p, spo_phase[s])
                    release_piece(v1)
                    iket_end(tok)
                    tok = iket_range("mma-issue")
                    issue_qk(s, k0, k0p, k1, k1p, o_held=True)
                    iket_end(tok)
                    txl.assign(spo_phase[s], spo_phase[s] ^ 1)
                    txl.assign(acc[s], 1)
                    advance_pieces(4)

            def tail(s):
                v0, v0p = piece_at(0)
                v1, v1p = piece_at(1)
                tok = iket_range("mma-wait-kv")
                mk.take(kv_full_link, v0, at=(v0, v0p), owns=piece_of(v0))
                iket_end(tok)
                tok = iket_range("mma-wait-p")
                mk.take(p_first_link, s, at=(s, spo_phase[s]), owns=p_head(s) + o_cols(s))
                iket_end(tok)
                # Port (b64.mma_p3): P and the rescaled O came from the softmax and correction threads (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                issue_pv(s, v0, v0p, v1, v1p, spo_phase[s], last=True)
                if cross_alias:
                    commit(pv_done_link, s, s_upper(1, when=n_stream1 == 0) if s == 0 else ())
                commit(oacc_full_link, s, o_cols(s))
                release_piece(v1)
                advance_pieces(2)
                txl.assign(spo_phase[s], spo_phase[s] ^ 1)

            with txl.while_(task < task_count):
                txl.assign(acc[0], 0)
                txl.assign(acc[1], 0)
                if cross_alias:
                    txl.assign(qk_gen[0], 0)
                    txl.assign(qk_gen[1], 0)
                tok = iket_range("mma-wait-q")
                mk.take(q_full_link, 0, at=(0, q_phase), owns=W(q_smem))
                iket_end(tok)
                txl.assign(q_phase, q_phase ^ 1)
                prologue_qk(0)
                with txl.if_(n_groups >= 2), txl.then_():
                    prologue_qk(1)
                pairs = (n_groups - 2) >> 1
                pair = txl.local_scalar("int32", init=0)
                with txl.while_(pair < pairs):
                    step(0)
                    step(1)
                    txl.assign(pair, pair + 1)

                with txl.if_((n_groups >= 3) & (((n_groups - 2) & 1) != 0)), txl.then_():
                    step(0)
                mk.give(q_empty_link, 0, at=(0,), completion="tcgen05", pred=leader, owns=W(q_smem))
                with txl.if_(n_groups >= 2):
                    with txl.then_():
                        with txl.if_((n_groups & 1) == 0):
                            with txl.then_():
                                tail(0)
                                tail(1)
                            with txl.else_():
                                tail(1)
                                tail(0)
                    with txl.else_():
                        tail(0)
                if cross_alias:
                    for s_, n_s_ in ((0, n_stream0), (1, n_stream1)):
                        txl.assign(cbase[s_ * 2], cbase[s_ * 2] + ((n_s_ + 1) >> 1))
                        txl.assign(cbase[s_ * 2 + 1], cbase[s_ * 2 + 1] + (n_s_ >> 1))
                txl.assign(task, task + cta_stride)
            mma_task.__exit__(None, None, None)

            txl.ptx[TMEM_RELINQUISH]()
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(allocated, tmem_mailbox.ptr_to([0]))
            txl.ptx[TMEM_DEALLOC](allocated, txl.uint32(TMEM_COLS))

        with r_softmax:
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            s = txl.if_then_else(warp < 4, 0, 1)
            softmax_task = mk.task("softmax", (cta, s))
            softmax_task.__enter__()
            mk.take(launcher, role_id(2), owns=(R(q2k[:]), R(lens[:])))
            local_warp = warp & 3
            half = local_warp >> 1
            tid128 = tid & 127
            row_hi = txl.shift_left(txl.cast(local_warp * 32, "uint32"), txl.uint32(16))
            n_s = txl.if_then_else(s == 0, n_stream0, n_stream1)
            score_phase = txl.local_scalar("int32", init=0)
            if cross_alias:
                pbase = [txl.local_scalar("int32", init=0) for _ in range(2)]
                stats_phase = txl.local_scalar("int32", init=1)

                pv_phase = txl.local_scalar("int32", init=1)
            else:
                stats_phase = txl.local_scalar("int32", init=1)
            row_max = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            row_sum = txl.local_scalar("float32", init=txl.float32(0.0))
            task = txl.local_scalar("int32", init=cta)

            if not full_blocks:
                cur_sid = [txl.local_scalar("int32", init=0) for _ in range(2)]
                cur_len = [txl.local_scalar("int32", init=64) for _ in range(2)]

                def prefetch_sid(g_next, list_base_next):
                    for c in range(2):
                        b = g_next * WS_GROUP + half + 2 * c
                        txl.assign(
                            cur_sid[c], ld_i32(q2k, list_base_next + txl.min(b, list_topk - 1))
                        )

                def prefetch_len():
                    for c in range(2):
                        txl.assign(cur_len[c], ld_i32(lens, cur_sid[c]))

            def consume(g, first, list_base):
                tok = iket_range("sm-wait-s")
                # Without cross aliasing the score commit carries O once a PV preceded it (records/vsa_multishape/plan.md).
                carried = () if first or cross_alias else o_cols(s, local_warp)
                mk.take(score_full_link, s, at=(s, score_phase), owns=s_lower(s, local_warp) + s_upper(s, local_warp) + carried)
                iket_end(tok)
                if cross_alias:
                    # The stream's last group of the task: S[s]'s lower half goes to the MMA with the last P.
                    last = (g >> 1) == txl.if_then_else(s == 0, n_stream0, n_stream1) - 1
                    reuse = last & reuse_peer(s)
                # Port (b64.s_full): S was written by the QK the commit tracks (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                if not cross_alias:
                    # Port (b64.relay): the relay of the PV's completion to the correction's rescale (the statistics arrive
                    # below) (records/vsa_multishape/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                tok_c = iket_range("sm-compute")
                tok_a = iket_range("sm-ldmax")
                score = txl.alloc_local((128,), "float32")
                for chunk in range(4):
                    tmem_load32_at(score, chunk * 32, tmem_base + s * 128 + chunk * 32 + row_hi)
                if not complete_groups:
                    lens_local = []
                    for c in range(2):
                        b = g * WS_GROUP + half + 2 * c
                        if full_blocks:
                            length = txl.if_then_else(b < list_topk, 64, 0)
                        else:
                            length = txl.if_then_else(b < list_topk, cur_len[c], 0)
                        lens_local.append(txl.local_scalar("int32", init=length))
                if not full_blocks:
                    prefetch_sid(g + 2, list_base)
                if not complete_groups:
                    with txl.if_((lens_local[0] < 64) | (lens_local[1] < 64)), txl.then_():
                        apply_column_mask(score, lens_local[0], lens_local[1])

                old_scale = txl.local_scalar("float32", init=txl.float32(0.0))
                new_max = txl.local_scalar("float32")
                max_safe = txl.local_scalar("float32")
                if first:
                    tile_max = reduce_max_128(score)
                    txl.assign(new_max, tile_max)
                    txl.assign(
                        max_safe, txl.if_then_else(tile_max != txl.float32(NEG_INF), tile_max, 0.0)
                    )
                else:
                    tile_max = reduce_max_128(score, row_max)
                    txl.assign(new_max, tile_max)
                    txl.assign(
                        max_safe, txl.if_then_else(new_max != txl.float32(NEG_INF), new_max, 0.0)
                    )
                    delta = txl.local_scalar("float32")
                    txl.ptx.sub.f32(delta, row_max, max_safe)
                    delta_scaled = txl.local_scalar("float32")
                    txl.ptx.mul.f32(delta_scaled, delta, scale_log2)
                    txl.assign(old_scale, exp2(delta_scaled))
                    with txl.if_(delta_scaled >= txl.float32(-8.0)), txl.then_():
                        txl.assign(new_max, row_max)
                        txl.assign(max_safe, row_max)
                        txl.assign(old_scale, txl.float32(1.0))
                if cross_alias:
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    # Port (b64.s_free): the S loads are ordered before S is freed (records/vsa_multishape/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(s_free_link, s * 2 + ((g >> 1) & 1), at=(s * 2 + ((g >> 1) & 1),), owns=s_lower(s, local_warp, last == txl.bool(False)) + s_upper(s, local_warp, n_stream1 > 0))
                iket_end(tok_a)
                tok = iket_range("sm-wait-stats")
                mk.take(stats_free_link, s, at=(s, stats_phase), owns=stats_cells(s, local_warp))
                iket_end(tok)
                txl.assign(stats_phase, stats_phase ^ 1)
                if not first:
                    st_stats(s * 128 + tid128, old_scale)
                mk.give(stats_link, s * 4 + local_warp, at=(3 + s * 4 + local_warp,), owns=stats_cells(s, local_warp) + carried)
                if not full_blocks:
                    prefetch_len()
                tok_b = iket_range("sm-exp-pstore")

                negative_max = txl.local_scalar("float32")
                txl.ptx.mul.f32(negative_max, max_safe, -scale_log2)
                # Port (b64.pin_last): without cross aliasing the last fragment's FMAs follow its spo_empty arrive
                # (records/vsa_multishape/plan.md).
                for pair in range(64 if cross_alias else 48):
                    base_idx = pair * 2
                    packed(
                        "fma.rn.f32x2",
                        score,
                        base_idx,
                        score[base_idx],
                        score[base_idx + 1],
                        scale_log2,
                        scale_log2,
                        negative_max,
                        negative_max,
                    )
                if cross_alias:
                    for fragment in range(4):
                        for pair in range(16):
                            base_idx = fragment * 32 + pair * 2
                            if emulate_pair(fragment, pair):
                                ex2_emulation_2(score, base_idx)
                            else:
                                txl.assign(score[base_idx], exp2(score[base_idx]))
                                txl.assign(score[base_idx + 1], exp2(score[base_idx + 1]))
                    for fragment in range(4):
                        packed_p = txl.alloc_local((16,), "uint32")
                        for pair in range(16):
                            base_idx = fragment * 32 + pair * 2
                            txl.ptx.cvt.rn.bf16x2.f32(
                                packed_p[pair], score[base_idx + 1], score[base_idx]
                            )
                        if fragment == 0:
                            mk.take(pv_done_link, s, at=(s, pv_phase), owns=s_upper(1 - s, local_warp, reuse))
                            txl.assign(pv_phase, pv_phase ^ 1)

                            with txl.if_((s == 1) | (g + 1 < n_groups)), txl.then_():
                                peer_gen = txl.local_scalar(
                                    "int32",
                                    init=(g >> 1)
                                    + txl.if_then_else((s == 1) & (g + 1 < n_groups), 1, 0),
                                )
                                peer_par = peer_gen & 1
                                mk.take(s_free_link, (1 - s) * 2 + peer_par, at=((1 - s) * 2 + peer_par, (txl.if_then_else(peer_par == 0, pbase[0], pbase[1]) + (peer_gen >> 1)) & 1), owns=s_upper(1 - s, local_warp, reuse == txl.bool(False)))
                            # Port (b64.p_wait): the previous PV read P, the peer stream loaded its S (records/vsa_multishape/plan.md).
                            txl.ptx.tcgen05.fence__after_thread_sync()
                        tmem_store16(
                            packed_p, tmem_base + 64 + (1 - s) * 128 + fragment * 16 + row_hi
                        )
                        if fragment == 2:
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            # Port (b64.p_publish): the stores are ordered before P is published (records/vsa_multishape/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(p_first_link, s, at=(s,), owns=p_head(s, local_warp))
                else:
                    for fragment in range(4):
                        for pair in range(16):
                            base_idx = fragment * 32 + pair * 2
                            if emulate_pair(fragment, pair):
                                ex2_emulation_2(score, base_idx)
                            else:
                                txl.assign(score[base_idx], exp2(score[base_idx]))
                                txl.assign(score[base_idx + 1], exp2(score[base_idx + 1]))
                        packed_p = txl.alloc_local((16,), "uint32")
                        for pair in range(16):
                            base_idx = fragment * 32 + pair * 2
                            txl.ptx.cvt.rn.bf16x2.f32(
                                packed_p[pair], score[base_idx + 1], score[base_idx]
                            )
                        tmem_store16(packed_p, tmem_base + s * 128 + fragment * 16 + row_hi)
                        if fragment == 2:
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            # Port (b64.p_publish2): the stores are ordered before P is published (records/vsa_multishape/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            # Port (b64.pin_last): the last fragment's FMAs follow the arrive; a link's arrive returns
                            # no state to pin them with (records/vsa_multishape/plan.md).
                            mk.give(p_first_link, s, at=(s,), owns=p_head(s, local_warp))
                            last_negative_max = txl.local_scalar("float32", init=negative_max)
                            for pair in range(48, 64):
                                base_idx = pair * 2
                                packed(
                                    "fma.rn.f32x2",
                                    score,
                                    base_idx,
                                    score[base_idx],
                                    score[base_idx + 1],
                                    scale_log2,
                                    scale_log2,
                                    last_negative_max,
                                    last_negative_max,
                                )
                txl.ptx.tcgen05.wait__st.sync.aligned()
                if not cross_alias:
                    # Port (b64.wait_ld): the next QK overwrites the S columns this thread loaded (records/vsa_multishape/plan.md).
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                # Port (b64.p_last): likewise for the last fragment (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                iket_end(tok_b)
                txl.cuda.warp_sync()
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    mk.give(p_last_link, s, at=(s,), owns=p_tail(s, local_warp) + (
                        s_lower(s, local_warp, last) + s_upper(s, local_warp, n_stream1 == 0) if cross_alias else ()))
                iket_end(tok_c)
                tok_s = iket_range("sm-sum")
                txl.assign(row_sum, packed_sum_128(score, row_sum, old_scale, first))
                iket_end(tok_s)
                txl.assign(row_max, new_max)
                txl.assign(score_phase, score_phase ^ 1)

            if not full_blocks:
                prefetch_sid(s, txl.min(task, task_count - 1) * list_topk)
                prefetch_len()
            with txl.while_(task < task_count):
                list_base = txl.local_scalar("int32", init=task * list_topk)
                txl.assign(row_max, txl.float32(NEG_INF))
                txl.assign(row_sum, txl.float32(0.0))
                with txl.if_(n_s > 0), txl.then_():
                    consume(txl.local_scalar("int32", init=s), True, list_base)
                    k = txl.local_scalar("int32", init=1)
                    with txl.while_(k < n_s):
                        consume(txl.local_scalar("int32", init=s + 2 * k), False, list_base)
                        txl.assign(k, k + 1)
                    mk.take(stats_free_link, s, at=(s, stats_phase), owns=stats_cells(s, local_warp))
                    txl.assign(stats_phase, stats_phase ^ 1)
                    st_stats(s * 128 + tid128, row_sum)
                    st_stats(256 + s * 128 + tid128, row_max)
                    mk.give(stats_link, s * 4 + local_warp, at=(3 + s * 4 + local_warp,), owns=stats_cells(s, local_warp))
                if cross_alias:
                    peer_count = txl.if_then_else(s == 0, n_stream1, n_stream0)
                    txl.assign(pbase[0], pbase[0] + ((peer_count + 1) >> 1))
                    txl.assign(pbase[1], pbase[1] + (peer_count >> 1))

                if not full_blocks:
                    prefetch_sid(s, txl.min(task + cta_stride, task_count - 1) * list_topk)
                    prefetch_len()
                txl.assign(task, task + cta_stride)
            softmax_task.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))

        with r_correction:
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))
            tmem_base = txl.local_scalar("uint32", init=txl.uint32(0))
            txl.ptx.ld.shared.u32(tmem_base, tmem_mailbox.ptr_to([0]))
            c = warp - 8
            correction_task = mk.task("correction", cta)
            correction_task.__enter__()
            # The accumulators, which the first spo_empty arrivals give the MMA, and the exchange staging (records/vsa_multishape/plan.md).
            mk.take(launcher, role_id(3), owns=o_cols(0, c) + o_cols(1, c) + (W(xchg), R(q2k[:]), R(lens[:])))
            tid128 = tid & 127
            row_hi = txl.shift_left(txl.cast(c * 32, "uint32"), txl.uint32(16))
            pair_bar = txl.cast(11 + (c & 1), "uint32")
            partner = c ^ 2
            oacc_phase = txl.local_scalar("int32", init=0)
            if cross_alias:
                pv_corr_phase = txl.alloc_local((2,), "int32")
                txl.assign(pv_corr_phase[0], 0)
                txl.assign(pv_corr_phase[1], 0)
            task = txl.local_scalar("int32", init=cta)

            def o_free_arrive():
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                # Port (b64.corr_free): the O loads are ordered before O is freed (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(p_first_link, 0, at=(0,), owns=o_cols(0, c))
                with txl.if_(n_stream1 > 0), txl.then_():
                    mk.give(p_first_link, 1, at=(1,), owns=o_cols(1, c))

            def rescale_o(s, scale):
                for chunk in range(D // 16):
                    values = txl.alloc_local((16,), "float32")
                    address = tmem_base + 256 + s * 128 + chunk * 16 + row_hi
                    tmem_load16(values, address)
                    for pair in range(8):
                        base_idx = pair * 2
                        packed(
                            "mul.rn.f32x2",
                            values,
                            base_idx,
                            values[base_idx],
                            values[base_idx + 1],
                            scale,
                            scale,
                        )
                    tmem_store16(values, address)
                txl.ptx.tcgen05.wait__st.sync.aligned()

            o_free_arrive()
            with txl.while_(task < task_count):
                head, qblock = task_coords(task)
                g = txl.local_scalar("int32", init=0)
                with txl.while_(g < n_groups):
                    s = g & 1
                    # Without cross aliasing O comes with the statistics from the stream's second group on (records/vsa_multishape/plan.md).
                    mk.take(stats_link, s * 4 + c, at=(3 + s * 4 + c,), owns=stats_cells(s, c) + (() if cross_alias else o_cols(s, c, g >= 2)))
                    with txl.if_(g >= 2), txl.then_():
                        scale = ld_stats(s * 128 + tid128)
                        if cross_alias:
                            mk.take(pv_done_link, s, at=(s, pv_corr_phase[s]), owns=o_cols(s, c))
                            txl.assign(pv_corr_phase[s], pv_corr_phase[s] ^ 1)
                        # Port (b64.corr_pv): O was written by the PV (cross_alias: its commit; otherwise relayed by the softmax's
                        # statistics arrive) (records/vsa_multishape/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        ballot = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(
                            ballot, txl.ptx.pred(scale < txl.float32(1.0)), txl.uint32(0xFFFFFFFF)
                        )
                        with txl.if_(ballot != 0), txl.then_():
                            tok = iket_range("corr-rescale")
                            rescale_o(s, scale)
                            # Port (b64.corr_rescale): the rescale is ordered before O is freed (records/vsa_multishape/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            iket_end(tok)
                        mk.give(p_first_link, s, at=(s,), owns=o_cols(s, c))
                    mk.give(stats_free_link, s, at=(s,), owns=stats_cells(s, c))
                    txl.assign(g, g + 1)

                sums = [txl.local_scalar("float32", init=txl.float32(0.0)) for _ in range(2)]
                maxes = [txl.local_scalar("float32", init=txl.float32(NEG_INF)) for _ in range(2)]
                mk.take(stats_link, 0 * 4 + c, at=(3 + 0 * 4 + c,), owns=stats_cells(0, c))
                txl.assign(sums[0], ld_stats(tid128))
                txl.assign(maxes[0], ld_stats(256 + tid128))
                mk.give(stats_free_link, 0, at=(0,), owns=stats_cells(0, c))
                with txl.if_(n_stream1 > 0), txl.then_():
                    mk.take(stats_link, 1 * 4 + c, at=(3 + 1 * 4 + c,), owns=stats_cells(1, c))
                    txl.assign(sums[1], ld_stats(128 + tid128))
                    txl.assign(maxes[1], ld_stats(384 + tid128))
                    mk.give(stats_free_link, 1, at=(1,), owns=stats_cells(1, c))
                valid = [(sums[i] != txl.float32(0.0)) & (sums[i] == sums[i]) for i in range(2)]
                rm = [txl.if_then_else(valid[i], maxes[i], txl.float32(NEG_INF)) for i in range(2)]
                m_half = txl.local_scalar("float32")
                txl.ptx.max.f32(m_half, rm[0], rm[1])
                m_half_safe = txl.local_scalar(
                    "float32", init=txl.if_then_else(m_half != txl.float32(NEG_INF), m_half, 0.0)
                )
                w = [
                    txl.local_scalar(
                        "float32",
                        init=txl.if_then_else(
                            valid[i], exp2((rm[i] - m_half_safe) * scale_log2), 0.0
                        ),
                    )
                    for i in range(2)
                ]
                sum_half = txl.local_scalar("float32", init=sums[0] * w[0] + sums[1] * w[1])

                txl.ptx.st.shared.f32(xchg.ptr_to([partner * 1024 + lane * 2]), sum_half)
                txl.ptx.st.shared.f32(xchg.ptr_to([partner * 1024 + lane * 2 + 1]), m_half)
                txl.ptx.bar.sync(pair_bar, txl.uint32(64))
                peer_sum = txl.local_scalar("float32")
                peer_max = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(peer_sum, xchg.ptr_to([c * 1024 + lane * 2]))
                txl.ptx.ld.shared.f32(peer_max, xchg.ptr_to([c * 1024 + lane * 2 + 1]))
                m_total = txl.local_scalar("float32")
                txl.ptx.max.f32(m_total, m_half, peer_max)
                m_total_safe = txl.if_then_else(m_total != txl.float32(NEG_INF), m_total, 0.0)
                own_w = txl.local_scalar(
                    "float32",
                    init=txl.if_then_else(
                        sum_half > txl.float32(0.0), exp2((m_half - m_total_safe) * scale_log2), 0.0
                    ),
                )
                peer_w = txl.local_scalar(
                    "float32",
                    init=txl.if_then_else(
                        peer_sum > txl.float32(0.0),
                        exp2((peer_max - m_total_safe) * scale_log2),
                        0.0,
                    ),
                )
                total = txl.local_scalar("float32", init=sum_half * own_w + peer_sum * peer_w)
                inv_total = txl.local_scalar(
                    "float32", init=txl.if_then_else(total > txl.float32(0.0), rcp(total), 0.0)
                )
                f = [txl.local_scalar("float32", init=w[i] * own_w * inv_total) for i in range(2)]

                txl.cuda.warp_sync()

                tok = iket_range("corr-wait-oacc")
                mk.take(oacc_full_link, 0, at=(0, oacc_phase), owns=o_cols(0, c))
                with txl.if_(n_stream1 > 0), txl.then_():
                    mk.take(oacc_full_link, 1, at=(1, oacc_phase), owns=o_cols(1, c))
                iket_end(tok)
                # Port (b64.corr_oacc): O was written by the PVs the commits track (records/vsa_multishape/plan.md).
                txl.ptx.tcgen05.fence__after_thread_sync()
                txl.assign(oacc_phase, oacc_phase ^ 1)
                tok = iket_range("corr-store")
                row = qblock * 64 + (c & 1) * 32 + lane
                out_row_base = (row * head_count + head) * (D // 2)
                # The thread's 64 output columns of its row (its partner's are the other 64).
                own_words = out_row_base + (c >> 1) * 32
                mk.take(launcher, 3 * task + 2, owns=W(out[own_words : own_words + 32]))

                own_lo = (c >> 1) * 64
                oth_lo = 64 - own_lo

                my_slot = c * 1024 + lane * 4
                peer_slot = partner * 1024 + lane * 4

                def load_combine(dim0, last):
                    """acc[0:32] = O0[dim0:dim0+32]*f0 (+ O1[...]*f1).  Both streams' 32-column
                    chunks are loaded back to back so each chunk costs one exposed TMEM round
                    trip (four per task instead of eight); the stream-0 chunk is scaled in place."""
                    acc = txl.alloc_local((32,), "float32")
                    tmem_load32(acc, tmem_base + 256 + dim0 + row_hi)
                    with txl.if_(n_stream1 > 0):
                        with txl.then_():
                            values1 = txl.alloc_local((32,), "float32")
                            tmem_load32(values1, tmem_base + 384 + dim0 + row_hi)
                            for pair in range(16):
                                idx = pair * 2
                                packed("mul.rn.f32x2", acc, idx, acc[idx], acc[idx + 1], f[0], f[0])
                                packed(
                                    "fma.rn.f32x2",
                                    acc,
                                    idx,
                                    values1[idx],
                                    values1[idx + 1],
                                    f[1],
                                    f[1],
                                    acc[idx],
                                    acc[idx + 1],
                                )
                        with txl.else_():
                            for pair in range(16):
                                idx = pair * 2
                                packed("mul.rn.f32x2", acc, idx, acc[idx], acc[idx + 1], f[0], f[0])
                    if last:
                        o_free_arrive()
                        if EARLY_TMEM_RELEASE:
                            with txl.if_(task + cta_stride >= task_count), txl.then_():
                                txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))
                    return acc

                for half in range(2):
                    acc_oth = load_combine(oth_lo + half * 32, False)
                    for j in range(8):
                        txl.ptx.st.shared.v4.f32(
                            xchg.ptr_to([my_slot + j * 128]),
                            acc_oth[j * 4],
                            acc_oth[j * 4 + 1],
                            acc_oth[j * 4 + 2],
                            acc_oth[j * 4 + 3],
                        )

                    acc_own = load_combine(own_lo + half * 32, half == 1)
                    txl.ptx.bar.sync(pair_bar, txl.uint32(64))
                    for half16 in range(2):
                        peer = txl.alloc_local((16,), "float32")
                        for j in range(4):
                            txl.ptx.ld.shared.v4.f32(
                                peer[j * 4],
                                peer[j * 4 + 1],
                                peer[j * 4 + 2],
                                peer[j * 4 + 3],
                                xchg.ptr_to([peer_slot + (half16 * 4 + j) * 128]),
                            )
                        for pair in range(8):
                            idx = half16 * 16 + pair * 2
                            packed(
                                "add.rn.f32x2",
                                acc_own,
                                idx,
                                acc_own[idx],
                                acc_own[idx + 1],
                                peer[pair * 2],
                                peer[pair * 2 + 1],
                            )
                        words = txl.alloc_local((8,), "uint32")
                        for pair in range(8):
                            idx = half16 * 16 + pair * 2
                            txl.ptx.cvt.rn.bf16x2.f32(words[pair], acc_own[idx + 1], acc_own[idx])
                        for j in range(2):
                            txl.ptx.st.global_.v4.b32(
                                out.ptr_to(
                                    [out_row_base + (own_lo + half * 32 + half16 * 16) // 2 + j * 4]
                                ),
                                words[j * 4],
                                words[j * 4 + 1],
                                words[j * 4 + 2],
                                words[j * 4 + 3],
                            )
                    if half == 0:
                        txl.ptx.bar.sync(pair_bar, txl.uint32(64))
                iket_end(tok)
                if cross_alias:
                    txl.assign(pv_corr_phase[0], pv_corr_phase[0] ^ 1)
                    with txl.if_(n_stream1 > 0), txl.then_():
                        txl.assign(pv_corr_phase[1], pv_corr_phase[1] ^ 1)
                txl.assign(task, task + cta_stride)
            correction_task.__exit__(None, None, None)
            if EARLY_TMEM_RELEASE:
                with txl.if_(cta >= task_count), txl.then_():
                    txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))
            else:
                txl.ptx.bar.arrive(txl.uint32(2), txl.uint32(416))

    def vsa_attn_blk64_ws(
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        out: txl.Tensor((txl.int64(),), "int32"),
        q2k: txl.Tensor((txl.int64(),), "int32"),
        lens: txl.Tensor((txl.int64(),), "int32"),
        num_tasks: "int32",
        num_blocks: "int32",
        num_heads: "int32",
        topk: "int32",
        num_ctas: "int32",
        scale_log2: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(block=16 * 32, grid=grid),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=resolve_backend_config(backend_config),
        )

        body(
            q_map,
            k_map,
            v_map,
            out,
            q2k,
            lens,
            num_tasks,
            num_blocks,
            num_heads,
            topk,
            num_ctas,
            scale_log2,
        )

    return txl.kernel()(vsa_attn_blk64_ws)
