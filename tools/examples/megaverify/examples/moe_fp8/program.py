# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MoE fp8 (original.py) decomposed into Tiles. records/moe_fp8/plan.md: why each Tile and boundary.

Tiles (j is a role's count of task records read, the task ring's position):
  route/reorder (cta) whole-CTA phases on the two sides of grid round 0
  gemm_begin (cta)    grid round 1, handed to the CTA's roles through its launcher
  load/mma/sfa/sfb (j, role owner) one source task record of that role
  math_record (j, cta, warp), math_g1 (j, cta), math_g2 (j, cta, warp)
  gemm_end (cta)      the CTA's role returns to grid round 2
  combine (cta)       grid round 2 to the exit arrival: tokens zeroed or summed
  reset (cta)         the elected last CTA's counter reset
The ticket claim, the setup and the TMEM allocation are the original's code, outside every Tile.
"""
import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk  # noqa: F401 -- installs the repo-local extension as txl.mk
from examples.moe_fp8.original import (
    A1_PACKS,
    A2_PACKS,
    A_STAGE_BYTES,
    B_STAGE_BYTES,
    BK,
    BM,
    BMP,
    BN,
    BNH,
    BULK_G2S,
    COMMIT,
    EVICT_NORMAL,
    FIN_G,
    FIN_RPP,
    FP8_MAX,
    HALF_A_BYTES,
    HIDDEN,
    IDESC_H_IDS,
    IDESC_IDS,
    INTER,
    KB1,
    KB2,
    KPACK,
    MATH_WARP0,
    MMA,
    NCONS,
    NT1,
    NT2,
    NUM_LOCAL,
    NWARPS,
    PAIR,
    REGS_MATH,
    REGS_WG0,
    ROW_CHUNKS,
    SF_DESC_BASE,
    SF_TILE_BYTES,
    SFA_TMEM_COL,
    SFB_TMEM_COL,
    STAGES,
    TASK_RING,
    TMA_2SM,
    TMEM_LD32,
    TOPK,
    UTCCP,
    _cfg,
    _num_ctas,
    emit_route_token,
    f32,
    i32,
    iket_end,
    iket_range,
    shfl_idx,
    u32,
    ue8m0_pack4,
    with_smem_addr,
)

R, W, ADD, APPEND = (mk.permission.R, mk.permission.W, mk.permission.ADD,
                     mk.permission.APPEND)
BOTH = (0, PAIR)


# CUDA helpers the kernel calls (tirx-lite's low-level IR contract).
ALLOWED_FUNC_CALLS = ()


def build_kernel(num_ctas, *, backend_config=None):
    ctas_per_warp = (num_ctas + NWARPS - 1) // NWARPS
    P_SHAPE = txl.int32()

    @txl.kernel(allowed_func_calls=ALLOWED_FUNC_CALLS)
    def moe_mega(
        logits: txl.Tensor((txl.int64(),), "float32"),
        bias: txl.Tensor((txl.int64(),), "bfloat16"),
        hs_scale: txl.Tensor((txl.int64(),), "float32"),
        w1s: txl.Tensor((txl.int64(),), "float32"),
        w2s: txl.Tensor((txl.int64(),), "float32"),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        route_id: txl.Tensor((txl.int64(),), "int32"),
        route_w: txl.Tensor((txl.int64(),), "float32"),
        tok_cnt: txl.Tensor((txl.int64(),), "int32"),
        cnt_cta: txl.Tensor((txl.int64(),), "int32"),
        cnt_warp: txl.Tensor((txl.int64(),), "int32"),
        sorted_token: txl.Tensor((txl.int64(),), "int32"),
        pos_of: txl.Tensor((txl.int64(),), "int32"),
        sorted_w: txl.Tensor((txl.int64(),), "float32"),
        a1p: txl.Tensor((txl.int64(),), "uint32"),
        a1h: txl.Tensor((txl.int64(),), "uint32"),
        a2p: txl.Tensor((P_SHAPE // BM * A2_PACKS * 32 * 4 * 4,), "uint8"),
        a2h: txl.Tensor((P_SHAPE // (BM // 2) * A2_PACKS * 32 * 4 * 4,), "uint8"),
        act: txl.Tensor((P_SHAPE * INTER,), "float8_e4m3fn"),
        hidden: txl.Tensor((txl.int64(),), "float8_e4m3fn"),
        ap: txl.Tensor((txl.int64(),), "float8_e4m3fn"),
        partial: txl.Tensor((P_SHAPE * HIDDEN,), "float8_e4m3fn"),
        task_ctr: txl.Tensor((txl.int64(),), "uint32"),
        done: txl.Tensor((txl.int64(),), "uint32"),
        sync_ctr: txl.Tensor((txl.int64(),), "uint32"),
        fin_list: txl.Tensor((txl.int64(),), "int32"),
        tm_ap: txl.Ptr(txl.TensorMap),
        tm_w1: txl.Ptr(txl.TensorMap),
        tm_w2: txl.Ptr(txl.TensorMap),
        tm_act: txl.Ptr(txl.TensorMap),
        tm_ap64: txl.Ptr(txl.TensorMap),
        tm_act64: txl.Ptr(txl.TensorMap),
        tm_w1h: txl.Ptr(txl.TensorMap),
        T: "int32",
        P: P_SHAPE,
        MAXMT: "int32",
        offset: "int32",
        rsf: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_ctas, block=NWARPS * 32, cluster=(PAIR,)),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )
        cta = txl.cta_id()
        crank = txl.cuda.cluster_cta_id("x")
        is_leader = crank == 0
        warp = txl.warp_id()
        lane = txl.lane_id()
        tid = txl.thread_id()

        smem = txl.smem_pool()
        a_tile0 = smem.alloc((STAGES, BM, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        a_tile1 = smem.alloc((STAGES, BM, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        b_tile0 = smem.alloc((STAGES, BNH, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        b_tile1 = smem.alloc((STAGES, BNH, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        a_tiles = (a_tile0, a_tile1)
        b_tiles = (b_tile0, b_tile1)
        sfa_tile = smem.alloc((STAGES, BM), txl.u32, align=16)

        sfb_tile = smem.alloc((STAGES, BN), txl.u32, align=16)
        s_cnt = smem.alloc((32,), txl.i32, align=16)
        s_base = smem.alloc((32,), txl.i32, align=16)
        s_ecnt = smem.alloc((32,), txl.i32, align=16)
        s_eoff = smem.alloc((32,), txl.i32, align=16)
        s_mpre = smem.alloc((33,), txl.i32, align=16)
        s_ptot = smem.alloc((NWARPS, 32), txl.i32, align=16)
        s_ppre = smem.alloc((NWARPS, 32), txl.i32, align=16)
        s_task = smem.alloc((TASK_RING, 8), txl.i32, align=16)
        s_amax = smem.alloc((512,), txl.f32, align=16)

        s_epi = smem.alloc((NWARPS - MATH_WARP0, 16, 36), txl.u32, align=16)
        tmem_slot = smem.alloc((1,), txl.u32, align=4)

        full_bar = txl.TMABar(smem, STAGES * KPACK)
        empty_bar = txl.TCGen05Bar(smem, STAGES * KPACK)
        sf_bar = txl.MBarrier(smem, STAGES)

        sfempty_bar = txl.TCGen05Bar(smem, STAGES)

        sfa_bar = txl.TMABar(smem, STAGES)
        tfull_bar = txl.TCGen05Bar(smem, 1)
        tempty_bar = txl.MBarrier(smem, 1)
        task_full = txl.MBarrier(smem, TASK_RING)
        task_empty = txl.MBarrier(smem, TASK_RING)

        roles = txl.specialize(chain_dispatch=True)
        control_regs = roles.register_scope("control", warps=range(4), regs=REGS_WG0)
        prod_role = roles.role("prod", warps=[0], register_scope=control_regs)
        mma_role = roles.role("mma", warps=[1], register_scope=control_regs)
        aux_role = roles.role("aux", warps=[2, 3], register_scope=control_regs)
        math_role = roles.role(
            "math", warps=range(MATH_WARP0, NWARPS), regs=REGS_MATH
        )

        # ---- setup: the original's, outside every Tile -----------------------------------------------
        txl.ptx.barrier.cluster.arrive.relaxed.aligned()
        txl.ptx.barrier.cluster.wait.acquire.aligned()
        with txl.if_(warp == 1), txl.then_():
            with txl.if_(lane == 0), txl.then_():
                for s in range(STAGES * KPACK):
                    txl.ptx.mbarrier.init.shared.b64(full_bar.ptr_to([s]), txl.uint32(1))
                    txl.ptx.mbarrier.init.shared.b64(empty_bar.ptr_to([s]), txl.uint32(1))
                for s in range(STAGES):
                    txl.ptx.mbarrier.init.shared.b64(sf_bar.ptr_to([s]), txl.uint32(2 * PAIR))
                    txl.ptx.mbarrier.init.shared.b64(sfempty_bar.ptr_to([s]), txl.uint32(1))
                    txl.ptx.mbarrier.init.shared.b64(sfa_bar.ptr_to([s]), txl.uint32(1))
                for s in range(1):
                    txl.ptx.mbarrier.init.shared.b64(tfull_bar.ptr_to([s]), txl.uint32(1))

                    txl.ptx.mbarrier.init.shared.b64(
                        tempty_bar.ptr_to([s]), txl.uint32(PAIR * (NWARPS - MATH_WARP0))
                    )
                for s in range(TASK_RING):
                    txl.ptx.mbarrier.init.shared.b64(task_full.ptr_to([s]), txl.uint32(1))
                    txl.ptx.mbarrier.init.shared.b64(task_empty.ptr_to([s]), txl.uint32(NCONS))
                txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp == 2), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
                txl.address_of(tmem_slot[0]), txl.uint32(512)
            )
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"]()
        with txl.if_(warp == 0), txl.then_():
            with txl.if_(lane == 0), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(tm_ap))
                txl.ptx.prefetch.tensormap(txl.address_of(tm_w1))
                txl.ptx.prefetch.tensormap(txl.address_of(tm_w2))
                txl.ptx.prefetch.tensormap(txl.address_of(tm_act))
                txl.ptx.prefetch.tensormap(txl.address_of(tm_ap64))
                txl.ptx.prefetch.tensormap(txl.address_of(tm_act64))
                txl.ptx.prefetch.tensormap(txl.address_of(tm_w1h))
        # ---- boundaries -----------------------------------------------------------------------------
        launcher = mk.link()
        # The ticket: the scheduler's word, reset by CTA 0's thread 0 before any claim. The same thread hands it to
        # its route Tile, whose grid round 0 gives every CTA an ADD share for the claims.
        ticket_reset = W(task_ctr[0:txl.cast(txl.And(cta == 0, tid == 0), "int32")])
        ticket_ready = ADD(task_ctr[0:1])
        with txl.if_(cta == 0), txl.then_():
            with txl.if_(tid == 0), txl.then_():
                with mk.task("ticket", cta):
                    mk.take(launcher, 0, owns=W(task_ctr[0:2]))
                    txl.ptx.st.global_.u32(task_ctr.ptr_to([0]), txl.uint32(0))
                    txl.ptx.st.global_.u32(task_ctr.ptr_to([1]), txl.uint32(0))
                    mk.give(launcher, 0, owns=W(task_ctr[0:2]))
        # The CTA barrier bar.sync 0 where thread 0's grid rounds reach every thread, and where the math
        # warps' partial pieces reach thread 0.
        cta_join = mk.link(mk.contracts.NamedBarrier, count=NWARPS * 32, rendezvous=True)
        grid = mk.link(mk.contracts.Counter, sync_ctr, sense=True)
        done_b = mk.link(mk.contracts.Counter, done)
        exit_b = mk.link(mk.contracts.Counter, task_ctr)
        # The source's CTA scope (W-scope), but record_peer: the source arrives .release.cluster, so the link is at
        # cluster scope (its wait .acquire.cluster, the source's .acquire.cta) (records/moe_fp8/plan.md).
        record = mk.link(mk.contracts.Mbarrier, task_full)
        record_peer = mk.link(mk.contracts.Mbarrier, task_full, remote=1, scope="cluster")
        record_free = mk.link(mk.contracts.Mbarrier, task_empty, remote=0)
        stage_full = mk.link(mk.contracts.Mbarrier, full_bar, remote=0)
        stage_free = mk.link(mk.contracts.Mbarrier, empty_bar, cta_group=2, cta_mask=3)
        sfa_loaded = mk.link(mk.contracts.Mbarrier, sfa_bar)
        scales_ready = mk.link(mk.contracts.Mbarrier, sf_bar, remote=0)
        scales_free = mk.link(mk.contracts.Mbarrier, sfempty_bar, cta_group=2, cta_mask=3)
        acc_full = mk.link(mk.contracts.Mbarrier, tfull_bar, cta_group=2, cta_mask=3)
        acc_free = mk.link(mk.contracts.Mbarrier, tempty_bar, remote=0)

        def stage_tiles(stage, sub, kind=W, ctas=None):
            return (kind(a_tiles[sub][stage], ctas=ctas), kind(b_tiles[sub][stage], ctas=ctas))

        def scale_tiles(stage, kind=W, ctas=None):
            return (kind(sfa_tile[stage], ctas=ctas), kind(sfb_tile[stage], ctas=ctas))

        # The TMEM-scale area travels with the accumulator: a task's scale copies follow its acc_free take, which
        # comes after the previous task's MMAs completed (their commit to tfull, the math warps' tempty arrivals).
        acc_pair = (W((tmem_slot, 0, BN), ctas=BOTH), W((tmem_slot, SFA_TMEM_COL, SFB_TMEM_COL + 8), ctas=BOTH))

        # The launch's gives of the rings' first cycles: a fresh barrier's previous phase is complete.
        for s in range(TASK_RING):
            mk.give(record_free, s - TASK_RING, at=(s, 1), owns=W(s_task[s], ctas=BOTH),
                        completion="init")
        for slot in range(STAGES * KPACK):
            mk.give(stage_free, slot - STAGES * KPACK, at=(slot, 1),
                        owns=stage_tiles(slot // KPACK, slot % KPACK, ctas=BOTH), completion="init")
        for s in range(STAGES):
            mk.give(scales_free, s - STAGES, at=(s, 1), owns=scale_tiles(s, ctas=BOTH), completion="init")
        mk.give(acc_free, -1, at=(0, 1), owns=acc_pair, completion="init")
        # The host zeros task_ctr for the first launch, and the elected last
        # CTA resets word 3 before every subsequent launch.  Declare that
        # launch value explicitly; this marker emits no device instruction.
        mk.give(exit_b, -1, at=(3, 0), owns=(), completion="init")

        # ---- what each phase writes and reads ----------------------------------------------------------
        # Outputs written by every CTA at data-dependent positions are APPEND shares (records/moe_fp8/plan.md); they become R
        # at the grid meeting after the phase.
        reorder_inputs = (R(hs_scale), R(hidden))
        route_written = (APPEND(route_id), APPEND(route_w), APPEND(tok_cnt), APPEND(cnt_cta),
                         APPEND(cnt_warp), APPEND(fin_list), ADD(task_ctr[2:3]))
        route_ready = tuple(R(p.value) for p in route_written)
        reorder_written = (APPEND(sorted_token), APPEND(pos_of), APPEND(sorted_w), APPEND(a1p),
                           APPEND(a1h), APPEND(ap))
        reorder_carried = tuple(R(p.value) for p in reorder_written[:2])
        gemm_input_ready = tuple(R(p.value) for p in reorder_written[2:])
        prefix = (W(s_ecnt), W(s_eoff), W(s_mpre))
        prefix_read = tuple(R(p.value) for p in prefix)
        reorder_scratch = (W(s_ptot), W(s_ppre), W(s_base))

        # GEMM 1's outputs per tile, at known rectangles: act rows x 128 columns, and the scale bytes of the
        # same rows (a2p and a2h interleave four rows' bytes per word; these views name them by coordinate).
        # The three parameters declare their lengths from P for these views.
        act_view = act.view(P, INTER)
        partial_view = partial.view(P, HIDDEN)
        a2p_view = a2p.view(P // BM, A2_PACKS, 32, 4, 4)
        a2h_view = a2h.view(P // (BM // 2), A2_PACKS, 32, 4, 4)

        def tile_rows(row0, half):
            rows = txl.Select(half != 0, txl.int32(BM // 2), txl.int32(BM))
            return row0 + crank * rows, rows

        def g1_block(row0, nt, half):
            """This CTA's share of GEMM-1 tile (row0, nt): act and the scale bytes its math warps write."""
            first, rows = tile_rows(row0, half)
            pack = nt // 2
            p_group = first // BM
            p_quad = (first - p_group * BM) // 32
            h_group = first // (BM // 2)
            return (
                W(act_view[first:first + rows, nt * (BN // 2):(nt + 1) * (BN // 2)]),
                APPEND(a2p_view[p_group:p_group + 1, pack:pack + 1, 0:32,
                                p_quad:p_quad + rows // 32, 0:4]),
                APPEND(a2h_view[h_group:h_group + rows // (BM // 2), pack:pack + 1,
                                0:32, 0:4, 0:4]),
            )

        def g1_rows(row0, half):
            """What a GEMM-2 tile of this CTA reads of its m-tile's GEMM-1 output: every column of its rows."""
            first, rows = tile_rows(row0, half)
            p_group = first // BM
            p_quad = (first - p_group * BM) // 32
            h_group = first // (BM // 2)
            return (
                R(act_view[first:first + rows, 0:INTER]),
                R(a2p_view[p_group:p_group + 1, 0:A2_PACKS, 0:32, p_quad:p_quad + rows // 32, 0:4]),
                R(a2h_view[h_group:h_group + rows // (BM // 2), 0:A2_PACKS, 0:32, 0:4, 0:4]),
            )

        def g2_block(row0, nt, half, mw):
            """One math warp's exact GEMM-2 output rectangle."""
            wg = mw // 4
            first = txl.Select(
                half != 0,
                row0 + crank * (BM // 2) + (mw % 2) * 32,
                row0 + crank * BM + (mw % 4) * 32,
            )
            col = txl.Select(
                half != 0,
                nt * BN + ((mw % 4) // 2) * 128 + wg * 64,
                nt * BN + wg * 128,
            )
            cols = txl.Select(half != 0, txl.int32(64), txl.int32(128))
            return APPEND(partial_view[first:first + 32, col:col + cols])

        # The done counters: CTA 0 resets them under W in route (a reset that begins their counting segment), and
        # the grid's round 0 hands every CTA a read share, which each Tile giving or taking done_b holds.
        done_words = done[0:MAXMT * NUM_LOCAL]
        done_reset = W(done[0:MAXMT * NUM_LOCAL * txl.cast(cta == 0, "int32")])
        done_ready = R(done_words)
        # What each GEMM role takes from the launch at every task, and gives back.
        prod_reads = (R(ap), R(tm_w1), R(tm_w2))
        prod_set = (*prod_reads, *prefix_read, done_ready, ticket_ready)
        sfa_set = (R(a1p), R(a1h), done_ready)
        sfb_set = (R(w1s), R(w2s), done_ready)
        # GEMM 2 math items are per warp: each owns its staging slot and takes independent compatible shares of
        # the immutable routing weights and partial output.  GEMM 1 stays collective because its source named
        # barriers exchange row maxima across all eight math warps.
        # The whole partial buffer, bytes no piece writes included, reaches the combine's R take through round 2:
        # CTA 0 carries one APPEND share of all of it; every CTA's pieces carry the rest.
        partial_share = APPEND(partial[0:P_SHAPE * HIDDEN * txl.cast(cta == 0, "int32")])
        # The partial pieces the math warps write, collected for gemm_end's take from the CTA barrier.
        g2_pieces = mk.permission.collection()
        math_g2_local = (W(s_epi[warp - MATH_WARP0]),)
        # What a CTA carries through the GEMM phase without using it, to the combine.
        carried = (*route_ready, *reorder_carried, done_ready, ticket_ready)

        def grid_at(round_):
            # Every round has all CTAs as givers on word 0; CTA 0 flips the sense bit.
            return 0, num_ctas

        def grid_give(round_, owns):
            """A grid meeting's give: thread 0's release-add after the source's CTA barrier."""
            txl.ptx.bar.sync(txl.uint32(0))
            with txl.if_(tid == 0), txl.then_():
                mk.give(grid, round_, at=grid_at(round_), flip=cta == 0, owns=owns)

        def grid_take(round_, owns):
            """A grid meeting's take: thread 0's poll, then the source's CTA barrier."""
            with txl.if_(tid == 0), txl.then_():
                mk.take(grid, round_, at=grid_at(round_), owns=owns)
            txl.ptx.bar.sync(txl.uint32(0))

        # ---- route: the CTA's tokens routed ------------------------------------------------------------
        chunk = (T + (num_ctas - 1)) // num_ctas
        t_begin = cta * chunk
        t_end = txl.min(T, t_begin + chunk)
        with mk.task("route", cta):
            mk.take(launcher, 0, owns=(R(logits), R(bias), *reorder_inputs, W(s_cnt),
                                           *route_written, done_reset, ticket_reset))
            # CTA 0 resets every done counter of the launch before the cluster barrier.
            with txl.if_(cta == 0), txl.then_():
                di = i32(tid)
                with txl.while_(di < MAXMT * NUM_LOCAL):
                    mk.init(done_b, at=di)
                    txl.assign(di, di + NWARPS * 32)
            with txl.if_(tid < 32), txl.then_():
                txl.ptx.st.shared.s32(s_cnt.ptr_to([tid]), txl.int32(0))
            txl.ptx.barrier.cluster.arrive.release.aligned()
            txl.ptx.barrier.cluster.wait.acquire.aligned()

            wcnt = i32(txl.int32(0))
            t = i32(t_begin + warp)
            with txl.while_(t < t_end):
                emit_route_token(
                    t,
                    lane,
                    logits,
                    bias,
                    offset,
                    rsf,
                    route_id,
                    route_w,
                    tok_cnt,
                    wcnt,
                    fin_list,
                    task_ctr.ptr_to([2]),
                )
                txl.assign(t, t + NWARPS)
            txl.ptx.st.global_.s32(cnt_warp.ptr_to([(cta * NWARPS + warp) * 32 + lane]), wcnt)
            txl.ptx.red.shared.add.u32(s_cnt.ptr_to([lane]), txl.cast(wcnt, "uint32"))
            txl.ptx.bar.sync(txl.uint32(0))
            with txl.if_(tid < 32), txl.then_():
                v = txl.local_scalar(txl.i32)
                txl.ptx.ld.shared.s32(v, s_cnt.ptr_to([tid]))
                txl.ptx.st.global_.s32(cnt_cta.ptr_to([cta * 32 + tid]), v)

            txl.cuda.iket.mark("R1-done")
            grid_give(0, (*route_written, *reorder_inputs, done_reset, ticket_reset))
            mk.give(launcher, 0, owns=(R(logits), R(bias), W(s_cnt)))

        # ---- reorder: the CTA's tokens' sorted rows ----------------------------------------------------
        with mk.task("reorder", cta):
            grid_take(0, (*route_ready, *reorder_inputs, done_ready, ticket_ready))
            mk.take(launcher, 0, owns=(W(s_cnt), *prefix, *reorder_scratch, *reorder_written))
            ptot = i32(txl.int32(0))
            ppre = i32(txl.int32(0))
            vals = txl.alloc_local((ctas_per_warp,), txl.i32)
            for i in range(ctas_per_warp):
                c = warp + i * NWARPS
                txl.assign(vals[i], txl.int32(0))
                with txl.if_(c < num_ctas), txl.then_():
                    txl.ptx.ld.global_.s32(vals[i], cnt_cta.ptr_to([c * 32 + lane]))
            for i in range(ctas_per_warp):
                c = warp + i * NWARPS
                txl.assign(ptot, ptot + vals[i])
                txl.assign(ppre, ppre + txl.Select(c < cta, vals[i], txl.int32(0)))
            txl.ptx.st.shared.s32(s_ptot.ptr_to([warp, lane]), ptot)
            txl.ptx.st.shared.s32(s_ppre.ptr_to([warp, lane]), ppre)
            txl.ptx.bar.sync(txl.uint32(0))
            with txl.if_(warp == 0), txl.then_():
                tot = i32(txl.int32(0))
                pre = i32(txl.int32(0))
                for w in range(NWARPS):
                    v = txl.local_scalar(txl.i32)
                    txl.ptx.ld.shared.s32(v, s_ptot.ptr_to([w, lane]))
                    txl.assign(tot, tot + v)
                    txl.ptx.ld.shared.s32(v, s_ppre.ptr_to([w, lane]))
                    txl.assign(pre, pre + v)
                mtiles = i32((tot + (BMP - 1)) // BMP)
                incl = i32(mtiles)
                for m in (1, 2, 4, 8, 16):
                    o = txl.local_scalar(txl.i32)
                    txl.ptx.shfl_sync.up.b32(o, incl, txl.uint32(m), txl.uint32(0), txl.uint32(0xFFFFFFFF))
                    txl.assign(incl, incl + txl.Select(lane >= m, o, txl.int32(0)))
                excl = i32(incl - mtiles)
                txl.ptx.st.shared.s32(s_ecnt.ptr_to([lane]), tot)
                txl.ptx.st.shared.s32(s_eoff.ptr_to([lane]), excl * BMP)
                txl.ptx.st.shared.s32(s_base.ptr_to([lane]), excl * BMP + pre)
                txl.ptx.st.shared.s32(s_mpre.ptr_to([lane]), excl)
                with txl.if_(lane == 31), txl.then_():
                    txl.ptx.st.shared.s32(s_mpre.ptr_to([32]), incl)
            txl.ptx.bar.sync(txl.uint32(0))

            base = txl.local_scalar(txl.i32)
            txl.ptx.ld.shared.s32(base, s_base.ptr_to([lane]))
            for wp in range(NWARPS - 1):
                with txl.if_(wp < warp), txl.then_():
                    v = txl.local_scalar(txl.i32)
                    txl.ptx.ld.global_.s32(v, cnt_warp.ptr_to([(cta * NWARPS + wp) * 32 + lane]))
                    txl.assign(base, base + v)
            cursor = i32(txl.int32(0))
            txl.assign(t, t_begin + warp)
            with txl.while_(t < t_end):
                e = i32(txl.int32(-1))
                w = f32(txl.float32(0.0))
                with txl.if_(lane < 8), txl.then_():
                    txl.ptx.ld.global_.s32(e, route_id.ptr_to([t * TOPK + lane]))
                    txl.ptx.ld.global_.f32(w, route_w.ptr_to([t * TOPK + lane]))
                has_local = txl.local_scalar(txl.u32)
                txl.ptx.vote_sync.ballot.b32(
                    has_local,
                    txl.ptx.pred(txl.cast(txl.And(lane < 8, e >= 0), "uint32")),
                    txl.uint32(0xFFFFFFFF),
                )
                sc0 = f32(txl.float32(0.0))
                sc1 = f32(txl.float32(0.0))
                with txl.if_(has_local != txl.uint32(0)), txl.then_():
                    with txl.if_(lane < KB1), txl.then_():
                        txl.ptx.ld.global_.f32(sc0, hs_scale.ptr_to([lane * T + t]))
                    with txl.if_(lane < KB1 - 32), txl.then_():
                        txl.ptx.ld.global_.f32(sc1, hs_scale.ptr_to([(lane + 32) * T + t]))
                sc0q = u32(ue8m0_pack4(sc0))
                sc1q = u32(ue8m0_pack4(sc1))
                qsrc = i32(txl.Select(lane < 16, lane * 2, (lane - 16) * 2))
                q00 = txl.local_scalar(txl.u32)
                q01 = txl.local_scalar(txl.u32)
                q10 = txl.local_scalar(txl.u32)
                q11 = txl.local_scalar(txl.u32)
                shfl_idx(q00, sc0q, qsrc)
                shfl_idx(q01, sc0q, qsrc + 1)
                shfl_idx(q10, sc1q, qsrc)
                shfl_idx(q11, sc1q, qsrc + 1)
                qpair = u32(
                    txl.bitwise_or(
                        txl.Select(lane < 16, q00, q10),
                        txl.shift_left(txl.Select(lane < 16, q01, q11), txl.uint32(8)),
                    )
                )
                ek = []
                for k in range(8):
                    v = txl.local_scalar(txl.i32)
                    shfl_idx(v, e, txl.int32(k))
                    ek.append(v)
                rank = i32(txl.int32(0))
                cnt_here = i32(txl.int32(0))
                for k in range(8):
                    txl.assign(rank, rank + txl.cast(txl.And(txl.int32(k) < lane, ek[k] == e), "int32"))
                    txl.assign(cnt_here, cnt_here + txl.cast(ek[k] == lane, "int32"))
                cur_e = txl.local_scalar(txl.i32)
                shfl_idx(cur_e, cursor, txl.max(e, txl.int32(0)))
                base_e = txl.local_scalar(txl.i32)
                shfl_idx(base_e, base, txl.max(e, txl.int32(0)))
                pos = i32(base_e + cur_e + rank)
                with txl.if_(lane < 8), txl.then_():
                    with txl.if_(e >= 0):
                        with txl.then_():
                            txl.ptx.st.global_.s32(sorted_token.ptr_to([pos]), t)
                            txl.ptx.st.global_.s32(pos_of.ptr_to([t * TOPK + lane]), pos)
                            txl.ptx.st.global_.f32(sorted_w.ptr_to([pos]), w)
                        with txl.else_():
                            txl.ptx.st.global_.s32(pos_of.ptr_to([t * TOPK + lane]), txl.int32(-1))
                txl.assign(cursor, cursor + cnt_here)

                rowv = txl.alloc_local((ROW_CHUNKS * 4,), txl.u32)
                with txl.if_(has_local != txl.uint32(0)), txl.then_():
                    for c in range(ROW_CHUNKS):
                        txl.ptx.ld.global_.nc.v4.b32(
                            rowv[4 * c],
                            rowv[4 * c + 1],
                            rowv[4 * c + 2],
                            rowv[4 * c + 3],
                            hidden.ptr_to([t * HIDDEN + c * 512 + lane * 16]),
                        )
                for k in range(8):
                    posk = txl.local_scalar(txl.i32)
                    shfl_idx(posk, pos, txl.int32(k))
                    with txl.if_(ek[k] >= 0), txl.then_():
                        with txl.if_(lane < A1_PACKS), txl.then_():
                            ht = posk // BM
                            lr = posk - ht * BM
                            pidx = (ht * A1_PACKS + lane) * BM + (lr % 32) * 4 + lr // 32
                            txl.ptx.st.global_.u32(a1p.ptr_to([pidx]), qpair)
                            ht2 = posk // (BM // 2)
                            lr2 = posk - ht2 * (BM // 2)
                            hidx = (ht2 * A1_PACKS + lane) * BM + (lr2 % 32) * 4 + lr2 // 32
                            txl.ptx.st.global_.u32(a1h.ptr_to([hidx]), qpair)
                        for c in range(ROW_CHUNKS):
                            txl.ptx.st.global_.v4.b32(
                                ap.ptr_to([posk * HIDDEN + c * 512 + lane * 16]),
                                rowv[4 * c],
                                rowv[4 * c + 1],
                                rowv[4 * c + 2],
                                rowv[4 * c + 3],
                            )
                txl.assign(t, t + NWARPS)

            txl.cuda.iket.mark("R2-done")
            grid_give(1, (*reorder_written, *route_ready, done_ready, ticket_ready))
            mk.give(launcher, 0, owns=(*reorder_inputs, W(s_cnt), *prefix, *reorder_scratch))

        # ---- gemm_begin: grid round 1 handed to this CTA's roles ---------------------------------------
        total_mt = txl.local_scalar(txl.i32)
        with mk.task("gemm_begin", cta):
            # Thread 0 takes the round; the round's trailing CTA barrier, inside the Task, orders every thread
            # after it, and every thread returns it to the CTA's launcher for the role items.
            with txl.if_(tid == 0), txl.then_():
                mk.take(grid, 1, at=grid_at(1), owns=(*carried, *gemm_input_ready))
            txl.ptx.bar.sync(txl.cast(0, "uint32"), txl.uint32(NWARPS * 32))
            # CTA 0's share of the whole partial buffer, from the launch; thread 0 gives it to round 2.
            mk.take(launcher, 0, owns=partial_share)
            mk.give(launcher, 0, owns=(*carried, *gemm_input_ready, partial_share))
            mk.take(launcher, 0, owns=prefix_read)
            txl.cuda.iket.mark("G-start")
            txl.ptx.ld.shared.s32(total_mt, s_mpre.ptr_to([32]))
        n_g1 = total_mt * NT1
        n_g2 = total_mt * NT2
        tmem_base = txl.local_scalar(txl.u32)
        txl.ptx.ld.shared.u32(tmem_base, tmem_slot.ptr_to([0]))

        def read_task(j, tstate, kind, e, mt, nt, row0, valid, nkb, half):
            """Record j: its copy in this CTA (the leader's own, or the one it sent this CTA), then the slot
            back to the leader."""
            here = s_task[tstate.stage]
            tk_t = iket_range("wait-task")
            with txl.if_(is_leader):
                with txl.then_():
                    mk.take(record, j, at=(tstate.stage, tstate.phase), owns=R(here))
                with txl.else_():
                    mk.take(record_peer, j, at=(tstate.stage, tstate.phase), owns=R(here))
            iket_end(tk_t)
            txl.ptx.ld.shared.s32(kind, s_task.ptr_to([tstate.stage, 0]))
            txl.ptx.ld.shared.s32(e, s_task.ptr_to([tstate.stage, 1]))
            txl.ptx.ld.shared.s32(mt, s_task.ptr_to([tstate.stage, 2]))
            txl.ptx.ld.shared.s32(nt, s_task.ptr_to([tstate.stage, 3]))
            txl.ptx.ld.shared.s32(row0, s_task.ptr_to([tstate.stage, 4]))
            txl.ptx.ld.shared.s32(valid, s_task.ptr_to([tstate.stage, 5]))
            txl.ptx.ld.shared.s32(nkb, s_task.ptr_to([tstate.stage, 6]))
            txl.ptx.ld.shared.s32(half, s_task.ptr_to([tstate.stage, 7]))
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(record_free, j, at=(tstate.stage, tstate.phase), owns=R(here))
            tstate.advance()

        def wait_done(e, mt, owns):
            """A GEMM-2 tile's wait for its m-tile's GEMM-1 tiles; the proxy fence orders their generic writes
            before this warp's asynchronous reads."""
            word = e * MAXMT + mt
            with txl.if_(lane == 0), txl.then_():
                mk.take(done_b, word, at=(word, PAIR * NT1), owns=owns)
            txl.cuda.warp_sync()
            txl.ptx.fence.proxy.async_.global_()

        def producer_loads(kind, e, nt, row0, nkb, sstate, half, kbn):
            arow0 = i32(txl.Select(half != 0, row0 + crank * (BM // 2), row0 + crank * BM))
            brow = i32(
                txl.Select(
                    kind == 0,
                    e * (2 * INTER) + crank * INTER + nt * BNH,
                    e * HIDDEN + nt * BN + crank * BNH,
                )
            )
            brow_g = e * (2 * INTER) + nt * 128 + crank * 64
            brow_u = e * (2 * INTER) + INTER + nt * 128 + crank * 64
            nbytes = txl.Select(
                half != 0,
                txl.uint32(PAIR * (HALF_A_BYTES + B_STAGE_BYTES)),
                txl.uint32(PAIR * (A_STAGE_BYTES + B_STAGE_BYTES)),
            )
            tk_tile = iket_range("prod-tile")
            with txl.serial(0, nkb) as kb:
                for sub in range(KPACK):
                    slot = sstate.stage * KPACK + sub
                    n = (kbn + kb) * KPACK + sub
                    stage = stage_tiles(sstate.stage, sub)
                    tk_w = iket_range("prod-wait-empty")
                    mk.take(stage_free, n - STAGES * KPACK, at=(slot, sstate.phase ^ 1), owns=stage)
                    iket_end(tk_w)
                    with txl.if_(lane == 0), txl.then_():
                        lbar = txl.cuda.sm100_2sm_leader_smem_addr(full_bar.ptr_to([slot]))
                        kcol = (kb * KPACK + sub) * BK
                        with txl.if_(half != 0):
                            with txl.then_():
                                with txl.if_(kind == 0):
                                    with txl.then_():
                                        txl.ptx[TMA_2SM](
                                            a_tiles[sub][sstate.stage].ptr_to(0, 0),
                                            txl.address_of(tm_ap64),
                                            kcol,
                                            arow0,
                                            lbar,
                                            txl.uint64(EVICT_NORMAL),
                                        )
                                        txl.ptx[TMA_2SM](
                                            b_tiles[sub][sstate.stage].ptr_to(0, 0),
                                            txl.address_of(tm_w1h),
                                            kcol,
                                            brow_g,
                                            lbar,
                                            txl.uint64(EVICT_NORMAL),
                                        )
                                        txl.ptx[TMA_2SM](
                                            b_tiles[sub][sstate.stage].ptr_to(64, 0),
                                            txl.address_of(tm_w1h),
                                            kcol,
                                            brow_u,
                                            lbar,
                                            txl.uint64(EVICT_NORMAL),
                                        )
                                    with txl.else_():
                                        txl.ptx[TMA_2SM](
                                            a_tiles[sub][sstate.stage].ptr_to(0, 0),
                                            txl.address_of(tm_act64),
                                            kcol,
                                            arow0,
                                            lbar,
                                            txl.uint64(EVICT_NORMAL),
                                        )
                                        txl.ptx[TMA_2SM](
                                            b_tiles[sub][sstate.stage].ptr_to(0, 0),
                                            txl.address_of(tm_w2),
                                            kcol,
                                            brow,
                                            lbar,
                                            txl.uint64(EVICT_NORMAL),
                                        )
                            with txl.else_():
                                with txl.if_(kind == 0):
                                    with txl.then_():
                                        txl.ptx[TMA_2SM](
                                            a_tiles[sub][sstate.stage].ptr_to(0, 0),
                                            txl.address_of(tm_ap),
                                            kcol,
                                            arow0,
                                            lbar,
                                            txl.uint64(EVICT_NORMAL),
                                        )
                                        txl.ptx[TMA_2SM](
                                            b_tiles[sub][sstate.stage].ptr_to(0, 0),
                                            txl.address_of(tm_w1),
                                            kcol,
                                            brow,
                                            lbar,
                                            txl.uint64(EVICT_NORMAL),
                                        )
                                    with txl.else_():
                                        txl.ptx[TMA_2SM](
                                            a_tiles[sub][sstate.stage].ptr_to(0, 0),
                                            txl.address_of(tm_act),
                                            kcol,
                                            arow0,
                                            lbar,
                                            txl.uint64(EVICT_NORMAL),
                                        )
                                        txl.ptx[TMA_2SM](
                                            b_tiles[sub][sstate.stage].ptr_to(0, 0),
                                            txl.address_of(tm_w2),
                                            kcol,
                                            brow,
                                            lbar,
                                            txl.uint64(EVICT_NORMAL),
                                        )
                        # The leader arms its full barrier for both CTAs' bytes; the peer's TMA only
                        # completes on it.
                        with txl.if_(is_leader):
                            with txl.then_():
                                mk.give(stage_full, n, at=(slot, sstate.phase), owns=stage,
                                            completion="target", tx=nbytes)
                            with txl.else_():
                                mk.give(stage_full, n, at=(slot, sstate.phase), owns=stage,
                                            completion="target")
                    txl.cuda.warp_sync()
                sstate.advance()
            iket_end(tk_tile)

        def scale_a_copies(kind, e, nt, row0, nkb, sstate, half, kbn, item):
            arow0 = i32(txl.Select(half != 0, row0 + crank * (BM // 2), row0 + crank * BM))
            hbase = i32(
                txl.Select(half != 0, (arow0 // (BM // 2)) * A1_PACKS, (arow0 // BM) * A1_PACKS)
            )
            hbase2 = i32(
                txl.Select(half != 0, (arow0 // (BM // 2)) * A2_PACKS, (arow0 // BM) * A2_PACKS)
            )
            have_prev = u32(txl.uint32(0))
            prev_stage = i32(txl.int32(0))
            prev_phase = u32(txl.uint32(0))
            tk_tile = iket_range("scale-tile")

            def forward(k, stage, phase):
                """Scale tile k is in: the leader's MMA may copy it."""
                with mk.task("sfa_forward", item):
                    mk.take(sfa_loaded, k, at=(stage, phase), owns=W(sfa_tile[stage]))
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(scales_ready, k, at=(stage, phase), owns=W(sfa_tile[stage]))

            with txl.serial(0, nkb) as kb:
                k = kbn + kb
                issue = mk.task("sfa", item)
                issue.__enter__()
                mk.take(scales_free, k - STAGES, at=(sstate.stage, sstate.phase ^ 1),
                            owns=W(sfa_tile[sstate.stage]))
                with txl.if_(lane == 0), txl.then_():
                    lbar_local = txl.cuda.cvta_generic_to_shared(sfa_bar.ptr_to([sstate.stage]))
                    with txl.if_(kind == 0):
                        with txl.then_():
                            with txl.if_(half != 0):
                                with txl.then_():
                                    txl.ptx[BULK_G2S](
                                        sfa_tile.ptr_to([sstate.stage, 0]),
                                        a1h.ptr_to([(hbase + kb) * BM]),
                                        txl.uint32(SF_TILE_BYTES),
                                        lbar_local,
                                    )
                                with txl.else_():
                                    txl.ptx[BULK_G2S](
                                        sfa_tile.ptr_to([sstate.stage, 0]),
                                        a1p.ptr_to([(hbase + kb) * BM]),
                                        txl.uint32(SF_TILE_BYTES),
                                        lbar_local,
                                    )
                        with txl.else_():
                            with txl.if_(half != 0):
                                with txl.then_():
                                    txl.ptx[BULK_G2S](
                                        sfa_tile.ptr_to([sstate.stage, 0]),
                                        a2h.ptr_to([((hbase2 + kb) * BM) * 4]),
                                        txl.uint32(SF_TILE_BYTES),
                                        lbar_local,
                                    )
                                with txl.else_():
                                    txl.ptx[BULK_G2S](
                                        sfa_tile.ptr_to([sstate.stage, 0]),
                                        a2p.ptr_to([((hbase2 + kb) * BM) * 4]),
                                        txl.uint32(SF_TILE_BYTES),
                                        lbar_local,
                                    )
                    mk.give(sfa_loaded, k, at=(sstate.stage, sstate.phase), completion="target", tx=SF_TILE_BYTES,
                            owns=W(sfa_tile[sstate.stage]))
                issue.__exit__(None, None, None)
                with txl.if_(have_prev != txl.uint32(0)), txl.then_():
                    forward(k - 1, prev_stage, prev_phase)
                txl.assign(prev_stage, sstate.stage)
                txl.assign(prev_phase, txl.cast(sstate.phase, "uint32"))
                txl.assign(have_prev, txl.uint32(1))
                sstate.advance()
            forward(kbn + nkb - 1, prev_stage, prev_phase)
            iket_end(tk_tile)

        def scale_loads(kind, e, nt, row0, nkb, sstate, half, aw, kbn):
            raw = txl.alloc_local((4,), txl.u32)

            def load_regs(kb):
                for sub in range(KPACK):
                    ks = kb * KPACK + sub
                    bscale0 = txl.local_scalar(txl.f32)
                    bscale1 = txl.local_scalar(txl.f32)
                    with txl.if_(kind == 0):
                        with txl.then_():
                            txl.ptx.ld.global_.f32(
                                bscale0, w1s.ptr_to([e * (32 * KB1) + nt * KB1 + ks])
                            )
                            txl.ptx.ld.global_.f32(
                                bscale1, w1s.ptr_to([e * (32 * KB1) + (16 + nt) * KB1 + ks])
                            )
                        with txl.else_():
                            txl.ptx.ld.global_.f32(
                                bscale0, w2s.ptr_to([e * (KB1 * KB2) + (nt * 2) * KB2 + ks])
                            )
                            txl.ptx.ld.global_.f32(
                                bscale1, w2s.ptr_to([e * (KB1 * KB2) + (nt * 2 + 1) * KB2 + ks])
                            )
                    txl.assign(raw[sub * 2], txl.reinterpret(bscale0, ty="uint32"))
                    txl.assign(raw[sub * 2 + 1], txl.reinterpret(bscale1, ty="uint32"))

            tk_tile = iket_range("scale-tile")
            load_regs(txl.int32(0))
            with txl.serial(0, nkb) as kb:
                k = kbn + kb
                mk.take(scales_free, k - STAGES, at=(sstate.stage, sstate.phase ^ 1),
                            owns=W(sfb_tile[sstate.stage]))
                txl.ptx.fence.proxy.async_.shared__cta()
                bpack0 = u32(
                    txl.bitwise_or(
                        ue8m0_pack4(txl.reinterpret(raw[0], ty="float32")),
                        txl.shift_left(ue8m0_pack4(txl.reinterpret(raw[2], ty="float32")), txl.uint32(8)),
                    )
                )
                bpack1 = u32(
                    txl.bitwise_or(
                        ue8m0_pack4(txl.reinterpret(raw[1], ty="float32")),
                        txl.shift_left(ue8m0_pack4(txl.reinterpret(raw[3], ty="float32")), txl.uint32(8)),
                    )
                )
                split_g1 = txl.And(kind == 0, half != 0)
                first_upper = txl.Select(split_g1, bpack1, bpack0)
                second_lower = txl.Select(split_g1, bpack0, bpack1)
                txl.ptx.st.shared.v4.u32(
                    sfb_tile.ptr_to([sstate.stage, lane * 4]),
                    bpack0, bpack0, first_upper, first_upper,
                )
                txl.ptx.st.shared.v4.u32(
                    sfb_tile.ptr_to([sstate.stage, 128 + lane * 4]),
                    second_lower, second_lower, bpack1, bpack1,
                )
                txl.cuda.warp_sync()
                txl.ptx.fence.proxy.async_.shared__cta()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(scales_ready, k, at=(sstate.stage, sstate.phase), owns=W(sfb_tile[sstate.stage]))
                sstate.advance()
                with txl.if_(kb + 1 < nkb), txl.then_():
                    load_regs(kb + 1)
            iket_end(tk_tile)

        with txl.if_(warp < MATH_WARP0):
            with txl.then_():
                control_regs.emit()

        # ---- producer: the record (the leader writes it), then the task's A and B stages ---------------
        with prod_role:
            tstate = txl.PipelineState(TASK_RING, phase=0)
            sstate = txl.PipelineState(STAGES, phase=0)
            running = i32(txl.int32(1))
            j = i32(txl.int32(0))
            kbn = i32(txl.int32(0))

            def task_loads(kind, e, mt, nt, row0, nkb, half):
                with txl.if_(kind == 2):
                    with txl.then_():
                        txl.assign(running, txl.int32(0))
                    with txl.else_():
                        with txl.if_(kind == 1), txl.then_():
                            tk_done = iket_range("prod-wait-done")
                            wait_done(e, mt, owns=g1_rows(row0, half)[0])
                            iket_end(tk_done)
                        producer_loads(kind, e, nt, row0, nkb, sstate, half, kbn)
                        txl.assign(kbn, kbn + nkb)

            with txl.if_(is_leader):
                with txl.then_():
                    with txl.while_(running == 1):
                        with mk.task("load", j * num_ctas + cta):
                            mk.take(launcher, 0, owns=prod_set)
                            # The ticket: the scheduler's claim under the CTA's ADD share.
                            tidx = u32(txl.uint32(0))
                            with txl.if_(lane == 0), txl.then_():
                                txl.ptx.atom.global_.add.u32(tidx, task_ctr.ptr_to([0]), txl.uint32(1))
                            tix = txl.local_scalar(txl.i32)
                            shfl_idx(tix, txl.cast(tidx, "int32"), txl.int32(0))
                            with txl.if_(j == 0), txl.then_():
                                txl.ptx.fence.proxy.async_.global_()
                            kind = i32(
                                txl.Select(
                                    tix < n_g1,
                                    txl.int32(0),
                                    txl.Select(tix < n_g1 + n_g2, txl.int32(1), txl.int32(2)),
                                )
                            )
                            rel = i32(txl.Select(kind == 0, tix, tix - n_g1))
                            ntn = txl.Select(kind == 0, txl.int32(NT1), txl.int32(NT2))
                            mtg = i32(rel // ntn)
                            nt = i32(rel - mtg * ntn)

                            mp1 = txl.local_scalar(txl.i32)
                            txl.ptx.ld.shared.s32(mp1, s_mpre.ptr_to([lane + 1]))
                            bal = txl.local_scalar(txl.u32)
                            txl.ptx.vote_sync.ballot.b32(
                                bal, txl.ptx.pred(txl.cast(mp1 <= mtg, "uint32")), txl.uint32(0xFFFFFFFF)
                            )
                            e = i32(txl.min(txl.cast(txl.popcount(bal), "int32"), txl.int32(NUM_LOCAL - 1)))
                            mp0 = txl.local_scalar(txl.i32)
                            txl.ptx.ld.shared.s32(mp0, s_mpre.ptr_to([e]))
                            ecnt = txl.local_scalar(txl.i32)
                            txl.ptx.ld.shared.s32(ecnt, s_ecnt.ptr_to([e]))
                            eoff = txl.local_scalar(txl.i32)
                            txl.ptx.ld.shared.s32(eoff, s_eoff.ptr_to([e]))
                            mt = i32(mtg - mp0)
                            row0 = i32(eoff + mt * BMP)
                            valid = i32(txl.max(txl.min(ecnt - mt * BMP, txl.int32(BMP)), txl.int32(0)))
                            nkb = i32(txl.Select(kind == 0, txl.int32(KB1 // KPACK), txl.int32(KB2 // KPACK)))
                            half = i32(txl.cast(txl.And(valid > 0, valid <= BM), "int32"))

                            slot_here = s_task[tstate.stage]
                            mk.take(record_free, j - TASK_RING, at=(tstate.stage, tstate.phase ^ 1),
                                        owns=W(slot_here, ctas=BOTH))
                            with txl.if_(lane == 0), txl.then_():
                                txl.ptx.st.shared.s32(s_task.ptr_to([tstate.stage, 0]), kind)
                                txl.ptx.st.shared.s32(s_task.ptr_to([tstate.stage, 1]), e)
                                txl.ptx.st.shared.s32(s_task.ptr_to([tstate.stage, 2]), mt)
                                txl.ptx.st.shared.s32(s_task.ptr_to([tstate.stage, 3]), nt)
                                txl.ptx.st.shared.s32(s_task.ptr_to([tstate.stage, 4]), row0)
                                txl.ptx.st.shared.s32(s_task.ptr_to([tstate.stage, 5]), valid)
                                txl.ptx.st.shared.s32(s_task.ptr_to([tstate.stage, 6]), nkb)
                                txl.ptx.st.shared.s32(s_task.ptr_to([tstate.stage, 7]), half)
                                mk.give(record, j, at=(tstate.stage, tstate.phase), owns=W(slot_here))
                                mbar32 = txl.local_scalar(txl.u32)
                                mdst = txl.local_scalar(txl.u32)
                                txl.ptx.mapa.shared__cluster.u32(
                                    mbar32,
                                    txl.cuda.cvta_generic_to_shared(task_full.ptr_to([tstate.stage])),
                                    txl.uint32(1),
                                )
                                txl.ptx.mapa.shared__cluster.u32(
                                    mdst,
                                    txl.cuda.cvta_generic_to_shared(s_task.ptr_to([tstate.stage, 0])),
                                    txl.uint32(1),
                                )
                                txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v4.u32(
                                    mdst,
                                    txl.cast(kind, "uint32"),
                                    txl.cast(e, "uint32"),
                                    txl.cast(mt, "uint32"),
                                    txl.cast(nt, "uint32"),
                                    mbar32,
                                )
                                txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v4.u32(
                                    mdst + txl.uint32(16),
                                    txl.cast(row0, "uint32"),
                                    txl.cast(valid, "uint32"),
                                    txl.cast(nkb, "uint32"),
                                    txl.cast(half, "uint32"),
                                    mbar32,
                                )
                                # The peer's copy: its barrier armed for the two async stores' 32 bytes.
                                mk.give(record_peer, j, at=(tstate.stage, tstate.phase),
                                            owns=W(slot_here, ctas=(1, PAIR)), completion="target", tx=32)
                            tstate.advance()
                            task_loads(kind, e, mt, nt, row0, nkb, half)
                        txl.assign(j, j + 1)
                with txl.else_():
                    kind = i32(txl.int32(0))
                    e = i32(txl.int32(0))
                    mt = i32(txl.int32(0))
                    nt = i32(txl.int32(0))
                    row0 = i32(txl.int32(0))
                    valid = i32(txl.int32(0))
                    nkb = i32(txl.int32(0))
                    half = i32(txl.int32(0))
                    with txl.while_(running == 1):
                        with mk.task("load", j * num_ctas + cta):
                            mk.take(launcher, 0, owns=prod_set)
                            with txl.if_(j == 0), txl.then_():
                                txl.ptx.fence.proxy.async_.global_()
                            read_task(j, tstate, kind, e, mt, nt, row0, valid, nkb, half)
                            task_loads(kind, e, mt, nt, row0, nkb, half)
                        txl.assign(j, j + 1)

        # ---- MMA (leader): the task's scale copies and 2-CTA MMAs --------------------------------------
        with mma_role:
            with txl.if_(is_leader), txl.then_():
                el = txl.local_scalar(txl.u32)
                ell = txl.local_scalar(txl.u32)
                txl.ptx.elect_sync(ell, el, txl.uint32(0xFFFFFFFF))
                tstate = txl.PipelineState(TASK_RING, phase=0)
                sstate = txl.PipelineState(STAGES, phase=0)
                astate = txl.PipelineState(1, phase=0)
                desc_sf = txl.local_scalar(txl.u64)
                sfa_smem = txl.local_scalar(txl.u32)
                sfb_smem = txl.local_scalar(txl.u32)
                txl.assign(sfa_smem, txl.cuda.cvta_generic_to_shared(sfa_tile.ptr_to([0, 0])))
                txl.assign(sfb_smem, txl.cuda.cvta_generic_to_shared(sfb_tile.ptr_to([0, 0])))
                kind = i32(txl.int32(0))
                e = i32(txl.int32(0))
                mt = i32(txl.int32(0))
                nt = i32(txl.int32(0))
                row0 = i32(txl.int32(0))
                valid = i32(txl.int32(0))
                nkb = i32(txl.int32(0))
                half = i32(txl.int32(0))
                running = i32(txl.int32(1))
                j = i32(txl.int32(0))
                kbn = i32(txl.int32(0))
                accn = i32(txl.int32(0))
                elected = el != txl.uint32(0)
                with txl.while_(running == 1):
                    with mk.task("mma", j * (num_ctas // PAIR) + cta // PAIR):
                        read_task(j, tstate, kind, e, mt, nt, row0, valid, nkb, half)
                        with txl.if_(kind == 2):
                            with txl.then_():
                                txl.assign(running, txl.int32(0))
                            with txl.else_():
                                tk_tile = iket_range("mma-tile")
                                tk_e = iket_range("mma-wait-tempty")
                                mk.take(acc_free, accn - 1, at=(0, astate.phase ^ 1), owns=acc_pair)
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                iket_end(tk_e)
                                with txl.serial(0, nkb) as kb:
                                    k = kbn + kb
                                    tk_s = iket_range("mma-wait-sf")
                                    mk.take(scales_ready, k, at=(sstate.stage, sstate.phase),
                                                owns=scale_tiles(sstate.stage, ctas=BOTH))
                                    iket_end(tk_s)
                                    txl.ptx.tcgen05.fence__after_thread_sync()
                                    sf_stage = txl.cast(sstate.stage, "uint32")
                                    txl.assign(
                                        desc_sf,
                                        with_smem_addr(
                                            SF_DESC_BASE, sfa_smem + sf_stage * txl.uint32(BM * 4)
                                        ),
                                    )
                                    txl.ptx[UTCCP](tmem_base + txl.uint32(SFA_TMEM_COL), desc_sf, pred=el)
                                    txl.assign(
                                        desc_sf,
                                        with_smem_addr(
                                            SF_DESC_BASE, sfb_smem + sf_stage * txl.uint32(BN * 4)
                                        ),
                                    )
                                    with txl.if_(half != 0):
                                        with txl.then_():
                                            txl.ptx["tcgen05.cp.cta_group::2.64x128b.warpx2::01_23"](
                                                tmem_base + txl.uint32(SFB_TMEM_COL), desc_sf, pred=el
                                            )
                                        with txl.else_():
                                            txl.ptx[UTCCP](tmem_base + txl.uint32(SFB_TMEM_COL), desc_sf, pred=el)
                                            txl.assign(
                                                desc_sf,
                                                with_smem_addr(
                                                    SF_DESC_BASE,
                                                    sfb_smem + sf_stage * txl.uint32(BN * 4) + txl.uint32(128 * 4),
                                                ),
                                            )
                                            txl.ptx[UTCCP](
                                                tmem_base + txl.uint32(SFB_TMEM_COL + 4), desc_sf, pred=el
                                            )
                                    txl.ptx.tcgen05.fence__before_thread_sync()
                                    txl.cuda.warp_sync()
                                    with txl.if_(elected), txl.then_():
                                        mk.give(scales_free, k, at=(sstate.stage, sstate.phase),
                                                    owns=scale_tiles(sstate.stage, ctas=BOTH), completion="tcgen05")
                                    txl.cuda.warp_sync()
                                    for sub in range(KPACK):
                                        slot = sstate.stage * KPACK + sub
                                        n = k * KPACK + sub
                                        tk_f = iket_range("mma-wait-full")
                                        mk.take(stage_full, n, at=(slot, sstate.phase),
                                                    owns=stage_tiles(sstate.stage, sub, ctas=BOTH))
                                        iket_end(tk_f)
                                        txl.ptx.tcgen05.fence__after_thread_sync()
                                        a_desc, a_off = a_tiles[sub][sstate.stage].encode(
                                            major="k", mma_k=32
                                        )
                                        b_desc, b_off = b_tiles[sub][sstate.stage].encode(
                                            major="k", mma_k=32
                                        )
                                        for ki in range(4):
                                            accumulate = txl.Or(kb > 0, txl.Or(txl.int32(sub) > 0, ki > 0))
                                            with txl.if_(half != 0):
                                                with txl.then_():
                                                    txl.ptx[MMA](
                                                        tmem_base,
                                                        a_desc + a_off(ki),
                                                        b_desc + b_off(ki),
                                                        txl.uint32(IDESC_H_IDS[sub]),
                                                        tmem_base + txl.uint32(SFA_TMEM_COL),
                                                        tmem_base + txl.uint32(SFB_TMEM_COL),
                                                        accumulate,
                                                        pred=el,
                                                    )
                                                with txl.else_():
                                                    txl.ptx[MMA](
                                                        tmem_base,
                                                        a_desc + a_off(ki),
                                                        b_desc + b_off(ki),
                                                        txl.uint32(IDESC_IDS[sub]),
                                                        tmem_base + txl.uint32(SFA_TMEM_COL),
                                                        tmem_base + txl.uint32(SFB_TMEM_COL),
                                                        accumulate,
                                                        pred=el,
                                                    )
                                        txl.ptx.tcgen05.fence__before_thread_sync()
                                        txl.cuda.warp_sync()
                                        with txl.if_(elected), txl.then_():
                                            mk.give(stage_free, n, at=(slot, sstate.phase),
                                                        owns=stage_tiles(sstate.stage, sub, ctas=BOTH),
                                                        completion="tcgen05")
                                        if sub == KPACK - 1:
                                            with txl.if_(txl.And(elected, kb == nkb - 1)), txl.then_():
                                                mk.give(acc_full, accn, at=(0, astate.phase), owns=acc_pair,
                                                            completion="tcgen05")
                                        txl.cuda.warp_sync()
                                    sstate.advance()
                                astate.advance()
                                txl.assign(kbn, kbn + nkb)
                                txl.assign(accn, accn + 1)
                                iket_end(tk_tile)
                    txl.assign(j, j + 1)

        # ---- aux: the task's scale tiles -------------------------------------------------------------
        with aux_role:
            aw = warp - 2
            tstate = txl.PipelineState(TASK_RING, phase=0)
            sstate = txl.PipelineState(STAGES, phase=0)
            kind = i32(txl.int32(0))
            e = i32(txl.int32(0))
            mt = i32(txl.int32(0))
            nt = i32(txl.int32(0))
            row0 = i32(txl.int32(0))
            valid = i32(txl.int32(0))
            nkb = i32(txl.int32(0))
            half = i32(txl.int32(0))
            running = i32(txl.int32(1))
            j = i32(txl.int32(0))
            kbn = i32(txl.int32(0))
            with txl.if_(aw == 0):
                with txl.then_():
                    with txl.while_(running == 1):
                        item = j * num_ctas + cta
                        with mk.task("sfa", item):
                            mk.take(launcher, 0, owns=sfa_set)
                            with txl.if_(j == 0), txl.then_():
                                txl.ptx.fence.proxy.async_.global_()
                            read_task(j, tstate, kind, e, mt, nt, row0, valid, nkb, half)
                        with txl.if_(kind == 2):
                            with txl.then_():
                                txl.assign(running, txl.int32(0))
                            with txl.else_():
                                with mk.task("sfa", item):
                                    with txl.if_(kind == 1), txl.then_():
                                        wait_done(e, mt, owns=g1_rows(row0, half)[1:])
                                # Each tile's copy is issued in "sfa" and forwarded, once landed, in "sfa_forward".
                                scale_a_copies(kind, e, nt, row0, nkb, sstate, half, kbn, item)
                                txl.assign(kbn, kbn + nkb)
                        txl.assign(j, j + 1)
                with txl.else_():
                    with txl.while_(running == 1):
                        with mk.task("sfb", j * num_ctas + cta):
                            mk.take(launcher, 0, owns=sfb_set)
                            with txl.if_(j == 0), txl.then_():
                                txl.ptx.fence.proxy.async_.global_()
                            read_task(j, tstate, kind, e, mt, nt, row0, valid, nkb, half)
                            with txl.if_(kind == 2):
                                with txl.then_():
                                    txl.assign(running, txl.int32(0))
                                with txl.else_():
                                    with txl.if_(kind == 1), txl.then_():
                                        wait_done(e, mt, owns=())
                                    scale_loads(kind, e, nt, row0, nkb, sstate, half, aw, kbn)
                                    txl.assign(kbn, kbn + nkb)
                        txl.assign(j, j + 1)

        # ---- math: the task's accumulator drained to act (GEMM 1) or partial (GEMM 2) -------------------
        with math_role:
            mw = warp - MATH_WARP0
            wg = mw // 4
            row = (mw % 4) * 32 + lane
            tstate = txl.PipelineState(TASK_RING, phase=0)
            astate = txl.PipelineState(1, phase=0)
            kind = i32(txl.int32(0))
            e = i32(txl.int32(0))
            mt = i32(txl.int32(0))
            nt = i32(txl.int32(0))
            row0 = i32(txl.int32(0))
            valid = i32(txl.int32(0))
            nkb = i32(txl.int32(0))
            half = i32(txl.int32(0))
            acc = txl.alloc_local((128,), txl.f32)
            tile_ctr = i32(txl.int32(0))
            j = i32(txl.int32(0))
            accn = i32(txl.int32(0))
            running = i32(txl.int32(1))

            def drain_tmem(cols):
                # Every math warp reads its own 32-row slices.  A half-width
                # task leaves the upper half untouched, but that storage must
                # still travel through acc_full/acc_free so a later full-width
                # task can reclaim it.  Assign the untouched half to the same
                # warps as the corresponding lower-half columns.  The scale
                # columns are likewise partitioned by warp-group and row;
                # math does not access them, but carries them without making
                # eight overlapping releases of the whole TMEM allocation.
                owned_cols = cols if len(cols) == 4 else cols + [col + BN // 2 for col in cols]
                row_lo = (mw % 4) * 32
                row_hi = row_lo + 32
                scale_width = SFB_TMEM_COL + 8 - SFA_TMEM_COL
                scale_lo = SFA_TMEM_COL + wg * scale_width // 2
                scale_hi = SFA_TMEM_COL + (wg + 1) * scale_width // 2
                acc_here = tuple(
                    R((tmem_slot, row_lo, row_hi, col, col + 32)) for col in owned_cols
                ) + (R((tmem_slot, row_lo, row_hi, scale_lo, scale_hi)),)
                tk_f = iket_range("math-wait-tfull")
                mk.take(acc_full, accn, at=(0, astate.phase), owns=acc_here)
                iket_end(tk_f)
                txl.ptx.tcgen05.fence__after_thread_sync()
                for c, col in enumerate(cols):
                    taddr = tmem_base + txl.uint32(col)
                    txl.ptx[TMEM_LD32](*[acc[c * 32 + i] for i in range(32)], taddr)
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(acc_free, accn, at=(0, astate.phase), owns=acc_here)
                astate.advance()

            L = (mw % 4) * 32 + lane
            hi = (mw % 4) // 2
            rowh = ((mw % 4) % 2) * 32 + lane

            def g1_mainloop(cols, sb_base0, sb_base1, arow):
                drain_tmem(cols)

            def g1_epilogue(nval, arow, is_valid, colbase, amax_slot, amax_others, a2s_writer):
                h = txl.alloc_local((64,), txl.f32)
                amax = f32(txl.float32(0.0))
                for j_ in range(nval):
                    uu = acc[nval + j_]
                    sig = txl.idioms.sigmoid_tanh_approx_f32(uu)
                    txl.assign(h[j_], txl.Select(is_valid, uu * sig * acc[j_], txl.float32(0.0)))
                    txl.assign(amax, txl.max(amax, txl.fabs(h[j_])))
                # The row maxima are exchanged under the math warps' own barriers.  Keep the
                # permission until the closing barrier has joined every reader back to lane 0.
                mk.take(launcher, 0, owns=W(s_amax))
                txl.ptx.st.shared.f32(s_amax.ptr_to([amax_slot]), amax)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32((NWARPS - MATH_WARP0) * 32))
                for other in amax_others:
                    oam = txl.local_scalar(txl.f32)
                    txl.ptx.ld.shared.f32(oam, s_amax.ptr_to([other]))
                    txl.assign(amax, txl.max(amax, oam))
                inv = f32(
                    txl.Select(amax > txl.float32(0.0), txl.float32(FP8_MAX) / amax, txl.float32(0.0))
                )
                q = txl.alloc_local((16,), txl.u32)
                for j_ in range(nval // 4):
                    lo16 = txl.local_scalar(txl.u16)
                    hi16 = txl.local_scalar(txl.u16)
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(lo16, h[4 * j_ + 1] * inv, h[4 * j_] * inv)
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(hi16, h[4 * j_ + 3] * inv, h[4 * j_ + 2] * inv)
                    txl.assign(
                        q[j_],
                        txl.bitwise_or(
                            txl.cast(lo16, "uint32"),
                            txl.shift_left(txl.cast(hi16, "uint32"), txl.uint32(16)),
                        ),
                    )
                abase = arow * INTER + nt * 128 + colbase
                for j_ in range(nval // 16):
                    txl.ptx.st.global_.v4.b32(
                        act.ptr_to([abase + j_ * 16]),
                        q[4 * j_],
                        q[4 * j_ + 1],
                        q[4 * j_ + 2],
                        q[4 * j_ + 3],
                    )
                with txl.if_(a2s_writer), txl.then_():
                    sbyte = txl.cast(ue8m0_pack4(amax * txl.float32(1.0 / FP8_MAX)), "uint8")
                    ht = arow // BM
                    lr = arow - ht * BM
                    wp = (ht * A2_PACKS + nt // 2) * BM + (lr % 32) * 4 + lr // 32
                    txl.ptx.st.global_.u8(a2p.ptr_to([wp * 4 + nt % 2]), sbyte)
                    ht2 = arow // (BM // 2)
                    lr2 = arow - ht2 * (BM // 2)
                    wh = (ht2 * A2_PACKS + nt // 2) * BM + (lr2 % 32) * 4 + lr2 // 32
                    txl.ptx.st.global_.u8(a2h.ptr_to([wh * 4 + nt % 2]), sbyte)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32((NWARPS - MATH_WARP0) * 32))
                mk.give(launcher, 0, owns=W(s_amax))
                with txl.if_(txl.And(mw == 0, lane == 0)), txl.then_():
                    word = e * MAXMT + mt
                    mk.give(done_b, word, at=(word, PAIR * NT1), owns=g1_block(row0, nt, half))

            def g2_mainloop(cols, sb_base, arow):
                drain_tmem(cols)

            def g2_store(npk, nq, prow, pdiv, dst_row, valid_row):
                """GEMM 2's epilogue: the weighted accumulator to fp8, through s_epi to partial."""
                pk = txl.alloc_local((npk,), txl.u32)
                for j_ in range(npk):
                    lo = txl.local_scalar(txl.u16)
                    hi8 = txl.local_scalar(txl.u16)
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(
                        lo, acc[4 * j_ + 1] * wtok, acc[4 * j_] * wtok
                    )
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(
                        hi8, acc[4 * j_ + 3] * wtok, acc[4 * j_ + 2] * wtok
                    )
                    txl.assign(
                        pk[j_],
                        txl.bitwise_or(
                            txl.cast(lo, "uint32"),
                            txl.shift_left(
                                txl.cast(hi8, "uint32"), txl.uint32(16)
                            ),
                        ),
                    )
                for r in range(2):
                    with txl.if_(lane // 16 == r), txl.then_():
                        for j_ in range(npk // 4):
                            txl.ptx.st.shared.v4.b32(
                                s_epi.ptr_to([mw, lane % 16, j_ * 4]),
                                pk[4 * j_],
                                pk[4 * j_ + 1],
                                pk[4 * j_ + 2],
                                pk[4 * j_ + 3],
                            )
                        txl.ptx.st.shared.s32(
                            s_epi.ptr_to([mw, lane % 16, 32]), dst_row
                        )
                        txl.ptx.st.shared.s32(
                            s_epi.ptr_to([mw, lane % 16, 33]),
                            txl.cast(valid_row, "int32"),
                        )
                    txl.cuda.warp_sync()
                    for q in range(nq):
                        f = q * 32 + lane
                        row_i = f // pdiv
                        piece = f % pdiv
                        t0 = txl.local_scalar(txl.u32)
                        t1 = txl.local_scalar(txl.u32)
                        t2 = txl.local_scalar(txl.u32)
                        t3 = txl.local_scalar(txl.u32)
                        txl.ptx.ld.shared.v4.b32(
                            t0,
                            t1,
                            t2,
                            t3,
                            s_epi.ptr_to([mw, row_i, piece * 4]),
                        )
                        doff = txl.local_scalar(txl.i32)
                        dval = txl.local_scalar(txl.i32)
                        txl.ptx.ld.shared.s32(
                            doff, s_epi.ptr_to([mw, row_i, 32])
                        )
                        txl.ptx.ld.shared.s32(
                            dval, s_epi.ptr_to([mw, row_i, 33])
                        )
                        with txl.if_(dval != 0), txl.then_():
                            txl.ptx.st.global_.v4.b32(
                                partial.ptr_to([doff + piece * 16]),
                                t0,
                                t1,
                                t2,
                                t3,
                            )
                    txl.cuda.warp_sync()

            # j is this cluster role's record count, not the global ticket.  Dispatch from the posted record:
            # multiple clusters consume different subsequences of the global G1/G2 stream.
            with txl.while_(running == 1):
                with mk.task(
                    "math_record",
                    (j * num_ctas + cta) * (NWARPS - MATH_WARP0) + mw,
                ):
                    read_task(j, tstate, kind, e, mt, nt, row0, valid, nkb, half)
                with txl.if_(kind == 0):
                    with txl.then_():
                        with mk.task("math_g1", j * num_ctas + cta):
                            arow_p = i32(row0 + crank * BM + row)
                            is_valid_p = row + crank * BM < valid
                            arow_h = i32(row0 + crank * (BM // 2) + rowh)
                            valid_h = txl.max(
                                txl.min(valid - crank * (BM // 2), txl.int32(BM // 2)), txl.int32(0)
                            )
                            is_valid_h = rowh < valid_h
                            par = txl.bitwise_and(tile_ctr, txl.int32(1))
                            tk_tile = iket_range("math-tile")
                            mk.take(launcher, 0, owns=(*g1_block(row0, nt, half), done_ready))
                            sb_base0 = e * (32 * KB1) + nt * KB1
                            sb_base1 = e * (32 * KB1) + (16 + nt) * KB1
                            with txl.if_(half != 0):
                                with txl.then_():
                                    g1_mainloop(
                                        [wg * 32, 64 + wg * 32], sb_base0, sb_base1, arow_h
                                    )
                                    tk_ep = iket_range("math-epi-g1")
                                    slot_h = par * 256 + (wg * 2 + hi) * 64 + rowh
                                    others = [
                                        par * 256 + (w2 * 2 + h2) * 64 + rowh
                                        for w2 in range(2)
                                        for h2 in range(2)
                                    ]
                                    g1_epilogue(
                                        32,
                                        arow_h,
                                        is_valid_h,
                                        hi * 64 + wg * 32,
                                        slot_h,
                                        [
                                            txl.Select(txl.And(w2 == wg, h2 == hi), slot_h, o)
                                            for (w2, h2), o in zip(
                                                [(a, b) for a in range(2) for b in range(2)],
                                                others,
                                            )
                                        ],
                                        txl.And(wg == 0, hi == 0),
                                    )
                                    iket_end(tk_ep)
                                with txl.else_():
                                    g1_mainloop(
                                        [
                                            wg * 64,
                                            wg * 64 + 32,
                                            128 + wg * 64,
                                            128 + wg * 64 + 32,
                                        ],
                                        sb_base0,
                                        sb_base1,
                                        arow_p,
                                    )
                                    tk_ep = iket_range("math-epi-g1")
                                    g1_epilogue(
                                        64,
                                        arow_p,
                                        is_valid_p,
                                        wg * 64,
                                        par * 256 + wg * 128 + row,
                                        [par * 256 + (1 - wg) * 128 + row],
                                        wg == 0,
                                    )
                                    iket_end(tk_ep)
                            iket_end(tk_tile)
                            txl.assign(tile_ctr, tile_ctr + 1)
                            txl.assign(accn, accn + 1)
                    with txl.else_():
                        with txl.if_(kind == 1):
                            with txl.then_():
                                with mk.task(
                                    "math_g2",
                                    (j * num_ctas + cta) * (NWARPS - MATH_WARP0) + mw,
                                ):
                                    partial_piece = g2_block(row0, nt, half, mw)
                                    math_g2_owned = (*math_g2_local, partial_piece)
                                    mk.take(launcher, 0, owns=(*math_g2_owned, R(sorted_w), done_ready))
                                    arow_p = i32(row0 + crank * BM + row)
                                    is_valid_p = row + crank * BM < valid
                                    arow_h = i32(row0 + crank * (BM // 2) + rowh)
                                    valid_h = txl.max(
                                        txl.min(valid - crank * (BM // 2), txl.int32(BM // 2)), txl.int32(0)
                                    )
                                    is_valid_h = rowh < valid_h
                                    arow = i32(txl.Select(half != 0, arow_h, arow_p))
                                    tk_tile = iket_range("math-tile")
                                    tk_d = iket_range("math-wait-done")
                                    word = e * MAXMT + mt
                                    mk.take(done_b, word, at=(word, PAIR * NT1), owns=())
                                    iket_end(tk_d)
                                    wtok = f32(txl.float32(0.0))
                                    with txl.if_(arow < row0 + valid), txl.then_():
                                        txl.ptx.ld.global_.f32(wtok, sorted_w.ptr_to([arow]))
                                    with txl.if_(half != 0):
                                        with txl.then_():
                                            g2_mainloop(
                                                [wg * 64, wg * 64 + 32],
                                                e * (KB1 * KB2) + (nt * 2 + hi) * KB2,
                                                arow_h,
                                            )
                                            tk_ep = iket_range("math-epi-g2")
                                            cbase_h = nt * BN + hi * 128 + wg * 64
                                            g2_store(16, 2, None, 4, arow_h * HIDDEN + cbase_h, is_valid_h)
                                            iket_end(tk_ep)
                                        with txl.else_():
                                            g2_mainloop(
                                                [wg * 128, wg * 128 + 32, wg * 128 + 64, wg * 128 + 96],
                                                e * (KB1 * KB2) + (nt * 2 + wg) * KB2,
                                                arow_p,
                                            )
                                            tk_ep = iket_range("math-epi-g2")
                                            cbase = nt * BN + wg * 128
                                            g2_store(32, 4, None, 8, arow * HIDDEN + cbase, is_valid_p)
                                            iket_end(tk_ep)
                                    iket_end(tk_tile)
                                    txl.assign(tile_ctr, tile_ctr + 1)
                                    txl.assign(accn, accn + 1)
                                    # g2_store's closing warp_sync follows every lane's s_epi and partial access.
                                    mk.give(launcher, 0, owns=math_g2_local)
                                    # gemm_end's CTA barrier hands the partial piece to thread 0.
                                    mk.permission.collect(g2_pieces, partial_piece)
                                    mk.give(cta_join, 2, at=(0,), owns=partial_piece)
                            with txl.else_():
                                txl.assign(running, txl.int32(0))
                txl.assign(j, j + 1)

        # ---- gemm_end: this CTA's returns to grid round 2 -----------------------------------------------
        # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
        # belong to different Tile occurrences).
        with mk.task("gemm_end_arrive", cta):
            mk.give(cta_join, 2, at=(0,), owns=())
        with mk.task("gemm_end", cta):
            txl.cuda.iket.mark("G-done")
            # The round's leading CTA barrier joins this CTA's roles and hands thread 0 the partial pieces of
            # its math warps; thread 0 takes back the phase state it carried from the CTA's launcher.
            mk.take(cta_join, 2, at=(0,), owns=g2_pieces)
            with txl.if_(tid == 0), txl.then_():
                mk.take(launcher, 0, owns=(*carried, partial_share))
                mk.give(grid, 2, at=grid_at(2), flip=cta == 0, owns=(*carried, partial_share, g2_pieces))

        # ---- combine: the CTA's tokens zeroed or summed, then its exit arrival ----------------------------
        is_last = txl.local_scalar("int32", init=txl.int32(0))
        fin_ctr = route_ready[-1]
        with mk.task("combine", cta):
            with txl.if_(tid == 0), txl.then_():
                mk.take(grid, 2, at=grid_at(2), owns=(*carried, R(partial)))
                mk.take(launcher, 0, owns=APPEND(out))
            txl.ptx.bar.sync(txl.uint32(0))
            txl.cuda.iket.mark("F-start")

            with aux_role:
                aw = warp - 2
                zt = i32(cta * 2 + aw)
                with txl.while_(zt < T):
                    zc = txl.local_scalar(txl.i32)
                    txl.ptx.ld.global_.s32(zc, tok_cnt.ptr_to([zt]))
                    with txl.if_(zc == 0), txl.then_():
                        for j_ in range(HIDDEN // 256):
                            txl.ptx.st.global_.v4.b32(
                                out.ptr_to([zt * HIDDEN + j_ * 256 + lane * 8]),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                            )
                    txl.assign(zt, zt + num_ctas * 2)

            with math_role:
                mw = warp - MATH_WARP0
                nmw = NWARPS - MATH_WARP0
                ngw = num_ctas * nmw
                nfin_u = txl.local_scalar(txl.u32)
                txl.ptx.ld.global_.u32(nfin_u, task_ctr.ptr_to([2]))
                nfin = i32(txl.cast(nfin_u, "int32"))
                fi = i32(cta * nmw + mw)
                ft = i32(txl.int32(0))
                mypos = i32(txl.int32(-1))
                posk = txl.alloc_local((8,), txl.i32)
                cpos = txl.alloc_local((8,), txl.i32)
                pw2 = txl.alloc_local((FIN_G, FIN_RPP, 2, 2), txl.u32)
                bacc2 = txl.alloc_local((FIN_G, 2, 4), txl.u32)

                def load_tok(dst_ft, dst_pos, idx):
                    txl.ptx.ld.global_.s32(dst_ft, fin_list.ptr_to([idx]))
                    with txl.if_(lane < 8), txl.then_():
                        txl.ptx.ld.global_.s32(dst_pos, pos_of.ptr_to([dst_ft * TOPK + lane]))

                with txl.if_(fi < nfin), txl.then_():
                    load_tok(ft, mypos, fi)
                with txl.while_(fi < nfin):
                    fi_n = i32(fi + ngw)
                    ft_n = i32(txl.int32(0))
                    mypos_n = i32(txl.int32(-1))
                    with txl.if_(fi_n < nfin), txl.then_():
                        load_tok(ft_n, mypos_n, fi_n)

                    bal = txl.local_scalar(txl.u32)
                    txl.ptx.vote_sync.ballot.b32(
                        bal,
                        txl.ptx.pred(txl.cast(txl.And(lane < 8, mypos >= 0), "uint32")),
                        txl.uint32(0xFFFFFFFF),
                    )
                    fc = i32(txl.cast(txl.popcount(bal), "int32"))
                    for k in range(8):
                        shfl_idx(posk[k], mypos, txl.int32(k))
                    for j_ in range(8):
                        txl.assign(cpos[j_], txl.int32(-1))
                    for k in range(8):
                        rk = i32(
                            txl.cast(txl.popcount(txl.bitwise_and(bal, txl.uint32((1 << k) - 1))), "int32")
                        )
                        vk = txl.bitwise_and(txl.shift_right(bal, txl.uint32(k)), txl.uint32(1)) != txl.uint32(0)
                        for j_ in range(8):
                            txl.assign(
                                cpos[j_],
                                txl.Select(txl.And(vk, rk == txl.int32(j_)), posk[k] * HIDDEN, cpos[j_]),
                            )
                    for cbase in range(0, HIDDEN, 512 * FIN_G):
                        ng = min(FIN_G, (HIDDEN - cbase) // 512)
                        for g in range(ng):
                            for h in range(2):
                                for i in range(4):
                                    txl.assign(bacc2[g, h, i], txl.uint32(0))

                        def fin_pass(r0):
                            rows = [r for r in range(r0, min(r0 + FIN_RPP, 8))]
                            for jj, r in enumerate(rows):
                                with txl.if_(cpos[r] >= 0), txl.then_():
                                    for g in range(ng):
                                        for h in range(2):
                                            col = cbase + g * 512 + h * 256 + lane * 8
                                            txl.ptx.ld.global_.nc.v2.b32(
                                                pw2[g, jj, h, 0],
                                                pw2[g, jj, h, 1],
                                                partial.ptr_to([cpos[r] + col]),
                                            )
                            for jj, r in enumerate(rows):
                                with txl.if_(cpos[r] >= 0), txl.then_():
                                    for g in range(ng):
                                        for h in range(2):
                                            for q4 in range(2):
                                                lo2 = txl.local_scalar(txl.u32)
                                                hi2 = txl.local_scalar(txl.u32)
                                                raw4 = pw2[g, jj, h, q4]
                                                txl.ptx.cvt.rn.bf16x2.e4m3x2(
                                                    lo2,
                                                    txl.cast(
                                                        txl.bitwise_and(raw4, txl.uint32(0xFFFF)), "uint16"
                                                    ),
                                                )
                                                txl.ptx.cvt.rn.bf16x2.e4m3x2(
                                                    hi2,
                                                    txl.cast(txl.shift_right(raw4, txl.uint32(16)), "uint16"),
                                                )
                                                txl.ptx.add.rn.bf16x2(
                                                    bacc2[g, h, 2 * q4], bacc2[g, h, 2 * q4], lo2
                                                )
                                                txl.ptx.add.rn.bf16x2(
                                                    bacc2[g, h, 2 * q4 + 1],
                                                    bacc2[g, h, 2 * q4 + 1],
                                                    hi2,
                                                )

                        for r0 in range(0, 8, FIN_RPP):
                            if r0 == 0:
                                fin_pass(0)
                            else:
                                with txl.if_(fc > r0), txl.then_():
                                    fin_pass(r0)
                        for g in range(ng):
                            for h in range(2):
                                col = cbase + g * 512 + h * 256 + lane * 8
                                txl.ptx.st.global_.v4.b32(
                                    out.ptr_to([ft * HIDDEN + col]),
                                    bacc2[g, h, 0],
                                    bacc2[g, h, 1],
                                    bacc2[g, h, 2],
                                    bacc2[g, h, 3],
                                )
                    txl.assign(fi, fi_n)
                    txl.assign(ft, ft_n)
                    txl.assign(mypos, mypos_n)

            txl.cuda.iket.mark("F-done")
            txl.ptx.barrier.cluster.arrive.release.aligned()
            txl.ptx.barrier.cluster.wait.acquire.aligned()
            with txl.if_(warp == 2), txl.then_():
                txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](txl.uint32(0), txl.uint32(512))
            with txl.if_(tid == 0), txl.then_():
                last = mk.give(exit_b, 0, at=(3, num_ctas), owns=fin_ctr)
                txl.assign(is_last, txl.Select(last, txl.int32(1), txl.int32(0)))

        # ---- reset: the last CTA resets the counters for the next launch -------------------------------
        with txl.if_(txl.And(tid == 0, is_last != 0)), txl.then_():
            with mk.task("reset", cta):
                mk.take(exit_b, 0, at=(3, num_ctas), owns=W(task_ctr[2:3]))
                mk.init(exit_b, at=3)
                txl.ptx.st.global_.u32(task_ctr.ptr_to([2]), txl.uint32(0))
                mk.give(launcher, 0, owns=W(task_ctr[2:3]))

    return moe_mega


def get_kernel(**kwargs):
    _cfg(**kwargs)
    return build_kernel(_num_ctas(**kwargs)).func
