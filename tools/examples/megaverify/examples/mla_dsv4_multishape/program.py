# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DeepSeek-V4 sparse MLA decomposed into tasks; see records/mla_dsv4_multishape/plan.md."""

import copy

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.mla.mla_dsv4_multishape import (
    BN,
    D,
    FP8_P_LOG2_SCALE,
    FP8_P_SCALE,
    FP8_RESCALE_THRESHOLD,
    LOG2E,
    N_LOADER_WARPS,
    N_SBUF,
    N_SOFTMAX_WARPS,
    NEG_INF,
    O_COL,
    RESCALE_THRESHOLD,
    S_COL,
    TMEM_COLS,
    TWO_PASS_MAX_BLOCKS,
    WARPS,
    _BULK_S2C,
    _CP_ASYNC,
    _CP_ASYNC_ARRIVE,
    _COMMIT,
    _MMA_WS,
    _Q_HINT,
    _TCGEN_CP_128X256,
    _TMA_2D,
    _TMA_4D,
    _TMA_S2G_2D,
    _TMEM_LD16,
    _TMEM_LD32,
    _chunk_bytes,
    _desc_add,
    _idesc,
    _recv_plan,
    _replace_smem_desc_addr,
)

R, W = mk.permission.R, mk.permission.W


def make_kernel(
    *,
    fp8,
    h_total,
    h_valid,
    groups,
    q_tokens,
    ktot,
    splits,
    bpc,
    nstage,
    swa_rows,
    comp_rows,
    n_items=None,
    backend_config=None,
):
    direct_output = fp8 and q_tokens <= 64 and splits > 1
    short_split_decode = fp8 and q_tokens <= 64 and h_total == 64 and splits == 5 and bpc == 2
    small = h_valid <= 32
    BM = 32 if small else 64
    import os

    q_in_tmem = (
        (not fp8)
        and (not small)
        and splits == 1
        and (q_tokens > 64 or os.environ.get("MLA_FORCE_Q_TMEM") == "1")
    )
    S_BASE = 384 if q_in_tmem else S_COL
    S_STRIDE = 64 if q_in_tmem else (16 if small else 32)
    O_BASE = 0 if q_in_tmem else (64 if small else O_COL)
    TMEM_USED = 256 if small else TMEM_COLS
    score_elems = 16 if small else 32
    stats_bytes = BM * 2 * 4
    esize = 1 if fp8 else 2
    dt = "float8_e4m3fn" if fp8 else "bfloat16"
    gt = "uint8" if fp8 else "bfloat16"
    tmap_dtype = "uint8" if fp8 else "bfloat16"
    atom = 128 if fp8 else 64
    natom = D // atom
    row_bytes = D * esize
    stage_bytes = 64 * row_bytes
    stage16 = stage_bytes // 16
    q_bytes = BM * row_bytes
    mma_k = 32 if fp8 else 16
    qk_steps = D // mma_k
    pv_steps = BN // mma_k
    pstage16 = (BM * BN * esize) // 16
    half16 = (D // 2) * 64 * esize // 16
    chunk_elems = 16 // esize
    half_elems = D // 2
    chunks_per_thread = half_elems // chunk_elems
    kblk = (ktot + BN - 1) // BN
    C = splits
    ch_max = (8 + C - 1) // C

    recv_where = _recv_plan(fp8, nstage, bpc, C, h_valid)
    if recv_where is None:
        raise ValueError("receive buffer does not fit in shared memory for this split")
    recv_kind, recv_bytes = recv_where
    HGc = ((h_valid + 7) // 8) * 8
    CHUNK = _chunk_bytes(h_valid)
    XCHUNK = CHUNK  # All peer partials travel as BF16.
    staging_bytes = 8 * CHUNK

    two_pass_blocks = TWO_PASS_MAX_BLOCKS
    two_pass = bpc <= min(two_pass_blocks, nstage)
    n_sbuf = N_SBUF if two_pass else 2
    q_rows = q_tokens * h_total
    if n_items is None:
        n_items = q_tokens * groups
    grid = n_items * C

    idesc_qk = _idesc(128 if q_in_tmem else BN, fp8, False, BM)
    idesc_pv = _idesc(256, fp8, True, BM)
    mma_ws = _MMA_WS[fp8]
    p_swizzle = txl.SwizzleMode.SWIZZLE_64B_ATOM if fp8 else txl.SwizzleMode.SWIZZLE_128B_ATOM
    guard_cols = ktot % BN != 0
    nthreads = WARPS * 32

    def prepare_host(params):
        descriptor = txl.stack_alloca("tensormap", 1)
        if q_in_tmem:
            txl.cu_tensor_map_encode_tiled(
                descriptor,
                tmap_dtype,
                4,
                txl.handle_add_byte_offset(params["q"].data, 0),
                64,
                h_total,
                D // 64,
                q_tokens,
                row_bytes,
                64 * esize,
                h_total * row_bytes,
                64,
                64,
                D // 64,
                1,
                1,
                1,
                1,
                1,
                0,
                3,
                3,
                0,
            )
        else:
            txl.cu_tensor_map_encode_tiled(
                descriptor,
                tmap_dtype,
                2,
                txl.handle_add_byte_offset(params["q"].data, 0),
                D,
                q_rows,
                row_bytes,
                atom,
                BM,
                1,
                1,
                0,
                3,
                3,
                0,
            )
        out_desc = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            out_desc,
            "bfloat16",
            2,
            txl.handle_add_byte_offset(params["out"].data, 0),
            D,
            q_rows,
            D * 2,
            64,
            h_valid,
            1,
            1,
            0,
            3,
            0,
            0,
        )
        return (descriptor, out_desc)

    @txl.kernel()
    def mla_dsv4_splitk(
        q: txl.Tensor((q_rows * D,), gt),
        swa: txl.Tensor((swa_rows * D,), gt),
        comp: txl.Tensor((comp_rows * D,), gt),
        indices: txl.Tensor((q_tokens * ktot,), "int32"),
        lens: txl.Tensor((q_tokens,), "int32"),
        sinks: txl.Tensor((h_total,), "float32"),
        out: txl.Tensor((q_rows * D,), "bfloat16"),
        scale_log2: "float32",
        bmm2_scale: "float32",
        item_base: "int32",
    ):
        host = prepare_host(
            {
                "q": q,
                "swa": swa,
                "comp": comp,
                "indices": indices,
                "lens": lens,
                "sinks": sinks,
                "out": out,
                "scale_log2": scale_log2,
                "bmm2_scale": bmm2_scale,
                "item_base": item_base,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=grid,
                block=WARPS * 32,
                cluster=(C,) if C > 1 else None,
                preferred_cluster=[C] if C > 1 else None,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        q_tmap, out_tmap = host
        bid = txl.cta_id()
        if C > 1:
            pass
        rank = bid % C
        cluster_idx = bid // C + item_base
        tok = cluster_idx // groups
        grp = cluster_idx % groups
        warp = txl.warp_id()
        lane = txl.lane_id()
        tid = txl.thread_id()

        def cvta(ptr):
            return txl.cuda.cvta_generic_to_shared(ptr)

        smem = txl.smem_pool()
        pool = smem.pool

        k_tile = smem.alloc((nstage, 64, D), dt, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        if q_in_tmem:
            kv_end = pool.offset
            pool.move_base_to(kv_end - stage_bytes)
            q_tile = smem.alloc((BM, D), dt, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
            pool.move_base_to(kv_end)
        else:
            q_tile = smem.alloc((BM, D), dt, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
            kv_end = pool.offset
        recv = None
        pool.move_base_to(0)

        staging = pool.alloc((staging_bytes // 2,), "uint16", align=1024)
        if recv_kind == "alias":
            pool.move_base_to(kv_end - recv_bytes)
            recv = pool.alloc((recv_bytes // 2,), "uint16", align=1024)
        pool.move_base_to(kv_end)
        if recv_kind == "own":
            recv = pool.alloc((recv_bytes // 2,), "uint16", align=1024)
        p_tile = smem.alloc((2, BM, BN), dt, swizzle=p_swizzle)
        maskbuf = pool.alloc((nstage, 4), "uint16", align=16)
        rowbuf = pool.alloc((2, 128), "float32", align=16)
        if q_in_tmem:
            score_exchange = pool.alloc((4, 32 * 32), "float32", align=16)
        lbuf = pool.alloc((128,), "float32", align=16)
        stats_all = pool.alloc((C, BM, 2), "float32", align=16)
        tmem_base = pool.alloc((4,), "uint32", align=16)
        q_ready = txl.TMABar(pool, 1)
        q_tmem_ready = txl.TCGen05Bar(pool, 1)
        k_ready = txl.MBarrier(pool, nstage)
        mask_ready = txl.MBarrier(pool, nstage)
        k_empty = txl.TCGen05Bar(pool, nstage)
        s_ready = txl.TCGen05Bar(pool, n_sbuf)
        s_free = txl.MBarrier(pool, n_sbuf)
        p_ready = txl.MBarrier(pool, 2)
        pv_half = txl.TCGen05Bar(pool, 2)
        p_free = txl.TCGen05Bar(pool, 2)
        recv_full = txl.MBarrier(pool, ch_max)
        peer_ready = txl.MBarrier(pool, 1)
        stats_full = txl.MBarrier(pool, 1)
        # A physical byte view of the region the K stages, Q, the output staging and the receive window share
        # (records/mla_dsv4_multishape/plan.md: permissions name the physical bytes; a swizzled tile's view is logical).
        mk_pool_end = pool.offset
        pool.move_base_to(0)
        phys = pool.alloc((kv_end,), "uint8")
        pool.move_base_to(mk_pool_end)
        smem.commit()

        def bar_addr(bar, i):
            return cvta(txl.address_of(bar.buf[i]))

        def bar_init(bar, i, count):
            txl.ptx["mbarrier.init.shared.b64"](bar_addr(bar, i), txl.uint32(count))

        def iket_range(name):
            token = txl.alloc_local((1,), "uint32")
            txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        def iket_end(token):
            txl.cuda.iket.range_end(token[0])

        def hot_wait(bar, i, parity):
            """Spin on an mbarrier phase without a suspend-time hint."""
            done = txl.local_scalar("uint32", init=txl.uint32(0))
            addr = bar_addr(bar, i)
            with txl.while_(done == txl.uint32(0)):
                txl.ptx["mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"](
                    done, addr, txl.cast(parity, "uint32")
                )

        len_t = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(len_t, lens.ptr_to([tok]))
        kblk_valid = txl.min(txl.int32(kblk), (len_t + (BN - 1)) // BN)
        first_blk = rank * bpc
        n_blk = txl.local_scalar(
            "int32", init=txl.max(txl.min(kblk_valid - first_blk, txl.int32(bpc)), 0)
        )

        # ---- links (records/mla_dsv4_multishape/plan.md) -----------------------------------------------------------------------------------
        launcher = mk.link()
        q_ready_l = mk.link(mk.contracts.Mbarrier, q_ready, wait_hint="none")
        q_tmem_ready_l = mk.link(mk.contracts.Mbarrier, q_tmem_ready, wait_hint="none")
        k_ready_l = mk.link(mk.contracts.Mbarrier, k_ready, wait_hint="none")
        mask_ready_l = mk.link(mk.contracts.Mbarrier, mask_ready, wait_hint="none")
        k_empty_l = mk.link(mk.contracts.Mbarrier, k_empty, wait_hint="none")
        s_ready_l = mk.link(mk.contracts.Mbarrier, s_ready, wait_hint="none")
        s_free_l = mk.link(mk.contracts.Mbarrier, s_free, wait_hint="none")
        # The PV issuer's handoffs with the softmax (records/mla_dsv4_multishape/plan.md): P, the K stage, its mask words and O to the PV
        # (p_ready); the PV's commit returns the P buffer and O, and a stage no later block reuses (p_free); in the
        # two-pass form each PV half's commit hands its O columns and the stage half it read (pv_half).
        p_ready_l = mk.link(mk.contracts.Mbarrier, p_ready, wait_hint="none")
        p_free_l = mk.link(mk.contracts.Mbarrier, p_free, wait_hint="none")
        pv_half_l = mk.link(mk.contracts.Mbarrier, pv_half, wait_hint="none")
        if C > 1:
            # The rank whose peer_ready an announce arrives on (the source's unrolled `r`).
            peer_rank = txl.local_scalar("int32", init=txl.int32(0))
            peer_ready_l = mk.link(mk.contracts.Mbarrier, peer_ready, remote=peer_rank, scope="cluster",
                                   wait_hint="none")
            recv_full_l = mk.link(mk.contracts.Mbarrier, recv_full, scope="cluster", wait_hint="none")
            stats_full_l = mk.link(mk.contracts.Mbarrier, stats_full, scope="cluster", wait_hint="none")

        q_byte_off = kv_end - q_bytes
        recv_off = kv_end - recv_bytes if recv_kind == "alias" else None

        def sized(count, active):
            return count if active is True else txl.if_then_else(active, count, 0)

        def k_stage(stage, active=True):
            lo = stage * stage_bytes
            return W(phys[lo:lo + sized(stage_bytes, active)])

        def k_piece(stage, row, a, j):
            # The 16-byte piece j of atom a of row `row` (SWIZZLE_128B: 8-row by 128-byte atoms, pieces XORed by row).
            lo = stage * stage_bytes + a * 8192 + row * 128 + txl.bitwise_xor(j, txl.bitwise_and(row, 7)) * 16
            return W(phys[lo:lo + 16])

        def mask_words(stage, active=True):
            return W(maskbuf[stage, 0:sized(4, active)])

        def q_region():
            return W(phys[q_byte_off:q_byte_off + q_bytes])

        def tmem(lo, hi, warp_=None, active=True):
            # Columns [lo, hi) of every lane, or of the 32 lanes warp `warp_` reaches.
            rows = (0, 128) if warp_ is None else (32 * txl.bitwise_and(warp_, 3), 32 * txl.bitwise_and(warp_, 3) + 32)
            return W((tmem_base, rows[0], rows[1], lo, lo + sized(hi - lo, active)))

        def s_cols(sbuf):
            return S_BASE + sbuf * S_STRIDE, S_BASE + sbuf * S_STRIDE + (64 if q_in_tmem else S_STRIDE)

        o_width = 128 if small else 256

        def p_buf(b):
            return W(p_tile.buf[b, 0:BM, 0:BN])

        def epi_half(c):
            # The PV half whose commit the epilogue waits before loading chunk c (and staging it over the stage).
            return (1 if c >= 2 else 0) if fp8 and not small else c // 4

        def pv_half_owns(stage, h):
            # Two-pass: what PV half h's commit hands the epilogue: the O columns and the staging rows over the
            # stage of every chunk whose fetch waits for it (records/mla_dsv4_multishape/plan.md).
            owns = ()
            for c in range(8):
                if epi_half(c) != h:
                    continue
                if small:
                    lo = O_BASE + (c // 4) * 64
                    owns += (W((tmem_base, 32 * (c % 4), 32 * (c % 4) + 32, lo, lo + 64)),)
                    rows = HGc * 128
                else:
                    lo = O_BASE + (c % 2) * 64 + (c // 4) * 128
                    owns += (W((tmem_base, 64 * ((c % 4) // 2), 64 * ((c % 4) // 2) + 64, lo, lo + 64)),)
                    rows = 64 * 128
                if c * CHUNK < stage_bytes:
                    base = stage * stage_bytes + c * CHUNK
                    owns += (W(phys[base:base + min(rows, stage_bytes - c * CHUNK)]),)
            return owns

        def s_tmem(sbuf, warp_=None):
            lo, hi = s_cols(sbuf)
            return tmem(lo, hi, warp_)

        def stage_part(stage, w_):
            # The bytes of K stage `stage` a softmax warp takes for the CTA (records/mla_dsv4_multishape/plan.md): layout G, warp 0 all of
            # it; layout E, warp 0 (1) the first (second) 4 KB of every 8 KB, the staging rows of heads 0-31
            # (32-63) of a chunk, which the warps of its pair stage.
            if small:
                return (k_stage(stage, active=w_ == 0),)
            base = stage * stage_bytes
            half = txl.bitwise_and(w_, 1)
            live = w_ < 2
            return tuple(W(phys[base + c_ * 8192 + half * 4096:base + c_ * 8192 + half * 4096 + sized(4096, live)])
                         for c_ in range(stage_bytes // 8192))

        def q_source():
            # The Q TMA boxes (one 4-D box, or natom 2-D boxes of one column atom each).
            tmap = mk.permission.tensor_map
            if q_in_tmem:
                return R(tmap(txl.address_of(q_tmap), (0, 64), (grp * 64, grp * 64 + 64), (0, D // 64),
                              (tok, tok + 1)))
            row0 = tok * h_total + grp * 64
            return R(tmap(txl.address_of(q_tmap), (0, D), (row0, row0 + BM)))

        reader = tid
        n_mine_of = lambda owner: (8 - owner + C - 1) // C  # noqa: E731 - the chunks rank `owner` combines

        def recv_slot(owner, sender, slot, own=W, ctas=None, active=True):
            # Sender's piece of slot `slot` in rank `owner`'s receive window (XCHUNK bytes).
            src_idx = sender - txl.if_then_else(sender > owner, 1, 0)
            lo = (slot * (C - 1) + src_idx) * XCHUNK // 2
            return own(recv[lo:lo + sized(XCHUNK // 2, active)], ctas=ctas)

        def recv_slots(owner, sender):
            return tuple(recv_slot(owner, sender, slot, active=slot < n_mine_of(owner)) for slot in range(ch_max))

        def announce_parts(lw_):
            # The slots of this CTA's receive window that loader warp lw_'s lane announces (peers r, r % 4 == lw_):
            # the pieces from the launch, and a function of the pieces over Q (taken when `live`).
            launch, over = [], []
            for r in range(C):
                for slot in range(ch_max):
                    src_idx = r - txl.if_then_else(r > rank, 1, 0)
                    active = txl.And(txl.And(r != rank, lw_ == r % N_LOADER_WARPS), slot < n_mine_of(rank))
                    if recv_kind == "own":
                        lo = (slot * (C - 1) + src_idx) * XCHUNK // 2
                        launch.append(W(recv[lo:lo + sized(XCHUNK // 2, active)]))
                        continue
                    a = recv_off + (slot * (C - 1) + src_idx) * XCHUNK
                    cut = txl.min(txl.max(a, q_byte_off), a + XCHUNK)
                    launch.append(W(phys[a:a + sized(cut - a, active)]))
                    over.append((cut, a + XCHUNK - cut, active))

            def over_q(live):
                return tuple(W(phys[c_:c_ + sized(n_, act if live is True else txl.And(act, live))])
                             for c_, n_, act in over)

            return tuple(launch), over_q

        def init_barriers():
            """Warp 0 (elected lane): every mbarrier plus the tensormap prefetch."""
            bar_init(q_ready, 0, 1)
            for i in range(nstage):
                bar_init(k_ready, i, N_LOADER_WARPS * 32)
                bar_init(mask_ready, i, N_LOADER_WARPS)
                bar_init(k_empty, i, 1)
            for b in range(n_sbuf):
                bar_init(s_ready, b, 1)
                bar_init(s_free, b, 128)
            bar_init(q_tmem_ready, 0, 1)
            for b in range(2):
                bar_init(p_ready, b, 128)
            bar_init(pv_half, 0, 1)
            bar_init(pv_half, 1, 1)
            bar_init(p_free, 0, 1)
            bar_init(p_free, 1, 1)
            for s_ in range(ch_max):
                bar_init(recv_full, s_, 1)
            bar_init(peer_ready, 0, max(C - 1, 1))
            bar_init(stats_full, 0, 1)
            txl.ptx["fence.mbarrier_init.release.cluster"]()
            txl.ptx["fence.proxy.async.shared::cta"]()
            txl.ptx.prefetch.tensormap(txl.address_of(q_tmap))

        def alloc_tmem():
            """Warp 8: the single TMEM allocation (must land at column 0)."""
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                cvta(txl.address_of(tmem_base[0])), txl.uint32(TMEM_USED)
            )
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(allocated, tmem_base.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(allocated == txl.uint32(0))

        def role_sync():
            """CTA-wide rendezvous: barriers initialised, TMEM allocated."""
            t_ps = iket_range("pro-sync")
            txl.ptx["bar.sync"](txl.uint32(1), txl.uint32(nthreads))
            iket_end(t_ps)

        def cluster_arrive():
            if C > 1:
                txl.ptx.barrier.cluster.arrive.relaxed.aligned()

        def cluster_wait():
            if C > 1:
                txl.ptx.barrier.cluster.wait.acquire.aligned()

        e_warp = txl.bitwise_and(warp, txl.int32(3))
        e_head = lane if small else 32 * txl.bitwise_and(e_warp, 1) + lane
        sink_own = txl.local_scalar("float32")

        def preload_sinks():
            txl.ptx.ld.global_.f32(
                sink_own, sinks.ptr_to([txl.min(grp * 64 + e_head, txl.int32(h_total - 1))])
            )

        def loader():
            lw = warp
            t_pi = iket_range("pro-init")
            with txl.if_(warp == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    init_barriers()
                    load_q = mk.task("load_q", 0)
                    load_q.__enter__()
                    mk.take(launcher, 0, owns=(q_region(), q_source()))
                    mk.give(q_ready_l, 0, at=(0,), owns=(), completion="target", tx=q_bytes)
                    if q_in_tmem:
                        txl.ptx[_TMA_4D](
                            cvta(q_tile.ptr_to(0, 0)),
                            txl.reinterpret(txl.address_of(q_tmap), ty=txl.handle().ty),
                            txl.int32(0),
                            grp * 64,
                            txl.int32(0),
                            tok,
                            bar_addr(q_ready, 0),
                            txl.uint64(_Q_HINT),
                        )
                    else:
                        for a in range(natom):
                            txl.ptx[_TMA_2D](
                                cvta(q_tile.ptr_to(0, a * atom)),
                                txl.reinterpret(txl.address_of(q_tmap), ty=txl.handle().ty),
                                txl.int32(a * atom),
                                tok * h_total + grp * 64,
                                bar_addr(q_ready, 0),
                                txl.uint64(_Q_HINT),
                            )
                    mk.give(q_ready_l, 0, at=(0,), owns=q_region(), completion="target")
                    load_q.__exit__(None, None, None)
            ring = txl.PipelineState(nstage, phase=0)
            sub = txl.bitwise_and(lane, txl.int32(7))
            idx_next = txl.local_scalar("int32", init=txl.int32(-1))

            def load_idx(k_blk, gated=True):
                """Row index owned by lanes 0..15 for block k_blk (or -1).  Block 0's column is
                always inside this token's index row, so its load is issued before the token
                length is known and its latency overlaps the lens load and the prologue."""
                txl.assign(idx_next, txl.int32(-1))
                col_n = (first_blk + k_blk) * BN + 16 * lw + lane
                cell = R(indices[tok * ktot + col_n:tok * ktot + col_n + 1])
                with txl.if_(txl.And(lane < 16, k_blk < n_blk) if gated else lane < 16), txl.then_():
                    if guard_cols:
                        with txl.if_(col_n < ktot), txl.then_():
                            mk.take(launcher, reader, owns=cell)
                            txl.ptx.ld.global_.s32(idx_next, indices.ptr_to([tok * ktot + col_n]))
                            mk.give(launcher, reader, owns=cell)
                    else:
                        mk.take(launcher, reader, owns=cell)
                        txl.ptx.ld.global_.s32(idx_next, indices.ptr_to([tok * ktot + col_n]))
                        mk.give(launcher, reader, owns=cell)

            with mk.task("load", 0):
                load_idx(txl.int32(0), gated=False)
            preload_sinks()
            iket_end(t_pi)
            role_sync()
            cluster_arrive()
            with txl.serial(n_blk, unroll=False) as k:
              with mk.task("load", k):
                t_idx = iket_range("ld-idx")
                gblk = first_blk + k
                col = gblk * BN + 16 * lw + lane
                idx = txl.local_scalar("int32", init=idx_next)
                load_idx(k + 1)
                valid = txl.And(txl.And(idx >= 0, col < len_t), lane < 16)
                m = txl.local_scalar("uint32")
                txl.ptx.vote_sync.ballot.b32(m, txl.ptx.pred(valid), txl.uint32(0xFFFFFFFF))

                idx_q = [txl.local_scalar("int32") for _ in range(4)]
                for rq in range(4):
                    txl.ptx.shfl_sync.idx.b32(
                        idx_q[rq],
                        idx,
                        txl.cast(rq * 4 + txl.shift_right(lane, txl.int32(3)), "uint32"),
                        txl.uint32(0x1F),
                        txl.uint32(0xFFFFFFFF),
                    )
                stage = ring.stage
                iket_end(t_idx)
                t_we = iket_range("ld-wait-empty")
                if q_in_tmem:
                    with txl.if_(k == 2), txl.then_():
                        # Q aliases K stage 2: its tcgen05.cp read completes before the gather overwrites it.
                        mk.take(q_tmem_ready_l, 0, at=(0, 0), owns=q_region())
                        txl.ptx["fence.proxy.async.shared::cta"]()
                with txl.if_(k >= nstage), txl.then_():
                    mk.take(k_empty_l, stage, at=(stage, txl.bitwise_xor((k // nstage) & 1, 1)),
                            owns=(k_stage(stage), mask_words(stage)))

                    txl.ptx["fence.proxy.async.shared::cta"]()
                with txl.if_(k < nstage), txl.then_():
                    # A stage's first use: from the launch (stage 2 with Q in TMEM: its mask words only).
                    mk.take(launcher, 0, owns=(k_stage(stage, active=k != 2) if q_in_tmem else k_stage(stage),
                                               mask_words(stage)))
                iket_end(t_we)
                t_gi = iket_range("ld-gather-issue")
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.u16(maskbuf.ptr_to([stage, lw]), txl.cast(m, "uint16"))
                    mk.give(mask_ready_l, stage, at=(stage,), owns=W(maskbuf[stage, lw:lw + 1]))
                kview = k_tile[stage]

                def gather_from(pool_buf, pool_rows):
                    rows_ = [16 * lw + rq * 4 + txl.shift_right(lane, txl.int32(3)) for rq in range(4)]
                    srcs_ = [txl.cast(txl.min(txl.max(idx_q[rq], txl.int32(0)), txl.int32(pool_rows - 1)), "int64")
                             for rq in range(4)]
                    # This lane's 16-byte pieces of the pool rows (R, kept: the lane never observes the copies).
                    mk.take(launcher, reader, owns=tuple(
                        R(pool_buf[srcs_[rq] * D + a * atom + sub * chunk_elems:
                                   srcs_[rq] * D + a * atom + sub * chunk_elems + chunk_elems])
                        for rq in range(4) for a in range(natom)))
                    for rq in range(4):
                        row = 16 * lw + rq * 4 + txl.shift_right(lane, txl.int32(3))
                        src_row = txl.cast(
                            txl.min(txl.max(idx_q[rq], txl.int32(0)), txl.int32(pool_rows - 1)),
                            "int64",
                        )
                        for a in range(natom):
                            col_e = a * atom + sub * chunk_elems
                            txl.ptx[_CP_ASYNC](
                                kview.ptr_to(row, col_e),
                                pool_buf.ptr_to([src_row * D + col_e]),
                                16,
                                16,
                            )

                with txl.if_(gblk < 2):
                    with txl.then_():
                        gather_from(swa, swa_rows)
                    with txl.else_():
                        gather_from(comp, comp_rows)
                mk.give(k_ready_l, stage, at=(stage,), completion="cp_async", owns=tuple(
                    k_piece(stage, 16 * lw + rq * 4 + txl.shift_right(lane, txl.int32(3)), a, sub)
                    for rq in range(4) for a in range(natom)))
                iket_end(t_gi)
                ring.advance()
            cluster_wait()
            if C > 1:
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    t_an = iket_range("ld-announce")
                    # This lane's peers' slots of the receive window: over unused K stages or in its own memory
                    # from the launch; over Q from q_ready (no blocks) or, after the last QK, from s_ready.
                    from_launch, over_q = announce_parts(lw)
                    announce = mk.task("announce", 0)
                    if recv_kind == "alias":
                        announce.__enter__()
                        mk.take(launcher, reader, owns=from_launch)
                        mk.take(q_ready_l, 0, at=(0, 0), owns=over_q(n_blk == 0))
                    with txl.if_(n_blk > 0), txl.then_():
                        last = n_blk - 1
                        if recv_kind == "alias":
                            if two_pass:
                                mk.take(s_ready_l, last, at=(last, 0), owns=over_q(True))
                            else:
                                mk.take(s_ready_l, last % n_sbuf, at=(last % n_sbuf, (last // n_sbuf) & 1),
                                        owns=over_q(True))
                        elif two_pass:
                            # Residual: the window is the CTA's own memory, which no QK reads (records/mla_dsv4_multishape/plan.md).
                            hot_wait(s_ready, last, 0)
                        else:
                            hot_wait(s_ready, last % n_sbuf, (last // n_sbuf) & 1)
                    if recv_kind != "alias":
                        announce.__enter__()
                        mk.take(launcher, reader, owns=from_launch)

                    txl.ptx["fence.proxy.async.shared::cta"]()
                    for r in range(C):
                        with txl.if_(txl.And(r != rank, warp == r % N_LOADER_WARPS)), txl.then_():
                            # Peer r's slots of this CTA's receive window.
                            txl.assign(peer_rank, r)
                            mk.give(peer_ready_l, 0, at=(0,), owns=recv_slots(rank, r))
                    announce.__exit__(None, None, None)
                    iket_end(t_an)

        def qk_issuer():
            t_pi = iket_range("pro-init")
            alloc_tmem()
            iket_end(t_pi)
            role_sync()
            cluster_arrive()
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                ring = txl.PipelineState(nstage, phase=0)
                sb = txl.PipelineState(n_sbuf, phase=0)
                if not q_in_tmem:
                    qd, q_off = q_tile.encode(major="k")
                kd, k_off = k_tile[0].encode(major="k")
                if q_in_tmem:
                    qk_tmem_b = txl.SmemDescriptor()
                    qk_tmem_b.init(k_tile[0].ptr_to(0, 0), ldo=1024, sdo=64, swizzle=3)
                t_wq = iket_range("mm-wait-q")
                if q_in_tmem:
                    copy_q = mk.task("copy_q", 0)
                    copy_q.__enter__()
                    mk.take(launcher, 0, owns=tmem(256, 384))
                    mk.take(q_ready_l, 0, at=(0, 0), owns=q_region())
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                    q_cp_desc = txl.local_scalar("uint64")
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(q_cp_desc),
                        txl.reinterpret(txl.uint64(0), ty=txl.handle().ty),
                        1,
                        64,
                        3,
                    )
                    for qi in range(16):
                        q_src = txl.ptr_byte_offset(
                            q_tile.ptr_to(0, 0),
                            (qi % 4 * 1024 + (qi // 4) % 4 * 2) * 16,
                            ty=txl.Ptr("bfloat16", (q_tile.ptr_to(0, 0)).ty.scope),
                        )
                        txl.ptx[_TCGEN_CP_128X256](
                            txl.uint32(256 + qi % 4 * 32 + (qi // 4) % 4 * 8),
                            _replace_smem_desc_addr(q_cp_desc, q_src),
                        )
                    mk.give(q_tmem_ready_l, 0, at=(0,), owns=(q_region(), tmem(256, 384)), completion="tcgen05")
                    copy_q.__exit__(None, None, None)
                qk_task = mk.task("qk", 0)
                qk_task.__enter__()
                # Every S buffer (Q's TMEM columns come from the copy).
                mk.take(launcher, 0, owns=tuple(s_tmem(b) for b in range(n_sbuf)))
                if q_in_tmem:
                    mk.take(q_tmem_ready_l, 0, at=(0, 0), owns=tmem(256, 384))
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                else:
                    # Q, when this rank has blocks (otherwise the announce takes it).
                    mk.take(q_ready_l, 0, at=(0, 0), owns=W(phys[q_byte_off:q_byte_off + sized(q_bytes, n_blk > 0)]))
                iket_end(t_wq)
                with txl.serial(n_blk, unroll=False) as k:
                    stage = ring.stage
                    sbuf = sb.stage
                    t_wk = iket_range("mm-wait-k")
                    mk.take(k_ready_l, stage, at=(stage, (k // nstage) & 1), owns=k_stage(stage))
                    if not two_pass:
                        with txl.if_(k >= n_sbuf), txl.then_():
                            mk.take(s_free_l, sbuf, at=(sbuf, txl.bitwise_xor((k // n_sbuf) & 1, 1)),
                                    owns=s_tmem(sbuf))
                    iket_end(t_wk)
                    t_qk = iket_range("mm-qk")

                    txl.ptx["fence.proxy.async.shared::cta"]()
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                    s_col = txl.uint32(S_BASE) + txl.cast(sbuf, "uint32") * txl.uint32(S_STRIDE)
                    if q_in_tmem:
                        for ks in range(16):
                            k_delta = (ks // 4) * 1024 + (ks % 4) * 2
                            txl.ptx[mma_ws](
                                s_col,
                                txl.uint32(256 + ks * 8),
                                _desc_add(qk_tmem_b.desc, stage * stage16 + k_delta),
                                txl.uint32(idesc_qk),
                                txl.ptx.pred(txl.cast(txl.uint32(1 if ks > 0 else 0), "bool")),
                                txl.uint64(0),
                            )
                    else:
                        for ks in range(qk_steps):
                            txl.ptx[mma_ws](
                                s_col,
                                _desc_add(qd.value, q_off(ks)),
                                _desc_add(kd.value, stage * stage16 + k_off(ks)),
                                txl.uint32(idesc_qk),
                                txl.ptx.pred(txl.cast(txl.uint32(1 if ks > 0 else 0), "bool")),
                                txl.uint64(0),
                            )
                    # S, the K stage (on to the PV through the softmax), and after the last block Q (the announce).
                    last_q = k == n_blk - 1
                    mk.give(s_ready_l, sbuf, at=(sbuf,), completion="tcgen05",
                            owns=(s_tmem(sbuf), k_stage(stage))
                            + ((tmem(256, 384, active=last_q),) if q_in_tmem
                               else (W(phys[q_byte_off:q_byte_off + sized(q_bytes, last_q)]),)))
                    iket_end(t_qk)
                    ring.advance()
                    sb.advance()
                qk_task.__exit__(None, None, None)
            cluster_wait()
            if C > 1:
              with mk.task("attention", 0):
                t_sp = iket_range("qk-stats-publish")
                txl.ptx["bar.sync"](txl.uint32(11), txl.uint32(32 + (32 if small else 64)))
                txl.ptx["fence.proxy.async.shared::cta"]()
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    for dest in range(C):
                        with txl.if_(dest != rank), txl.then_():
                            # This CTA's statistics slot in the peer's stats_all (written only by this copy).
                            mk.take(launcher, reader, owns=W(stats_all[rank, 0:BM, 0:2], ctas=(dest, dest + 1)))
                            rb = txl.local_scalar("uint32")
                            txl.ptx["mapa.shared::cluster.u32"](
                                rb, bar_addr(stats_full, 0), txl.uint32(dest)
                            )
                            rs = txl.local_scalar("uint32")
                            txl.ptx["mapa.shared::cluster.u32"](
                                rs, cvta(stats_all.ptr_to([rank, 0, 0])), txl.uint32(dest)
                            )
                            txl.ptx[_BULK_S2C](
                                rs,
                                cvta(stats_all.ptr_to([rank, 0, 0])),
                                txl.uint32(stats_bytes),
                                rb,
                            )
                            mk.give(stats_full_l, 0, at=(0,), completion="target",
                                    owns=W(stats_all[rank, 0:BM, 0:2], ctas=(dest, dest + 1)))
                iket_end(t_sp)

        def pv_issuer():
            role_sync()
            cluster_arrive()
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                ring = txl.PipelineState(nstage, phase=0)
                sb = txl.PipelineState(2, phase=0)
                vd, v_off = k_tile[0].encode(major="mn")
                pd, p_off = p_tile[0].encode(major="k")
                pv_task = mk.task("pv", 0)
                pv_task.__enter__()
                with txl.serial(n_blk, unroll=False) as k:
                    stage = ring.stage
                    sbuf = sb.stage
                    t_wp = iket_range("mm-wait-p")
                    # The stage reaches this task through the QK (s_ready) and the softmax (p_ready).
                    mk.take(k_ready_l, stage, at=(stage, (k // nstage) & 1), owns=())
                    mk.take(p_ready_l, sbuf, at=(sbuf, (k // 2) & 1),
                            owns=(p_buf(sbuf), k_stage(stage), R(maskbuf[stage, 0:4]), tmem(O_BASE, O_BASE + o_width)))
                    iket_end(t_wp)
                    t_pv = iket_range("mm-pv")
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                    accum0 = txl.local_scalar(
                        "uint32", init=txl.if_then_else(k > 0, txl.uint32(1), txl.uint32(0))
                    )
                    for half in range(2):
                        for ks in range(pv_steps):
                            txl.ptx[mma_ws](
                                txl.uint32(O_BASE + half * (64 if small else 128)),
                                _desc_add(pd.value, sbuf * pstage16 + p_off(ks)),
                                _desc_add(vd.value, stage * stage16 + half * half16 + v_off(ks)),
                                txl.uint32(idesc_pv),
                                txl.ptx.pred(
                                    txl.cast(
                                        txl.bitwise_or(accum0, txl.uint32(1 if ks > 0 else 0)),
                                        "bool",
                                    )
                                ),
                                txl.uint64(0),
                            )
                        if two_pass:
                            with txl.if_(k == n_blk - 1), txl.then_():
                                mk.give(pv_half_l, half, at=(half,), completion="tcgen05", owns=pv_half_owns(stage, half))
                    # The stage back to the loader, unless it is one of the last nstage blocks: the epilogue stages
                    # its output over the K stages.
                    reused = k + nstage < n_blk
                    mk.give(k_empty_l, stage, at=(stage,), completion="tcgen05",
                            owns=(k_stage(stage, active=reused), R(maskbuf[stage, 0:sized(4, reused)])))

                    # The P buffer back to the softmax; O (on to the next block, or the epilogue) and a stage no later
                    # block reuses (its output staging) when the halves do not hand them.
                    mk.give(p_free_l, sbuf, at=(sbuf,), completion="tcgen05",
                            owns=(p_buf(sbuf),) + (() if two_pass else (tmem(O_BASE, O_BASE + o_width),
                                                                       k_stage(stage, active=txl.Not(reused)))))
                    iket_end(t_pv)
                    ring.advance()
                    sb.advance()
                pv_task.__exit__(None, None, None)
            cluster_wait()

        def load_s(sbuf, dst):
            s_col = txl.uint32(S_BASE) + txl.cast(sbuf, "uint32") * txl.uint32(S_STRIDE)
            if q_in_tmem:
                peer = txl.alloc_local((32,), "float32")
                with txl.if_(warp < N_LOADER_WARPS + 2):
                    with txl.then_():
                        txl.ptx[_TMEM_LD32](
                            *[dst[i] for i in range(32)], txl.cuda.get_tmem_addr(s_col, 0, 0)
                        )
                        txl.ptx[_TMEM_LD32](
                            *[peer[i] for i in range(32)], txl.cuda.get_tmem_addr(s_col, 0, 32)
                        )
                    with txl.else_():
                        txl.ptx[_TMEM_LD32](
                            *[peer[i] for i in range(32)], txl.cuda.get_tmem_addr(s_col, 0, 0)
                        )
                        txl.ptx[_TMEM_LD32](
                            *[dst[i] for i in range(32)], txl.cuda.get_tmem_addr(s_col, 0, 32)
                        )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                w = warp - N_LOADER_WARPS
                peer_words = peer.view("uint32")
                for i in range(8):
                    off = i * 32 * 4 + lane * 4
                    txl.ptx["st.shared.v4.u32"](
                        score_exchange.ptr_to([txl.bitwise_xor(w, 2), off]),
                        peer_words[4 * i],
                        peer_words[4 * i + 1],
                        peer_words[4 * i + 2],
                        peer_words[4 * i + 3],
                    )
                txl.ptx["bar.sync"](
                    txl.uint32(8) + txl.cast(txl.bitwise_and(w, 1), "uint32"), txl.uint32(64)
                )
                incoming = txl.alloc_local((4,), "float32")
                incoming_words = incoming.view("uint32")
                for i in range(8):
                    off = i * 32 * 4 + lane * 4
                    txl.ptx["ld.shared.v4.u32"](
                        incoming_words[0],
                        incoming_words[1],
                        incoming_words[2],
                        incoming_words[3],
                        score_exchange.ptr_to([w, off]),
                    )
                    for j in range(4):
                        txl.assign(dst[4 * i + j], dst[4 * i + j] + incoming[j])
            elif small:
                txl.ptx[_TMEM_LD16](
                    *[dst[i] for i in range(16)], txl.cuda.get_tmem_addr(s_col, 0, 0)
                )
            else:
                txl.ptx[_TMEM_LD32](
                    *[dst[i] for i in range(32)], txl.cuda.get_tmem_addr(s_col, 0, 0)
                )

        def scaled_masked(s, x, stage, shalf):
            """x[j] = valid ? s[j] * scale_log2 : -inf; returns the row max over the 32 slots."""
            mask = txl.local_scalar("uint32")
            if small:
                txl.ptx.ld.shared.u16(mask, maskbuf.ptr_to([stage, shalf]))
            else:
                txl.ptx.ld.shared.u32(mask, maskbuf.ptr_to([stage, shalf * 2]))
            if h_total == 64 and q_tokens <= 64:
                mloc = [txl.local_scalar("float32", init=txl.float32(NEG_INF)) for _ in range(4)]
                for base in range(0, score_elems, 8):
                    for j in range(base, base + 8):
                        vj = txl.bitwise_and(
                            txl.shift_right(mask, txl.uint32(j)), txl.uint32(1)
                        ) != txl.uint32(0)
                        txl.assign(
                            x[j], txl.if_then_else(vj, s[j] * scale_log2, txl.float32(NEG_INF))
                        )
                    for chain in range(4):
                        txl.ptx.max.f32(
                            mloc[chain], mloc[chain], x[base + 2 * chain], x[base + 2 * chain + 1]
                        )
                m012 = txl.local_scalar("float32")
                txl.ptx.max.f32(m012, mloc[0], mloc[1], mloc[2])
                return txl.max(m012, mloc[3])
            mloc = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            for j in range(score_elems):
                vj = txl.bitwise_and(
                    txl.shift_right(mask, txl.uint32(j)), txl.uint32(1)
                ) != txl.uint32(0)
                txl.assign(x[j], txl.if_then_else(vj, s[j] * scale_log2, txl.float32(NEG_INF)))
                txl.assign(mloc, txl.max(mloc, x[j]))
            return mloc

        def exp_pack(x, m_new, pw):
            """Pack P; FP8 P and its FP32 sum both carry a factor of 448."""
            exp_bias = (
                txl.local_scalar("float32", init=txl.float32(FP8_P_LOG2_SCALE) - m_new)
                if fp8
                else -m_new
            )
            psum = txl.local_scalar("float32", init=txl.float32(0.0))
            e = txl.alloc_local((score_elems,), "float32")
            for j in range(score_elems):
                txl.ptx["ex2.approx.ftz.f32"](e[j], x[j] + exp_bias if fp8 else x[j] - m_new)
                txl.assign(psum, psum + e[j])
            if fp8:
                for i in range(score_elems // 4):
                    txl.assign(
                        pw[i],
                        txl.cuda.fp8x4_e4m3_from_float4(
                            e[4 * i], e[4 * i + 1], e[4 * i + 2], e[4 * i + 3]
                        ),
                    )
            else:
                for i in range(score_elems // 2):
                    txl.ptx.cvt.rn.bf16x2.f32(pw[i], e[2 * i + 1], e[2 * i])
            return psum

        def store_p(pbuf, head, shalf, pw):
            p_view = p_tile[pbuf]
            p_chunk = 16 // esize
            for i in range(score_elems // p_chunk):
                txl.ptx["st.shared.v4.u32"](
                    cvta(p_view.ptr_to(head, score_elems * shalf + i * p_chunk)),
                    pw[4 * i],
                    pw[4 * i + 1],
                    pw[4 * i + 2],
                    pw[4 * i + 3],
                )

        def softmax():
            preload_sinks()
            role_sync()
            cluster_arrive()
            w = warp - N_LOADER_WARPS
            head = lane if small else 32 * txl.bitwise_and(w, 1) + lane
            shalf = w if small else txl.shift_right(w, 1)
            m_run = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            l_run = txl.local_scalar("float32", init=txl.float32(0.0))
            ptid = w * 32 + lane
            pw = txl.alloc_local((score_elems * esize // 4,), "uint32")

            def mask_read(stage_):
                # The mask word(s) this warp reads (layout G: its own; E: its half's two).
                return R(maskbuf[stage_, shalf:shalf + 1]) if small else R(maskbuf[stage_, shalf * 2:shalf * 2 + 2])

            def reduce_max(buf_idx, own):
                txl.ptx.st.shared.f32(rowbuf.ptr_to([buf_idx, ptid]), own)
                if small:
                    txl.ptx["bar.sync"](txl.uint32(8), txl.uint32(128))
                    total = txl.local_scalar("float32", init=own)
                    for wr in range(4):
                        peer = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(peer, rowbuf.ptr_to([buf_idx, wr * 32 + lane]))
                        txl.assign(total, txl.max(total, peer))
                    return total
                txl.ptx["bar.sync"](
                    txl.uint32(8) + txl.cast(txl.bitwise_and(w, 1), "uint32"), txl.uint32(64)
                )
                peer = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(
                    peer, rowbuf.ptr_to([buf_idx, txl.bitwise_xor(w, 2) * 32 + lane])
                )
                return txl.max(own, peer)

            def rescale_output(alpha):
                txl.ptx["tcgen05.fence::after_thread_sync"]()
                rescale_width = 64 if fp8 and not short_split_decode else 32
                o = txl.alloc_local((rescale_width,), "float32")
                if fp8:
                    alpha2 = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(alpha2, alpha, alpha)
                for c in range((128 if small else 256) // rescale_width):
                    addr = txl.cuda.get_tmem_addr(txl.uint32(O_BASE), 0, c * rescale_width)
                    txl.ptx[f"tcgen05.ld.sync.aligned.32x32b.x{rescale_width}.b32"](
                        *[o[i] for i in range(rescale_width)], addr
                    )
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    if fp8:
                        for i in range(0, rescale_width, 2):
                            pair = txl.local_scalar("uint64")
                            txl.ptx.mov.b64(pair, o[i], o[i + 1])
                            txl.ptx["mul.rn.ftz.f32x2"](pair, pair, alpha2)
                            txl.ptx.mov.b64(o[i], o[i + 1], pair)
                    else:
                        for i in range(32):
                            txl.assign(o[i], o[i] * alpha)
                    txl.ptx[f"tcgen05.st.sync.aligned.32x32b.x{rescale_width}.b32"](
                        addr, *[o[i] for i in range(rescale_width)]
                    )
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                txl.ptx["tcgen05.fence::before_thread_sync"]()

            sm_task = mk.task("attention", 0)
            sm_task.__enter__()
            # The softmax's shared buffers and this CTA's statistics slot.
            mk.take(launcher, 0, owns=(W(p_tile.buf[0:2, 0:BM, 0:BN]), W(rowbuf[0:2, 0:128]), W(lbuf[0:128]),
                                       W(stats_all[rank, 0:BM, 0:2]), tmem(O_BASE, O_BASE + (128 if small else 256)))
                    + ((W(score_exchange[0:4, 0:32 * 32]),) if q_in_tmem else ()))
            if two_pass:
                xs = [txl.alloc_local((score_elems,), "float32") for _ in range(two_pass_blocks)]
                mloc = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                for k in range(two_pass_blocks):
                    with txl.if_(k < n_blk), txl.then_():
                        t_ws = iket_range("sm-wait-s")
                        mk.take(mask_ready_l, k % nstage, at=(k % nstage, (k // nstage) & 1),
                                owns=mask_read(k % nstage))
                        mk.take(s_ready_l, k, at=(k, 0), owns=(s_tmem(k, warp),) + stage_part(k % nstage, w))
                        iket_end(t_ws)
                        t_math = iket_range("sm-math")
                        txl.ptx["tcgen05.fence::after_thread_sync"]()
                        s = txl.alloc_local((score_elems,), "float32")
                        load_s(k, s)
                        txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                        m_k = scaled_masked(s, xs[k], k % nstage, shalf)
                        txl.assign(mloc, txl.max(mloc, m_k))
                        iket_end(t_math)
                txl.assign(m_run, reduce_max(txl.int32(0), mloc))

                for k in range(two_pass_blocks):
                    with txl.if_(k < n_blk), txl.then_():
                        t_ps = iket_range("sm-pstore")
                        with txl.if_(m_run == txl.float32(NEG_INF)):
                            with txl.then_():
                                for i in range(score_elems * esize // 4):
                                    txl.assign(pw[i], txl.uint32(0))
                            with txl.else_():
                                psum = exp_pack(xs[k], m_run, pw)
                                txl.assign(l_run, l_run + psum)
                        if k >= 2:
                            hot_wait(p_free, k % 2, ((k // 2) & 1) ^ 1)
                            txl.ptx["fence.proxy.async.shared::cta"]()
                        store_p(k % 2, head, shalf, pw)
                        txl.ptx["fence.proxy.async.shared::cta"]()
                        mk.give(p_ready_l, k % 2, at=(k % 2,),
                                owns=(p_buf(k % 2),) + stage_part(k % nstage, w)
                                + (mask_read(k % nstage), tmem(O_BASE, O_BASE + o_width, warp)))
                        iket_end(t_ps)
            else:
                ring = txl.PipelineState(nstage, phase=0)
                sb = txl.PipelineState(n_sbuf, phase=0)
                with txl.serial(n_blk, unroll=False) as k:
                    stage = ring.stage
                    sbuf = sb.stage
                    t_ws = iket_range("sm-wait-s")
                    mk.take(mask_ready_l, stage, at=(stage, (k // nstage) & 1), owns=mask_read(stage))
                    mk.take(s_ready_l, sbuf, at=(sbuf, (k // n_sbuf) & 1),
                            owns=(s_tmem(sbuf, warp),) + stage_part(stage, w))
                    iket_end(t_ws)
                    t_math = iket_range("sm-math")
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                    s = txl.alloc_local((score_elems,), "float32")
                    load_s(sbuf, s)
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx["tcgen05.fence::before_thread_sync"]()
                    mk.give(s_free_l, sbuf, at=(sbuf,), owns=s_tmem(sbuf, warp))
                    x = txl.alloc_local((score_elems,), "float32")
                    mloc = scaled_masked(s, x, stage, shalf)
                    kb = txl.bitwise_and(k, 1)
                    m_blk = reduce_max(kb, mloc)

                    need = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        need,
                        m_blk - m_run
                        > txl.float32(FP8_RESCALE_THRESHOLD if fp8 else RESCALE_THRESHOLD),
                        txl.uint32(0xFFFFFFFF),
                    )
                    m_new = txl.local_scalar(
                        "float32",
                        init=txl.if_then_else(
                            txl.Or(need != txl.uint32(0), m_run == txl.float32(NEG_INF)),
                            txl.max(m_run, m_blk),
                            m_run,
                        ),
                    )
                    alpha = txl.local_scalar("float32", init=txl.float32(1.0))
                    with txl.if_(m_new == txl.float32(NEG_INF)):
                        with txl.then_():
                            for i in range(score_elems * esize // 4):
                                txl.assign(pw[i], txl.uint32(0))
                        with txl.else_():
                            txl.ptx["ex2.approx.ftz.f32"](alpha, m_run - m_new)
                            psum = exp_pack(x, m_new, pw)
                            lt = txl.local_scalar("float32")
                            txl.ptx.fma.rn.f32(lt, l_run, alpha, psum)
                            txl.assign(l_run, lt)
                    txl.assign(m_run, m_new)
                    iket_end(t_math)
                    t_ps = iket_range("sm-pstore")
                    with txl.if_(k >= 2), txl.then_():
                        # The P buffer, and block k - 2's stage when no later block reuses it.
                        mk.take(p_free_l, txl.bitwise_and(k, 1), at=(txl.bitwise_and(k, 1), txl.bitwise_xor((k // 2) & 1, 1)),
                                owns=(p_buf(txl.bitwise_and(k, 1)),
                                      k_stage((k - 2) % nstage, active=k - 2 + nstage >= n_blk)))
                        txl.ptx["fence.proxy.async.shared::cta"]()
                    store_p(txl.bitwise_and(k, 1), head, shalf, pw)
                    iket_end(t_ps)
                    t_wpv = iket_range("sm-wait-pv-rescale")
                    # Experiment: the previous PV's commit is waited every block, the rescale stays conditional.
                    with txl.if_(k > 0), txl.then_():
                        # O, from the previous PV.
                        mk.take(p_free_l, (k - 1) % 2, at=((k - 1) % 2, ((k - 1) // 2) & 1),
                                owns=tmem(O_BASE, O_BASE + o_width, warp))
                        with txl.if_(need != txl.uint32(0)), txl.then_():
                            rescale_output(alpha)
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    mk.give(p_ready_l, txl.bitwise_and(k, 1), at=(txl.bitwise_and(k, 1),),
                            owns=(p_buf(txl.bitwise_and(k, 1)),) + stage_part(stage, w)
                            + (mask_read(stage), tmem(O_BASE, O_BASE + o_width, warp)))
                    iket_end(t_wpv)
                    ring.advance()
                    sb.advance()
            t_tail = iket_range("sm-wait-pv-last")
            with txl.if_(n_blk > 0), txl.then_():
                if two_pass:
                    # The epilogue takes the halves' columns (fetch).
                    mk.take(pv_half_l, 0, at=(0, 0), owns=())
                else:
                    last = n_blk - 1
                    with txl.if_(n_blk >= 2), txl.then_():
                        prev = n_blk - 2
                        mk.take(p_free_l, prev % 2, at=(prev % 2, (prev // 2) & 1),
                                owns=(p_buf(prev % 2), k_stage(prev % nstage)))
                    mk.take(p_free_l, last % 2, at=(last % 2, (last // 2) & 1),
                            owns=(p_buf(last % 2), k_stage(last % nstage), tmem(O_BASE, O_BASE + o_width, warp)))
                txl.ptx["tcgen05.fence::after_thread_sync"]()
                # Port: the PV's completion, observed here, relayed to the epilogue's loads (records/mla_dsv4_multishape/plan.md).
                txl.ptx["tcgen05.fence::before_thread_sync"]()
            iket_end(t_tail)
            t_stats = iket_range("sm-stats")
            txl.ptx.st.shared.f32(lbuf.ptr_to([ptid]), l_run)
            if small:
                txl.ptx["bar.sync"](txl.uint32(8), txl.uint32(128))
                l_tot = txl.local_scalar("float32", init=txl.float32(0.0))
                for wr in range(4):
                    peer_l = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(peer_l, lbuf.ptr_to([wr * 32 + lane]))
                    txl.assign(l_tot, l_tot + peer_l)
            else:
                txl.ptx["bar.sync"](
                    txl.uint32(8) + txl.cast(txl.bitwise_and(w, 1), "uint32"), txl.uint32(64)
                )
                peer_l = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(peer_l, lbuf.ptr_to([txl.bitwise_xor(w, 2) * 32 + lane]))
                l_tot = txl.local_scalar("float32", init=l_run + peer_l)

            cluster_wait()
            with txl.if_(w == 0 if small else shalf == 0), txl.then_():
                txl.ptx.st.shared.f32(stats_all.ptr_to([rank, head, 0]), m_run)
                txl.ptx.st.shared.f32(stats_all.ptr_to([rank, head, 1]), l_tot)
                if C > 1:
                    txl.ptx["bar.arrive"](txl.uint32(11), txl.uint32(32 + (32 if small else 64)))
            if two_pass and not small:
                if C > 1:
                    # Change (records/mla_dsv4_multishape/plan.md): the statistics stores before the epilogue's reads, inside the Task (the
                    # source orders them only through the stats_full arm).
                    txl.ptx["bar.sync"](txl.uint32(3), txl.uint32(256))
                else:
                    txl.ptx["bar.arrive"](txl.uint32(3), txl.uint32(256))
            iket_end(t_stats)
            sm_task.__exit__(None, None, None)

        def epilogue(att):
            """Stage bf16 partials per chunk and bulk-copy them into the owners' receive windows;
            owners combine the C partials of each owned chunk in the TMEM row layout (own partial
            straight from registers, peers' from the receive window) and TMA-store the chunk.

            Thread (warp, lane) holds head ``head`` and two 64-dim chunks of O.  Chunk c is owned
            by cluster rank c % C in receive slot c // C.  Staging and receive rows are
            [head][128 B] with the 16 B pieces XOR-swizzled by head, so every access is
            conflict-free.
            """
            ew = txl.bitwise_and(warp, txl.int32(3))
            head = lane if small else 32 * txl.bitwise_and(ew, 1) + lane
            shalf = txl.int32(0) if small else txl.shift_right(ew, 1)
            is_smx = txl.bool(True) if small else warp >= N_LOADER_WARPS
            etid = (warp - N_LOADER_WARPS) * 32 + lane if small else warp * 32 + lane
            zero_o = n_blk == 0
            hsw = txl.bitwise_and(head, txl.int32(7))
            pid = ew if small else txl.shift_right(warp, txl.int32(1))
            is_leader = (
                lane == 0 if small else txl.And(txl.bitwise_and(warp, txl.int32(1)) == 0, lane == 0)
            )

            def pair_sync():
                txl.ptx["bar.sync"](
                    txl.uint32(4) + txl.cast(pid, "uint32"), txl.uint32(32 if small else 64)
                )

            def o_col(c):
                return O_BASE + (c % 2) * 64 + (c // 4) * 128

            oa = txl.alloc_local((32,), "float32")
            ob = txl.alloc_local((32,), "float32")
            pk = txl.alloc_local((32,), "uint32")
            regs = (oa, ob)
            def staging_rows(c, active=True):
                # This warp's rows of staging chunk c (its heads' 128-byte rows).
                lo = c * CHUNK + (0 if small else 32 * txl.bitwise_and(ew, 1) * 128)
                return W(phys[lo:lo + sized(32 * 128 if not small else HGc * 128, active)])

            def out_row(c):
                # A thread's 64 output elements of chunk c (the direct stores).
                lo = (tok * h_total + grp * 64 + head) * D + c * 64
                return W(out[lo:lo + 64])

            def chunk_cols(c):
                # The O columns of chunk c this warp loads.
                lo = O_BASE + (c // 4) * 64 if small else o_col(c)
                return tmem(lo, lo + 64, warp)

            def fetch(c):
                if two_pass:
                    with txl.if_(n_blk > 0), txl.then_():
                        # The chunk's O columns and its staging rows over the stage (records/mla_dsv4_multishape/plan.md).
                        over_stage = staging_rows(c, active=c * CHUNK < stage_bytes)
                        if fp8 and not small:
                            # Repair: the chunk's staging rows from 16 KB on overlap the V half the second PV half
                            # reads (FP8 layout E): wait for that half's commit (records/mla_dsv4_multishape/plan.md).
                            mk.take(pv_half_l, txl.if_then_else(c >= 2, 1, 0), at=(txl.if_then_else(c >= 2, 1, 0), 0),
                                    owns=(chunk_cols(c), over_stage))
                        else:
                            mk.take(pv_half_l, c // 4, at=(c // 4, 0), owns=(chunk_cols(c), over_stage))
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                    txl.ptx["fence.proxy.async.shared::cta"]()
                else:
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                if small:
                    base = txl.uint32(O_BASE) + txl.cast(c // 4, "uint32") * txl.uint32(64)
                    txl.ptx[_TMEM_LD32](
                        *[oa[i] for i in range(32)], txl.cuda.get_tmem_addr(base, 0, 0)
                    )
                    txl.ptx[_TMEM_LD32](
                        *[ob[i] for i in range(32)], txl.cuda.get_tmem_addr(base, 0, 32)
                    )
                else:
                    txl.ptx[_TMEM_LD32](
                        *[oa[i] for i in range(32)],
                        txl.cuda.get_tmem_addr(txl.uint32(0), 0, o_col(c)),
                    )
                    txl.ptx[_TMEM_LD32](
                        *[ob[i] for i in range(32)],
                        txl.cuda.get_tmem_addr(txl.uint32(0), 0, o_col(c) + 32),
                    )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()

            def elem(d):
                """fp32 register holding dim d (0..63) of the fetched chunk."""
                return regs[d // 32][d % 32]

            def clear_if_empty():
                """A CTA without blocks never accumulated O: its partial is zero, not TMEM garbage."""
                with txl.if_(zero_o), txl.then_():
                    for d in range(64):
                        txl.assign(elem(d), txl.float32(0.0))

            def scale_regs(scale_v):
                scale2 = txl.local_scalar("uint64")
                txl.ptx.mov.b64(scale2, scale_v, scale_v)
                for d in range(0, 64, 2):
                    vals2 = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(vals2, elem(d), elem(d + 1))
                    txl.ptx["mul.rn.ftz.f32x2"](vals2, vals2, scale2)
                    txl.ptx.mov.b64(elem(d), elem(d + 1), vals2)

            def pack_piece(i):
                """pk[4i..4i+3] <- bf16x2 of dims 8i..8i+7."""
                for w in range(4 * i, 4 * i + 4):
                    txl.ptx.cvt.rn.bf16x2.f32(pk[w], elem(2 * w + 1), elem(2 * w))

            def stage_piece(c, i, output=False):
                if output and direct_output:
                    txl.ptx["st.global.v4.u32"](
                        out.ptr_to([(tok * h_total + grp * 64 + head) * D + c * 64 + i * 8]),
                        pk[4 * i],
                        pk[4 * i + 1],
                        pk[4 * i + 2],
                        pk[4 * i + 3],
                    )
                    return
                piece = txl.bitwise_xor(txl.int32(i), hsw)
                txl.ptx["st.shared.v4.u32"](
                    cvta(
                        txl.ptr_byte_offset(
                            staging.ptr_to([0]),
                            c * CHUNK + head * 128 + piece * 16,
                            ty=txl.Ptr("uint16", (staging.ptr_to([0])).ty.scope),
                        )
                    ),
                    pk[4 * i],
                    pk[4 * i + 1],
                    pk[4 * i + 2],
                    pk[4 * i + 3],
                )

            def stage_exchange(c):
                """Stage BF16 partials in the same P scale as the FP32 sums.

                Keeping the common factor avoids an extra multiply on every
                output element; it cancels in the final normalization.
                """
                if fp8 and not short_split_decode:
                    for i in range(8):
                        pack_piece(i)
                    for i in range(8):
                        stage_piece(c, i)
                else:
                    for i in range(8):
                        pack_piece(i)
                        stage_piece(c, i)

            def tma_store_chunk(c):
                """Store staging chunk c (h_valid heads x 64 dims bf16, 128B-swizzled) to the output."""
                # The box (W, kept: the store may still write at the launch's end).
                row0 = tok * h_total + grp * 64
                mk.take(launcher, reader, owns=W(mk.permission.tensor_map(
                    txl.address_of(out_tmap), (c * 64, c * 64 + 64), (row0, row0 + h_valid))))
                txl.ptx[_TMA_S2G_2D](
                    txl.reinterpret(txl.address_of(out_tmap), ty=txl.handle().ty),
                    txl.int32(c * 64),
                    tok * h_total + grp * 64,
                    cvta(
                        txl.ptr_byte_offset(
                            staging.ptr_to([0]),
                            c * CHUNK,
                            ty=txl.Ptr("uint16", (staging.ptr_to([0])).ty.scope),
                        )
                    ),
                )
                txl.ptx["cp.async.bulk.commit_group"]()

            def head_scales(h, sink_v):
                """Per-source output scales for head h from the C (m, l) pairs (own at [rank])."""
                mr = [txl.local_scalar("float32") for _ in range(C)]
                lr = [txl.local_scalar("float32") for _ in range(C)]
                for r in range(C):
                    txl.ptx.ld.shared.f32(mr[r], stats_all.ptr_to([r, h, 0]))
                    txl.ptx.ld.shared.f32(lr[r], stats_all.ptr_to([r, h, 1]))
                m_all = txl.local_scalar("float32", init=mr[0])
                for r in range(1, C):
                    txl.assign(m_all, txl.max(m_all, mr[r]))
                fr = [txl.local_scalar("float32") for _ in range(C)]
                l_all = txl.local_scalar("float32", init=txl.float32(0.0))
                for r in range(C):
                    txl.ptx["ex2.approx.ftz.f32"](fr[r], mr[r] - m_all)
                    txl.assign(
                        fr[r],
                        txl.if_then_else(mr[r] == txl.float32(NEG_INF), txl.float32(0.0), fr[r]),
                    )
                    txl.assign(l_all, l_all + lr[r] * fr[r])
                sink_e = txl.local_scalar("float32")
                txl.ptx["ex2.approx.ftz.f32"](sink_e, sink_v * txl.float32(LOG2E) - m_all)
                inv = txl.local_scalar(
                    "float32",
                    init=txl.if_then_else(
                        m_all == txl.float32(NEG_INF),
                        txl.float32(0.0),
                        txl.cuda.fdividef(
                            bmm2_scale, l_all + sink_e * txl.float32(FP8_P_SCALE if fp8 else 1.0)
                        ),
                    ),
                )
                return [txl.local_scalar("float32", init=fr[r] * inv) for r in range(C)]

            def select_rank(vals, r_dyn):
                v = txl.local_scalar("float32", init=vals[0])
                for r in range(1, C):
                    txl.assign(v, txl.if_then_else(r_dyn == r, vals[r], v))
                return v

            cbase = (
                ew if small else txl.if_then_else(is_smx, txl.int32(0), txl.int32(4)) + 2 * shalf
            )
            cnext = cbase + (4 if small else 1)

            # The staging rows this warp writes over a K stage no block loaded (the loaded ones are held since the
            # stage's last block).
            mk.take(launcher, warp, owns=tuple(staging_rows(c, active=(c * CHUNK) // stage_bytes >= n_blk)
                                                 for c in (cbase, cnext)))

            if C == 1:
                t_stage = iket_range("ep-stage")
                own_scale = head_scales(head, sink_own)[0]
                for c in (cbase, cnext):
                    fetch(c)
                    clear_if_empty()
                    scale_regs(own_scale)
                    with txl.if_(head < HGc), txl.then_():
                        if direct_output:
                            mk.take(launcher, reader, owns=out_row(c))
                        for i in range(8):
                            pack_piece(i)
                            stage_piece(c, i, output=True)
                        if direct_output:
                            mk.give(launcher, reader, owns=out_row(c))
                    if not direct_output:
                        txl.ptx["fence.proxy.async.shared::cta"]()
                        pair_sync()
                        with txl.if_(is_leader), txl.then_():
                            tma_store_chunk(c)
                iket_end(t_stage)
                t_st = iket_range("ep-store")
                if not direct_output:
                    with txl.if_(is_leader), txl.then_():
                        txl.ptx["cp.async.bulk.wait_group.read"](txl.int32(0))
                iket_end(t_st)
                # Repair: the O loads before the final synchronization and the deallocation (records/mla_dsv4_multishape/plan.md).
                txl.ptx["tcgen05.fence::before_thread_sync"]()
                return

            n_mine = txl.local_scalar("int32", init=(txl.int32(8) - rank + C - 1) // C)
            if small and two_pass:
                # Change (records/mla_dsv4_multishape/plan.md): warp 0's statistics stores before every softmax warp's reads, inside the Task
                # (the source orders them only through lane 0's stats_full arm; the port's earlier repair was this
                # warp's __syncwarp).
                txl.ptx["bar.sync"](txl.uint32(3), txl.uint32(128))
            # The receive arms leave the attention task, which takes them (a give and its take belong to different
            # Tile occurrences, records/mla_dsv4_multishape/plan.md).
            att[0].__exit__(None, None, None)
            with mk.task("arm", 0):
                with txl.if_(etid == 0), txl.then_():
                    mk.give(stats_full_l, 0, at=(0,), owns=(), completion="target", tx=(C - 1) * stats_bytes)
                    for s_ in range(ch_max):
                        with txl.if_(s_ < n_mine), txl.then_():
                            mk.give(recv_full_l, s_, at=(s_,), owns=(), completion="target", tx=(C - 1) * XCHUNK)
            att[0] = mk.task("attention", 0)
            att[0].__enter__()

            def send_chunk(c, wait_peer=True, also=None):
                """Stage a BF16 peer partial and bulk-copy it into its owner's slot.

                Peer readiness has one phase per launch. The same leader can
                reuse its first acquire for a subsequent send to another slot.
                """
                t_s = iket_range("ep-send")
                dest = c % C
                slot = c // C
                fetch(c)
                clear_if_empty()
                with txl.if_(head < HGc), txl.then_():
                    stage_exchange(c)
                txl.ptx["fence.proxy.async.shared::cta"]()
                pair_sync()
                with txl.if_(is_leader), txl.then_():
                    if wait_peer:
                        # The owner's slot this send writes (and the leader's next send's, which reuses this acquire).
                        mk.take(peer_ready_l, 0, at=(0, 0), owns=tuple(
                            recv_slot(c_ % C, rank, c_ // C, ctas=(c_ % C, c_ % C + 1))
                            for c_ in ((c,) if also is None else (c, also))))
                    src_idx = rank - txl.if_then_else(rank > dest, txl.int32(1), txl.int32(0))
                    rb = txl.local_scalar("uint32")
                    txl.ptx["mapa.shared::cluster.u32"](
                        rb, bar_addr(recv_full, slot), txl.cast(dest, "uint32")
                    )
                    raddr = txl.local_scalar("uint32")
                    txl.ptx["mapa.shared::cluster.u32"](
                        raddr,
                        cvta(
                            txl.ptr_byte_offset(
                                recv.ptr_to([0]),
                                (slot * (C - 1) + src_idx) * XCHUNK,
                                ty=txl.Ptr("uint16", (recv.ptr_to([0])).ty.scope),
                            )
                        ),
                        txl.cast(dest, "uint32"),
                    )
                    txl.ptx[_BULK_S2C](
                        raddr,
                        cvta(
                            txl.ptr_byte_offset(
                                staging.ptr_to([0]),
                                c * CHUNK,
                                ty=txl.Ptr("uint16", (staging.ptr_to([0])).ty.scope),
                            )
                        ),
                        txl.uint32(XCHUNK),
                        rb,
                    )
                    mk.give(recv_full_l, slot, at=(slot,), completion="target",
                            owns=recv_slot(dest, rank, slot, ctas=(dest, dest + 1)))
                iket_end(t_s)

            def reduce_chunk(c):
                """Chunk c is ours: combine the C partials for this head, stage, and TMA-store."""
                slot = c // C
                fetch(c)
                t_ws = iket_range("ep-wait-stats")
                mk.take(stats_full_l, 0, at=(0, 0), owns=tuple(
                    R(stats_all[r, 0:sized(BM, r != rank), 0:2]) for r in range(C)))
                iket_end(t_ws)
                sc2 = [txl.local_scalar("uint64", init=txl.uint64(0)) for _ in range(C - 1)]
                with txl.if_(head < HGc), txl.then_():
                    scales = head_scales(head, sink_own)
                    clear_if_empty()
                    scale_regs(select_rank(scales, rank))
                    for si in range(C - 1):
                        r_dyn = txl.int32(si) + txl.if_then_else(
                            txl.int32(si) >= rank, txl.int32(1), txl.int32(0)
                        )
                        sc_r = select_rank(scales, r_dyn)
                        txl.ptx.mov.b64(sc2[si], sc_r, sc_r)
                t_wr = iket_range("ep-wait-recv")
                mk.take(recv_full_l, slot, at=(slot, 0), owns=tuple(
                    R(recv[(slot * (C - 1) + si) * XCHUNK // 2:(slot * (C - 1) + si + 1) * XCHUNK // 2])
                    for si in range(C - 1)))
                iket_end(t_wr)
                t_red = iket_range("ep-reduce-store")
                with txl.if_(head < HGc), txl.then_():
                    for i in range(8):
                        piece = txl.bitwise_xor(txl.int32(i), hsw)
                        words = [txl.alloc_local((4,), "uint32") for _ in range(C - 1)]
                        for si in range(C - 1):
                            txl.ptx["ld.shared.v4.u32"](
                                words[si][0],
                                words[si][1],
                                words[si][2],
                                words[si][3],
                                cvta(
                                    txl.ptr_byte_offset(
                                        recv.ptr_to([0]),
                                        (slot * (C - 1) + si) * XCHUNK + head * 128 + piece * 16,
                                        ty=txl.Ptr("uint16", (recv.ptr_to([0])).ty.scope),
                                    )
                                ),
                            )
                        for si in range(C - 1):
                            for q in range(4):
                                w = 4 * i + q
                                lo = txl.cuda.uint_as_float(
                                    txl.shift_left(words[si][q], txl.uint32(16))
                                )
                                hi = txl.cuda.uint_as_float(
                                    txl.bitwise_and(words[si][q], txl.uint32(0xFFFF0000))
                                )
                                vals2 = txl.local_scalar("uint64")
                                acc2 = txl.local_scalar("uint64")
                                txl.ptx.mov.b64(vals2, lo, hi)
                                txl.ptx.mov.b64(acc2, elem(2 * w), elem(2 * w + 1))
                                txl.ptx["fma.rn.ftz.f32x2"](acc2, vals2, sc2[si], acc2)
                                txl.ptx.mov.b64(elem(2 * w), elem(2 * w + 1), acc2)
                        pack_piece(i)
                        if direct_output and i == 0:
                            mk.take(launcher, reader, owns=out_row(c))
                        stage_piece(c, i, output=True)
                    if direct_output:
                        mk.give(launcher, reader, owns=out_row(c))
                if not direct_output:
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    pair_sync()
                    with txl.if_(is_leader), txl.then_():
                        tma_store_chunk(c)
                iket_end(t_red)

            own_b = (cbase % C) == rank
            own_n = (cnext % C) == rank
            if small and 4 % C == 0:
                with txl.if_(own_b):
                    with txl.then_():
                        reduce_chunk(cbase)
                        reduce_chunk(cnext)
                    with txl.else_():
                        send_chunk(cbase, also=cnext if short_split_decode else None)
                        send_chunk(cnext, wait_peer=not short_split_decode)
            else:
                with txl.if_(own_b):
                    with txl.then_():
                        send_chunk(cnext)
                        reduce_chunk(cbase)
                    with txl.else_():
                        with txl.if_(own_n):
                            with txl.then_():
                                send_chunk(cbase)
                                reduce_chunk(cnext)
                            with txl.else_():
                                send_chunk(cbase, also=cnext if short_split_decode else None)
                                send_chunk(cnext, wait_peer=not short_split_decode)
            t_st = iket_range("ep-store")
            if not direct_output:
                with txl.if_(is_leader), txl.then_():
                    txl.ptx["cp.async.bulk.wait_group.read"](txl.int32(0))
            iket_end(t_st)
            # Repair: the O loads before the final synchronization and the deallocation (records/mla_dsv4_multishape/plan.md).
            txl.ptx["tcgen05.fence::before_thread_sync"]()

        roles = txl.specialize(chain_dispatch=True)
        r_load = roles.role("loader", warps=range(0, N_LOADER_WARPS))
        r_smx = roles.role("softmax", warps=range(N_LOADER_WARPS, N_LOADER_WARPS + N_SOFTMAX_WARPS))
        r_qk = roles.role("qk", warps=[8])
        r_pv = roles.role("pv", warps=[9])
        with r_load:
            loader()
        with r_smx:
            softmax()
        with r_qk:
            qk_issuer()
        with r_pv:
            pv_issuer()
        if two_pass:
            with txl.if_(txl.And(warp >= N_LOADER_WARPS, warp < 8)), txl.then_():
                att = [mk.task("attention", 0)]
                att[0].__enter__()
                epilogue(att)
                att[0].__exit__(None, None, None)
            if not small:
                with txl.if_(warp < N_LOADER_WARPS), txl.then_():
                    att = [mk.task("attention", 0)]
                    att[0].__enter__()
                    t_cb = iket_range("cta-bar")
                    txl.ptx["bar.sync"](txl.uint32(3), txl.uint32(256))
                    iket_end(t_cb)
                    epilogue(att)
                    att[0].__exit__(None, None, None)
        else:
            with (
                txl.if_(txl.And(warp >= N_LOADER_WARPS, warp < 8) if small else warp < 8),
                txl.then_(),
            ):
                att = [mk.task("attention", 0)]
                att[0].__enter__()
                t_cb = iket_range("cta-bar")
                txl.ptx["bar.sync"](txl.uint32(3), txl.uint32(128 if small else 256))

                txl.ptx["fence.proxy.async.shared::cta"]()
                iket_end(t_cb)
                epilogue(att)
                att[0].__exit__(None, None, None)
        t_fin = iket_range("final-sync")
        if C > 1:
            txl.cuda.cluster_sync()
        else:
            txl.cuda.cta_sync()
        iket_end(t_fin)
        with txl.if_(warp == 8), txl.then_():
            txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                txl.uint32(0), txl.uint32(TMEM_USED)
            )

    return mla_dsv4_splitk


# ---------------------------------------------------------------------------------------------------------------
# The H128 BF16 prefill ("dual-issuer") kernel: the body of the original's `_make_h128_bf16_prefill.make_kernel`.
# Its constants and helper are locals of that factory, so they are copied here verbatim.
# ---------------------------------------------------------------------------------------------------------------
import math  # noqa: E402

B_H = 128
B_TOPK = 64
D_QK = 512
D_V = 512
SWA_COLS = 128
NUM_UNITS = 5
UNIT_ELEMS = 64 * 256
LOG_2_E = math.log2(math.e)
BF16_BYTES = 2

KERNEL_NAME = "mla_dsv4_sparse_prefill_pkt_quad_static_dual_issuer_maskfirst"

_Q_CACHE_HINT = 0x12F0000000000000
_KV_CACHE_HINT = 0x14F0000000000000

_TMA_GATHER4 = (
    "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
    ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
)
_TMA_Q_5D = (
    "cp.async.bulk.tensor.5d.shared::cluster.global"
    ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
)
_MMA_F16 = "tcgen05.mma.cta_group::2.kind::f16"
_COMMIT_MC = (
    "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64"
)
_COMMIT_ONE = "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64"
_IDESC_QK = 0x08200490
_IDESC_PV = 0x08410490

TMEM_O = 0
TMEM_Q = 256
TMEM_S0 = 384
TMEM_S1 = 448

SPIN_WAITS = True
POLY_EX2_DEG2 = (1.0017247200012207, 0.657636284828186, 0.3371894359588623)
FP32_ROUND_INT = float(2**23 + 2**22)

def _add_smem_desc_offset(dst, desc, offset):
    desc_lo = txl.alloc_local((1,), "uint32")
    desc_hi = txl.alloc_local((1,), "uint32")
    txl.ptx.mov.b64(desc_lo[0], desc_hi[0], desc)
    txl.ptx.add.u32(desc_lo[0], desc_lo[0], txl.cast(offset, "uint32"))
    txl.ptx.mov.b64(dst, desc_lo[0], desc_hi[0])

def make_h128_kernel(s_q, topk, swa_rows, comp_rows, *, backend_config=None):
    if topk % B_TOPK != 0 or topk < SWA_COLS:
        raise ValueError("topk must be a positive multiple of 64 including the 128 SWA slots")
    swa_blocks = SWA_COLS // B_TOPK
    grid_ctas = 152 if s_q == 386 else 2 * s_q

    def prepare_host(params):
        q = params["q"]
        swa = params["swa"]
        comp = params["comp"]

        def encode(data, rank, *shape):
            descriptor = txl.stack_alloca("tensormap", 1)
            txl.cu_tensor_map_encode_tiled(descriptor, "bfloat16", rank, data, *shape)
            return descriptor

        def pool_map(buf, rows):
            return encode(
                txl.handle_add_byte_offset(buf.data, 0),
                2,
                D_QK,
                rows,
                D_QK * BF16_BYTES,
                64,
                1,
                1,
                1,
                0,
                3,
                3,
                0,
            )

        swa_tma = pool_map(swa, swa_rows)
        comp_tma = pool_map(comp, comp_rows)

        q_tma = encode(
            txl.handle_add_byte_offset(q.data, 0),
            5,
            64,
            B_H,
            2,
            4,
            s_q,
            D_QK * BF16_BYTES,
            256 * BF16_BYTES,
            64 * BF16_BYTES,
            B_H * D_QK * BF16_BYTES,
            64,
            B_H // 2,
            2,
            2,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            3,
            3,
            0,
        )
        return swa_tma, comp_tma, q_tma

    @txl.kernel()
    def mla_dsv4_sparse_prefill_pkt_pingpong(
        q: txl.Tensor((s_q, B_H, D_QK), "bfloat16"),
        swa: txl.Tensor((swa_rows * D_QK,), "bfloat16"),
        comp: txl.Tensor((comp_rows * D_QK,), "bfloat16"),
        indices: txl.Tensor((s_q * topk,), "int32"),
        topk_lens: txl.Tensor((s_q,), "int32"),
        sinks: txl.Tensor((B_H,), "float32"),
        out: txl.Tensor((s_q, B_H, D_V), "bfloat16"),
        scale_log2: "float32",
        bmm2_scale: "float32",
    ):
        host = prepare_host(
            {
                "q": q,
                "swa": swa,
                "comp": comp,
                "indices": indices,
                "topk_lens": topk_lens,
                "sinks": sinks,
                "out": out,
                "scale_log2": scale_log2,
                "bmm2_scale": bmm2_scale,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=grid_ctas, block=20 * 32, cluster=(2,), preferred_cluster=[2]
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        swa_tensormap, comp_tensormap, q_tma_tensormap = host
        block_idx = txl.cta_id()
        thread_idx = txl.thread_id()
        warp_idx = txl.warp_id()
        lane_idx = txl.lane_id()
        idx_in_warpgroup = txl.cuda.thread_in_warpgroup()
        cta_idx = block_idx % 2

        def prefetch(tensor_map):
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    txl.ptx.prefetch.tensormap(txl.address_of(tensor_map))

        prefetch(q_tma_tensormap)
        prefetch(swa_tensormap)
        prefetch(comp_tensormap)

        def iket_range(name):
            token = txl.alloc_local((1,), "uint32")
            txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        smem = txl.smem_pool()
        pool = smem.pool

        ring_smem = smem.alloc((NUM_UNITS * 64, 256), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        s_smem_gemm = smem.alloc((2, 64, 64), "bfloat16", align=1024)
        p_exchange = pool.alloc((2, 4, 1024), "uint32", align=128)
        rowwise_max_buf = pool.alloc((2, 128), "float32")
        m_buf = pool.alloc((2, 64), "float32")
        rowwise_li_buf = pool.alloc((2, 128), "float32")
        rowwise_ref_buf = pool.alloc((2, 128), "float32")
        rowwise_real_buf = pool.alloc((2, 128), "float32")
        rowwise_scale_buf = pool.alloc((64,), "float32")
        is_k_valid = pool.alloc((4, 8), "int8", align=16)

        k_ready = txl.TMABar(pool, NUM_UNITS)
        k_empty = txl.TCGen05Bar(pool, NUM_UNITS)
        umma_ready = txl.TCGen05Bar(pool, 2)
        p_empty = txl.MBarrier(pool, 2)
        so_full = txl.MBarrier(pool, 2)
        softmax_ready = txl.TCGen05Bar(pool, 2)
        m_ready = txl.MBarrier(pool, 2)
        q_consumed = txl.MBarrier(pool, 1)
        tq_ready = txl.TCGen05Bar(pool, 1)
        q_released = txl.MBarrier(pool, 1)
        t_out_empty = txl.MBarrier(pool, 1)
        li_full = txl.MBarrier(pool, 1)
        li_empty = txl.MBarrier(pool, 1)
        valid_full = txl.MBarrier(pool, 4)
        valid_empty = txl.MBarrier(pool, 4)
        clc_response_ready = txl.TMABar(pool, 1)
        clc_empty = txl.MBarrier(pool, 1)
        # Repair (records/mla_dsv4_multishape/plan.md, H4): gather warps 5-7 report their wait on each Q unit's release to warp 4, per job parity
        # and Q unit.
        q_met = txl.MBarrier(pool, 4)

        clc_response = pool.alloc((4,), "uint32", align=16)
        tmem_start_addr = pool.alloc((1,), "uint32", align=4)
        if is_k_valid.data_alignment % 16:
            raise ValueError("is_k_valid must be 16-byte aligned for the u32 view")
        # A flat view of the ring's physical elements (records/mla_dsv4_multishape/plan.md: permissions name physical bytes).
        mk_pool_end = pool.offset
        pool.move_base_to(0)
        ring_phys = pool.alloc((NUM_UNITS * UNIT_ELEMS,), "bfloat16")
        pool.move_base_to(mk_pool_end)
        smem.commit()

        ring_base = txl.address_of(ring_smem[0, 0])

        def ring_ptr(byte_offset):
            return txl.ptr_byte_offset(
                ring_base, byte_offset, ty=txl.Ptr("bfloat16", (ring_base).ty.scope)
            )

        class CLCJobScheduler:
            """One role-local walk over the shared CLC job stream."""

            def __init__(self):
                self.valid = txl.local_scalar("int32")
                self.block_idx = txl.local_scalar("int32")
                self.epoch = txl.PipelineState(1, phase=0)
                txl.assign(self.valid, 1)
                txl.assign(self.block_idx, block_idx)

            def issue_cancel(self):
                return

            def advance(self):
                next_job = self.block_idx + grid_ctas
                with txl.if_(next_job >= 2 * s_q):
                    with txl.then_():
                        txl.assign(self.valid, 0)
                    with txl.else_():
                        txl.assign(self.block_idx, next_job)
                self.epoch.advance()

        def leader_bar(bar):
            """shared::cluster address of the pair leader's copy of an mbarrier."""
            mapped = txl.local_scalar("uint32")
            txl.ptx["mapa.shared::cluster.u32"](
                mapped, txl.cuda.cvta_generic_to_shared(txl.address_of(bar)), txl.uint32(0)
            )
            return mapped

        # ---- links and permissions (records/mla_dsv4_multishape/plan.md) -------------------------------------------------------------
        launcher = mk.link()
        reader_id = warp_idx * 32 + lane_idx

        def committed(bar):
            # The source declares q_consumed a plain MBarrier and commits to it: the same barrier typed for the
            # contract's commit (no code; as flashmla_sparse_prefill_head128_small_topk_phase1).
            view = copy.copy(bar)
            view.__class__ = txl.TCGen05Bar
            return view

        k_ready_l = mk.link(mk.contracts.Mbarrier, k_ready, domain="cluster", wait_hint="none")
        k_empty_l = mk.link(mk.contracts.Mbarrier, k_empty, cta_group=2, cta_mask=3)
        umma_ready_l = mk.link(mk.contracts.Mbarrier, umma_ready, cta_group=2, cta_mask=3, wait_hint="none")
        p_empty_l = mk.link(mk.contracts.Mbarrier, p_empty, remote=0, wait_hint="none")
        # Port (records/mla_dsv4_multishape/plan.md): the copy's commit to CTA 0's q_consumed only; nobody waits CTA 1's copy.
        q_consumed_l = mk.link(mk.contracts.Mbarrier, committed(q_consumed), cta_group=2, cta_mask=1)
        tq_ready_l = mk.link(mk.contracts.Mbarrier, tq_ready, cta_group=2)
        valid_full_l = mk.link(mk.contracts.Mbarrier, valid_full, wait_hint="none")
        valid_empty_l = mk.link(mk.contracts.Mbarrier, valid_empty)
        # The attention roles (records/mla_dsv4_multishape/plan.md): the softmax warpgroups' P, K unit and (after a job's first block) O to the
        # PV (so_full); the PV's commit returns the P buffer and O (not after a job's last block) to the softmax
        # warpgroups; the running maximum between the warpgroups (m_ready); O after a job's last PV to the store
        # (q_released) and back (t_out_empty); the row scale and the warpgroup 1 row statistics to the store (li_full)
        # and back (li_empty), the statistics from warpgroup 1 to warpgroup 0 at the job's end (bar.sync 1).
        so_full_l = mk.link(mk.contracts.Mbarrier, so_full, remote=0, wait_hint="none")
        softmax_ready_l = mk.link(mk.contracts.Mbarrier, softmax_ready, cta_group=2, cta_mask=3, wait_hint="none")
        m_ready_l = mk.link(mk.contracts.Mbarrier, m_ready, wait_hint="none")
        q_released_l = mk.link(mk.contracts.Mbarrier, committed(q_released), cta_group=2, cta_mask=3)
        t_out_empty_l = mk.link(mk.contracts.Mbarrier, t_out_empty, remote=0)
        li_full_l = mk.link(mk.contracts.Mbarrier, li_full)
        li_empty_l = mk.link(mk.contracts.Mbarrier, li_empty)
        q_met_l = mk.link(mk.contracts.Mbarrier, q_met)
        stats_relay = mk.link(mk.contracts.NamedBarrier, count=256, rendezvous=True)

        # This CTA (permissions of the cluster-scope attention task name their CTA explicitly).
        mine = (cta_idx, cta_idx + 1)

        def sized_(count, active):
            return count if active is True else txl.if_then_else(active, count, 0)

        def tm(col, width, warp_=None, group=False, active=True):
            # TMEM columns [col, col + width) of every lane, or of the lanes warp `warp_` reaches; `group`: both CTAs.
            rows = (0, 128) if warp_ is None else (32 * (warp_ % 4), 32 * (warp_ % 4) + 32)
            return W((tmem_start_addr, rows[0], rows[1], col, col + sized_(width, active)),
                     ctas=(0, 2) if group else mine)

        def ring_unit(stage, group=False, active=True):
            return W(ring_phys[stage * UNIT_ELEMS:stage * UNIT_ELEMS + sized_(UNIT_ELEMS, active)],
                     ctas=(0, 2) if group else mine)

        def unit_piece(stage, producer):
            # One gather lane's sixteen 4-row x 64-column boxes of a unit.
            return tuple(W(ring_phys[stage * UNIT_ELEMS + producer * 512 + rg // 2 * 2048 + rg % 2 * 256 + atom * 4096:
                                     stage * UNIT_ELEMS + producer * 512 + rg // 2 * 2048 + rg % 2 * 256 + atom * 4096
                                     + 256])
                         for rg in range(4) for atom in range(4))

        def s_cols(s_buf, warp_=None, group=True):
            return tm(TMEM_S0 + 64 * s_buf, 64, warp_=warp_, group=group)

        def p_buf(b, group=False):
            # P (the softmax's S stores) in shared memory, the PV's A operand.
            return W(s_smem_gemm[b, 0:64, 0:64], ctas=(0, 2) if group else mine)

        def stats_one(w=1, active=True):
            # Warpgroup w's row statistics, read by warpgroup 0's first 64 threads.
            n = sized_(128, active)
            return (W(rowwise_li_buf[w, 0:n], ctas=mine), W(rowwise_ref_buf[w, 0:n], ctas=mine),
                    W(rowwise_real_buf[w, 0:n], ctas=mine))

        def li_pieces():
            # The row scale and both warpgroups' statistics, through the store between two jobs (a job may have no
            # block for a warpgroup, so nothing else orders the reads before the next job's writes).
            return (W(rowwise_scale_buf[0:64], ctas=mine),) + stats_one(0) + stats_one(1)

        def gather_source(tensor_map, rows, n_rows):
            pieces = ()
            for j in range(16):
                row = rows[j]
                lo = txl.min(txl.max(row, 0), n_rows)
                hi = txl.if_then_else((row >= 0) & (row < n_rows), lo + 1, lo)
                pieces += (R(mk.permission.tensor_map(txl.address_of(tensor_map),
                                                      (cta_idx * 256, cta_idx * 256 + 256), (lo, hi))),)
            return pieces

        def hot_wait(bar_elem, parity):
            """Wait for an mbarrier phase on a per-block handoff."""
            if not SPIN_WAITS:
                txl.cuda.mbarrier_wait(txl.address_of(bar_elem), parity)
                return
            done = txl.local_scalar("uint32", init=txl.uint32(0))
            addr = txl.cuda.cvta_generic_to_shared(txl.address_of(bar_elem))
            with txl.while_(done == txl.uint32(0)):
                txl.ptx["mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"](
                    done, addr, txl.cast(parity, "uint32")
                )

        def ex2_emulation_2(out, idx, x, y):
            """Two-lane minimax-quadratic ex2 on the packed f32x2 datapath."""
            xy_clamped = txl.alloc_local([2], "float32")
            txl.ptx.mov.b32(xy_clamped[0], txl.max(x, txl.float32(-127.0)))
            txl.ptx.mov.b32(xy_clamped[1], txl.max(y, txl.float32(-127.0)))
            packed = txl.local_scalar("uint64")
            rhs = txl.local_scalar("uint64")
            addend = txl.local_scalar("uint64")
            xy_rounded = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xy_clamped[0], xy_clamped[1])
            txl.ptx.mov.b64(rhs, txl.float32(FP32_ROUND_INT), txl.float32(FP32_ROUND_INT))
            txl.ptx["add.rm.ftz.f32x2"](packed, packed, rhs)
            txl.ptx.mov.b64(xy_rounded[0], xy_rounded[1], packed)
            xy_rounded_back = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xy_rounded[0], xy_rounded[1])
            txl.ptx.mov.b64(rhs, txl.float32(FP32_ROUND_INT), txl.float32(FP32_ROUND_INT))
            txl.ptx["sub.rn.ftz.f32x2"](packed, packed, rhs)
            txl.ptx.mov.b64(xy_rounded_back[0], xy_rounded_back[1], packed)
            xy_frac = txl.alloc_local([2], "float32")
            txl.ptx.mov.b64(packed, xy_clamped[0], xy_clamped[1])
            txl.ptx.mov.b64(rhs, xy_rounded_back[0], xy_rounded_back[1])
            txl.ptx["sub.rn.ftz.f32x2"](packed, packed, rhs)
            txl.ptx.mov.b64(xy_frac[0], xy_frac[1], packed)
            xy_frac_ex2 = txl.alloc_local([2], "float32")
            txl.ptx.mov.b32(xy_frac_ex2[0], txl.float32(POLY_EX2_DEG2[2]))
            txl.ptx.mov.b32(xy_frac_ex2[1], txl.float32(POLY_EX2_DEG2[2]))
            for coeff in (POLY_EX2_DEG2[1], POLY_EX2_DEG2[0]):
                txl.ptx.mov.b64(rhs, xy_frac[0], xy_frac[1])
                txl.ptx.mov.b64(packed, xy_frac_ex2[0], xy_frac_ex2[1])
                txl.ptx.mov.b64(addend, txl.float32(coeff), txl.float32(coeff))
                txl.ptx["fma.rz.ftz.f32x2"](packed, packed, rhs, addend)
                txl.ptx.mov.b64(xy_frac_ex2[0], xy_frac_ex2[1], packed)
            for j in range(2):
                x_rounded_i = txl.local_scalar("int32")
                frac_ex_i = txl.local_scalar("int32")
                x_rounded_e = txl.local_scalar("int32")
                out_i = txl.local_scalar("int32")
                txl.ptx.mov.b32(x_rounded_i, xy_rounded[j])
                txl.ptx.mov.b32(frac_ex_i, xy_frac_ex2[j])
                txl.ptx.shl.b32(x_rounded_e, x_rounded_i, txl.uint32(23))
                txl.ptx.add.s32(out_i, x_rounded_e, frac_ex_i)
                txl.ptx.mov.b32(out[idx + j], out_i)

        def num_blocks_of(s_q_idx, in_task=False):
            length = txl.local_scalar("int32")
            cell = R(topk_lens[s_q_idx:s_q_idx + 1])
            if in_task:
                mk.take(launcher, reader_id, owns=cell)
            # Read-only: the share stays with the task (as small_topk's load_topk_length).
            txl.ptx.ld.global_.s32(length, topk_lens.ptr_to([s_q_idx]))
            return txl.max((length + B_TOPK - 1) // B_TOPK, 1)

        def scheduled_q_idx(job_block_idx):
            """Permute CLC jobs so its six-job workers receive the shortest tokens."""
            physical = job_block_idx // 2
            if s_q != 386:
                return physical
            schedule_round = physical // 76
            cluster = physical - schedule_round * 76
            token = txl.local_scalar("int32")
            with txl.if_(cluster < 6):
                with txl.then_():
                    txl.assign(token, 350 + cluster * 6 + schedule_round)
                with txl.else_():
                    regular = cluster - 6
                    with txl.if_(schedule_round == 0):
                        with txl.then_():
                            txl.assign(
                                token, txl.if_then_else(regular < 6, 64 + regular, regular - 6)
                            )
                        with txl.else_():
                            with txl.if_(schedule_round == 1):
                                with txl.then_():
                                    txl.assign(
                                        token,
                                        txl.if_then_else(
                                            regular < 6,
                                            70 + regular,
                                            txl.if_then_else(
                                                regular < 47, 76 + regular, 100 + regular
                                            ),
                                        ),
                                    )
                                with txl.else_():
                                    with txl.if_(schedule_round == 2):
                                        with txl.then_():
                                            with txl.if_(regular < 6):
                                                with txl.then_():
                                                    txl.assign(token, 76 + regular)
                                                with txl.else_():
                                                    with txl.if_(regular < 24):
                                                        with txl.then_():
                                                            txl.assign(token, 192 + regular)
                                                        with txl.else_():
                                                            with txl.if_(regular < 47):
                                                                with txl.then_():
                                                                    txl.assign(
                                                                        token,
                                                                        99
                                                                        + regular
                                                                        + txl.cast(
                                                                            regular >= 29,
                                                                            "int32",
                                                                        ),
                                                                    )
                                                                with txl.else_():
                                                                    txl.assign(
                                                                        token, 123 + regular
                                                                    )
                                        with txl.else_():
                                            with txl.if_(schedule_round == 3):
                                                with txl.then_():
                                                    with txl.if_(regular < 6):
                                                        with txl.then_():
                                                            txl.assign(
                                                                token,
                                                                txl.if_then_else(
                                                                    regular == 0,
                                                                    txl.int32(128),
                                                                    192 + regular,
                                                                ),
                                                            )
                                                        with txl.else_():
                                                            txl.assign(
                                                                token,
                                                                txl.if_then_else(
                                                                    regular < 24,
                                                                    210 + regular,
                                                                    txl.if_then_else(
                                                                        regular < 47,
                                                                        251 + regular,
                                                                        187 + regular,
                                                                    ),
                                                                ),
                                                            )
                                                with txl.else_():
                                                    txl.assign(
                                                        token,
                                                        txl.if_then_else(
                                                            regular < 6,
                                                            321 + regular,
                                                            txl.if_then_else(
                                                                regular < 24,
                                                                251 + regular,
                                                                txl.if_then_else(
                                                                    regular < 47,
                                                                    274 + regular,
                                                                    280 + regular,
                                                                ),
                                                            ),
                                                        ),
                                                    )
            return token

        def initialize_protocol():
            with txl.if_(warp_idx == 1):
                with txl.then_():
                    with txl.if_(txl.cuda.elect_sync()):
                        with txl.then_():
                            for init_bar, arrive_count in (
                                (q_consumed, 1),
                                (tq_ready, 1),
                                (q_released, 1),
                                (t_out_empty, 256),
                                (li_full, 64),
                                (li_empty, 128),
                                (clc_response_ready, 1),
                                (clc_empty, 779),
                            ):
                                with txl.unroll(1) as i:
                                    txl.ptx["mbarrier.init.shared.b64"](
                                        txl.cuda.cvta_generic_to_shared(
                                            txl.address_of(init_bar.buf[i])
                                        ),
                                        txl.uint32(arrive_count),
                                    )
                            with txl.unroll(2) as sb:
                                for bar, count in (
                                    (umma_ready, 1),
                                    (p_empty, 256),
                                    (so_full, 256),
                                    (softmax_ready, 1),
                                    (m_ready, 128),
                                ):
                                    txl.ptx["mbarrier.init.shared.b64"](
                                        txl.cuda.cvta_generic_to_shared(
                                            txl.address_of(bar.buf[sb])
                                        ),
                                        txl.uint32(count),
                                    )
                            with txl.unroll(4) as qm:
                                txl.ptx["mbarrier.init.shared.b64"](
                                    txl.cuda.cvta_generic_to_shared(txl.address_of(q_met.buf[qm])), txl.uint32(3)
                                )
                            txl.ptx["fence.mbarrier_init.release.cluster"]()
                with txl.else_():
                    with txl.if_(warp_idx == 2):
                        with txl.then_():
                            txl.ptx["tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32"](
                                txl.cuda.cvta_generic_to_shared(
                                    txl.address_of(tmem_start_addr[0])
                                ),
                                txl.uint32(512),
                            )
                            allocated_tmem_addr = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.u32(
                                allocated_tmem_addr, tmem_start_addr.ptr_to([0])
                            )
                            txl.cuda.trap_when_assert_failed(
                                allocated_tmem_addr == txl.uint32(0)
                            )
                            txl.ptx[
                                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned"
                            ]()
                        with txl.else_():
                            with txl.if_(warp_idx == 3), txl.then_():
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    with txl.unroll(NUM_UNITS) as unit:
                                        txl.ptx["mbarrier.init.shared.b64"](
                                            txl.cuda.cvta_generic_to_shared(
                                                txl.address_of(k_ready.buf[unit])
                                            ),
                                            txl.uint32(1),
                                        )
                                        txl.ptx["mbarrier.init.shared.b64"](
                                            txl.cuda.cvta_generic_to_shared(
                                                txl.address_of(k_empty.buf[unit])
                                            ),
                                            txl.uint32(1),
                                        )
                                    with txl.unroll(4) as init_stage:
                                        txl.ptx["mbarrier.init.shared.b64"](
                                            txl.cuda.cvta_generic_to_shared(
                                                txl.address_of(valid_full.buf[init_stage])
                                            ),
                                            txl.uint32(4),
                                        )
                                        txl.ptx["mbarrier.init.shared.b64"](
                                            txl.cuda.cvta_generic_to_shared(
                                                txl.address_of(valid_empty.buf[init_stage])
                                            ),
                                            txl.uint32(128),
                                        )
                                    txl.ptx["fence.mbarrier_init.release.cluster"]()
            txl.cuda.cluster_sync()

        initialize_protocol()

        # The launch's gives of the pre-completed first phases (records/mla_dsv4_multishape/plan.md): each CTA's units and mask stages on its
        # own barriers; the pair's S columns on CTA 0's p_empty.
        for init_stage in range(NUM_UNITS):
            mk.give(k_empty_l, init_stage, at=(init_stage, 1), owns=ring_unit(init_stage), completion="init")
        for init_stage in range(4):
            mk.give(valid_empty_l, init_stage, at=(init_stage, 1), owns=W(is_k_valid[init_stage, 0:8]),
                    completion="init")
        for b in range(2):
            mk.give(p_empty_l, b, at=(b, 1), owns=tm(TMEM_S0 + 64 * b, 64, group=True, active=cta_idx == 0),
                    completion="init")
            mk.give(softmax_ready_l, b, at=(b, 1), owns=p_buf(b), completion="init")
        mk.give(t_out_empty_l, 0, at=(0, 1), owns=tm(TMEM_O, 256, group=True, active=cta_idx == 0), completion="init")
        mk.give(li_empty_l, 0, at=(0, 1), owns=li_pieces(), completion="init")

        def store_output(output_epoch, s_q_idx):
          """Scale O (TMEM) by the per-head softmax denominator and store bf16 to global."""
          with mk.task("store", 0):
            mk.take(li_full_l, 0, at=(0, output_epoch), owns=li_pieces())
            output_scale = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(
                output_scale, rowwise_scale_buf.ptr_to([idx_in_warpgroup % 64])
            )
            mk.give(li_empty_l, 0, at=(0,), owns=li_pieces())
            mk.take(q_released_l, 0, at=(0, output_epoch), owns=tm(TMEM_O, 256, warp_=warp_idx))
            txl.ptx["tcgen05.fence::after_thread_sync"]()
            head = cta_idx * 64 + idx_in_warpgroup % 64
            d_half = idx_in_warpgroup // 64
            out_row = txl.ptr_byte_offset(
                out.ptr_to([s_q_idx, head, 0]),
                d_half * 256 * BF16_BYTES,
                ty=txl.Ptr("uint32", (out.ptr_to([s_q_idx, head, 0])).ty.scope),
            )
            output_storage = txl.alloc_local((32,))
            bf16_storage = txl.alloc_local((16,), "uint32")
            # This thread's output row half (W, returned after its stores).
            row_lo = (s_q_idx * B_H + head) * D_V + d_half * 256
            out_piece = W(out[s_q_idx, head, d_half * 256:d_half * 256 + 256])  # global: no CTA
            mk.take(launcher, reader_id, owns=out_piece)
            with txl.unroll(8) as epi_k:
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *[output_storage[i] for i in range(32)],
                    txl.cuda.get_tmem_addr(txl.uint32(TMEM_O), 0, epi_k * 32),
                )
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                with txl.if_(epi_k == 7), txl.then_():
                    txl.ptx["tcgen05.fence::before_thread_sync"]()
                    mk.give(t_out_empty_l, 0, at=(0,), owns=tm(TMEM_O, 256, warp_=warp_idx))
                for f in range(16):
                    packed_values = txl.local_scalar("uint64")
                    packed_scale = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(
                        packed_values, output_storage[f * 2], output_storage[f * 2 + 1]
                    )
                    txl.ptx.mov.b64(packed_scale, output_scale, output_scale)
                    txl.ptx["mul.rz.ftz.f32x2"](packed_values, packed_values, packed_scale)
                    txl.ptx.mov.b64(
                        output_storage[f * 2], output_storage[f * 2 + 1], packed_values
                    )
                for f in range(16):
                    txl.ptx.cvt.rn.bf16x2.f32(
                        bf16_storage[f], output_storage[f * 2 + 1], output_storage[f * 2]
                    )
                for f in range(2):
                    txl.ptx["st.global.L1::no_allocate.v8.b32"](
                        txl.ptr_byte_offset(
                            out_row,
                            (epi_k * 32 + f * 16) * BF16_BYTES,
                            ty=txl.Ptr("uint32", (out_row).ty.scope),
                        ),
                        bf16_storage[f * 8],
                        bf16_storage[f * 8 + 1],
                        bf16_storage[f * 8 + 2],
                        bf16_storage[f * 8 + 3],
                        bf16_storage[f * 8 + 4],
                        bf16_storage[f * 8 + 5],
                        bf16_storage[f * 8 + 6],
                        bf16_storage[f * 8 + 7],
                    )
            mk.give(launcher, reader_id, owns=out_piece)

        def q_load_output():
            q_o_token = iket_range("q-load-output")
            jobs = CLCJobScheduler()
            ring = txl.PipelineState(NUM_UNITS, phase=0)
            last_valid = txl.local_scalar("int32", init=0)
            last_s_q_idx = txl.local_scalar("int32", init=0)
            with txl.while_(jobs.valid != 0):
                wg0_s_q_idx = scheduled_q_idx(jobs.block_idx)
                previous_epoch = txl.bitwise_xor(jobs.epoch.phase, 1)
                n_blocks = num_blocks_of(wg0_s_q_idx)
                unit_lo = txl.local_scalar("int32", init=ring.stage)
                phase_lo = txl.local_scalar("int32", init=ring.phase)
                ring.advance()
                unit_hi = txl.local_scalar("int32", init=ring.stage)
                phase_hi = txl.local_scalar("int32", init=ring.phase)
                ring.advance()
                with txl.if_(cta_idx == 0), txl.then_():
                    with txl.if_(warp_idx == 0), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                          with mk.task("copy_q", jobs.block_idx):
                            qo_tq_tok = iket_range("qo-wait-tqready")
                            # Q's TMEM columns of both CTAs: from the launch for the first job, then from the last QK.
                            mk.take(launcher, 0, owns=tm(TMEM_Q, 128, group=True, active=last_valid == 0))
                            with txl.if_(last_valid != 0), txl.then_():
                                mk.take(tq_ready_l, 0, at=(0, previous_epoch), owns=tm(TMEM_Q, 128, group=True))
                            txl.cuda.iket.range_end(qo_tq_tok[0])
                            qo_qw_tok = iket_range("qo-wait-q")
                            mk.take(k_ready_l, unit_lo, at=(unit_lo, phase_lo), owns=ring_unit(unit_lo, group=True))
                            mk.take(k_ready_l, unit_hi, at=(unit_hi, phase_hi), owns=ring_unit(unit_hi, group=True))
                            txl.cuda.iket.range_end(qo_qw_tok[0])
                            txl.ptx["tcgen05.fence::after_thread_sync"]()
                            cp_desc = txl.local_scalar("uint64")
                            txl.cuda.tcgen05.encode_matrix_descriptor(
                                cp_desc.source.data,
                                txl.reinterpret(txl.uint64(0), ty=txl.handle().ty),
                                1,
                                64,
                                3,
                            )
                            for unit_sel, unit in ((0, unit_lo), (1, unit_hi)):
                                for p_local in range(2):
                                    for kq in range(4):
                                        p_glob = 2 * unit_sel + p_local
                                        src_byte = (
                                            unit * (UNIT_ELEMS * BF16_BYTES)
                                            + p_local * 16384
                                            + kq * 32
                                        )
                                        txl.ptx["tcgen05.cp.cta_group::2.128x256b"](
                                            txl.cast(TMEM_Q + p_glob * 32 + kq * 8, "uint32"),
                                            txl.bitwise_or(
                                                txl.bitwise_and(
                                                    cp_desc, txl.bitwise_not(txl.uint64(16383))
                                                ),
                                                txl.cast(
                                                    txl.bitwise_and(
                                                        txl.shift_right(
                                                            txl.cuda.cvta_generic_to_shared(
                                                                ring_ptr(src_byte)
                                                            ),
                                                            txl.uint32(4),
                                                        ),
                                                        txl.uint32(16383),
                                                    ),
                                                    "uint64",
                                                ),
                                            ),
                                        )

                            for unit_ in (unit_lo, unit_hi):
                                mk.give(k_empty_l, unit_, at=(unit_,), owns=ring_unit(unit_, group=True),
                                        completion="tcgen05")
                            mk.give(q_consumed_l, 0, at=(0,), owns=tm(TMEM_Q, 128, group=True), completion="tcgen05")

                ring_linear = txl.local_scalar("int32", init=ring.stage + n_blocks)
                txl.assign(
                    ring.phase,
                    ring.phase ^ txl.bitwise_and(ring_linear // NUM_UNITS, txl.int32(1)),
                )
                txl.assign(ring.stage, ring_linear % NUM_UNITS)
                with txl.if_(last_valid != 0), txl.then_():
                    qo_store_tok = iket_range("qo-store")
                    store_output(previous_epoch, last_s_q_idx)
                    txl.cuda.iket.range_end(qo_store_tok[0])
                txl.assign(last_valid, 1)
                txl.assign(last_s_q_idx, wg0_s_q_idx)
                jobs.advance()
            with txl.if_(last_valid != 0), txl.then_():
                last_epoch = txl.bitwise_xor(jobs.epoch.phase, 1)
                store_output(last_epoch, last_s_q_idx)
            txl.ptx["tcgen05.fence::before_thread_sync"]()
            txl.ptx["bar.sync"](txl.uint32(0), txl.uint32(128))
            # Repair (records/mla_dsv4_multishape/plan.md): the deallocation moves after the final cluster_sync.
            txl.cuda.iket.range_end(q_o_token[0])

        def kv_gather():
            kv_gather_token = iket_range("kv-gather")
            wg1_warp_idx = thread_idx // 32 - 4
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                jobs = CLCJobScheduler()
                ring = txl.PipelineState(NUM_UNITS, phase=0)
                mask_pipe = txl.PipelineState(4, phase=0)
                cur_indices = txl.alloc_local((16,), "int32")
                nxt_indices = txl.alloc_local((16,), "int32")
                cur_u32 = txl.decl_tensor(
                    (16,), "int32", data=cur_indices.data, scope="local"
                ).view("uint32")
                nxt_u32 = txl.decl_tensor(
                    (16,), "int32", data=nxt_indices.data, scope="local"
                ).view("uint32")

                def load_indices(dst_u32, s_q_idx, k):
                    """The 16 rows this warp gathers: {8w..8w+7} and {32+8w..32+8w+7}."""
                    with txl.unroll(2) as local_row:
                        row_base = (
                            s_q_idx * topk + k * B_TOPK + local_row * 32 + wg1_warp_idx * 8
                        )
                        cells = R(indices[row_base:row_base + 8])
                        mk.take(launcher, reader_id, owns=cells)
                        txl.ptx["ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.u32"](
                            *[dst_u32[local_row * 8 + i] for i in range(8)],
                            txl.address_of(indices[row_base]),
                        )
                        mk.give(launcher, reader_id, owns=cells)

                q_job = txl.local_scalar("int32", init=0)
                with txl.while_(jobs.valid != 0):
                    wg1_s_q_idx = scheduled_q_idx(jobs.block_idx)
                    wg1_topk_len = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(wg1_topk_len, topk_lens.ptr_to([wg1_s_q_idx]))
                    wg1_num_k_blocks = txl.max((wg1_topk_len + B_TOPK - 1) // B_TOPK, 1)
                    # Port (records/mla_dsv4_multishape/plan.md): every gather lane waits the Q units' release (warp 4's lane writes them), so
                    # each lane's next wait on a unit is on the phase after one it observed. Repair (records/mla_dsv4_multishape/plan.md, H4):
                    # warps 5-7 report each wait to warp 4, which copies Q only then, so a unit's next phase (the Q's
                    # consumption) completes only after every lane's wait has returned (M-gen).
                    with txl.if_(wg1_warp_idx != 0), txl.then_(), mk.task("gather_q_wait", 0):
                        for unit_sel in range(2):
                            q_linear = ring.stage + unit_sel
                            q_stage = q_linear % NUM_UNITS
                            q_phase = ring.phase ^ txl.int32(1) ^ txl.bitwise_and(q_linear // NUM_UNITS, txl.int32(1))
                            mk.take(k_empty_l, q_stage, at=(q_stage, q_phase), owns=())
                            q_slot = txl.bitwise_and(q_job, txl.int32(1)) * 2 + unit_sel
                            mk.give(q_met_l, q_slot, at=(q_slot,), owns=())
                    gather_task = mk.task("gather", 0)
                    gather_task.__enter__()
                    load_indices(cur_u32, wg1_s_q_idx, 0)

                    for unit_sel in range(2):
                        with txl.if_(wg1_warp_idx == 0), txl.then_():
                            mk.take(k_empty_l, ring.stage, at=(ring.stage, txl.bitwise_xor(ring.phase, 1)),
                                    owns=ring_unit(ring.stage))
                            q_slot = txl.bitwise_and(q_job, txl.int32(1)) * 2 + unit_sel
                            mk.take(q_met_l, q_slot, at=(q_slot, txl.bitwise_and(q_job >> 1, txl.int32(1))), owns=())
                        # Port (records/mla_dsv4_multishape/plan.md): the unit's arm, which the source's MMA thread made before its wait, by the leader's
                        # first gather warp after the unit's release and before its copies; the MMA only waits (a give
                        # and its take belong to different Tile occurrences).
                        with txl.if_(txl.And(cta_idx == 0, wg1_warp_idx == 0)), txl.then_():
                            mk.give(k_ready_l, ring.stage, at=(ring.stage,), owns=(), completion="target", tx=65536)
                        with txl.if_(wg1_warp_idx == 0), txl.then_():
                            # The Q box (R, kept: the lane never observes the copy).
                            mk.take(launcher, reader_id, owns=R(mk.permission.tensor_map(
                                txl.address_of(q_tma_tensormap), (0, 64), (cta_idx * 64, cta_idx * 64 + 64), (0, 2),
                                (2 * unit_sel, 2 * unit_sel + 2), (wg1_s_q_idx, wg1_s_q_idx + 1))))
                            txl.ptx[_TMA_Q_5D](
                                txl.cuda.cvta_generic_to_shared(
                                    ring_ptr(ring.stage * (UNIT_ELEMS * BF16_BYTES))
                                ),
                                txl.reinterpret(
                                    txl.address_of(q_tma_tensormap), ty=txl.handle().ty
                                ),
                                0,
                                cta_idx * 64,
                                0,
                                2 * unit_sel,
                                wg1_s_q_idx,
                                leader_bar(k_ready.buf[ring.stage]),
                                txl.uint64(_Q_CACHE_HINT),
                            )
                            mk.give(k_ready_l, ring.stage, at=(ring.stage,), owns=ring_unit(ring.stage),
                                    completion="target")
                        ring.advance()
                    txl.assign(q_job, q_job + txl.int32(1))
                    with txl.serial(wg1_num_k_blocks, unroll=False) as k:
                        with txl.if_(k + 1 < wg1_num_k_blocks), txl.then_():
                            load_indices(nxt_u32, wg1_s_q_idx, k + 1)

                        pool_rows = txl.if_then_else(
                            k < swa_blocks, txl.int32(swa_rows), txl.int32(comp_rows)
                        )
                        gt_mask_tok = iket_range("gt-mask")
                        mask_bytes = tuple(W(is_k_valid[mask_pipe.stage, r * 4 + wg1_warp_idx:r * 4 + wg1_warp_idx + 1])
                                           for r in range(2))
                        mk.take(valid_empty_l, mask_pipe.stage,
                                at=(mask_pipe.stage, txl.bitwise_xor(mask_pipe.phase, 1)), owns=mask_bytes)
                        for local_row in range(2):
                            pos0 = k * B_TOPK + local_row * 32 + wg1_warp_idx * 8
                            terms = []
                            for j in range(8):
                                idx = cur_indices[local_row * 8 + j]
                                valid = txl.bitwise_and(
                                    txl.bitwise_and(idx >= 0, idx < pool_rows),
                                    pos0 + j < wg1_topk_len,
                                )
                                terms.append(txl.Select(valid, txl.int32(1 << j), txl.int32(0)))
                            while len(terms) > 1:
                                terms = [
                                    txl.bitwise_or(terms[j], terms[j + 1])
                                    for j in range(0, len(terms), 2)
                                ]
                            txl.ptx.st.shared.b8(
                                is_k_valid.ptr_to(
                                    [mask_pipe.stage, local_row * 4 + wg1_warp_idx]
                                ),
                                txl.reinterpret(txl.cast(terms[0], "int8"), ty="uint8"),
                            )
                        mk.give(valid_full_l, mask_pipe.stage, at=(mask_pipe.stage,), owns=mask_bytes)
                        txl.cuda.iket.range_end(gt_mask_tok[0])
                        mask_pipe.advance()
                        gt_wait_tok = iket_range("gt-wait-empty")
                        mk.take(k_empty_l, ring.stage, at=(ring.stage, txl.bitwise_xor(ring.phase, 1)),
                                owns=unit_piece(ring.stage, wg1_warp_idx))
                        txl.cuda.iket.range_end(gt_wait_tok[0])
                        # Port (records/mla_dsv4_multishape/plan.md): the unit's arm, which the source's MMA thread made before its wait, by the leader's
                        # first gather warp after the unit's release and before its copies; the MMA only waits (a give
                        # and its take belong to different Tile occurrences).
                        with txl.if_(txl.And(cta_idx == 0, wg1_warp_idx == 0)), txl.then_():
                            mk.give(k_ready_l, ring.stage, at=(ring.stage,), owns=(), completion="target", tx=65536)
                        gt_issue_tok = iket_range("gt-issue")
                        src_col = cta_idx * 256
                        mbar = leader_bar(k_ready.buf[ring.stage])

                        def issue_gather(tensor_map, n_rows):
                            # The gathered rows' source windows (R, kept: the lane never observes the copies).
                            mk.take(launcher, reader_id, owns=gather_source(tensor_map, cur_indices, n_rows))
                            with txl.unroll(4) as row_group:
                                with txl.unroll(4) as col_atom:
                                    kv_dst_offset = (
                                        ring.stage * UNIT_ELEMS
                                        + wg1_warp_idx * 512
                                        + row_group // 2 * 2048
                                        + row_group % 2 * 256
                                        + col_atom * 4096
                                    ) * BF16_BYTES
                                    txl.ptx[_TMA_GATHER4](
                                        txl.cuda.cvta_generic_to_shared(
                                            ring_ptr(kv_dst_offset)
                                        ),
                                        txl.reinterpret(
                                            txl.address_of(tensor_map), ty=txl.handle().ty
                                        ),
                                        src_col + col_atom * 64,
                                        cur_indices[row_group * 4],
                                        cur_indices[row_group * 4 + 1],
                                        cur_indices[row_group * 4 + 2],
                                        cur_indices[row_group * 4 + 3],
                                        mbar,
                                        txl.uint64(_KV_CACHE_HINT),
                                    )

                        with txl.if_(k < swa_blocks):
                            with txl.then_():
                                issue_gather(swa_tensormap, swa_rows)
                            with txl.else_():
                                issue_gather(comp_tensormap, comp_rows)
                        mk.give(k_ready_l, ring.stage, at=(ring.stage,), owns=unit_piece(ring.stage, wg1_warp_idx),
                                completion="target")
                        txl.cuda.iket.range_end(gt_issue_tok[0])
                        ring.advance()
                        with txl.if_(k + 1 < wg1_num_k_blocks), txl.then_():
                            for i in range(16):
                                txl.assign(cur_indices[i], nxt_indices[i])
                    gather_task.__exit__(None, None, None)
                    jobs.advance()
            txl.cuda.iket.range_end(kv_gather_token[0])

        def qk_issuer():
            """Leader warp 8: stream the QK^T MMAs over the continuous block sequence.

            Its only waits are the S buffer release (p_empty), the K ring (k_ready) and
            the job's Q copy (q_consumed).  It never waits on PV progress, so the next
            job's first QK blocks are computed while the previous job's PVs drain and
            the softmax of the new job overlaps the old job's tail.
            """
            qk_role_token = iket_range("qk-issue-role")
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                jobs = CLCJobScheduler()
                qk_ring = txl.PipelineState(NUM_UNITS, phase=0)
                qk_blk = txl.PipelineState(4, phase=0)

                def issue_qk(is_last):
                    s_buf = txl.bitwise_and(qk_blk.stage, 1)
                    mm_wp_tok = iket_range("mm-wait-pempty")
                    # The S columns of both CTAs (the fence after the K wait orders the MMAs after this wait too).
                    mk.take(p_empty_l, s_buf,
                            at=(s_buf, txl.bitwise_xor(txl.bitwise_and(txl.shift_right(qk_blk.stage, 1), 1), 1)),
                            owns=s_cols(s_buf))
                    txl.cuda.iket.range_end(mm_wp_tok[0])
                    mm_wk_tok = iket_range("mm-wait-kready")
                    mk.take(k_ready_l, qk_ring.stage, at=(qk_ring.stage, qk_ring.phase),
                            owns=ring_unit(qk_ring.stage, group=True))
                    txl.cuda.iket.range_end(mm_wk_tok[0])
                    mm_qk_tok = iket_range("mm-qk-issue")
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                    descB_local = txl.local_scalar("uint64")
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(descB_local), ring_base, 512, 64, 3
                    )
                    s_col = txl.cast(TMEM_S0 + 64 * s_buf, "uint32")
                    with txl.unroll(16) as ki:
                        descB_off = txl.local_scalar("uint64")
                        _add_smem_desc_offset(
                            descB_off,
                            descB_local,
                            (qk_ring.stage * UNIT_ELEMS + ki // 4 * 4096 + ki % 4 * 16) // 8,
                        )
                        txl.ptx[_MMA_F16](
                            s_col,
                            txl.cast(ki * 8 + TMEM_Q, "uint32"),
                            descB_off,
                            txl.uint32(_IDESC_QK),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.Or(ki != 0, txl.bool(False)),
                        )
                    # S, and the unit on to the PV through the softmax (records/mla_dsv4_multishape/plan.md).
                    mk.give(umma_ready_l, s_buf, at=(s_buf,), owns=(s_cols(s_buf), ring_unit(qk_ring.stage, group=True)),
                            completion="tcgen05")
                    with txl.if_(is_last), txl.then_():
                        mk.give(tq_ready_l, 0, at=(0,), owns=tm(TMEM_Q, 128, group=True), completion="tcgen05")
                    txl.cuda.iket.range_end(mm_qk_tok[0])
                    qk_ring.advance()
                    qk_blk.advance()

                with txl.while_(jobs.valid != 0):
                    qk_s_q_idx = scheduled_q_idx(jobs.block_idx)
                    n_blocks = num_blocks_of(qk_s_q_idx)

                    for _ in range(2):
                        qk_ring.advance()
                    qk_task = mk.task("qk", 0)
                    qk_task.__enter__()
                    mm_wq_tok = iket_range("mm-wait-qconsumed")
                    mk.take(q_consumed_l, 0, at=(0, jobs.epoch.phase), owns=tm(TMEM_Q, 128, group=True))
                    txl.cuda.iket.range_end(mm_wq_tok[0])
                    with txl.serial(n_blocks, unroll=False) as k:
                        issue_qk(k == n_blocks - 1)
                    qk_task.__exit__(None, None, None)
                    jobs.advance()
                # Port: the Q copies' completion, observed through q_consumed, relayed to the deallocation (records/mla_dsv4_multishape/plan.md).
                txl.ptx["tcgen05.fence::before_thread_sync"]()
            txl.cuda.iket.range_end(qk_role_token[0])

        def pv_issuer():
            """Leader warp 10: issue each block's PV as soon as its P lands.

            Owns the O accumulator ordering, the K ring release (k_empty: QK(k) finished
            before P(k) could exist, so the PV commit covers both readers) and the
            per-job q_released commit (all of the job's MMAs are complete once its last
            PV is, for the same reason).
            """
            pv_role_token = iket_range("qk-pv-issue")
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                jobs = CLCJobScheduler()
                pv_ring = txl.PipelineState(NUM_UNITS, phase=0)
                pv_blk = txl.PipelineState(4, phase=0)
                pv_task = mk.task("pv", 0)
                pv_task.__enter__()

                def issue_pv(is_first, is_last):
                    pbuf = txl.bitwise_and(pv_blk.stage, 1)
                    mm_ws_tok = iket_range("mm-wait-sofull")
                    # Both CTAs' P and K unit, and O after the job's first block (records/mla_dsv4_multishape/plan.md).
                    mk.take(so_full_l, pbuf, at=(pbuf, txl.bitwise_and(txl.shift_right(pv_blk.stage, 1), 1)),
                            owns=(p_buf(pbuf, group=True), ring_unit(pv_ring.stage, group=True),
                                  tm(TMEM_O, 256, group=True, active=txl.Not(is_first))))
                    with txl.if_(is_first), txl.then_():
                        # O, once the store loaded the previous job's.
                        mk.take(t_out_empty_l, 0, at=(0, txl.bitwise_xor(jobs.epoch.phase, 1)),
                                owns=tm(TMEM_O, 256, group=True))
                    txl.cuda.iket.range_end(mm_ws_tok[0])
                    mm_pv_tok = iket_range("mm-pv-issue")
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                    o_accumulate = txl.local_scalar(
                        "uint32", init=txl.if_then_else(is_first, txl.uint32(0), txl.uint32(1))
                    )
                    descA_local = txl.local_scalar("uint64")
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(descA_local),
                        txl.address_of(s_smem_gemm[pbuf, 0, 0]),
                        64,
                        8,
                        0,
                    )
                    descB_local = txl.local_scalar("uint64")
                    txl.cuda.tcgen05.encode_matrix_descriptor(
                        txl.address_of(descB_local), ring_base, 512, 64, 3
                    )
                    for n_half, b_half in ((0, 0), (128, 8192)):
                        with txl.unroll(4) as ki:
                            descA_off = txl.local_scalar("uint64")
                            _add_smem_desc_offset(descA_off, descA_local, (ki * 1024) // 8)
                            descB_off = txl.local_scalar("uint64")
                            _add_smem_desc_offset(
                                descB_off,
                                descB_local,
                                (pv_ring.stage * UNIT_ELEMS + ki * 1024 + b_half) // 8,
                            )
                            txl.ptx[_MMA_F16](
                                txl.cast(TMEM_O + n_half, "uint32"),
                                descA_off,
                                descB_off,
                                txl.uint32(_IDESC_PV),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.Or(ki != 0, txl.cast(o_accumulate, "bool")),
                            )
                    # The softmax of both CTAs may store the next P (the commit tracks this PV's reads), and O to the
                    # next block's warpgroup unless the job ends here.
                    mk.give(softmax_ready_l, pbuf, at=(pbuf,), completion="tcgen05",
                            owns=(p_buf(pbuf, group=True), tm(TMEM_O, 256, group=True, active=txl.Not(is_last))))
                    mk.give(k_empty_l, pv_ring.stage, at=(pv_ring.stage,), owns=ring_unit(pv_ring.stage, group=True),
                            completion="tcgen05")
                    txl.cuda.iket.range_end(mm_pv_tok[0])
                    pv_ring.advance()
                    pv_blk.advance()

                with txl.while_(jobs.valid != 0):
                    pv_s_q_idx = scheduled_q_idx(jobs.block_idx)
                    n_blocks = num_blocks_of(pv_s_q_idx, in_task=True)
                    for _ in range(2):
                        pv_ring.advance()
                    with txl.serial(n_blocks, unroll=False) as k:
                        issue_pv(k == 0, k == n_blocks - 1)
                    txl.ptx["tcgen05.fence::before_thread_sync"]()
                    mk.give(q_released_l, 0, at=(0,), completion="tcgen05", owns=tm(TMEM_O, 256, group=True))
                    jobs.advance()
                pv_task.__exit__(None, None, None)
            txl.cuda.iket.range_end(pv_role_token[0])

        def valid_mask():
            """Retired: the gather warps produce the validity mask."""
            return

        def clc_role(active: txl.constexpr):
            clc_token = txl.alloc_local((1,), "uint32")
            txl.assign(clc_token[0], txl.cuda.iket.sentinel_token("clc"))
            if active:
                txl.assign(clc_token[0], txl.cuda.iket.range_start("clc"))
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    jobs = CLCJobScheduler()
                    with txl.while_(jobs.valid != 0):
                        jobs.issue_cancel()
                        jobs.advance()
            txl.cuda.iket.range_end(clc_token[0])

        def softmax(sel: txl.constexpr):
            """Softmax warpgroup ``sel`` handles blocks k with k % 2 == sel (S/P buffer sel).

            Block k needs the running max m_{k-1} produced by the other warpgroup; it is
            handed off through ``m_buf[(k-1) % 2]`` / ``m_ready``. Each warpgroup keeps its
            own partial row sum ``li`` relative to ``m_ref`` (the last max it used) and the
            two partials are combined at the end of the job.
            """
            softmax_token = iket_range("softmax")
            local_warp_idx = warp_idx - (12 + 4 * sel)
            other = 1 - sel
            s_col = txl.uint32(TMEM_S0 + 64 * sel)
            pair_bar = txl.cast(2 + 2 * sel + txl.bitwise_and(local_warp_idx, 1), "uint32")
            head_in_half = idx_in_warpgroup % 64
            jobs = CLCJobScheduler()

            valid_ring = txl.RingState(4, phase=0, stage=sel, stride=2)
            sblk = txl.PipelineState(1, phase=0)
            c0 = txl.local_scalar("int32", init=txl.int32(0))
            sm_task = [mk.task("softmax", sel)]
            sm_task[0].__enter__()

            def in_mask_task():
                # Leave this warpgroup's softmax task for its mask task; re-enter after (the regions open and close
                # at the same nesting level of the block's body).
                sm_task[0].__exit__(None, None, None)
                return mk.task("mask_read", sel)

            def resume():
                sm_task[0] = mk.task("softmax", sel)
                sm_task[0].__enter__()

            def leave():
                sm_task[0].__exit__(None, None, None)
            # This warpgroup's buffers (the row statistics come through li_empty).
            mk.take(launcher, 0, owns=(
                W(p_exchange[sel, 0:4, 0:1024], ctas=mine), W(rowwise_max_buf[sel, 0:128], ctas=mine),
                W(m_buf[sel, 0:64], ctas=mine)))
            leave()
            with txl.while_(jobs.valid != 0):
                resume()
                wg3_s_q_idx = scheduled_q_idx(jobs.block_idx)
                wg3_num_k_blocks = num_blocks_of(wg3_s_q_idx, in_task=True)
                k_first = txl.bitwise_and(c0 + sel, 1)
                m_ref = txl.local_scalar(
                    "float32", init=txl.float32(-1000000000000000019884624838656.0)
                )
                li = txl.local_scalar("float32", init=txl.float32(0.0))
                real_mi = txl.local_scalar("float32", init=txl.float32("-inf"))
                scale_pair = txl.local_scalar(
                    "uint64", init=txl.cuda.make_float2(scale_log2, scale_log2)
                )
                my_blocks = (wg3_num_k_blocks - k_first + 1) // 2
                leave()
                with txl.serial(my_blocks, unroll=False) as kk:
                    resume()
                    k = kk * 2 + k_first
                    v_stage = txl.cast(valid_ring.stage, "int32")
                    v_phase = txl.cast(valid_ring.phase, "int32")
                    sm_wait_tok = iket_range("sm-wait-s")
                    valid_word = R(is_k_valid[v_stage, txl.if_then_else(local_warp_idx >= 2, 4, 0):
                                              txl.if_then_else(local_warp_idx >= 2, 4, 0) + 4], ctas=mine)
                    # The mask word passes through a per-CTA task of this warpgroup (records/mla_dsv4_multishape/plan.md).
                    with in_mask_task():
                        mk.take(valid_full_l, v_stage, at=(v_stage, v_phase), owns=valid_word)
                    resume()
                    p = txl.alloc_local((32,), "uint32")
                    p_peer = txl.alloc_local((32,), "uint32")
                    # S (this warp's lanes) and, by the warpgroup's warp 0, this CTA's K unit of block k, which
                    # reaches the PV through so_full (records/mla_dsv4_multishape/plan.md). Block k's unit follows the job's two Q units.
                    k_unit = (2 * ((jobs.block_idx - block_idx) // grid_ctas + 1) + c0 + k) % NUM_UNITS
                    mk.take(umma_ready_l, sel, at=(sel, sblk.phase),
                            owns=(s_cols(sel, warp_=local_warp_idx, group=False),
                                  ring_unit(k_unit, active=local_warp_idx == 0)))
                    txl.cuda.iket.range_end(sm_wait_tok[0])
                    sm_math_tok = iket_range("sm-math")
                    txl.ptx["tcgen05.fence::after_thread_sync"]()
                    peer_col = txl.if_then_else(
                        local_warp_idx < 2, txl.uint32(32), txl.uint32(0)
                    )
                    own_col = txl.uint32(32) - peer_col
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                        *[p_peer[i] for i in range(32)],
                        txl.cuda.get_tmem_addr(s_col, 0, peer_col),
                    )
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                        *[p[i] for i in range(32)], txl.cuda.get_tmem_addr(s_col, 0, own_col)
                    )
                    with txl.unroll(8) as exchange_i:
                        exchange_offset: txl.int32 = exchange_i * 32 * 4 + lane_idx * 4
                        p_peer_offset = exchange_i * 4
                        txl.ptx["st.shared.v4.u32"](
                            txl.cuda.cvta_generic_to_shared(
                                txl.address_of(
                                    p_exchange[
                                        sel, txl.bitwise_xor(local_warp_idx, 2), exchange_offset
                                    ]
                                )
                            ),
                            p_peer[p_peer_offset],
                            p_peer[p_peer_offset + 1],
                            p_peer[p_peer_offset + 2],
                            p_peer[p_peer_offset + 3],
                        )
                    valid_word_offset = txl.if_then_else(local_warp_idx >= 2, 1, 0)
                    buffer_18 = txl.decl_tensor(
                        (4, 2),
                        "uint32",
                        data=is_k_valid.data,
                        scope="shared.dyn",
                        align=16,
                    )
                    is_k_valid_u32 = txl.local_scalar("uint32")
                    with in_mask_task():
                        txl.ptx.ld.shared.u32(
                            is_k_valid_u32, buffer_18.ptr_to([v_stage, valid_word_offset])
                        )
                    resume()
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx["tcgen05.fence::before_thread_sync"]()
                    mk.give(p_empty_l, sel, at=(sel,), owns=s_cols(sel, warp_=local_warp_idx, group=False))
                    with txl.if_(is_k_valid_u32 != txl.uint32(4294967295)), txl.then_():
                        with txl.unroll(32) as p_i:
                            invalid_p_predicate = txl.bitwise_and(
                                txl.shift_right(is_k_valid_u32, txl.cast(p_i, "uint32")),
                                txl.uint32(1),
                            ) == txl.uint32(0)
                            txl.ptx.mov.b32(
                                p[p_i],
                                txl.if_then_else(
                                    invalid_p_predicate, txl.uint32(4286578688), p[p_i]
                                ),
                            )
                    sum_pair0 = txl.local_scalar("uint64")
                    sum_pair1 = txl.local_scalar("uint64")
                    mx = txl.alloc_local((8,), "float32")
                    txl.ptx["bar.sync"](pair_bar, txl.uint32(64))
                    with txl.unroll(8) as exchange_i:
                        exchange_offset: txl.int32 = exchange_i * 32 * 4 + lane_idx * 4
                        p_exchange_tmp = txl.alloc_local((4,), "uint32")
                        txl.ptx["ld.shared.v4.u32"](
                            p_exchange_tmp[0],
                            p_exchange_tmp[1],
                            p_exchange_tmp[2],
                            p_exchange_tmp[3],
                            txl.cuda.cvta_generic_to_shared(
                                txl.address_of(p_exchange[sel, local_warp_idx, exchange_offset])
                            ),
                        )
                        p_pair0 = txl.cuda.make_float2(
                            txl.cuda.uint_as_float(p[exchange_i * 4]),
                            txl.cuda.uint_as_float(p[exchange_i * 4 + 1]),
                        )
                        peer_pair0 = txl.cuda.make_float2(
                            txl.cuda.uint_as_float(p_exchange_tmp[0]),
                            txl.cuda.uint_as_float(p_exchange_tmp[1]),
                        )
                        txl.ptx["add.rn.f32x2"](sum_pair0, p_pair0, peer_pair0)
                        txl.ptx.mov.b32(
                            p[exchange_i * 4],
                            txl.cuda.float_as_uint(txl.cuda.float2_x(sum_pair0)),
                        )
                        txl.ptx.mov.b32(
                            p[exchange_i * 4 + 1],
                            txl.cuda.float_as_uint(txl.cuda.float2_y(sum_pair0)),
                        )
                        p_pair1 = txl.cuda.make_float2(
                            txl.cuda.uint_as_float(p[exchange_i * 4 + 2]),
                            txl.cuda.uint_as_float(p[exchange_i * 4 + 3]),
                        )
                        peer_pair1 = txl.cuda.make_float2(
                            txl.cuda.uint_as_float(p_exchange_tmp[2]),
                            txl.cuda.uint_as_float(p_exchange_tmp[3]),
                        )
                        txl.ptx["add.rn.f32x2"](sum_pair1, p_pair1, peer_pair1)
                        txl.ptx.mov.b32(
                            p[exchange_i * 4 + 2],
                            txl.cuda.float_as_uint(txl.cuda.float2_x(sum_pair1)),
                        )
                        txl.ptx.mov.b32(
                            p[exchange_i * 4 + 3],
                            txl.cuda.float_as_uint(txl.cuda.float2_y(sum_pair1)),
                        )
                        txl.assign(
                            mx[exchange_i],
                            txl.max(
                                txl.max(
                                    txl.cuda.float2_x(sum_pair0), txl.cuda.float2_y(sum_pair0)
                                ),
                                txl.max(
                                    txl.cuda.float2_x(sum_pair1), txl.cuda.float2_y(sum_pair1)
                                ),
                            ),
                        )

                    for width in (4, 2, 1):
                        for i in range(width):
                            txl.assign(mx[i], txl.max(mx[i], mx[i + width]))
                    cur_pi_max = txl.local_scalar("float32", init=mx[0] * scale_log2)
                    txl.ptx.st.shared.f32(
                        rowwise_max_buf.ptr_to([sel, idx_in_warpgroup]), cur_pi_max
                    )
                    txl.ptx["bar.sync"](pair_bar, txl.uint32(64))
                    peer_pi_max = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(
                        peer_pi_max,
                        rowwise_max_buf.ptr_to([sel, txl.bitwise_xor(idx_in_warpgroup, 64)]),
                    )
                    txl.assign(cur_pi_max, txl.max(cur_pi_max, peer_pi_max))
                    txl.assign(real_mi, txl.max(real_mi, cur_pi_max))

                    m_prev = txl.local_scalar(
                        "float32", init=txl.float32(-1000000000000000019884624838656.0)
                    )
                    sm_wm_tok = iket_range("sm-wait-m")

                    with txl.if_(c0 + k > 0), txl.then_():
                        # The other warpgroup's maximum, and (from the second) this warpgroup's own buffer back.
                        mk.take(m_ready_l, other, at=(other, txl.bitwise_xor(sblk.phase, 1) if sel == 0 else sblk.phase),
                                owns=(W(m_buf[other, 0:64], ctas=mine),
                                      W(m_buf[sel, 0:sized_(64, c0 + k > 1)], ctas=mine)))
                        with txl.if_(k > 0), txl.then_():
                            txl.ptx.ld.shared.f32(m_prev, m_buf.ptr_to([other, head_in_half]))
                    txl.cuda.iket.range_end(sm_wm_tok[0])
                    should_scale_o = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        should_scale_o,
                        cur_pi_max - m_prev > txl.float32(6.0),
                        txl.uint32(4294967295),
                    )
                    new_max = txl.local_scalar("float32")
                    scale_for_old = txl.local_scalar("float32")
                    with txl.if_(should_scale_o == txl.uint32(0)):
                        with txl.then_():
                            txl.assign(scale_for_old, txl.float32(1.0))
                            txl.assign(new_max, m_prev)
                        with txl.else_():
                            txl.assign(new_max, txl.max(cur_pi_max, m_prev))
                            txl.ptx["ex2.approx.ftz.f32"](scale_for_old, m_prev - new_max)

                    with txl.if_(idx_in_warpgroup < 64), txl.then_():
                        txl.ptx.st.shared.f32(m_buf.ptr_to([sel, head_in_half]), new_max)
                    mk.give(m_ready_l, sel, at=(sel,), owns=(W(m_buf[sel, 0:64], ctas=mine),
                                                              W(m_buf[other, 0:sized_(64, c0 + k > 0)], ctas=mine)))

                    li_scale = txl.local_scalar("float32")
                    txl.ptx["ex2.approx.ftz.f32"](li_scale, m_ref - new_max)
                    txl.assign(m_ref, new_max)
                    s_frag = txl.alloc_local((32,), "bfloat16")
                    s_pack = s_frag.view("uint32")
                    cur_sum_pair = txl.local_scalar(
                        "uint64", init=txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                    )
                    neg_new_max_pair = txl.local_scalar(
                        "uint64",
                        init=txl.cuda.make_float2(
                            new_max * txl.float32(-1.0), new_max * txl.float32(-1.0)
                        ),
                    )
                    fma_pair = txl.local_scalar("uint64")
                    s_vals = txl.alloc_local((2,), "float32")
                    for s_i in range(16):
                        p_pair = txl.cuda.make_float2(
                            txl.cuda.uint_as_float(p[s_i * 2]),
                            txl.cuda.uint_as_float(p[s_i * 2 + 1]),
                        )
                        txl.ptx["fma.rn.f32x2"](fma_pair, p_pair, scale_pair, neg_new_max_pair)

                        if s_i % 4 == 3:
                            ex2_emulation_2(
                                s_vals,
                                0,
                                txl.cuda.float2_x(fma_pair),
                                txl.cuda.float2_y(fma_pair),
                            )
                        else:
                            txl.ptx["ex2.approx.ftz.f32"](
                                s_vals[0], txl.cuda.float2_x(fma_pair)
                            )
                            txl.ptx["ex2.approx.ftz.f32"](
                                s_vals[1], txl.cuda.float2_y(fma_pair)
                            )
                        s_pair = txl.cuda.make_float2(s_vals[0], s_vals[1])
                        txl.ptx["add.rn.f32x2"](cur_sum_pair, cur_sum_pair, s_pair)
                        txl.ptx.mov.b32(
                            s_pack[s_i], txl.cuda.float22bfloat162_rn(s_vals[0], s_vals[1])
                        )
                    cur_sum = txl.cuda.float2_x(cur_sum_pair) + txl.cuda.float2_y(cur_sum_pair)
                    li_tmp = txl.local_scalar("float32")
                    txl.ptx["fma.rn.f32"](li_tmp, li, li_scale, cur_sum)
                    txl.assign(li, li_tmp)
                    txl.cuda.iket.range_end(sm_math_tok[0])
                    sm_wpv_tok = iket_range("sm-wait-pvdone")

                    mk.take(softmax_ready_l, sel, at=(sel, txl.bitwise_xor(sblk.phase, 1)), owns=p_buf(sel))
                    txl.cuda.iket.range_end(sm_wpv_tok[0])
                    sm_post_tok = iket_range("sm-pstore-rescale")
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    s_base: txl.int32 = (
                        idx_in_warpgroup // 64 * 2048 + idx_in_warpgroup % 64 * 8
                    )
                    r_words = s_frag.view("uint32")
                    for f in range(4):
                        s_ptr = txl.ptr_byte_offset(
                            txl.address_of(s_smem_gemm[sel, 0, 0]),
                            (s_base + f * 512) * BF16_BYTES,
                            ty=txl.Ptr(
                                "bfloat16", (txl.address_of(s_smem_gemm[sel, 0, 0])).ty.scope
                            ),
                        )
                        txl.ptx["st.shared.v4.u32"](
                            txl.cuda.cvta_generic_to_shared(s_ptr),
                            r_words[f * 4],
                            r_words[f * 4 + 1],
                            r_words[f * 4 + 2],
                            r_words[f * 4 + 3],
                        )
                    # Experiment: the previous PV's commit is waited every block, the rescale stays conditional.
                    with txl.if_(k > 0), txl.then_():
                        # The previous block's PV (O is this task's own; the other warpgroup takes its S).
                        mk.take(softmax_ready_l, other,
                                at=(other, txl.bitwise_xor(sblk.phase, 1) if sel == 0 else sblk.phase),
                                owns=tm(TMEM_O, 256, warp_=local_warp_idx))
                        with txl.if_(should_scale_o != txl.uint32(0)), txl.then_():
                            txl.ptx["tcgen05.fence::after_thread_sync"]()
                            o_rescale = txl.alloc_local((32,), "float32")
                            with txl.unroll(8) as chunk_idx:
                                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                                    *[o_rescale[i] for i in range(32)],
                                    txl.cuda.get_tmem_addr(txl.uint32(TMEM_O), 0, chunk_idx * 32),
                                )
                                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                                for f in range(16):
                                    buffer_23 = txl.local_scalar("uint64")
                                    buffer_24 = txl.local_scalar("uint64")
                                    txl.ptx.mov.b64(
                                        buffer_23, o_rescale[f * 2], o_rescale[f * 2 + 1]
                                    )
                                    txl.ptx.mov.b64(buffer_24, scale_for_old, scale_for_old)
                                    txl.ptx["mul.rz.ftz.f32x2"](buffer_23, buffer_23, buffer_24)
                                    txl.ptx.mov.b64(
                                        o_rescale[f * 2], o_rescale[f * 2 + 1], buffer_23
                                    )
                                txl.ptx["tcgen05.st.sync.aligned.32x32b.x32.b32"](
                                    txl.cuda.get_tmem_addr(txl.uint32(TMEM_O), 0, chunk_idx * 32),
                                    *[o_rescale[i] for i in range(32)],
                                )
                                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                            txl.ptx["tcgen05.fence::before_thread_sync"]()
                    txl.ptx["fence.proxy.async.shared::cta"]()
                    mk.give(so_full_l, sel, at=(sel,), owns=(p_buf(sel), ring_unit(k_unit, active=local_warp_idx == 0),
                                                             tm(TMEM_O, 256, warp_=local_warp_idx, active=k > 0)))
                    with in_mask_task():
                        mk.give(valid_empty_l, v_stage, at=(v_stage,), owns=valid_word)
                    txl.cuda.iket.range_end(sm_post_tok[0])
                    valid_ring.advance()
                    sblk.advance()
                resume()

                if sel == 0:
                    li_mine = (W(rowwise_scale_buf[0:sized_(64, local_warp_idx < 2)], ctas=mine),) + stats_one(0)
                else:
                    li_mine = stats_one()
                mk.take(li_empty_l, 0, at=(0, txl.bitwise_xor(jobs.epoch.phase, 1)), owns=li_mine)

                txl.ptx.st.shared.f32(rowwise_li_buf.ptr_to([sel, idx_in_warpgroup]), li)
                txl.ptx.st.shared.f32(rowwise_ref_buf.ptr_to([sel, idx_in_warpgroup]), m_ref)
                txl.ptx.st.shared.f32(rowwise_real_buf.ptr_to([sel, idx_in_warpgroup]), real_mi)
                # Warpgroup 1's statistics to warpgroup 0's first 64 threads; each side's other half of the
                # rendezvous is in a Task of its own (a give and its take belong to different Tiles).
                if sel == 0:
                    leave()
                    with mk.task("stats_join", sel):
                        mk.give(stats_relay, 0, at=(1,), owns=())
                    resume()
                    mk.take(stats_relay, 0, at=(1,), owns=stats_one(active=local_warp_idx < 2))
                else:
                    mk.give(stats_relay, 0, at=(1,), owns=stats_one())
                    leave()
                    with mk.task("stats_join", sel):
                        mk.take(stats_relay, 0, at=(1,), owns=())
                    resume()
                if sel == 0:
                    with txl.if_(idx_in_warpgroup < 64), txl.then_():
                        last_wg = txl.bitwise_and(c0 + wg3_num_k_blocks - 1, 1)
                        m_fin = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            m_fin, rowwise_ref_buf.ptr_to([last_wg, idx_in_warpgroup])
                        )
                        li_total = txl.local_scalar("float32", init=txl.float32(0.0))
                        real_total = txl.local_scalar("float32", init=txl.float32("-inf"))
                        for w in range(2):
                            for half in range(2):
                                slot = idx_in_warpgroup + 64 * half
                                li_w = txl.local_scalar("float32")
                                ref_w = txl.local_scalar("float32")
                                real_w = txl.local_scalar("float32")
                                txl.ptx.ld.shared.f32(li_w, rowwise_li_buf.ptr_to([w, slot]))
                                txl.ptx.ld.shared.f32(ref_w, rowwise_ref_buf.ptr_to([w, slot]))
                                txl.ptx.ld.shared.f32(
                                    real_w, rowwise_real_buf.ptr_to([w, slot])
                                )
                                f_w = txl.local_scalar("float32")
                                txl.ptx["ex2.approx.ftz.f32"](f_w, ref_w - m_fin)
                                txl.assign(li_total, li_total + li_w * f_w)
                                txl.assign(real_total, txl.max(real_total, real_w))
                        head_idx = cta_idx * 64 + idx_in_warpgroup
                        attn_sink_value = txl.local_scalar("float32")
                        sink_cell = R(sinks[head_idx:head_idx + 1])  # global
                        mk.take(launcher, reader_id, owns=sink_cell)
                        txl.ptx.ld.global_.f32(attn_sink_value, sinks.ptr_to([head_idx]))
                        attn_sink_log2 = attn_sink_value * txl.float32(LOG_2_E)
                        sink_exp = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](sink_exp, attn_sink_log2 - m_fin)
                        output_scale = txl.local_scalar(
                            "float32", init=txl.cuda.fdividef(bmm2_scale, li_total + sink_exp)
                        )
                        txl.ptx.st.shared.f32(
                            rowwise_scale_buf.ptr_to([idx_in_warpgroup]),
                            txl.if_then_else(
                                txl.Or(
                                    real_total == txl.float32("-inf"),
                                    li_total == txl.float32(0.0),
                                ),
                                txl.float32(0.0),
                                output_scale,
                            ),
                        )
                        mk.give(li_full_l, 0, at=(0,), owns=li_pieces())
                txl.assign(c0, c0 + wg3_num_k_blocks)
                jobs.advance()
                leave()
            txl.cuda.iket.range_end(softmax_token[0])

        roles = txl.specialize(chain_dispatch=True)
        q_output = roles.role("q_load_output", warps=range(0, 4), regs=104)
        kv_load = roles.role("kv_gather", warps=range(4, 8), regs=88)
        producer = roles.warpgroup("qk_control", warps=range(8, 12), regs=48)
        qk = roles.role("qk_issue", warps=[8], when=cta_idx == 0, group=producer)
        valid = roles.role("valid_mask", warps=[9], group=producer)
        pv = roles.role("pv_issue", warps=[10], when=cta_idx == 0, group=producer)
        idle = roles.role("idle", warps=[11], group=producer)
        scale_a = roles.role("softmax_a", warps=range(12, 16), regs=120)
        scale_b = roles.role("softmax_b", warps=range(16, 20), regs=120)
        with q_output:
            q_load_output()
        with kv_load:
            kv_gather()
        with producer:
            with qk:
                qk_issuer()
            with valid:
                clc_role(False)
            with pv:
                pv_issuer()
            with idle:
                clc_role(False)
        with scale_a:
            softmax(0)
        with scale_b:
            softmax(1)

        txl.cuda.cluster_sync()
        # Repair (records/mla_dsv4_multishape/plan.md): the cta_group::2 deallocation after both CTAs' Tensor Memory accesses.
        with txl.if_(warp_idx == 0), txl.then_():
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](
                txl.uint32(0), txl.uint32(512)
            )

    return mla_dsv4_sparse_prefill_pkt_pingpong.func.with_attr("global_symbol", KERNEL_NAME)
