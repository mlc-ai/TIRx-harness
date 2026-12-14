# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""KDA forward portfolio (original.py), decomposed into MK tasks and links.

The three kernel factories (the packed fused kernel, the split route's front end and chain) are the original's
bodies with their synchronization declared (records/kda_forward_portfolio_multishape/plan.md); the host side and the module-level helpers are the
original's, imported.
"""

import tirx_kernels.tirx_lite as txl
import tvm_tirx

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W

from tirx_kernels.kda.kda_forward_portfolio_multishape import (  # noqa: F401
    BAR_DONE2,
    BAR_EPI2,
    BAR_PREP,
    BAR_PREP2,
    BAR_RDO,
    BAR_ST,
    BAR_TMEM_N1,
    BAR_TMEM_N2,
    BT,
    BULK_G2S,
    BULK_WAIT,
    BULK_WAIT_READ,
    C,
    CACHE_EVICT_FIRST,
    CLAMP_F,
    COMMIT,
    C_AA0,
    C_GACC,
    C_GBF,
    C_OACC,
    C_SACC,
    C_SBF,
    C_VNBF,
    D,
    EPS,
    FENCE_AFTER,
    FENCE_ASYNC,
    FENCE_BEFORE,
    GATE_C,
    GSTAGES,
    IDESC_M64_N80,
    IDESC_N128_TB,
    IDESC_N32,
    IDESC_N32_TA,
    IDESC_N32_TB_NEG,
    ID_AQK64,
    ID_DL,
    ID_G64,
    ID_OX,
    ID_U,
    ID_VN,
    LD16x2,
    LD16x4,
    LD16x8,
    LD32x16,
    LD32x32,
    LD32x64,
    LDM_X1,
    LDM_X1T,
    LDM_X4,
    LDM_X4T,
    LOG2E,
    MAX_ITEMS,
    MMA,
    MMA_K16,
    MMA_K8,
    MMA_WS,
    NB,
    NB_INTRA,
    NB_PREP,
    NB_ROWS,
    NB_STATE,
    NPROD,
    NSLOT,
    NWARPS,
    N_COLS,
    PDONE_SLOTS,
    RCP_LN2,
    ROW_QZ0,
    ROW_QZ1,
    ROW_Y0,
    ROW_Z0,
    ROW_Z1,
    SIG_BATCH,
    SIG_C1,
    SLOW_WAIT_NS,
    ST32x16,
    ST32x32,
    ST32x64,
    STAGES1,
    STM_X1,
    STM_X4,
    STM_X4T,
    TC_LD16,
    TC_LD256_X4,
    TC_LD32,
    TC_ST16,
    TC_ST32,
    TMA2,
    TMA3,
    TMA_G2S,
    TMA_G2S_HINT,
    TMA_S2G,
    TMA_S2G3,
    TMEM1_COLS,
    TMEM2_COLS,
    TMEM_ALLOC,
    TMEM_DEALLOC,
    TMEM_RELINQ,
    TRY_WAIT_HINT,
    TM_A,
    TM_A_STRIDE,
    TM_O0,
    TM_S0,
    TM_SB0,
    TM_U0,
    STAGES2,
    TM_W1,
    TX2,
    VEC_F32,
    W1_LAG,
    WAIT_LD,
    WAIT_ST,
    W_INTRA,
    W_LD,
    W_MMC,
    W_MMI,
    W_PREP,
    W_RND,
    W_STATE,
    _bf16_hi,
    _bid,
    _bf16_lo,
    _chain,
    _f2,
    _pack_bf16x2,
    _rng,
    _rng_end,
    _taddr,
    _tmem_preamble,
)




def build_kernel(
    H,
    state_regs=112,
    wg_regs=40,
    intra_regs=104,
    prep_regs=112,
    intra_unroll=False,
    bf16_handoff=False,
    max_items=MAX_ITEMS,
    *,
    backend_config=None,
):
    """Persistent CTAs, each walking its host-built item list (see _host_item_table).

    Item lists up to MAX_ITEMS long are staged in SMEM; longer ones (long sequences on few
    (sequence, head) units) are read from global memory in place."""
    assert H % 8 == 0
    global_items = max_items > MAX_ITEMS

    def kda_fwd(
        q_map,
        k_map,
        v_map,
        g_map,
        beta_map,
        o_map,
        out,
        A_log,
        dt_bias,
        h0,
        final_state,
        hand,
        flags,
        items,
        item_counts,
        num_ctas,
        scale,
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(block=NWARPS * 32, grid=num_ctas),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        tid = txl.thread_id()

        smem = txl.smem_pool()
        tmem_addr = smem.alloc((1,), "uint32")
        item_tbl = smem.alloc((2 * min(max_items, MAX_ITEMS),), "uint32", align=16)
        item_meta = smem.alloc((4,), "uint32", align=16)
        adt_s = smem.alloc((128 + 4,), "float32", align=16)
        rsq = smem.alloc((2 * 4 * 64,), "float32", align=16)
        beta_s = smem.alloc((2 * 64 * 8,), "bfloat16", align=128)
        bsig = smem.alloc((3 * 64,), "float32", align=16)
        dvec = smem.alloc((3 * 128,), "float32", align=16)

        tot = smem.alloc((4 * 128,), "float32", align=16)

        def mbar(count, depth=1):
            b = txl.MBarrier(smem, depth)
            b.init(count)
            return b

        ring_full = mbar(1, 2)
        v_full = mbar(1)
        rfull = mbar(8, 2)

        aa_r = mbar(1, 2)
        akk_r = mbar(1, 2)
        aa_free = mbar(4, 2)
        T_ready = mbar(4, 2)
        dvec_ready = mbar(2, 3)
        dvec_free = mbar(4, 3)
        g_done = mbar(1)
        g_ready = mbar(4)
        u_done = mbar(1, 2)
        Aqk_ready = mbar(4)
        S_ready = mbar(4, 1)
        vnew_done = mbar(1, 2)
        kA_free = mbar(1, 2)
        oi_done = mbar(1)
        o_done = mbar(1)
        o_free = mbar(4)
        aqk_stage_free = mbar(1)

        pool = smem.pool
        TOFF = {}

        def tile_alloc(name, shape):
            view = smem.alloc(shape, "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
            nbytes = 2
            for d_ in shape:
                nbytes *= d_
            TOFF[name] = pool.offset - nbytes
            return view

        pool.move_base_to((pool.offset + 1023) // 1024 * 1024)
        # interleaved kq ring tile, rows [k 0-31 | q 0-31 | k 32-63 | q 32-63]: token t of x (k 0, q 1) is row (t // 32) * 64 + 32 * x + t % 32, so a rounds half reads its k- and q-targets as one N=64 operand
        kq_t = tile_alloc("kq", (2, 2 * BT, D))
        KQ_Q_OFF = (
            32 * 128
        )  # byte offset of a q row from the k row of the same token (32 rows of one 128-B slab)
        g_t = tile_alloc("g", (2, BT, D))
        STAGE_UNITS = BT * D * 2 // 16
        v_t = tile_alloc("v", (BT, D))
        pool.move_base_to((pool.offset + 1023) // 1024 * 1024)
        kA = tile_alloc("kA", (2, BT, D))
        q2t = tile_alloc("q2", (BT, D))
        k2t = tile_alloc("k2", (BT, D))
        Aqk_s = tile_alloc("Aqk", (64, 64))
        LTT = tile_alloc("LTT", (64, 64))
        TpT_t = tile_alloc("TpT", (64, 64))

        TpTlo_t = tile_alloc("TpTlo", (64, 64))
        o_st = tile_alloc("ost", (2, 32, 64))
        base0 = TOFF["kq"]
        for name in TOFF:
            TOFF[name] -= base0
        assert min(TOFF.values()) == 0

        launcher = mk.link()

        def tpt_rows(J, lo, hi, access=W):
            """Rows 16 J .. 16 J + 16, columns [lo, hi) of T'^T (hi and lo halves)."""
            return (access(TpT_t.buf[16 * J : 16 * J + 16, lo:hi]), access(TpTlo_t.buf[16 * J : 16 * J + 16, lo:hi]))

        # T'^T's blocks below the diagonal: zero, written once by intra warp 3; the rest, written per item.
        tpt_zero = tpt_rows(1, 0, 16) + tpt_rows(2, 0, 32) + tpt_rows(3, 0, 48)
        tpt_upper = sum((tpt_rows(J, 16 * J, 64) for J in range(4)), ())

        def as_commit(bar):
            """The barrier `commit` arrives on, as the TCGen05Bar the Mbarrier link's tcgen05 give expects (the same
            `tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64` on the same word)."""
            view = object.__new__(txl.TCGen05Bar)
            view.__dict__.update(vars(bar))
            return view

        def mlink(bar):
            # The source's `fwait`: a try_wait spin without a suspend hint.
            return mk.link(mk.contracts.Mbarrier, bar, wait_hint="none")

        l_ring_full, l_v_full, l_rfull = mlink(ring_full), mlink(v_full), mlink(rfull)
        l_aa_free, l_T_ready = mlink(aa_free), mlink(T_ready)
        l_dvec_ready, l_dvec_free = mlink(dvec_ready), mlink(dvec_free)
        l_g_ready, l_Aqk_ready, l_S_ready = mlink(g_ready), mlink(Aqk_ready), mlink(S_ready)
        l_o_free, l_stage_free = mlink(o_free), mlink(aqk_stage_free)
        # The barriers the MMA warps' commits arrive on.
        l_aa_r, l_akk_r, l_g_done, l_u_done = (mlink(as_commit(b)) for b in (aa_r, akk_r, g_done, u_done))
        l_vnew_done, l_kA_free, l_oi_done, l_o_done = (mlink(as_commit(b)) for b in (vnew_done, kA_free, oi_done, o_done))
        # bar.sync NB_PREP, 288: the eight prep warps and the norm warp hand the row-norm scratch back and forth.
        l_prep_bar = mk.link(mk.contracts.NamedBarrier, count=288, rendezvous=True)
        # The continuation flag of CTA cta + 1: one release-add by the head piece, one acquire by the continuation.
        l_hand = mk.link(mk.contracts.Counter, flags)
        # The output rows through a [T, H, D] view of the flat buffer.
        out_v = txl.decl_tensor((out.shape[0] // (H * D), H, D), "bfloat16", data=out.data)

        def keep_hi(keep, lo, hi):
            if isinstance(keep, bool):
                return hi if keep else lo
            return txl.if_then_else(keep, hi, lo)

        def tbl_r():
            """The item words this CTA's roles read (shared table, or global for long lists) and its item count."""
            words = (R(items[cta * (2 * max_items) : (cta + 1) * (2 * max_items)]) if global_items else R(item_tbl))
            return (words, R(item_meta[0:1]))

        def tc(col, width, access=W):
            """Tensor Memory columns [col, col + width) of all 128 lanes."""
            return access((tmem_addr, 0, 128, col, col + width))

        def tq(col, width, access=W):
            """This warp's lane quadrant of columns [col, col + width)."""
            q0 = (warp % 4) * 32
            return access((tmem_addr, q0, q0 + 32, col, col + width))

        def aa_half(b2, hh, access=W):
            """Half hh of the round accumulator AA[b2] (an M = 64 MMA at lane offset 16 hh: lanes 16 hh .. 16 hh + 16
            of each 32-lane quadrant)."""
            return tuple(access((tmem_addr, 32 * q + 16 * hh, 32 * q + 16 * hh + 16, C_AA0 + 64 * b2, C_AA0 + 64 * b2 + 64))
                         for q in range(4))

        def ring_slot(sc, access=W):
            return (access(kq_t[sc]), access(g_t[sc]), access(beta_s[sc * 512 : sc * 512 + 512]))

        def box(m, d0, d1, t0, t1, h0_, h1_):
            """A TMA box of a TensorMap parameter, in TMA coordinate order."""
            return mk.permission.tensor_map(txl.address_of(m), (d0, d1), (t0, t1), (h0_, h1_))

        def rsq_slot(sc, access=W):
            return access(rsq[sc * 256 : sc * 256 + 256])

        def bsig_slot(sb, access=W):
            return access(bsig[sb * 64 : sb * 64 + 64])


        with mk.task("pk_prologue", 0):
            # The item table and the TMEM mailbox, written here, read by every role after the CTA barriers.
            mk.take(launcher, 0, owns=(W(item_tbl), W(item_meta), W(tmem_addr), R(item_counts[cta : cta + 1]),
                                       R(items[cta * (2 * max_items) : (cta + 1) * (2 * max_items)])))
            # this CTA's host-built item table (see _host_item_table) -> SMEM by one warp; read only after the CTA barrier below
            with txl.if_(warp == 0), txl.then_():
                cnt = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(cnt, item_counts.ptr_to([cta]))
                if not global_items:
                    with txl.serial(2 * max_items // 32) as it_:
                        wi = it_ * 32 + lane
                        with txl.if_(wi < 2 * cnt), txl.then_():
                            wv = txl.local_scalar("uint32")
                            txl.ptx.ld.global_.u32(wv, items.ptr_to([cta * (2 * max_items) + wi]))
                            txl.ptx.st.shared.u32(item_tbl.ptr_to([wi]), wv)
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.u32(item_meta.ptr_to([0]), txl.cast(cnt, "uint32"))
                # the item table aliases nothing, but the ring tiles are filled by TMA (async proxy) right after
                txl.ptx.fence.proxy.async_.shared__cta()

            txl.ptx.fence.mbarrier_init.release.cluster()
            txl.cuda.cta_sync()

            with txl.if_(warp == 0), txl.then_():
                txl.ptx[TMEM_ALLOC](txl.address_of(tmem_addr[0]), txl.uint32(N_COLS))
                txl.cuda.warp_sync()
            txl.cuda.cta_sync()
            # The item table returns to the launch (every role reads it); the TMEM mailbox, read below, stays.
            mk.give(launcher, 0, owns=(W(item_tbl), W(item_meta)))

            def n_items_local():
                n_items = txl.local_scalar("int32")
                w = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(w, item_meta.ptr_to([0]))
                txl.assign(n_items, txl.cast(w, "int32"))
                return n_items

            def item_word(idx):
                w = txl.local_scalar("uint32")
                if global_items:
                    txl.ptx.ld.global_.u32(w, items.ptr_to([cta * (2 * max_items) + 2 * idx]))
                else:
                    txl.ptx.ld.shared.u32(w, item_tbl.ptr_to([2 * idx]))
                return w

            def item_word1(idx):
                w = txl.local_scalar("uint32")
                if global_items:
                    txl.ptx.ld.global_.u32(w, items.ptr_to([cta * (2 * max_items) + 2 * idx + 1]))
                else:
                    txl.ptx.ld.shared.u32(w, item_tbl.ptr_to([2 * idx + 1]))
                return w

            def item_tok0(w):
                lo = txl.bitwise_and(w, txl.uint32(0xFFFF))
                hi = txl.shift_left(
                    txl.bitwise_and(txl.shift_right(w, txl.uint32(23)), txl.uint32(0x1F)),
                    txl.uint32(16),
                )
                return txl.cast(txl.bitwise_or(lo, hi), "int32")

            def item_nvalid(w):
                return txl.cast(
                    txl.bitwise_and(txl.shift_right(w, txl.uint32(16)), txl.uint32(0x7F)), "int32"
                )

            def item_first(w):
                return txl.bitwise_and(w, txl.uint32(1 << 30)) != txl.uint32(0)

            def item_last(w):
                return txl.bitwise_and(w, txl.uint32(1 << 31)) != txl.uint32(0)

            def item_src_hand(w):
                """Continuation piece: its state comes from handoff slot `cta` after the producer's flag."""
                return txl.bitwise_and(w, txl.uint32(1 << 29)) != txl.uint32(0)

            def item_dst_hand(w):
                """Head piece: its state goes to handoff slot `cta + 1`, published with a release flag."""
                return txl.bitwise_and(w, txl.uint32(1 << 28)) != txl.uint32(0)

            def item_seq(w1):
                return txl.cast(txl.bitwise_and(w1, txl.uint32(0xFFFF)), "int32")

            def item_head(w1):
                return txl.cast(txl.shift_right(w1, txl.uint32(16)), "int32")

            tbase = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tbase, tmem_addr.ptr_to([0]))

            tbase = txl.uniform(tbase)

        def tmem(col, lane_off=0):
            # plain add: the allocation starts at lane 0 and the column sum stays below 2^16, so no address field overflows and constant offsets fold into the tcgen05 immediates
            if isinstance(col, int):
                return tbase + txl.uint32((lane_off << 16) + col)
            return tbase + txl.uint32(lane_off << 16) + txl.cast(col, "uint32")

        def aa_col(b2, extra=0):
            return C_AA0 + extra + 64 * b2

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def warrive(b, idx):
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                b.arrive(idx)

        def warp_give(link, id, at, owns):
            """`warrive` as a give: the warp joins, then its lane 0 arrives (the barrier counts one per warp)."""
            txl.cuda.warp_sync()
            with txl.if_(lane == 0), txl.then_():
                mk.give(link, id, at=at, owns=owns)

        def irange(name):
            token = txl.alloc_local((1,), "uint32")
            txl.assign(token[0], txl.cuda.iket.range_start(name))
            return token

        def iend(token):
            txl.cuda.iket.range_end(token[0])

        def mark(name):
            txl.cuda.iket.mark(name)

        def fwait(b, stage, parity, name=None):
            tok = irange(name) if name else None
            ready = txl.local_scalar("uint32", init=txl.uint32(0))
            # no suspend-time hint: a 2-instruction spin loop keeps the hot code small
            with txl.while_(ready == txl.uint32(0)):
                txl.ptx.mbarrier.try_wait.parity.shared.b64(
                    ready, b.ptr_to([stage]), txl.cast(parity, "uint32")
                )
            iend(tok)

        ZERO4 = (txl.uint32(0),) * 4

        def mma(d, aop, bop, idesc, acc):
            if not isinstance(acc, bool):
                acc = txl.local_scalar("uint32", init=txl.Select(acc, txl.uint32(1), txl.uint32(0)))
            txl.ptx[MMA](
                txl.cast(d, "uint32"), aop, bop, txl.uint32(idesc), *ZERO4, txl.ptx.pred(acc)
            )

        def mma_ws(d, aop, bop, idesc, acc, collector):
            txl.ptx[f"{MMA_WS}.collector::b{collector}::fill"](
                txl.cast(d, "uint32"), aop, bop, txl.uint32(idesc), txl.ptx.pred(acc), txl.uint64(0)
            )

        def mma_ws_lastuse(d, aop, bop, idesc, acc, collector):
            txl.ptx[f"{MMA_WS}.collector::b{collector}::lastuse"](
                txl.cast(d, "uint32"), aop, bop, txl.uint32(idesc), txl.ptx.pred(acc), txl.uint64(0)
            )

        def commit(ptr):
            txl.ptx[COMMIT](ptr)

        PARENT_ROWS = {
            "kq": 2 * BT,
            "g": BT,
            "v": BT,
            "kA": BT,
            "q2": BT,
            "k2": BT,
            "Aqk": 64,
            "LTT": 64,
            "TpT": 64,
            "TpTlo": 64,
        }
        LBO_UNITS = sorted({r * 8 for r in PARENT_ROWS.values()} | {0})

        def make_templates():
            t = {}
            for ldo in LBO_UNITS:
                d = txl.SmemDescriptor()
                d.init(kq_t[0].ptr_to(0, 0), ldo=ldo, sdo=64, swizzle=3)
                t[ldo] = d.desc
            return t

        def tile_desc(tmpl, name, cols, major, kp=0, stage_units=None):
            """Descriptor of tile `name` at K step `kp` (a Python int, or a loop variable for rolled K loops)."""
            lbo = PARENT_ROWS[name] * 8
            ldo = 0 if (major == "k" and cols <= 64) else lbo
            if major == "k":
                step = (kp % 4) * 2 + (kp // 4) * lbo
            else:
                step = kp * 128
            if isinstance(kp, int):
                off = (TOFF[name] >> 4) + step
                d = tmpl[ldo] + txl.uint64(off) if off else tmpl[ldo]
            else:
                d = tmpl[ldo] + txl.cast(step + (TOFF[name] >> 4), "uint64")
            if stage_units is not None:
                d = d + txl.cast(stage_units, "uint64")
            return d

        def bf16x2(lo, hi):
            r = txl.local_scalar("uint32")
            txl.ptx.cvt.rn.bf16x2.f32(r, hi, lo)
            return r

        def unpack(u):
            lo = txl.reinterpret(txl.shift_left(u, txl.uint32(16)), ty="float32")
            hi = txl.reinterpret(txl.bitwise_and(u, txl.uint32(0xFFFF0000)), ty="float32")
            return lo, hi

        def hmul2(a, b):
            r = txl.local_scalar("uint32")
            txl.ptx.mul.rn.bf16x2(r, a, b)
            return r

        def hfma2(a, b, c):
            r = txl.local_scalar("uint32")
            txl.ptx.fma.rn.bf16x2(r, a, b, c)
            return r

        def hrcp2(a):
            """Packed bf16 reciprocal from a bit seed and one fused Newton step.

            Positive normal inputs use the exponent/mantissa reflection seed
            0x7ef2 - bits.  The constant minimizes the exhaustive bf16 maximum
            relative error after r * (2 - a*r); the fused step keeps that
            bound below 0.0063 for the range used by the scaled gate factors.
            """
            r0 = txl.uint32(0x7EF27EF2) - a
            corr = hfma2(txl.bitwise_xor(a, txl.uint32(0x80008000)), r0, txl.uint32(0x40004000))
            return hmul2(r0, corr)

        def ex2(x):
            r = txl.local_scalar("float32")
            txl.ptx.ex2.approx.ftz.f32(r, x)
            return r

        sp = txl.specialize()
        r_state = sp.role("state", warps=W_STATE, regs=state_regs)
        wg1 = sp.warpgroup("wg1", warps=range(4, 8), regs=wg_regs)
        r_ld = sp.role("load", warps=[W_LD], group=wg1)
        r_mmi = sp.role("mma_i", warps=[W_MMI], group=wg1)
        r_mmc = sp.role("mma_c", warps=[W_MMC], group=wg1)
        r_rnd = sp.role("rounds", warps=[W_RND], group=wg1)
        r_intra = sp.role("intra", warps=W_INTRA, regs=intra_regs)
        r_prep = sp.role("prep", warps=W_PREP, regs=prep_regs)

        def load_body():
            with mk.task("pk_load_items", 0):
                mk.take(launcher, 0, owns=tbl_r())
                n_items = n_items_local()

            def issue_loads(cc, recycled=False):
                sc = cc % 2
                with mk.task("pk_load_ring", cc):
                    mk.take(launcher, cc, owns=tbl_r())
                    # The slot: from the launch for the first two items, then back from the rounds warp's half-1
                    # commit of item cc - 2 (prep's and the norm warp's accesses relayed to it), with the row-norm
                    # scratch of the same slot.
                    slot = (*ring_slot(sc), rsq_slot(sc))
                    if recycled:
                        mk.take(l_aa_r, cc - 2, at=(sc, ((cc - 2) // 2) % 2), owns=slot)
                        txl.ptx.fence.proxy.async_.shared__cta()
                    else:
                        mk.take(launcher, cc, owns=slot)
                    issue_loads_body(cc, sc, slot)

            def issue_loads_body(cc, sc, slot):
                with txl.if_(elected()), txl.then_():
                    tok0 = txl.local_scalar("int32", init=item_tok0(item_word(cc)))
                    h = txl.local_scalar("int32", init=item_head(item_word1(cc)))
                    mk.take(launcher, cc, owns=(R(box(k_map, 0, 64, tok0, tok0 + BT, 2 * h, 2 * h + 2)),
                                                R(box(q_map, 0, 64, tok0, tok0 + BT, 2 * h, 2 * h + 2)),
                                                R(box(g_map, 0, 64, tok0, tok0 + BT, 2 * h, 2 * h + 2)),
                                                R(mk.permission.tensor_map(txl.address_of(beta_map), ((h // 8) * 8, (h // 8) * 8 + 8),
                                                                           (tok0, tok0 + BT)))))
                    mb = txl.cuda.cvta_generic_to_shared(ring_full.ptr_to([sc]))
                    # k / q: 4 KB boxes (64 channels x 32 tokens x 1 channel slab) into the interleaved kq tile
                    for tx, tmap in ((0, k_map), (1, q_map)):
                        for hf_ in range(2):
                            for sl_ in range(2):
                                txl.ptx[TMA3](
                                    kq_t[sc].ptr_to(64 * hf_ + 32 * tx, 64 * sl_),
                                    txl.address_of(tmap),
                                    txl.int32(0),
                                    tok0 + 32 * hf_,
                                    txl.cast(2 * h + sl_, "int32"),
                                    mb,
                                    CACHE_EVICT_FIRST,
                                )
                    txl.ptx[TMA3](
                        g_t[sc].ptr_to(0, 0),
                        txl.address_of(g_map),
                        txl.int32(0),
                        tok0,
                        txl.cast(2 * h, "int32"),
                        mb,
                        CACHE_EVICT_FIRST,
                    )
                    txl.ptx[TMA2](
                        beta_s.ptr_to([sc * 512]),
                        txl.address_of(beta_map),
                        txl.cast((h // 8) * 8, "int32"),
                        tok0,
                        mb,
                        CACHE_EVICT_FIRST,
                    )
                    mk.give(l_ring_full, cc, at=(sc,), completion="target", tx=3 * BT * D * 2 + 1024, owns=slot)

            def load_v(c):
                with txl.if_(elected()), txl.then_():
                    tok0v = txl.local_scalar("int32", init=item_tok0(item_word(c)))
                    hv = txl.local_scalar("int32", init=item_head(item_word1(c)))
                    mk.take(launcher, c, owns=R(box(v_map, 0, 64, tok0v, tok0v + BT, 2 * hv, 2 * hv + 2)))
                    mbv = txl.cuda.cvta_generic_to_shared(v_full.ptr_to([0]))
                    txl.ptx[TMA3](
                        v_t.ptr_to(0, 0),
                        txl.address_of(v_map),
                        txl.int32(0),
                        tok0v,
                        txl.cast(2 * hv, "int32"),
                        mbv,
                        CACHE_EVICT_FIRST,
                    )
                    mk.give(l_v_full, c, at=(0,), completion="target", tx=BT * D * 2, owns=W(v_t))

            issue_loads(txl.int32(0))
            with txl.if_(n_items > 1), txl.then_():
                issue_loads(txl.int32(1))
            with txl.serial(n_items, unroll=False) as c:
                with txl.if_(tvm_tirx.tirx.all(c >= 1, c + 1 < n_items)), txl.then_():
                    issue_loads(c + 1, recycled=True)
                with mk.task("pk_load_v", c):
                    mk.take(launcher, c, owns=tbl_r())
                    with txl.if_(c >= 1):
                        with txl.then_():
                            mk.take(l_u_done, c - 1, at=((c + 1) % 2, ((c - 1) // 2) % 2), owns=W(v_t))
                        with txl.else_():
                            mk.take(launcher, c, owns=W(v_t))
                    load_v(c)

        def rounds_body(halves):
            """The assigned independent halves of the intra-chunk products.  Target half h (tokens 32h..32h+31) of the
            round accumulator lives at lane offset 16h of AA[b2]: D_h[m][n] = source_h[m] . target_h[n],
            columns 0-31 = Akk^T (target = k * 2^(gamma_t - r_h)), 32-63 = Aqk^T (target = q * scale * 2^(gamma_t - r_h)).
            Half 0 (r_0 = gamma_31 / 2): source = k * 2^(r_0 - gamma_m) in g_t[b2] rows 0-31 (rows 32-63 are the
            raw gate tile, finite and always masked).  Half 1 (r_1 = eps): source = kA (the delta operand
            k * 2^(eps - gamma_m)).  Targets: k_t[b2] row t = k-target of token t, q_t[b2] row t = q-target of
            token t (prep writes each row in place of the raw row it read); half h uses rows 32h..32h+31 of both
            tiles as two N=32 operands (columns 0-31 and 32-63 of the accumulator)."""
            def rounds_item(c, b2, su, tmpl):
                    sb = c % 3
                    aa = tc(aa_col(b2), 64)
                    with txl.if_(c >= 2):
                        with txl.then_():
                            mk.take(l_aa_free, c - 2, at=(b2, (c // 2 + 1) % 2), owns=aa)
                        with txl.else_():
                            mk.take(launcher, c, owns=aa)
                    mk.take(l_rfull, c, at=(b2, (c // 2) % 2),
                            owns=(*ring_slot(b2), rsq_slot(b2), R(kA[b2]), bsig_slot(sb)))
                    # Repair: the state warps' loads of AA[b2] are handed over by their thread arrivals; the MMAs
                    # that overwrite it follow tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.4).
                    txl.ptx[FENCE_AFTER]()
                    for hh_ in halves:
                        tok_round = irange(f"rd-half{hh_}")
                        mark("rd-issue")
                        a_name = "g" if hh_ == 0 else "kA"
                        # B operand: rows 64 hh_ .. 64 hh_ + 63 of the kq tile = [k-targets of half hh_ | q-targets] -> accumulator columns 0-31 = Akk^T, 32-63 = Aqk^T; the K loop is rolled (run-time descriptor offsets) to keep the hot code small
                        with txl.serial(8, unroll=False) as kp:
                            bd = tile_desc(tmpl, "kq", 128, "k", kp, 2 * su) + txl.uint64(512 * hh_)
                            mma(
                                tmem(aa_col(b2), 16 * hh_),
                                tile_desc(tmpl, a_name, 128, "k", kp, su),
                                bd,
                                ID_AQK64,
                                kp != 0,
                            )
                        if hh_ == 0:
                            mk.give(l_akk_r, c, at=(b2,), completion="tcgen05", owns=(*aa_half(b2, 0), bsig_slot(sb)))
                        else:
                            mk.give(l_aa_r, c, at=(b2,), completion="tcgen05",
                                    owns=(*aa_half(b2, 1), *ring_slot(b2), rsq_slot(b2), R(kA[b2])))
                        iend(tok_round)

            with mk.task("pk_rounds_items", 0):
                mk.take(launcher, 0, owns=tbl_r())
                n_items = n_items_local()
            with txl.if_(elected()), txl.then_():
                tmpl = make_templates()
                with txl.serial(n_items, unroll=False) as c:
                    b2 = c % 2
                    su = b2 * STAGE_UNITS
                    with mk.task("pk_rounds", c):
                        rounds_item(c, b2, su, tmpl)

        def mmc_body():
            """Recurrence MMAs: G^T = S^T k2^T; O = S^T q2^T; u^T = v^T T'^T; v_new^T = u^T - G_bf^T T'^T;
            S^T += v_new^T kA; O += v_new^T Aqk^T."""

            def mmc_item(c, b2, su, tmpl):
                    sb = c % 3
                    s_cols = (tc(C_SACC, 128), tc(C_SBF, 64))
                    g_cols = (tc(C_GACC, 64), tc(C_GBF, 32))
                    tpt_all = tpt_zero + tpt_upper
                    # Carried from item c - 1 through this warp's launch returns: G (its accumulator and the bf16
                    # copy the vnew MMAs read: TCGEN reads in flight travel with it) and the beta slot of item
                    # c - 1, which goes to prep(c + 1) on this item's oi_done (prep relays it to the norm warp).
                    bsig_prev = W(bsig[((c + 2) % 3) * 64 : ((c + 2) % 3) * 64 + keep_hi(c >= 1, 0, 64)])
                    vn_prev = tc(C_VNBF, keep_hi(c >= 1, 0, 32), R)
                    # With them, this warp's OX read share of v_new's bf16 copy of item c - 1.
                    mk.take(launcher, c, owns=(*g_cols, bsig_prev, vn_prev, tc(C_OACC, keep_hi(c == 0, 0, 64))))
                    mk.take(l_rfull, c, at=(b2, (c // 2) % 2), owns=(W(q2t), W(k2t), R(kA[b2])))
                    # With S, the read share of kA[(c - 1) % 2] this warp's delta MMA of item c - 1 held, which
                    # the state warps relay (kA_free, then S_ready) to this item's oi_done: prep(c + 1) waits it
                    # before rewriting kA (the commit tracks that MMA).
                    ka_prev = R(kA.buf[(c + 1) % 2, 0 : keep_hi(c >= 1, 0, BT)])
                    # And the delta MMA's read share of v_new's copy of item c - 1 (both go back with vnew_done).
                    mk.take(l_S_ready, c, at=(0, c % 2), owns=(*s_cols, ka_prev, ka_prev, vn_prev))
                    # Repair: S (its bf16 copy, the A operand) is handed over by the state warps' thread arrivals;
                    # the MMAs follow tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.4).
                    txl.ptx[FENCE_AFTER]()
                    mark("mm-issue-G")
                    # rolled K loops for the plain MMAs (G, O_I, delta, OX) keep the hot code small
                    with txl.serial(8, unroll=False) as kp:
                        mma(
                            tmem(C_GACC, 0),
                            txl.cast(tmem(C_SBF + 8 * kp, 0), "uint32"),
                            tile_desc(tmpl, "k2", 128, "k", kp),
                            ID_G64,
                            kp != 0,
                        )
                    mk.give(l_g_done, c, at=(0,), completion="tcgen05", owns=g_cols)
                    with txl.if_(c >= 1), txl.then_():
                        mk.take(l_o_free, c - 1, at=(0, (c + 1) % 2), owns=tc(C_OACC, 64))
                        # Repair: as for S_ready (the state warps' O loads before the O_I MMA overwrites O).
                        txl.ptx[FENCE_AFTER]()
                    mark("mm-issue-OI")
                    with txl.serial(8, unroll=False) as kp:
                        mma(
                            tmem(C_OACC, 0),
                            txl.cast(tmem(C_SBF + 8 * kp, 0), "uint32"),
                            tile_desc(tmpl, "q2", 128, "k", kp),
                            ID_G64,
                            kp != 0,
                        )
                    mk.give(l_oi_done, c, at=(0,), completion="tcgen05", owns=(W(q2t), W(k2t), ka_prev, ka_prev, bsig_prev))
                    mk.take(l_T_ready, c, at=(b2, (c // 2) % 2),
                            owns=(*tpt_all, tc(aa_col(b2), 64), bsig_slot(sb), R(kA[b2])))
                    mk.take(l_v_full, c, at=(0, c % 2), owns=W(v_t))
                    # Repair: AA is handed over by the intra warps' thread arrivals (their loads of it).
                    txl.ptx[FENCE_AFTER]()
                    mark("mm-issue-u")
                    for kp in range(4):
                        mma_ws(
                            tmem(aa_col(b2), 0),
                            tile_desc(tmpl, "v", 128, "mn", kp),
                            tile_desc(tmpl, "TpT", 64, "mn", kp),
                            ID_U,
                            kp != 0,
                            kp,
                        )
                    mk.give(l_u_done, c, at=(b2,), completion="tcgen05", owns=W(v_t))
                    mk.take(l_g_ready, c, at=(0, c % 2), owns=g_cols)
                    # Repair: as for S_ready (G's bf16 copy, the A operand).
                    txl.ptx[FENCE_AFTER]()
                    mark("mm-issue-vnew")
                    for kp in range(4):
                        mma_ws_lastuse(
                            tmem(aa_col(b2), 0),
                            txl.cast(tmem(C_GBF + 8 * kp, 0), "uint32"),
                            tile_desc(tmpl, "TpT", 64, "mn", kp),
                            ID_VN,
                            True,
                            kp,
                        )
                    for kp in range(4):
                        mma(
                            tmem(aa_col(b2), 0),
                            txl.cast(tmem(C_GBF + 8 * kp, 0), "uint32"),
                            tile_desc(tmpl, "TpTlo", 64, "mn", kp),
                            ID_VN,
                            True,
                        )
                    mk.give(l_vnew_done, c, at=(b2,), completion="tcgen05", owns=(tc(aa_col(b2), 64), *tpt_all, vn_prev, vn_prev))
                    # v_new's bf16 copy, two read shares: one back to the state warps with kA_free (their decay
                    # prefetches it), one with o_done.
                    vn = tc(C_VNBF, 32, R)
                    mk.take(l_aa_free, c, at=(b2, (c // 2) % 2), owns=(vn, vn))
                    # Repair: as for S_ready (v_new's bf16 copy, the A operand).
                    txl.ptx[FENCE_AFTER]()
                    mark("mm-issue-delta")
                    with txl.serial(4, unroll=False) as kp:
                        mma(
                            tmem(C_SACC, 0),
                            txl.cast(tmem(C_VNBF + 8 * kp, 0), "uint32"),
                            tile_desc(tmpl, "kA", 128, "mn", kp, su),
                            ID_DL,
                            True,
                        )
                    # Both read shares of kA[b2] (this warp's, the rounds warp's), relayed to prep(c + 2).
                    mk.give(l_kA_free, c, at=(b2,), completion="tcgen05", owns=(*s_cols, vn, R(kA[b2]), R(kA[b2])))
                    mk.take(l_Aqk_ready, c, at=(0, c % 2), owns=(W(Aqk_s), W(o_st)))
                    mark("mm-issue-OX")
                    with txl.serial(4, unroll=False) as kp:
                        mma(
                            tmem(C_OACC, 0),
                            txl.cast(tmem(C_VNBF + 8 * kp, 0), "uint32"),
                            tile_desc(tmpl, "Aqk", 64, "mn", kp),
                            ID_OX,
                            True,
                        )
                    mk.give(l_o_done, c, at=(0,), completion="tcgen05", owns=(tc(C_OACC, 64), W(Aqk_s), W(o_st)))
                    # Carried to item c + 1 (above): G, this item's beta-slot read share and the OX MMA's read share
                    # of v_new's copy (TCGEN reads in flight travel with Tensor Memory).
                    mk.give(launcher, c, owns=(*g_cols, bsig_slot(sb), vn))

            with mk.task("pk_mmc_items", 0):
                mk.take(launcher, 0, owns=tbl_r())
                n_items = n_items_local()
            with txl.if_(elected()), txl.then_():
                tmpl = make_templates()
                with txl.serial(n_items, unroll=False) as c:
                    b2 = c % 2
                    su = b2 * STAGE_UNITS
                    with mk.task("pk_mmc", c):
                        mmc_item(c, b2, su, tmpl)

        def state_body():
            v_idx = tid
            regs = txl.alloc_local((64,), "float32")
            packed = txl.alloc_local((16,), "uint32")

            def st_packed(col, base):
                for j in range(16):
                    txl.assign(packed[j], bf16x2(regs[base + 2 * j], regs[base + 2 * j + 1]))
                txl.ptx[ST32x16](tmem(col), *[packed[j] for j in range(16)])

            with mk.task("pk_state_items", 0):
                mk.take(launcher, 0, owns=tbl_r())
                n_items = n_items_local()

            s_cols = (tq(C_SACC, 128), tq(C_SBF, 64))
            staging = (W(Aqk_s), W(o_st))

            def load_state_from(buf, base, external=False, relay=()):
                """[v][k] fp32 block at element offset `base` (V-first, lane = v row) -> S_acc fp32 and S_bf bf16 in TMEM, then S_ready."""

                for half_ in range(2):
                    if external:
                        for u in range(8):
                            txl.ptx["ld.global.L1::no_allocate.L2::evict_first.v8.f32"](
                                *[regs[8 * u + j] for j in range(8)],
                                buf.ptr_to([base + 64 * half_ + 8 * u]),
                            )
                    else:
                        for u in range(16):
                            txl.ptx.ld.global_.v4.f32(
                                regs[4 * u],
                                regs[4 * u + 1],
                                regs[4 * u + 2],
                                regs[4 * u + 3],
                                buf.ptr_to([base + 64 * half_ + 4 * u]),
                            )
                    txl.ptx[ST32x64](tmem(C_SACC + 64 * half_), *[regs[j] for j in range(64)])
                    st_packed(C_SBF + 32 * half_, 0)
                    st_packed(C_SBF + 32 * half_ + 16, 32)
                txl.ptx.tcgen05.wait__st.sync.aligned()
                txl.ptx[FENCE_BEFORE]()
                warp_give(l_S_ready, idx_of_s(), (0,), s_cols + relay)

            def load_state(seq, h, relay=()):
                """initial_state[seq][h] -> TMEM."""
                base = txl.local_scalar("int32", init=(seq * H + h) * (D * D) + v_idx * D)
                mk.take(launcher, idx_of_s(), owns=R(h0[(seq * H + h) * (D * D) : (seq * H + h + 1) * (D * D)]))
                load_state_from(h0, base, external=True, relay=relay)

            def load_state_hand(relay=()):
                """Continuation piece: acquire the producer CTA's flag, then expand its bf16 handoff state.

                Warp 0 polls (all lanes read the same word); the other state warps wait at the role barrier, which
                orders their loads after the acquire.  The flag is reset here so every launch starts from zero."""
                with txl.if_(warp == 0), txl.then_():
                    tok_fl = irange("st-wait-hand")
                    # The Counter's acquire poll of flags[cta] (target 1) replaces the source's poll; its reset the
                    # source's plain store (records/kda_forward_portfolio_multishape/plan.md).
                    mk.take(l_hand, cta, at=(cta, 1), owns=R(hand[cta * (D * D) : (cta + 1) * (D * D)]))
                    iend(tok_fl)
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.init(l_hand, at=cta)
                txl.ptx.bar.sync(txl.uint32(NB_STATE), txl.uint32(128))
                base = txl.local_scalar("int32", init=cta * (D * D) + v_idx * D)
                if bf16_handoff:
                    for half_ in range(2):
                        for q_ in range(2):
                            qbase = 64 * half_ + 32 * q_
                            for u in range(4):
                                txl.ptx.ld.global_.v4.b32(
                                    packed[4 * u],
                                    packed[4 * u + 1],
                                    packed[4 * u + 2],
                                    packed[4 * u + 3],
                                    hand.ptr_to([base + qbase + 8 * u]),
                                )
                            for j in range(16):
                                lo, hi = unpack(packed[j])
                                txl.assign(regs[2 * j], lo)
                                txl.assign(regs[2 * j + 1], hi)
                            txl.ptx[ST32x32](tmem(C_SACC + qbase), *[regs[j] for j in range(32)])
                            txl.ptx[ST32x16](
                                tmem(C_SBF + qbase // 2), *[packed[j] for j in range(16)]
                            )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    txl.ptx[FENCE_BEFORE]()
                    warp_give(l_S_ready, idx_of_s(), (0,), s_cols + relay)
                else:
                    load_state_from(hand, base, relay=relay)

            def store_state_to(buf, fbase, external=False):
                """S_acc (after the piece's last decay) -> [v][k] fp32 block at element offset `fbase`, one v row per lane."""
                for half_ in range(2):
                    txl.ptx[LD32x64](*[regs[j] for j in range(64)], tmem(C_SACC + 64 * half_))
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    if external:
                        for u in range(8):
                            txl.ptx["st.global.L1::no_allocate.L2::evict_first.v8.f32"](
                                buf.ptr_to([fbase + 64 * half_ + 8 * u]),
                                *[regs[8 * u + j] for j in range(8)],
                            )
                    else:
                        for u in range(16):
                            txl.ptx.st.global_.v4.f32(
                                buf.ptr_to([fbase + 64 * half_ + 4 * u]),
                                regs[4 * u],
                                regs[4 * u + 1],
                                regs[4 * u + 2],
                                regs[4 * u + 3],
                            )

            def store_state(seq, h):
                """-> final_state[seq][h]."""
                fbase = txl.local_scalar("int32", init=(seq * H + h) * (D * D) + v_idx * D)
                mk.take(launcher, idx_of_s(),
                        owns=W(final_state[(seq * H + h) * (D * D) : (seq * H + h + 1) * (D * D)]))
                store_state_to(final_state, fbase, external=True)

            def store_state_hand():
                """Head piece: quantize once into a bf16 handoff slot, then publish it.

                Every thread fences its own stores, the role barrier collects them, and thread 0 releases the flag
                at gpu scope.  The authoritative final-state path remains fp32."""
                fbase = txl.local_scalar("int32", init=(cta + txl.int32(1)) * (D * D) + v_idx * D)
                slot = W(hand[(cta + 1) * (D * D) : (cta + 2) * (D * D)])
                mk.take(launcher, idx_of_s(), owns=slot)
                if bf16_handoff:
                    for half_ in range(2):
                        for q_ in range(2):
                            qbase = 64 * half_ + 32 * q_
                            txl.ptx[LD32x16](
                                *[packed[j] for j in range(16)], tmem(C_SBF + qbase // 2)
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            for u in range(4):
                                txl.ptx.st.global_.v4.b32(
                                    hand.ptr_to([fbase + qbase + 8 * u]),
                                    packed[4 * u],
                                    packed[4 * u + 1],
                                    packed[4 * u + 2],
                                    packed[4 * u + 3],
                                )
                else:
                    store_state_to(hand, fbase)
                txl.ptx.fence.acq_rel.gpu()
                txl.ptx.bar.sync(txl.uint32(NB_STATE), txl.uint32(128))
                with txl.if_(tid == 0), txl.then_():
                    txl.ptx.fence.acq_rel.gpu()
                    # The Counter's release-add of flags[cta + 1] (target 1) replaces the source's release store
                    # of 1 (records/kda_forward_portfolio_multishape/plan.md).
                    mk.give(l_hand, cta + 1, at=(cta + 1, 1), owns=slot)

            def epilogue(c1, tok0, nvalid, h):
                """Stage both token halves through SMEM; full chunks go out by TMA, tail chunks by predicated stores."""
                # O and the staging tiles (Aqk_s: its second half; o_st: its first, relayed with Aqk_s).
                mk.take(l_o_done, c1, at=(0, c1 % 2), owns=(tq(C_OACC, 64), *staging))
                tok_epi = irange("st-epilogue")
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx[FENCE_AFTER]()
                for half in range(2):
                    txl.ptx[LD16x8](
                        *[regs[32 * half + j] for j in range(32)], tmem(C_OACC, 16 * half)
                    )
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                txl.ptx[FENCE_BEFORE]()
                warp_give(l_o_free, c1, (0,), tq(C_OACC, 64))
                for g_ in range(2):
                    for half in range(2):
                        b = 32 * half
                        for m in range(4):
                            u = 4 * g_ + m
                            for hh in range(2):
                                txl.assign(
                                    packed[2 * m + hh],
                                    bf16x2(regs[b + 4 * u + 2 * hh], regs[b + 4 * u + 2 * hh + 1]),
                                )
                        for hh in range(2):
                            if g_ == 0:
                                dst = o_st[warp // 2].ptr_to(
                                    lane, 32 * (warp % 2) + 16 * half + 8 * hh
                                )
                            else:
                                dst = Aqk_s.ptr_to(
                                    32 * (warp // 2) + lane, 32 * (warp % 2) + 16 * half + 8 * hh
                                )
                            txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                                dst, packed[hh], packed[2 + hh], packed[4 + hh], packed[6 + hh]
                            )
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.sync(txl.uint32(NB_STATE), txl.uint32(128))
                with txl.if_(nvalid == BT):
                    with txl.then_():
                        with txl.if_(warp == 0), txl.then_():
                            with txl.if_(lane == 0), txl.then_():
                                # The output rows the bulk store writes until the launch ends stay with this task.
                                mk.take(launcher, c1, owns=W(box(o_map, 0, 64, tok0, tok0 + BT, 2 * h, 2 * h + 2)))
                                for g_ in range(2):
                                    src = o_st[0].ptr_to(0, 0) if g_ == 0 else Aqk_s.ptr_to(0, 0)
                                    txl.ptx[TMA_S2G3](
                                        txl.address_of(o_map),
                                        txl.int32(0),
                                        tok0 + 32 * g_,
                                        txl.cast(2 * h, "int32"),
                                        src,
                                        CACHE_EVICT_FIRST,
                                    )
                                txl.ptx.cp.async_.bulk.commit_group()
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                                mk.give(l_stage_free, c1, at=(0,), owns=staging)
                    with txl.else_():
                        j8 = tid % 8
                        trow = tid // 8
                        obase = txl.local_scalar("int32", init=(tok0 * H + h) * D + 8 * j8)
                        ov = txl.alloc_local((4,), "uint32")
                        mk.take(launcher, c1, owns=W(out_v[tok0 : tok0 + nvalid, h, :]))
                        for g_ in range(2):
                            with txl.serial(2, unroll=False) as p:
                                for th_ in range(2):
                                    t = trow + 16 * th_
                                    if g_ == 0:
                                        src = o_st[p].ptr_to(t, 8 * j8)
                                    else:
                                        src = Aqk_s.ptr_to(32 * p + t, 8 * j8)
                                    txl.ptx.ld.shared.v4.b32(ov[0], ov[1], ov[2], ov[3], src)
                                    txl.ptx.st.global_.v4.b32(
                                        out.ptr_to([obase + (32 * g_ + t) * (H * D) + 64 * p]),
                                        ov[0],
                                        ov[1],
                                        ov[2],
                                        ov[3],
                                        pred=(32 * g_ + t < nvalid),
                                    )
                        txl.ptx.bar.sync(txl.uint32(NB_STATE), txl.uint32(128))
                        with txl.if_(warp == 0), txl.then_():
                            with txl.if_(lane == 0), txl.then_():
                                mk.give(l_stage_free, c1, at=(0,), owns=staging)
                iend(tok_epi)

            def gconv(c):
                """G^T (fp32, GACC) -> bf16 GBF."""
                g_cols = (tq(C_GACC, 64), tq(C_GBF, 32))
                mk.take(l_g_done, c, at=(0, c % 2), owns=g_cols)
                tok_g = irange("st-gconv")
                txl.ptx[FENCE_AFTER]()
                txl.ptx[LD32x64](*[regs[j] for j in range(64)], tmem(C_GACC))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                st_packed(C_GBF, 0)
                st_packed(C_GBF + 16, 32)
                txl.ptx.tcgen05.wait__st.sync.aligned()
                txl.ptx[FENCE_BEFORE]()
                warp_give(l_g_ready, c, (0,), g_cols)
                iend(tok_g)

            def load_piece_state(idx, relay=()):
                """Item idx starts a piece: bring its state into TMEM (handoff slot or initial_state), arrive S_ready."""
                iwn = item_word(idx)
                iw1n = item_word1(idx)
                tok_ld = irange("st-load")
                saved, s_item[0] = s_item[0], idx  # the S_ready round: item idx
                with txl.if_(item_src_hand(iwn)):
                    with txl.then_():
                        load_state_hand(relay)
                    with txl.else_():
                        load_state(item_seq(iw1n), item_head(iw1n), relay)
                s_item[0] = saved
                iend(tok_ld)

            s_item = [None]

            def idx_of_s():
                return s_item[0]

            # a piece's first item has its state loaded at the end of the previous piece's last item, ahead of that item's epilogue; only item 0 is loaded here
            with txl.if_(n_items > 0), txl.then_():
                with mk.task("pk_state_load", 0):
                    s_item[0] = txl.int32(0)
                    mk.take(launcher, 0, owns=(*tbl_r(), *s_cols))
                    load_piece_state(txl.int32(0))
            with txl.serial(n_items, unroll=False) as c:
              s_item[0] = c
              with mk.task("pk_state", c):
                s = c % 2
                # The item's words; v_new's bf16 copy (item 0: from the launch).
                mk.take(launcher, c, owns=(*tbl_r(), tq(C_VNBF, keep_hi(c == 0, 0, 32))))
                iw = item_word(c)
                iw1 = item_word1(c)
                hcur = txl.local_scalar("int32", init=item_head(iw1))
                with txl.if_(item_last(iw)), txl.then_():
                    with txl.if_(c + 1 < n_items), txl.then_():
                        # the next piece's initial state (64 KB, contiguous) into L2 while this item runs
                        iwn = item_word(c + 1)
                        with txl.if_(txl.Not(item_src_hand(iwn))), txl.then_():
                            with txl.if_(tid == 0), txl.then_():
                                iw1n = item_word1(c + 1)
                                pf_base = txl.local_scalar(
                                    "int32", init=(item_seq(iw1n) * H + item_head(iw1n)) * (D * D)
                                )
                                mk.take(launcher, c, owns=R(h0[pf_base : pf_base + D * D]))
                                txl.ptx["cp.async.bulk.prefetch.L2.global"](
                                    h0.ptr_to([pf_base]), txl.uint32(D * D * 4)
                                )
                gconv(c)
                aa_q = tq(aa_col(s), 64)
                # From item 1 on, v_new's bf16 copy comes back with vnew_done: the MMA warp's commit follows both
                # of its reads of item c - 1 (the delta MMA's share through kA_free and S_ready, the OX MMA's).
                mk.take(l_vnew_done, c, at=(s, (c // 2) % 2), owns=(aa_q, tq(C_VNBF, keep_hi(c >= 1, 0, 32))))
                tok_vn = irange("st-vnconv")
                txl.ptx[FENCE_AFTER]()
                txl.ptx[LD32x64](*[regs[j] for j in range(64)], tmem(aa_col(s)))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                st_packed(C_VNBF, 0)
                st_packed(C_VNBF + 16, 32)
                txl.ptx.tcgen05.wait__st.sync.aligned()
                txl.ptx[FENCE_BEFORE]()
                # AA[s] back to the rounds warp (item c + 2); v_new's bf16 copy to the MMA warp (which takes two
                # read shares: one for its delta MMA, back with kA_free, one for OX).
                vn = tq(C_VNBF, 32, R)
                warp_give(l_aa_free, c, (s,), (aa_q, tq(C_VNBF, 32)))
                iend(tok_vn)

                # S, a read share of v_new's copy (the decay's prefetch reads it) and the delta MMA's read share of
                # kA[s] (relayed to the next item's S_ready).
                mk.take(l_kA_free, c, at=(s, (c // 2) % 2), owns=(*s_cols, vn, R(kA[s]), R(kA[s])))
                txl.ptx[FENCE_AFTER]()
                mk.take(l_dvec_ready, c, at=(c % 3, (c // 3) % 2), owns=R(dvec[(c % 3) * 128 : (c % 3) * 128 + 128]))
                tok_dec = irange("st-decay")

                # decay: the four 32-column quarters as a 2-iteration loop with an unconditional prefetch of the next two, to keep the hot code small
                def ld_q(col, b):
                    txl.ptx[LD32x32](*[regs[b + j] for j in range(32)], tmem(col))

                def proc_q(qi, b):
                    dv4 = txl.alloc_local((4,), "float32")
                    for j in range(0, 32, 4):
                        txl.ptx.ld.shared.v4.f32(
                            dv4[0],
                            dv4[1],
                            dv4[2],
                            dv4[3],
                            dvec.ptr_to([(c % 3) * 128 + 32 * qi + j]),
                        )
                        for m in range(0, 4, 2):
                            pair = txl.local_scalar("uint64")
                            txl.ptx.mov.b64(pair, regs[b + j + m], regs[b + j + m + 1])
                            txl.ptx.mul.rn.ftz.f32x2(
                                pair, pair, txl.cuda.make_float2(dv4[m], dv4[m + 1])
                            )
                            txl.ptx.mov.b64(regs[b + j + m], regs[b + j + m + 1], pair)
                    for j in range(16):
                        txl.assign(packed[j], bf16x2(regs[b + 2 * j], regs[b + 2 * j + 1]))
                    txl.ptx[ST32x16](tmem(C_SBF + 16 * qi), *[packed[j] for j in range(16)])
                    txl.ptx[ST32x32](tmem(C_SACC + 32 * qi), *[regs[b + j] for j in range(32)])

                ld_q(C_SACC, 0)
                ld_q(C_SACC + 32, 32)
                with txl.serial(2, unroll=False) as kq_:
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    proc_q(2 * kq_, 0)
                    # the last iteration's prefetch reads the complete, read-only bf16 v_new columns instead, so no in-flight store is re-read
                    ld_q(txl.Select(kq_ == 0, C_SACC + 64, C_VNBF), 0)
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    proc_q(2 * kq_ + 1, 32)
                    ld_q(txl.Select(kq_ == 0, C_SACC + 96, C_VNBF), 32)
                warp_give(l_dvec_free, c, (c % 3,), R(dvec[(c % 3) * 128 : (c % 3) * 128 + 128]))
                txl.ptx.tcgen05.wait__st.sync.aligned()
                txl.ptx[FENCE_BEFORE]()
                with txl.if_(item_last(iw)):
                    with txl.then_():
                        tok_st = irange("st-store")
                        with txl.if_(item_dst_hand(iw)):
                            with txl.then_():
                                store_state_hand()
                            with txl.else_():
                                store_state(item_seq(iw1), hcur)
                        iend(tok_st)
                        with txl.if_(c + 1 < n_items), txl.then_():
                            load_piece_state(c + 1, relay=(R(kA[s]), R(kA[s]), vn))
                    with txl.else_():
                        warp_give(l_S_ready, c + 1, (0,), s_cols + (R(kA[s]), R(kA[s]), vn))
                iend(tok_dec)
                epilogue(c, item_tok0(iw), item_nvalid(iw), hcur)

        def intra_body():
            """L = strict-lower(Akk) beta -> T = (I+L)^-1 -> T' = T diag(beta); Aqk_s."""
            q = warp - W_INTRA[0]
            r16 = lane // 4
            c4 = lane % 4
            aqk = txl.alloc_local((32,), "float32")
            acc = txl.alloc_local((8,), "float32")
            a_frag = txl.alloc_local((4,), "uint32")
            b_frag = txl.alloc_local((4,), "uint32")
            aM = txl.alloc_local((4,), "uint32")
            bM = txl.alloc_local((4,), "uint32")
            aP = txl.alloc_local((4,), "uint32")
            bP4 = txl.alloc_local((4,), "uint32")
            bP8 = txl.alloc_local((4,), "uint32")
            tA = [txl.alloc_local((4,), "uint32") for _ in range(3)]
            bL = [txl.alloc_local((4,), "uint32") for _ in range(3)]

            def round_coords(L, reg):
                rep, rem = divmod(reg, 4)
                hh, cc = divmod(rem, 2)
                i = 8 * rep + 2 * c4 + cc
                j = q * 16 + r16 + 8 * hh
                return j, i, L == 0, rep // 2

            def isync():
                txl.ptx.bar.sync(txl.uint32(NB_INTRA), txl.uint32(128))

            def frag_addr(tile, rb, cb):
                return tile.ptr_to(rb + lane % 16, cb + (lane // 16) * 8)

            def ld_b(B, br, bc, dst):
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                    dst[0], dst[1], dst[2], dst[3], frag_addr(B, br, bc)
                )

            def st_frag(tile, rb, cb, src):
                txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                    frag_addr(tile, rb, cb), src[0], src[1], src[2], src[3]
                )

            def movm(dst, src):
                for z in range(4):
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(dst[z], src[z])

            def mma_frag(a, b, clear):
                if clear:
                    for z in range(8):
                        txl.assign(acc[z], txl.float32(0.0))
                for nh in range(2):
                    z = 4 * nh
                    txl.ptx.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(
                        acc[z],
                        acc[z + 1],
                        acc[z + 2],
                        acc[z + 3],
                        a[0],
                        a[1],
                        a[2],
                        a[3],
                        b[2 * nh],
                        b[2 * nh + 1],
                        acc[z],
                        acc[z + 1],
                        acc[z + 2],
                        acc[z + 3],
                    )

            def pack_acc(dst, neg=False, rs=None):
                for z in range(4):
                    v0, v1 = acc[2 * z], acc[2 * z + 1]
                    if rs is not None:
                        v0, v1 = v0 * rs[z % 2], v1 * rs[z % 2]
                    p = bf16x2(v0, v1)
                    txl.assign(dst[z], txl.bitwise_xor(p, txl.uint32(0x80008000)) if neg else p)

            def identity_minus_acc():
                """acc <- I - acc (one FADD per element; identical to negating and adding the identity)."""
                for nh in range(2):
                    z = 4 * nh
                    txl.assign(
                        acc[z],
                        txl.Select(r16 == 8 * nh + 2 * c4, txl.float32(1.0), txl.float32(0.0))
                        - acc[z],
                    )
                    txl.assign(
                        acc[z + 1],
                        txl.Select(r16 == 8 * nh + 2 * c4 + 1, txl.float32(1.0), txl.float32(0.0))
                        - acc[z + 1],
                    )
                    txl.assign(
                        acc[z + 2],
                        txl.Select(r16 + 8 == 8 * nh + 2 * c4, txl.float32(1.0), txl.float32(0.0))
                        - acc[z + 2],
                    )
                    txl.assign(
                        acc[z + 3],
                        txl.Select(
                            r16 + 8 == 8 * nh + 2 * c4 + 1, txl.float32(1.0), txl.float32(0.0)
                        )
                        - acc[z + 3],
                    )

            def add_identity():
                for nh in range(2):
                    z = 4 * nh
                    txl.assign(
                        acc[z],
                        acc[z]
                        + txl.Select(r16 == 8 * nh + 2 * c4, txl.float32(1.0), txl.float32(0.0)),
                    )
                    txl.assign(
                        acc[z + 1],
                        acc[z + 1]
                        + txl.Select(
                            r16 == 8 * nh + 2 * c4 + 1, txl.float32(1.0), txl.float32(0.0)
                        ),
                    )
                    txl.assign(
                        acc[z + 2],
                        acc[z + 2]
                        + txl.Select(
                            r16 + 8 == 8 * nh + 2 * c4, txl.float32(1.0), txl.float32(0.0)
                        ),
                    )
                    txl.assign(
                        acc[z + 3],
                        acc[z + 3]
                        + txl.Select(
                            r16 + 8 == 8 * nh + 2 * c4 + 1, txl.float32(1.0), txl.float32(0.0)
                        ),
                    )

            def beta_rows(sb, J, neg=True):
                b0 = txl.local_scalar("float32")
                b1 = txl.local_scalar("float32")
                txl.ptx.ld.shared.f32(b0, bsig.ptr_to([sb * 64 + 16 * J + r16]))
                txl.ptx.ld.shared.f32(b1, bsig.ptr_to([sb * 64 + 16 * J + r16 + 8]))
                if not neg:
                    return (b0, b1)
                return (txl.float32(0.0) - b0, txl.float32(0.0) - b1)

            LT = LTT
            TT = LTT
            TpT = TpT_t
            TpTlo = TpTlo_t
            a_lo = txl.alloc_local((4,), "uint32")

            def pack_acc_rs_hilo(dst_hi, dst_lo, rs):
                """Row-scaled C fragment -> bf16 hi/lo A fragments (T'^T = beta_j T^T); hi + lo carries ~16 mantissa bits because the block chains sum columns of T that cancel to ~(1-beta)^15."""
                for z in range(4):
                    v0 = txl.local_scalar("float32", init=acc[2 * z] * rs[z % 2])
                    v1 = txl.local_scalar("float32", init=acc[2 * z + 1] * rs[z % 2])
                    hi = bf16x2(v0, v1)
                    h0, h1 = unpack(hi)
                    txl.assign(dst_hi[z], hi)
                    txl.assign(dst_lo[z], bf16x2(v0 - h0, v1 - h1))

            staging = (W(Aqk_s), W(o_st))

            def aa_quads(b2, hh, quads):
                return tuple(W((tmem_addr, 32 * qq + 16 * hh, 32 * qq + 16 * hh + 16, aa_col(b2), aa_col(b2) + 64))
                             for qq in quads)

            # Each lane of warp 3 returns the 16-byte rows of the zero blocks it wrote (no warp join follows the
            # stores) and takes them back for item 0, which hands them on with the rest of T'^T.
            zero_mine = tuple(
                W(t.buf[16 * UJ + lane // 2 : 16 * UJ + lane // 2 + 1, 16 * UI + 8 * (lane % 2) : 16 * UI + 8 * (lane % 2) + 8])
                for UJ, UI in ((1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2)) for t in (TpT, TpTlo))
            with txl.if_(q == 3), txl.then_():
              with mk.task("pk_intra_zero", 0):
                mk.take(launcher, 0, owns=tpt_zero)
                z = txl.uint32(0)
                for m in range(6):
                    n = m * 32 + lane
                    rr, hf = (n % 32) // 2, n % 2
                    UJ = [1, 2, 3, 2, 3, 3][m]
                    UI = [0, 0, 0, 1, 1, 2][m]
                    txl.ptx.st.shared.v4.u32(TpT.ptr_to(16 * UJ + rr, 16 * UI + 8 * hf), z, z, z, z)
                    txl.ptx.st.shared.v4.u32(
                        TpTlo.ptr_to(16 * UJ + rr, 16 * UI + 8 * hf), z, z, z, z
                    )
                mk.give(launcher, 0, owns=zero_mine)
            txl.ptx.fence.proxy.async_.shared__cta()
            with mk.task("pk_intra_items", 0):
                mk.take(launcher, 0, owns=tbl_r())
                n_items = n_items_local()
            with txl.serial(n_items, unroll=False) as c:
              with mk.task("pk_intra", c):
                s = c % 2
                sb = c % 3
                mk.take(launcher, c, owns=W(LTT))

                mk.take(l_akk_r, c, at=(s, (c // 2) % 2), owns=(*aa_half(s, 0), bsig_slot(sb)))
                with txl.if_(q >= 2), txl.then_():
                    # Warps 2 and 3 read their diagonal blocks from AA's second half (their quadrants) at once.
                    mk.take(l_aa_r, c, at=(s, (c // 2) % 2), owns=aa_quads(s, 1, (2, 3)))
                tok_in = irange("in-transform")
                txl.ptx[FENCE_AFTER]()
                bcol = txl.alloc_local((16,), "float32")
                for I in range(4):
                    for r2 in range(2):
                        txl.ptx.ld.shared.v2.f32(
                            bcol[I * 4 + r2 * 2],
                            bcol[I * 4 + r2 * 2 + 1],
                            bsig.ptr_to([sb * 64 + 16 * I + 8 * r2 + 2 * c4]),
                        )
                dblk = txl.alloc_local((8,), "float32")

                txl.ptx[LD16x2](
                    *[dblk[j] for j in range(8)],
                    tbase
                    + txl.shift_left(txl.cast(16 * (q // 2), "uint32"), txl.uint32(16))
                    + txl.cast(aa_col(s, 0) + 16 * (q % 2), "uint32"),
                )
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                bdiag = txl.alloc_local((4,), "float32")
                for rep_ in range(2):
                    txl.ptx.ld.shared.v2.f32(
                        bdiag[2 * rep_],
                        bdiag[2 * rep_ + 1],
                        bsig.ptr_to([sb * 64 + 16 * q + 8 * rep_ + 2 * c4]),
                    )

                for reg in range(0, 8, 2):
                    rep_, rem = divmod(reg, 4)
                    hh = rem // 2
                    j = q * 16 + r16 + 8 * hh
                    i = 16 * q + 8 * rep_ + 2 * c4
                    lv = []
                    for cc in range(2):
                        lv.append(
                            txl.local_scalar(
                                "float32",
                                init=txl.Select(
                                    i + cc > j,
                                    dblk[reg + cc] * bdiag[2 * rep_ + cc],
                                    txl.float32(0.0),
                                ),
                            )
                        )
                    hpack = bf16x2(lv[0], lv[1])
                    txl.assign(aM[reg // 2], hpack)
                movm(bM, aM)

                aqk_pk = txl.alloc_local((16,), "uint32")
                ltw = txl.alloc_local((16,), "uint32")
                npk = 0
                # With the rounds warp's read share of kA[s] (relayed to the MMA warp on T_ready).
                mk.take(l_aa_r, c, at=(s, (c // 2) % 2), owns=(*aa_quads(s, 1, (0, 1)), R(kA[s])))
                txl.ptx[FENCE_AFTER]()
                for L in (1, 0):
                    for hh_ in range(2):
                        txl.ptx[LD16x4](
                            *[aqk[16 * hh_ + j] for j in range(16)],
                            tmem(aa_col(s, 32 * (1 - L)), 16 * hh_),
                        )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    # packed word reg // 2 = 2 rep + hh holds rows q 16 + r16 + 8 hh, columns 8 rep + 2 c4 .. +1 (mma C order): stored as stmatrix.x4 16x16 blocks at frag_addr(tile, 16 q, 16 n); L^T blocks on or below the diagonal (n <= q) are skipped
                    for reg in range(0, 32, 2):
                        j, i, is_aqk, I = round_coords(L, reg)
                        rep_ = reg // 4
                        if is_aqk:
                            av = [
                                txl.local_scalar(
                                    "float32",
                                    init=txl.Select(i + cc >= j, aqk[reg + cc], txl.float32(0.0)),
                                )
                                for cc in range(2)
                            ]
                            txl.assign(aqk_pk[npk], bf16x2(av[0], av[1]))
                            npk += 1
                            continue
                        lv = []
                        for cc in range(2):
                            bidx = I * 4 + (rep_ % 2) * 2 + cc
                            lv.append(txl.local_scalar("float32", init=aqk[reg + cc] * bcol[bidx]))
                        txl.assign(ltw[reg // 2], bf16x2(lv[0], lv[1]))
                    if L == 1:
                        for n_ in range(1, 4):
                            with txl.if_(q < n_), txl.then_():
                                txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                                    frag_addr(LT, 16 * q, 16 * n_),
                                    ltw[4 * n_],
                                    ltw[4 * n_ + 1],
                                    ltw[4 * n_ + 2],
                                    ltw[4 * n_ + 3],
                                )

                mma_frag(aM, bM, True)
                pack_acc(aP)
                movm(b_frag, aP)
                mma_frag(aP, b_frag, True)
                pack_acc(a_frag)
                movm(bP4, a_frag)
                mma_frag(a_frag, bP4, True)
                pack_acc(a_frag)
                movm(bP8, a_frag)
                for z in range(4):
                    lo, hi = unpack(aP[z])
                    txl.assign(acc[2 * z], lo)
                    txl.assign(acc[2 * z + 1], hi)
                add_identity()
                pack_acc(a_frag)
                mma_frag(a_frag, bP4, False)
                pack_acc(a_frag)
                mma_frag(a_frag, bP8, False)
                pack_acc(a_frag)
                movm(b_frag, a_frag)
                # T = Q - M Q as one accumulate onto Q with the B fragment negated (sign flips are exact)
                for z in range(4):
                    txl.assign(b_frag[z], txl.bitwise_xor(b_frag[z], txl.uint32(0x80008000)))
                mma_frag(aM, b_frag, False)
                pack_acc(tA[0])

                movm(b_frag, tA[0])
                mma_frag(aM, b_frag, True)
                for z in range(4):
                    th0, th1 = unpack(tA[0][z])
                    txl.assign(acc[2 * z], acc[2 * z] + th0)
                    txl.assign(acc[2 * z + 1], acc[2 * z + 1] + th1)
                identity_minus_acc()
                pack_acc(aP)
                movm(bP4, aP)
                mma_frag(tA[0], bP4, True)
                for z in range(4):
                    th0, th1 = unpack(tA[0][z])
                    txl.assign(acc[2 * z], acc[2 * z] + th0)
                    txl.assign(acc[2 * z + 1], acc[2 * z + 1] + th1)
                pack_acc(tA[0])
                with txl.if_(c >= 1):
                    with txl.then_():
                        mk.take(l_vnew_done, c - 1, at=((c + 1) % 2, ((c - 1) // 2) % 2), owns=tpt_zero + tpt_upper)
                        txl.ptx.fence.proxy.async_.shared__cta()
                    with txl.else_():
                        mk.take(launcher, c, owns=tpt_upper)
                        with txl.if_(q == 3), txl.then_():
                            mk.take(launcher, c, owns=zero_mine)
                st_frag(TT, 16 * q, 16 * q, tA[0])
                # acc holds +T here (the negation and beta_rows' sign cancel): scale by +beta
                rs = beta_rows(sb, q, neg=False)
                pack_acc_rs_hilo(a_frag, a_lo, rs)
                st_frag(TpT, 16 * q, 16 * q, a_frag)
                st_frag(TpTlo, 16 * q, 16 * q, a_lo)
                isync()

                # beta is constant across the off-diagonal block-column solve: reuse the diagonal's row scales at every chain step
                chain_rs = (txl.float32(0.0) - rs[0], txl.float32(0.0) - rs[1])

                if intra_unroll:

                    def chain(I, J, terms):
                        for n, Kk in enumerate(terms):
                            ld_b(LT, 16 * Kk, 16 * I, bL[n])
                        ld_b(TT, 16 * I, 16 * I, b_frag)
                        for n, Kk in enumerate(terms):
                            mma_frag(tA[Kk - J], bL[n], n == 0)
                        pack_acc(a_frag)
                        mma_frag(a_frag, b_frag, True)
                        if I - J < 3:
                            pack_acc(tA[I - J], neg=True)
                        rs = beta_rows(sb, J)
                        pack_acc_rs_hilo(a_frag, a_lo, rs)
                        st_frag(TpT, 16 * J, 16 * I, a_frag)
                        st_frag(TpTlo, 16 * J, 16 * I, a_lo)

                    with txl.if_(q == 0), txl.then_():
                        chain(1, 0, [0])
                        chain(2, 0, [0, 1])
                        chain(3, 0, [0, 1, 2])
                    with txl.if_(q == 1), txl.then_():
                        chain(2, 1, [1])
                        chain(3, 1, [1, 2])
                    with txl.if_(q == 2), txl.then_():
                        chain(3, 2, [2])
                else:
                    # software-pipelined chain: step s+1's ldmatrix operands are fetched during step s; unconsumed fetches are clamped to an already written block
                    bL2 = [txl.alloc_local((4,), "uint32") for _ in range(3)]
                    b_frag2 = txl.alloc_local((4,), "uint32")

                    def ld_ops(I_rt, dbL, db):
                        # unconsumed operands are clamped onto the diagonal block of the same column (always written)
                        I_c = txl.min(I_rt, 3)
                        for n in range(3):
                            ld_b(LT, 16 * txl.min(q + n, I_c), 16 * I_c, dbL[n])
                        ld_b(TT, 16 * I_c, 16 * I_c, db)

                    with txl.if_(q < 3), txl.then_():
                        ld_ops(q + 1, bL, b_frag)
                    with txl.serial(3 - q, unroll=False) as step:
                        I_rt = q + 1 + step
                        mma_frag(tA[0], bL[0], True)
                        for n in range(1, 3):
                            with txl.if_(n <= step), txl.then_():
                                mma_frag(tA[n], bL[n], False)
                        pack_acc(a_frag)
                        mma_frag(a_frag, b_frag, True)
                        ld_ops(I_rt + 1, bL2, b_frag2)
                        with txl.if_(step == 0), txl.then_():
                            pack_acc(tA[1], neg=True)
                        with txl.if_(step == 1), txl.then_():
                            pack_acc(tA[2], neg=True)
                        pack_acc_rs_hilo(a_frag, a_lo, chain_rs)
                        st_frag(TpT, 16 * q, 16 * I_rt, a_frag)
                        st_frag(TpTlo, 16 * q, 16 * I_rt, a_lo)
                        for n in range(3):
                            for z in range(4):
                                txl.assign(bL[n][z], bL2[n][z])
                        for z in range(4):
                            txl.assign(b_frag[z], b_frag2[z])

                isync()
                mk.give(launcher, c, owns=W(LTT))
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx[FENCE_BEFORE]()
                warp_give(l_T_ready, c, (s,), (*tpt_zero, *tpt_upper, tc(aa_col(s), 64), bsig_slot(sb), R(kA[s])))
                iend(tok_in)

                with txl.if_(c >= 1):
                    with txl.then_():
                        mk.take(l_o_done, c - 1, at=(0, (c + 1) % 2), owns=())
                        mk.take(l_stage_free, c - 1, at=(0, (c + 1) % 2), owns=staging)
                        txl.ptx.fence.proxy.async_.shared__cta()
                    with txl.else_():
                        mk.take(launcher, c, owns=staging)
                for n_ in range(4):
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.shared.b16(
                        frag_addr(Aqk_s, 16 * q, 16 * n_),
                        aqk_pk[4 * n_],
                        aqk_pk[4 * n_ + 1],
                        aqk_pk[4 * n_ + 2],
                        aqk_pk[4 * n_ + 3],
                    )
                txl.ptx.fence.proxy.async_.shared__cta()
                warp_give(l_Aqk_ready, c, (0,), staging)

        def norm_body():
            """Use the otherwise idle MMA-I warp for row norms and beta."""
            with mk.task("pk_norm_items", 0):
                mk.take(launcher, 0, owns=tbl_r())
                n_items = n_items_local()
            with txl.serial(n_items, unroll=False) as c:
              with mk.task("pk_norm", c):
                mk.take(launcher, c, owns=tbl_r())
                iw = item_word(c)
                iw1 = item_word1(c)
                hcur = item_head(iw1)
                nvalid = item_nvalid(iw)
                s = c % 2
                # The row-norm scratch, the beta slot and the sigmoid slot, from prep at its first barrier of the
                # item and back to it at the second (the head-constant barrier hands over nothing).
                scratch = (rsq_slot(s), W(beta_s[s * 512 : s * 512 + 512]), bsig_slot(c % 3))
                # The three prep barriers of the item each end one occurrence and open the next (a give and its
                # take belong to different Tile occurrences).
                with txl.if_(item_first(iw)), txl.then_():
                    mk.give(l_prep_bar, 3 * c, at=(NB_PREP,), owns=())
              with mk.task("pk_norm_head", c):
                with txl.if_(item_first(iw)), txl.then_():
                    mk.take(l_prep_bar, 3 * c, at=(NB_PREP,), owns=())
                mk.give(l_prep_bar, 3 * c + 1, at=(NB_PREP,), owns=())
              with mk.task("pk_norm_work", c):
                mk.take(l_prep_bar, 3 * c + 1, at=(NB_PREP,), owns=scratch)
                tok_norm = irange("nr-work")
                for hf in range(2):
                    row = lane + 32 * hf
                    for which in range(2):
                        n0 = txl.local_scalar("float32")
                        n1 = txl.local_scalar("float32")
                        norm = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(n0, rsq.ptr_to([s * 256 + which * 128 + row]))
                        txl.ptx.ld.shared.f32(n1, rsq.ptr_to([s * 256 + which * 128 + 64 + row]))
                        txl.ptx.rsqrt.approx.ftz.f32(norm, n0 + n1 + txl.float32(EPS))
                        fac = norm * scale if which == 0 else norm
                        fac = txl.Select(row < nvalid, fac, txl.float32(0.0))
                        txl.ptx.st.shared.b32(
                            rsq.ptr_to([s * 256 + which * 128 + row]), bf16x2(fac, fac)
                        )
                    rawb = txl.local_scalar("uint16")
                    txl.ptx.ld.shared.b16(rawb, beta_s.ptr_to([s * 512 + row * 8 + hcur % 8]))
                    bv = txl.reinterpret(
                        txl.shift_left(txl.cast(rawb, "uint32"), txl.uint32(16)), ty="float32"
                    )
                    sg = txl.idioms.sigmoid_tanh_approx_f32(bv)
                    txl.ptx.st.shared.f32(
                        bsig.ptr_to([(c % 3) * 64 + row]),
                        txl.Select(row < nvalid, sg, txl.float32(0.0)),
                    )
                iend(tok_norm)
                mk.give(l_prep_bar, 3 * c + 2, at=(NB_PREP,), owns=scratch)
              with mk.task("pk_norm_end", c):
                mk.take(l_prep_bar, 3 * c + 2, at=(NB_PREP,), owns=())

        def prep_body():
            """Gate/cumsum/normalize/scaled-copy producer: thread = 4 tokens x 8 channels."""
            w = warp - W_PREP[0]
            I = w // 2
            half = w % 2
            cg8 = lane % 8
            j4 = lane // 8
            d0 = (half * 8 + cg8) * 8
            tl0 = I * 16 + 4 * j4
            th = I // 2

            cX = txl.alloc_local((16,), "float32")
            cY = txl.alloc_local((16,), "float32")
            sqx = txl.alloc_local((4,), "float32")
            sqy = txl.alloc_local((4,), "float32")
            qraw = txl.alloc_local((4,), "uint32")
            kraw = txl.alloc_local((4,), "uint32")
            ra = txl.local_scalar("uint32")
            rb = txl.local_scalar("uint32")

            # roff[i]: byte offset of this thread's row tl0 + i (channels d0..d0+7) in a [64][128] tile; in the [128][128] kq tile the k row sits at roff + half * 8 KB + th * 4 KB (same swizzle) and the q row KQ_Q_OFF further
            sh0 = txl.local_scalar(
                "uint32", init=txl.cuda.cvta_generic_to_shared(g_t[0].ptr_to(0, 0))
            )
            roff = [
                txl.local_scalar(
                    "uint32", init=txl.cuda.cvta_generic_to_shared(g_t[0].ptr_to(tl0 + i, d0)) - sh0
                )
                for i in range(4)
            ]
            KQ_K_OFF = txl.local_scalar(
                "uint32", init=txl.cast(half * 8192 + th * KQ_Q_OFF, "uint32")
            )
            KQ_QQ_OFF = txl.local_scalar("uint32", init=KQ_K_OFF + txl.uint32(KQ_Q_OFF))

            def tptr_off(view, r):
                return txl.ptx.addr(view.ptr_to(0, 0), r)

            RINT_C, RINT_BITS = 12582912.0, 0x4B400000

            def add_rint_c(x):
                t = txl.local_scalar("float32")
                txl.ptx.add.rn.f32(t, txl.local_scalar("float32", init=x), txl.float32(RINT_C))
                return t

            def rint(x):
                r = txl.local_scalar("float32")
                txl.ptx.sub.rn.f32(r, add_rint_c(x), txl.float32(RINT_C))
                return r

            def shfl_xor(x, xr):
                peer = txl.local_scalar("uint32")
                txl.ptx.shfl_sync.bfly.b32(
                    peer,
                    txl.reinterpret(x, ty="uint32"),
                    txl.uint32(xr),
                    txl.uint32(31),
                    txl.uint32(0xFFFFFFFF),
                )
                return txl.reinterpret(peer, ty="float32")

            def shfl_up(x, delta):
                peer = txl.local_scalar("uint32")
                txl.ptx.shfl_sync.up.b32(
                    peer,
                    txl.reinterpret(x, ty="uint32"),
                    txl.uint32(delta),
                    txl.uint32(0),
                    txl.uint32(0xFFFFFFFF),
                )
                return txl.reinterpret(peer, ty="float32")

            def ld4u(dst, off, ptr):
                txl.ptx.ld.shared.v4.b32(dst[off], dst[off + 1], dst[off + 2], dst[off + 3], ptr)

            def st4u(ptr, src, off):
                txl.ptx.st.shared.v4.b32(ptr, src[off], src[off + 1], src[off + 2], src[off + 3])

            def rcp(x):
                r = txl.local_scalar("float32")
                txl.ptx.rcp.approx.ftz.f32(r, x)
                return r

            def fadd2f(a0, a1, b0, b1):
                """Two independent RN fp32 additions in one packed instruction."""
                packed = txl.local_scalar("uint64")
                o0 = txl.local_scalar("float32")
                o1 = txl.local_scalar("float32")
                txl.ptx.add.rn.f32x2(
                    packed, txl.cuda.make_float2(a0, a1), txl.cuda.make_float2(b0, b1)
                )
                txl.ptx.mov.b64(o0, o1, packed)
                return o0, o1

            def ffma2f(a0, a1, b0, b1, c0, c1):
                """Two independent RN fp32 FMAs in one packed instruction."""
                packed = txl.local_scalar("uint64")
                o0 = txl.local_scalar("float32")
                o1 = txl.local_scalar("float32")
                txl.ptx.fma.rn.f32x2(
                    packed,
                    txl.cuda.make_float2(a0, a1),
                    txl.cuda.make_float2(b0, b1),
                    txl.cuda.make_float2(c0, c1),
                )
                txl.ptx.mov.b64(o0, o1, packed)
                return o0, o1

            adt2 = txl.alloc_local((8,), "float32")
            a_e2 = txl.local_scalar("float32")

            prep_c = [None]

            def head_consts(hh):
                """Per-head gate constants (exp(A_log)/2 and its dt_bias products) -> adt_s -> registers."""
                mk.take(launcher, prep_c[0], owns=(W(adt_s), R(A_log[hh : hh + 1]), R(dt_bias[hh * D : hh * D + D])))
                with txl.if_(I == 0), txl.then_():
                    a_h = txl.local_scalar("float32")
                    txl.ptx.ld.global_.f32(a_h, A_log.ptr_to([hh]))
                    a_e2v = txl.local_scalar(
                        "float32", init=ex2(a_h * txl.float32(RCP_LN2)) * txl.float32(0.5)
                    )
                    with txl.if_(j4 == 0), txl.then_():
                        dtb = txl.alloc_local((8,), "float32")
                        txl.ptx.ld.global_.v4.f32(
                            dtb[0], dtb[1], dtb[2], dtb[3], dt_bias.ptr_to([hh * D + d0])
                        )
                        txl.ptx.ld.global_.v4.f32(
                            dtb[4], dtb[5], dtb[6], dtb[7], dt_bias.ptr_to([hh * D + d0 + 4])
                        )
                        txl.ptx.st.shared.v4.f32(
                            adt_s.ptr_to([d0]),
                            a_e2v * dtb[0],
                            a_e2v * dtb[1],
                            a_e2v * dtb[2],
                            a_e2v * dtb[3],
                        )
                        txl.ptx.st.shared.v4.f32(
                            adt_s.ptr_to([d0 + 4]),
                            a_e2v * dtb[4],
                            a_e2v * dtb[5],
                            a_e2v * dtb[6],
                            a_e2v * dtb[7],
                        )
                    with txl.if_(tvm_tirx.tirx.all(half == 0, lane == 0)), txl.then_():
                        txl.ptx.st.shared.f32(adt_s.ptr_to([128]), a_e2v)
                # The constants reach every prep thread through the head barrier, which ends this occurrence.
                mk.give(l_prep_bar, 3 * prep_c[0], at=(NB_PREP,), owns=W(adt_s))

            def head_consts_load():
                """The constants, from the head barrier, into registers."""
                mk.take(l_prep_bar, 3 * prep_c[0], at=(NB_PREP,), owns=W(adt_s))
                txl.ptx.ld.shared.v4.f32(adt2[0], adt2[1], adt2[2], adt2[3], adt_s.ptr_to([d0]))
                txl.ptx.ld.shared.v4.f32(adt2[4], adt2[5], adt2[6], adt2[7], adt_s.ptr_to([d0 + 4]))
                txl.ptx.ld.shared.f32(a_e2, adt_s.ptr_to([128]))

            with mk.task("pk_prep_items", 0):
                mk.take(launcher, 0, owns=tbl_r())
                n_items = n_items_local()
            with txl.serial(n_items, unroll=False) as c:
              prep_c[0] = c
              # The item's head and, on a head's first item, its constants up to the head barrier (a give and its
              # take belong to different Tile occurrences).
              with mk.task("pk_prep_head", c):
                mk.take(launcher, c, owns=tbl_r())
                iw = item_word(c)
                iw1 = item_word1(c)
                hcur = txl.local_scalar("int32", init=item_head(iw1))
                nvalid = txl.local_scalar("int32", init=item_nvalid(iw))
                with txl.if_(item_first(iw)), txl.then_():
                    head_consts(hcur)
              with mk.task("pk_prep", c):
                s = c % 2
                sb = c % 3
                # The gate totals (this role's own scratch) and the sigmoid slot of this item, relayed from item
                # c - 3's readers (this role's return of item c - 1: rounds -> intra -> MMA -> oi_done).
                scratch = (rsq_slot(s), W(beta_s[s * 512 : s * 512 + 512]), bsig_slot(sb))
                mk.take(launcher, c, owns=(*tbl_r(), W(tot), bsig_slot(sb)))
                with txl.if_(item_first(iw)), txl.then_():
                    head_consts_load()
                # The ring slot and its row-norm scratch.
                mk.take(l_ring_full, c, at=(s, (c // 2) % 2), owns=(*ring_slot(s), rsq_slot(s)))
                tok_pa = irange("pr-phaseA")
                kqs, gs_ = kq_t[s], g_t[s]

                g8 = txl.alloc_local((4,), "uint32")
                for m in range(8):
                    txl.assign(cY[8 + m], txl.float32(0.0))
                txl.assign(ra, roff[0])
                txl.assign(rb, roff[1])

                with txl.serial(2, unroll=False) as it:
                    tokA = tl0 + 2 * it
                    for a in range(2):
                        r = ra if a == 0 else rb
                        va = tokA + a < nvalid
                        ld4u(g8, 0, tptr_off(gs_, r))
                        ld4u(qraw, 0, tptr_off(kqs, r + KQ_QQ_OFF))
                        ld4u(kraw, 0, tptr_off(kqs, r + KQ_K_OFF))
                        sqa = txl.local_scalar("uint32", init=txl.uint32(0))
                        ska = txl.local_scalar("uint32", init=txl.uint32(0))
                        for p in range(4):
                            g0, g1 = unpack(g8[p])
                            x0, x1 = ffma2f(g0, g1, a_e2, a_e2, adt2[2 * p], adt2[2 * p + 1])
                            th0 = txl.local_scalar("float32")
                            th1 = txl.local_scalar("float32")
                            txl.ptx.tanh.approx.f32(th0, x0)
                            txl.ptx.tanh.approx.f32(th1, x1)
                            gl0, gl1 = ffma2f(
                                th0,
                                th1,
                                txl.float32(GATE_C),
                                txl.float32(GATE_C),
                                txl.float32(GATE_C),
                                txl.float32(GATE_C),
                            )
                            gl0 = txl.local_scalar(
                                "float32", init=txl.Select(va, gl0, txl.float32(0.0))
                            )
                            gl1 = txl.local_scalar(
                                "float32", init=txl.Select(va, gl1, txl.float32(0.0))
                            )

                            gl0, gl1 = fadd2f(
                                cY[8 * (1 - a) + 2 * p], cY[8 * (1 - a) + 2 * p + 1], gl0, gl1
                            )
                            txl.assign(cY[a * 8 + 2 * p], gl0)
                            txl.assign(cY[a * 8 + 2 * p + 1], gl1)
                            txl.assign(sqa, hfma2(qraw[p], qraw[p], sqa))
                            txl.assign(ska, hfma2(kraw[p], kraw[p], ska))
                        q0, q1 = unpack(sqa)
                        k0, k1 = unpack(ska)
                        txl.assign(sqy[a], q0 + q1)
                        txl.assign(sqy[2 + a], k0 + k1)
                    with txl.if_(it == 0), txl.then_():
                        for m in range(16):
                            txl.assign(cX[m], cY[m])
                        for m in range(4):
                            txl.assign(sqx[m], sqy[m])
                        txl.assign(ra, roff[2])
                        txl.assign(rb, roff[3])

                xin = [txl.local_scalar("float32", init=cY[8 + m]) for m in range(8)]
                for step in (1, 2):
                    for m in range(8):
                        y = shfl_up(xin[m], 8 * step)
                        txl.assign(xin[m], txl.Select(j4 >= step, xin[m] + y, xin[m]))
                with txl.if_(j4 == 3), txl.then_():
                    txl.ptx.st.shared.v4.f32(
                        tot.ptr_to([I * 128 + d0]), xin[0], xin[1], xin[2], xin[3]
                    )
                    txl.ptx.st.shared.v4.f32(
                        tot.ptr_to([I * 128 + d0 + 4]), xin[4], xin[5], xin[6], xin[7]
                    )
                excl = [txl.local_scalar("float32", init=xin[m] - cY[8 + m]) for m in range(8)]

                cur = [sqx[0], sqx[1], sqy[0], sqy[1], sqx[2], sqx[3], sqy[2], sqy[3]]
                for xr in (4, 2, 1):
                    nb = len(cur) // 2
                    hi = txl.cast(txl.bitwise_and(lane, txl.int32(xr)), "bool")
                    nxt = []
                    for m in range(nb):
                        send = txl.local_scalar("float32", init=txl.Select(hi, cur[m], cur[nb + m]))
                        keep = txl.Select(hi, cur[nb + m], cur[m])
                        nxt.append(txl.local_scalar("float32", init=keep + shfl_xor(send, xr)))
                    cur = nxt
                txl.ptx.st.shared.f32(
                    rsq.ptr_to([s * 256 + (cg8 // 4) * 128 + half * 64 + tl0 + cg8 % 4]), cur[0]
                )
                # The prep barriers end one occurrence and open the next; what the role holds goes along through the
                # barrier (every participant's accesses precede every take).
                first = item_first(iw)
                held = (*tbl_r(), W(tot), W(kq_t[s]), W(g_t[s]), W(adt_s[0 : txl.Select(first, 132, 0)]))
                mk.give(l_prep_bar, 3 * c + 1, at=(NB_PREP,), owns=scratch + held)
              with mk.task("pk_prep_b", c):
                mk.take(l_prep_bar, 3 * c + 1, at=(NB_PREP,), owns=held)
                with txl.if_(item_first(iw)), txl.then_():
                    mk.give(launcher, c, owns=W(adt_s))

                iend(tok_pa)
                tok_pc = irange("pr-consts")

                cp = half * 32 + lane
                tt = txl.alloc_local((8,), "float32")
                for J in range(4):
                    txl.ptx.ld.shared.v2.f32(
                        tt[2 * J], tt[2 * J + 1], tot.ptr_to([J * 128 + 2 * cp])
                    )
                # adjacent channels share the prefix/rounding chain: packed f32x2 ops keep each channel's operation order
                pref = [[txl.float32(0.0)] + [None] * 4 for _ in range(2)]
                for J in range(4):
                    pref[0][J + 1], pref[1][J + 1] = fadd2f(
                        pref[0][J], pref[1][J], tt[2 * J], tt[2 * J + 1]
                    )

                def rint2(x0, x1):
                    y0, y1 = fadd2f(x0, x1, txl.float32(RINT_C), txl.float32(RINT_C))
                    return fadd2f(y0, y1, txl.float32(-RINT_C), txl.float32(-RINT_C))

                e = [pref[0][4], pref[1][4]]
                eps_arg = fadd2f(e[0], e[1], txl.float32(CLAMP_F + 0.5), txl.float32(CLAMP_F + 0.5))
                eps_round = rint2(*eps_arg)
                eps = [
                    txl.local_scalar("float32", init=txl.min(x, txl.float32(0.0)))
                    for x in eps_round
                ]
                e_cl = fadd2f(e[0], e[1], -eps[0], -eps[1])
                r0 = rint2(pref[0][2] * txl.float32(0.5), pref[1][2] * txl.float32(0.5))
                ref = [
                    txl.local_scalar("float32", init=txl.Select(th == 0, r0[m], eps[m]))
                    for m in range(2)
                ]
                r = [pref[m][3] for m in range(2)]
                for m in range(2):
                    for J in (2, 1, 0):
                        r[m] = txl.Select(I == J, pref[m][J], r[m])
                lane_off = fadd2f(r[0], r[1], -ref[0], -ref[1])
                ca = [
                    txl.local_scalar("float32", init=txl.max(x, txl.float32(-126.0))) for x in ref
                ]
                cb_arg = fadd2f(ref[0], ref[1], -ca[0], -ca[1])
                cb = [
                    txl.local_scalar("float32", init=txl.max(x, txl.float32(-126.0)))
                    for x in cb_arg
                ]
                dx = fadd2f(eps[0], eps[1], -r0[0], -r0[1])
                da = [txl.local_scalar("float32", init=txl.max(x, txl.float32(-126.0))) for x in dx]
                db_arg = fadd2f(dx[0], dx[1], -da[0], -da[1])
                db = [
                    txl.local_scalar("float32", init=txl.max(x, txl.float32(-126.0)))
                    for x in db_arg
                ]
                scal = [ca, cb, da, db]
                lane_c = txl.alloc_local((4,), "uint32")
                for z in range(4):
                    nr = fadd2f(scal[z][0], scal[z][1], txl.float32(RINT_C), txl.float32(RINT_C))
                    power = [
                        txl.reinterpret(
                            txl.shift_left(
                                txl.reinterpret(nr[m], ty="uint32") - txl.uint32(RINT_BITS - 127),
                                txl.uint32(23),
                            ),
                            ty="float32",
                        )
                        for m in range(2)
                    ]
                    txl.assign(lane_c[z], bf16x2(power[0], power[1]))
                # the q2/k2 clamp product cc = 2^ca * 2^cb is per-channel, so it is formed once and broadcast; the kA factors 2^da, 2^db stay separate (their fused product can underflow where the staged one does not)
                cc_lane = txl.local_scalar("uint32", init=hmul2(lane_c[0], lane_c[1]))
                lane_b = [cc_lane, lane_c[2], lane_c[3]]

                with txl.if_(I == 0), txl.then_():
                    dv = W(dvec[(c % 3) * 128 : (c % 3) * 128 + 128])
                    with txl.if_(c >= 3):
                        with txl.then_():
                            mk.take(l_dvec_free, c - 3, at=(c % 3, ((c - 3) // 3) % 2), owns=dv)
                        with txl.else_():
                            mk.take(launcher, c, owns=dv)
                    txl.ptx.st.shared.v2.f32(
                        dvec.ptr_to([(c % 3) * 128 + 2 * cp]), ex2(e_cl[0]), ex2(e_cl[1])
                    )
                    warp_give(l_dvec_ready, c, (c % 3,), dv)

                cst4 = txl.alloc_local((12,), "uint32")
                for p in range(4):
                    src_lane = txl.cast(4 * cg8 + p, "uint32")
                    for m in range(2):
                        v = txl.local_scalar("uint32")
                        txl.ptx.shfl_sync.idx.b32(
                            v,
                            txl.reinterpret(lane_off[m], ty="uint32"),
                            src_lane,
                            txl.uint32(31),
                            txl.uint32(0xFFFFFFFF),
                        )
                        txl.assign(
                            excl[2 * p + m], excl[2 * p + m] + txl.reinterpret(v, ty="float32")
                        )
                    for z in range(3):
                        v = txl.local_scalar("uint32")
                        txl.ptx.shfl_sync.idx.b32(
                            v, lane_b[z], src_lane, txl.uint32(31), txl.uint32(0xFFFFFFFF)
                        )
                        txl.assign(cst4[3 * p + z], v)

                # all tot reads finish before reuse, and the helper's packed norms and beta are visible before phase B publishes rfull
                held2 = (*tbl_r(), W(tot), W(kq_t[s]), W(g_t[s]))
                mk.give(l_prep_bar, 3 * c + 2, at=(NB_PREP,), owns=held2)
              with mk.task("pk_prep_c", c):
                mk.take(l_prep_bar, 3 * c + 2, at=(NB_PREP,), owns=scratch + held2)
                mk.give(launcher, c, owns=W(tot))
                iend(tok_pc)

                ka = W(kA[s])
                # The sigmoid slot of item c - 2 (for the norm warp's item c + 1), relayed by the MMA warp.
                bsig_next = W(bsig[((c + 1) % 3) * 64 : ((c + 1) % 3) * 64 + keep_hi(c >= 2, 0, 64)])
                with txl.if_(c >= 1):
                    with txl.then_():
                        mk.take(l_aa_r, c - 1, at=((c + 1) % 2, ((c - 1) // 2) % 2), owns=())
                        # kA[s]: both read shares of item c - 2 (the rounds and the MMA warp's), relayed to oi_done.
                        mk.take(l_oi_done, c - 1, at=(0, (c + 1) % 2),
                                owns=(W(q2t), W(k2t), W(kA.buf[s, 0 : keep_hi(c >= 2, 0, BT)]), bsig_next))
                        txl.ptx.fence.proxy.async_.shared__cta()
                    with txl.else_():
                        mk.take(launcher, c, owns=(W(q2t), W(k2t)))
                with txl.if_(c < 2), txl.then_():
                    mk.take(launcher, c, owns=ka)
                tok_pb = irange("pr-phaseB")
                Ex = txl.alloc_local((4,), "uint32")
                Fp = txl.alloc_local((4,), "uint32")
                xq = txl.alloc_local((4,), "uint32")
                xk = txl.alloc_local((4,), "uint32")
                q2v = txl.alloc_local((4,), "uint32")
                k2v = txl.alloc_local((4,), "uint32")
                kf = txl.alloc_local((4,), "uint32")
                kaa = txl.alloc_local((4,), "uint32")
                rq2 = txl.alloc_local((2,), "uint32")
                rk2 = txl.alloc_local((2,), "uint32")

                txl.assign(ra, roff[0])
                txl.assign(rb, roff[1])
                with txl.serial(2, unroll=False) as it:
                    tokA = tl0 + 2 * it
                    txl.ptx.ld.shared.v2.b32(rq2[0], rq2[1], rsq.ptr_to([s * 256 + tokA]))
                    txl.ptx.ld.shared.v2.b32(rk2[0], rk2[1], rsq.ptr_to([s * 256 + 128 + tokA]))
                    for a in range(2):
                        r = ra if a == 0 else rb
                        ld4u(qraw, 0, tptr_off(kqs, r + KQ_QQ_OFF))
                        ld4u(kraw, 0, tptr_off(kqs, r + KQ_K_OFF))
                        for p in range(4):
                            ex0 = ex2(cX[a * 8 + 2 * p] + excl[2 * p])
                            ex1 = ex2(cX[a * 8 + 2 * p + 1] + excl[2 * p + 1])
                            txl.assign(Ex[p], bf16x2(ex0, ex1))
                            txl.assign(Fp[p], hrcp2(Ex[p]))
                        for p in range(4):
                            qn = hmul2(qraw[p], rq2[a])
                            kn = hmul2(kraw[p], rk2[a])
                            txl.assign(xq[p], hmul2(qn, Ex[p]))
                            txl.assign(xk[p], hmul2(kn, Ex[p]))
                            txl.assign(kf[p], hmul2(kn, Fp[p]))
                            # q2 and k2 share the fused power-of-two clamp product cc = cst4[3 p]
                            txl.assign(q2v[p], hmul2(xq[p], cst4[3 * p]))
                            txl.assign(k2v[p], hmul2(xk[p], cst4[3 * p]))
                        st4u(tptr_off(q2t, r), q2v, 0)
                        st4u(tptr_off(k2t, r), k2v, 0)

                        st4u(tptr_off(kqs, r + KQ_K_OFF), xk, 0)
                        st4u(tptr_off(kqs, r + KQ_QQ_OFF), xq, 0)
                        with txl.if_(th == 0):
                            with txl.then_():
                                for p in range(4):
                                    txl.assign(
                                        kaa[p],
                                        hmul2(hmul2(kf[p], cst4[3 * p + 1]), cst4[3 * p + 2]),
                                    )
                                st4u(tptr_off(g_t[s], r), kf, 0)
                                st4u(tptr_off(kA[s], r), kaa, 0)
                            with txl.else_():
                                st4u(tptr_off(kA[s], r), kf, 0)
                    with txl.if_(it == 0), txl.then_():
                        for m in range(16):
                            txl.assign(cX[m], cY[m])
                        txl.assign(ra, roff[2])
                        txl.assign(rb, roff[3])
                txl.ptx.fence.proxy.async_.shared__cta()
                iend(tok_pb)
                warp_give(l_rfull, c, (s,), (W(kq_t[s]), W(g_t[s]), *scratch, ka, W(q2t), W(k2t)))
                mk.give(launcher, c, owns=bsig_next)

        with r_state:
            state_body()
        with wg1:
            with r_ld:
                load_body()
            with r_mmi:
                norm_body()
            with r_mmc:
                mmc_body()
            with r_rnd:
                rounds_body((0, 1))
        with r_intra:
            intra_body()
        with r_prep:
            prep_body()

        txl.cuda.cta_sync()
        with txl.if_(warp == 0), txl.then_():
            txl.ptx[TMEM_RELINQ]()
            txl.ptx[TMEM_DEALLOC](tbase, txl.uint32(N_COLS))

    kda_fwd.__annotations__ = {
        "q_map": txl.Ptr(txl.TensorMap),
        "k_map": txl.Ptr(txl.TensorMap),
        "v_map": txl.Ptr(txl.TensorMap),
        "g_map": txl.Ptr(txl.TensorMap),
        "beta_map": txl.Ptr(txl.TensorMap),
        "o_map": txl.Ptr(txl.TensorMap),
        "out": txl.Tensor((txl.int64(),), "bfloat16"),
        "A_log": txl.Tensor((H,), "float32"),
        "dt_bias": txl.Tensor((H * D,), "float32"),
        "h0": txl.Tensor((txl.int64(),), "float32"),
        "final_state": txl.Tensor((txl.int64(),), "float32"),
        "hand": txl.Tensor((txl.int64(),), "bfloat16")
        if bf16_handoff
        else txl.Tensor((txl.int64(),), "float32"),
        "flags": txl.Tensor((txl.int64(),), "int32"),
        "items": txl.Tensor((txl.int64(),), "uint32"),
        "item_counts": txl.Tensor((txl.int64(),), "int32"),
        "num_ctas": "int32",
        "scale": "float32",
    }
    return txl.kernel()(kda_fwd)


def make_front(H: int, *, backend_config=None):
    """Front-end kernel for a fixed head count: item it = c*H + h.  All per-item outputs are written
    straight to global memory with coalesced generic stores (row-major tiles, read back by K2 with TMA).

    "flip" revision: raw (un-normalised) key tiles; both norms come out of the A chain (diagonals of
    X Z^T and QX QZ^T); the A chain is M=64 x N=80 with A = [X ; QX] and B = [Y0 ; Z1 ; Z0 ; QZ0 ; QZ1]
    so that every L row / Aqk row lands in ONE TMEM lane (Layout F); the norms are folded into
    T1' = diag(kn) T diag(b) and T2' = T1' diag(kn); one warp per item inverts (four solvers)."""

    @txl.kernel()
    def kda_front(
        q: txl.Tensor((txl.int64(),), "bfloat16"),
        k: txl.Tensor((txl.int64(),), "bfloat16"),
        g: txl.Tensor((txl.int64(),), "bfloat16"),
        beta: txl.Tensor((txl.int64(),), "bfloat16"),
        a_log: txl.Tensor((txl.int64(),), "float32"),
        dt_bias: txl.Tensor((txl.int64(),), "float32"),
        vec: txl.Tensor((txl.int64(),), "float32"),
        kbar_g: txl.Tensor((txl.int64(),), "bfloat16"),
        qt_g: txl.Tensor((txl.int64(),), "bfloat16"),
        t1_g: txl.Tensor((txl.int64(),), "bfloat16"),
        aqk_g: txl.Tensor((txl.int64(),), "bfloat16"),
        w1_g: txl.Tensor((txl.int64(),), "bfloat16"),
        flags: txl.Tensor((txl.int64(),), "int32"),
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        g_map: txl.Ptr(txl.TensorMap),
        item_base: "int32",
        num_items: "int32",
        num_ctas: "int32",
        items_per_cta: "int32",
        do_signal: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_ctas, block=20 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        for buf in (q, k, g):
            txl.keep_alive(buf.ptr_to([0]))

        cta = txl.cta_id()
        lane = txl.lane_id()
        tid = txl.thread_id()
        last_it = cta + (items_per_cta - 1) * num_ctas
        n_cta = txl.Select(last_it < num_items, items_per_cta, items_per_cta - 1)

        sp = txl.specialize()

        prep = sp.role("prep", warps=list(range(8)), regs=128)
        rdo = sp.role("rdo", warps=[8, 9, 10, 11], regs=96)
        solve = sp.role("solve", warps=[12, 13, 14, 15], regs=88)
        mma2 = sp.role("mma2", warps=[16], regs=40)
        mma3 = sp.role("mma3", warps=[17], regs=40)
        tma = sp.role("tma", warps=[18], regs=40)
        aux = sp.role("aux", warps=[19], regs=40)

        smem = txl.smem_pool()
        s_tmem_addr = smem.alloc((1,), "int32", align=4)
        p_raw = txl.Pipeline(smem, STAGES1, full="tma", empty="mbar", init_empty=1)
        p_g = txl.Pipeline(smem, GSTAGES, full="tma", empty="mbar", init_empty=128)
        m_tiles = txl.MBarrier(smem, 2)
        m_akk = txl.TCGen05Bar(smem, 2)
        m_afree = txl.MBarrier(smem, 2)
        m_w1 = txl.TCGen05Bar(smem, 4)
        m_w1free = txl.MBarrier(smem, 4)
        m_beta = txl.MBarrier(smem, NSLOT)
        m_gates0 = txl.MBarrier(smem, 1)
        m_bdone = txl.MBarrier(smem, NSLOT)
        m_lready = txl.MBarrier(smem, 4)
        m_lfree = txl.MBarrier(smem, 4)
        m_tp = txl.MBarrier(smem, 4)
        m_pdone = txl.MBarrier(smem, PDONE_SLOTS)
        m_sfree = txl.MBarrier(smem, PDONE_SLOTS)
        for bar, cnt in (
            (m_tiles, 1),
            (m_akk, 1),
            (m_afree, 1),
            (m_w1, 1),
            (m_w1free, 1),
            (m_beta, 32),
            (m_gates0, 1),
            (m_bdone, 1),
            (m_lready, 1),
            (m_lfree, 1),
            (m_tp, 1),
            (m_pdone, NPROD),
            (m_sfree, 1),
        ):
            bar.init(cnt)

        s_q = smem.alloc((STAGES1, C, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_k = smem.alloc((STAGES1, C, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_g = smem.alloc((GSTAGES, C, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_a = smem.alloc((2, 2 * C, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_b = smem.alloc((2, NB_ROWS + 16, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_kt = smem.alloc((4, C, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_l = smem.alloc((4, C, C), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM)
        s_t2 = smem.alloc((4, C, C), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM)
        s_bt = smem.alloc((NSLOT, C), "float32", align=16)
        s_ha = smem.alloc((NSLOT, 4), "float32", align=16)
        s_hadt = smem.alloc((NSLOT, D), "float32", align=16)
        s_kn = smem.alloc((4, C), "float32", align=16)
        s_bblk = smem.alloc((4, NB, D), "float32", align=16)

        launcher = mk.link()

        def mlink(bar, hint=None):
            return mk.link(mk.contracts.Mbarrier, bar, wait_hint=hint)

        # Polling: the source's `_slow_wait` (try_wait with a suspend hint) where it is the only wait on a barrier;
        # `m_beta`, `m_akk` and `m_w1` are also waited with the plain wait (prep), which their links keep.
        l_raw_full = mlink(p_raw.full)
        l_raw_empty = mlink(p_raw.empty, TRY_WAIT_HINT)
        l_g_full = mlink(p_g.full)
        l_g_empty = mlink(p_g.empty, TRY_WAIT_HINT)
        l_beta = mlink(m_beta)
        l_bdone = mlink(m_bdone, TRY_WAIT_HINT)
        l_gates0 = mlink(m_gates0)
        l_tiles = mlink(m_tiles, 200)
        l_akk = mlink(m_akk)
        l_afree = mlink(m_afree, 200)
        l_lready = mlink(m_lready, TRY_WAIT_HINT)
        l_lfree = mlink(m_lfree, TRY_WAIT_HINT)
        l_tp = mlink(m_tp, 200)
        l_w1 = mlink(m_w1)
        l_w1free = mlink(m_w1free, 200)
        l_pdone = mlink(m_pdone, TRY_WAIT_HINT)
        l_sfree = mlink(m_sfree)

        n_tok = (item_base + num_items) // H * C
        q_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=q.data)
        k_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=k.data)
        g_v = txl.decl_tensor((n_tok, H, D), "bfloat16", data=g.data)
        beta_v = txl.decl_tensor((n_tok, H), "bfloat16", data=beta.data)

        def keep_hi(keep, lo, hi):
            if isinstance(keep, bool):
                return hi if keep else lo
            return txl.if_then_else(keep, hi, lo)

        def tmem(lo, width, access=W):
            """Tensor Memory columns [lo, lo + width) of all 128 lanes."""
            return access((s_tmem_addr, 0, 128, lo, lo + width))

        def a_cols(slot):
            return tmem(TM_A + TM_A_STRIDE * slot, TM_A_STRIDE)

        def w1_cols(slot):
            return tmem(TM_W1 + 32 * slot, 32)

        def beta_slot(slot, which, access=R):
            """The aux warp's constants slot: `bt` (s_bt, which rdo and solve read), `ha` (s_ha, s_hadt: prep)."""
            if which == "bt":
                return (access(s_bt[slot, :]),)
            return (access(s_ha[slot, :]), access(s_hadt[slot, :]))

        def outputs(li, part):
            """Item li's global outputs written by one producer (`prep`, `apass`, `w1`, `solve`), or all."""
            t = it64(li)
            parts = {
                "prep": (W(qt_g[t * (C * D) : (t + 1) * (C * D)]), W(kbar_g[t * (C * D) : (t + 1) * (C * D)]),
                         W(vec[t * VEC_F32 : t * VEC_F32 + D])),
                "apass": (W(aqk_g[t * (C * C) : (t + 1) * (C * C)]), W(vec[t * VEC_F32 + D : (t + 1) * VEC_F32])),
                "w1": (W(w1_g[t * (C * D) : (t + 1) * (C * D)]),),
                "solve": (W(t1_g[t * (C * C) : (t + 1) * (C * C)]),),
            }
            if part == "all":
                return parts["prep"] + parts["apass"] + parts["w1"] + parts["solve"]
            return parts[part]

        # The rings whose first round passes on the initial phase: their stages start with the launch.
        for slot in range(STAGES1):
            mk.give(l_raw_empty, slot - STAGES1, at=(slot, 1), completion="init", owns=(W(s_q[slot]), W(s_k[slot])))
        for slot in range(GSTAGES):
            mk.give(l_g_empty, slot - GSTAGES, at=(slot, 1), completion="init", owns=W(s_g[slot]))

        with txl.if_(tid == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        def elect():
            return txl.cuda.elect_sync()

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def elect_local():
            e = txl.local_scalar("uint32")
            txl.assign(e, txl.cuda.elect_sync())
            return e

        def item_of(li):
            return item_base + cta + li * num_ctas

        def it64(li):
            return txl.cast(item_of(li), "int64")

        def unpack(dst, i, word):
            txl.assign(dst[2 * i], _bf16_lo(word))
            txl.assign(dst[2 * i + 1], _bf16_hi(word))

        with prep:
            wid_all = txl.warp_id_in_role()
            parity = wid_all >> 2
            bar_id = txl.uint32(BAR_PREP) + txl.cast(parity, "uint32") * txl.uint32(
                BAR_PREP2 - BAR_PREP
            )
            wid = wid_all & 3
            blk = wid >> 1
            khalf = wid & 1
            grp = lane >> 4
            kq = lane & 15
            k0 = khalf * 64 + kq * 4
            k064 = txl.cast(k0, "int64")
            rowbase = blk * 16 + grp * 8
            tidp = txl.tid_in_role() & 127
            is_grp1 = grp == 1

            gd = txl.alloc_local([32], "float32")
            ff = txl.alloc_local([32], "float32")
            ew = txl.alloc_local([16], "uint32")
            fw = txl.alloc_local([16], "uint32")
            kws = txl.alloc_local([16], "uint32")
            qws = txl.alloc_local([16], "uint32")
            n_mine = (n_cta + 1 - parity) >> 1
            with txl.serial(n_mine) as ci:
                li = ci * 2 + parity
                it = item_of(li)
                itb = txl.cast(it, "int64")
                stage = txl.local_scalar("int32", init=li & (STAGES1 - 1))
                rphase = (li >> 2) & 1
                gstage = txl.local_scalar("int32", init=li & (GSTAGES - 1))
                slot8 = li & (NSLOT - 1)

                with mk.task("front_prep", li):
                    # This group's gate scratch slot, private to the group.
                    bslot_cols = W(s_bblk[parity * 2 + (ci & 1), :, :])
                    mk.take(launcher, li, owns=bslot_cols)
                    with txl.if_((parity == 1) & (ci == 0)), txl.then_():
                        mk.take(l_gates0, 0, at=(0, 0), owns=())

                    tk = _rng("prep-wait-consts")
                    mk.take(l_beta, li, at=(slot8, (li >> 3) & 1), owns=beta_slot(slot8, "ha"))
                    _rng_end(tk)
                    ha = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(ha, txl.address_of(s_ha[slot8, 0]))
                    hadt = txl.alloc_local([4], "float32")
                    txl.ptx["ld.shared.v4.f32"](
                        hadt[0], hadt[1], hadt[2], hadt[3], txl.address_of(s_hadt[slot8, k0])
                    )

                    tk = _rng("prep-wait-raw")
                    mk.take(l_g_full, li, at=(gstage, (li >> 1) & 1), owns=W(s_g[gstage]))
                    _rng_end(tk)
                    gg = s_g[gstage]
                    tk = _rng("prep-gates")
                    gw = txl.alloc_local([2], "uint32")
                    th = txl.alloc_local([4], "float32")
                    xarg = txl.alloc_local([2], "uint64")
                    gd2 = txl.alloc_local([2], "uint64")
                    for t in range(8):
                        txl.ptx["ld.shared.v2.b32"](gw[0], gw[1], gg.ptr_to(rowbase + t, k0))
                        for p in range(2):
                            txl.ptx.fma.rn.f32x2(
                                xarg[p],
                                _f2(_bf16_lo(gw[p]), _bf16_hi(gw[p])),
                                _f2(ha, ha),
                                _f2(hadt[2 * p], hadt[2 * p + 1]),
                            )
                            txl.ptx.tanh.approx.f32(th[2 * p], txl.cuda.float2_x(xarg[p]))
                            txl.ptx.tanh.approx.f32(th[2 * p + 1], txl.cuda.float2_y(xarg[p]))
                        for p in range(2):
                            txl.ptx.fma.rn.f32x2(
                                gd2[p],
                                _f2(th[2 * p], th[2 * p + 1]),
                                _f2(txl.float32(SIG_C1), txl.float32(SIG_C1)),
                                _f2(txl.float32(SIG_C1), txl.float32(SIG_C1)),
                            )
                            txl.ptx.ex2.approx.ftz.f32(gd[4 * t + 2 * p], txl.cuda.float2_x(gd2[p]))
                            txl.ptx.ex2.approx.ftz.f32(gd[4 * t + 2 * p + 1], txl.cuda.float2_y(gd2[p]))
                    txl.ptx[FENCE_ASYNC]()
                    mk.give(l_g_empty, li, at=(gstage,), owns=W(s_g[gstage]))

                    acc = txl.alloc_local([2], "uint64")
                    for p in range(2):
                        txl.assign(acc[p], _f2(txl.float32(1.0), txl.float32(1.0)))
                    for t in range(7, -1, -1):
                        for p in range(2):
                            txl.assign(ff[4 * t + 2 * p], txl.cuda.float2_x(acc[p]))
                            txl.assign(ff[4 * t + 2 * p + 1], txl.cuda.float2_y(acc[p]))
                            if t > 0:
                                txl.ptx.mul.rn.f32x2(
                                    acc[p], acc[p], _f2(gd[4 * t + 2 * p], gd[4 * t + 2 * p + 1])
                                )
                    for t in range(1, 8):
                        for p in range(2):
                            txl.ptx.mul.rn.f32x2(
                                acc[p],
                                _f2(gd[4 * (t - 1) + 2 * p], gd[4 * (t - 1) + 2 * p + 1]),
                                _f2(gd[4 * t + 2 * p], gd[4 * t + 2 * p + 1]),
                            )
                            txl.assign(gd[4 * t + 2 * p], txl.cuda.float2_x(acc[p]))
                            txl.assign(gd[4 * t + 2 * p + 1], txl.cuda.float2_y(acc[p]))

                    oth = txl.alloc_local([4], "float32")
                    for j in range(4):
                        tot_w = txl.local_scalar("uint32")
                        txl.ptx.shfl_sync.bfly.b32(
                            tot_w,
                            txl.reinterpret(gd[28 + j], ty="uint32"),
                            txl.uint32(16),
                            txl.uint32(31),
                            txl.uint32(0xFFFFFFFF),
                        )
                        txl.assign(oth[j], txl.reinterpret(tot_w, ty="float32"))
                    efac = txl.alloc_local([4], "float32")
                    ffac = txl.alloc_local([4], "float32")
                    bb = txl.alloc_local([4], "float32")
                    for j in range(4):
                        txl.assign(efac[j], txl.Select(is_grp1, oth[j], txl.float32(1.0)))
                        txl.assign(ffac[j], txl.Select(is_grp1, txl.float32(1.0), oth[j]))
                        txl.assign(bb[j], gd[28 + j] * oth[j])
                    prod = txl.local_scalar("uint64")
                    for t in range(8):
                        for p in range(2):
                            txl.ptx.mul.rn.f32x2(
                                prod,
                                _f2(gd[4 * t + 2 * p], gd[4 * t + 2 * p + 1]),
                                _f2(efac[2 * p], efac[2 * p + 1]),
                            )
                            _pack_bf16x2(
                                ew[2 * t + p], txl.cuda.float2_x(prod), txl.cuda.float2_y(prod)
                            )
                            txl.ptx.mul.rn.f32x2(
                                prod,
                                _f2(ff[4 * t + 2 * p], ff[4 * t + 2 * p + 1]),
                                _f2(ffac[2 * p], ffac[2 * p + 1]),
                            )
                            _pack_bf16x2(
                                fw[2 * t + p], txl.cuda.float2_x(prod), txl.cuda.float2_y(prod)
                            )
                    bslot = parity * 2 + (ci & 1)
                    with txl.if_(grp == 0), txl.then_():
                        txl.ptx["st.shared.v4.f32"](
                            txl.address_of(s_bblk[bslot, blk, k0]), bb[0], bb[1], bb[2], bb[3]
                        )
                    rbb = txl.alloc_local([4], "float32")
                    for j in range(4):
                        txl.ptx.rcp.approx.ftz.f32(rbb[j], bb[j])
                    txl.ptx.bar.sync(bar_id, txl.uint32(128))
                    with txl.if_((parity == 0) & (ci == 0) & (tidp == 0)), txl.then_():
                        mk.give(l_gates0, 0, at=(0,), owns=())
                    mk.take(launcher, li, owns=outputs(li, "prep"))
                    ob = txl.alloc_local([4], "float32")
                    txl.ptx["ld.shared.v4.f32"](
                        ob[0], ob[1], ob[2], ob[3], txl.address_of(s_bblk[bslot, 1 - blk, k0])
                    )
                    with txl.if_((blk == 1) & (grp == 0)), txl.then_():
                        txl.ptx["st.global.v4.f32"](
                            vec.ptr_to([itb * txl.int64(VEC_F32) + k064]),
                            bb[0] * ob[0],
                            bb[1] * ob[1],
                            bb[2] * ob[2],
                            bb[3] * ob[3],
                        )
                    _rng_end(tk)
                    pf = txl.alloc_local([4], "float32")
                    rf = txl.alloc_local([4], "float32")
                    with txl.if_(blk == 1):
                        with txl.then_():
                            for j in range(4):
                                txl.assign(pf[j], ob[j])
                                txl.assign(rf[j], txl.float32(1.0))
                        with txl.else_():
                            for j in range(4):
                                txl.assign(pf[j], txl.float32(1.0))
                                txl.assign(rf[j], ob[j])
                    pfw = txl.alloc_local([2], "uint32")
                    rfw = txl.alloc_local([2], "uint32")
                    rbw = txl.alloc_local([2], "uint32")
                    for p in range(2):
                        _pack_bf16x2(pfw[p], pf[2 * p], pf[2 * p + 1])
                        _pack_bf16x2(rfw[p], rf[2 * p], rf[2 * p + 1])
                        _pack_bf16x2(rbw[p], rbb[2 * p], rbb[2 * p + 1])

                    tk = _rng("prep-wait-rawqk")
                    mk.take(l_raw_full, li, at=(stage, rphase), owns=(W(s_q[stage]), W(s_k[stage])))
                    _rng_end(tk)
                    tk = _rng("prep-wait-akk")
                    # The A-chain operand slot: from the launch for the first two items, then back from the MMA.
                    ab_slot = (W(s_a[li & 1]), W(s_b[li & 1]))
                    mk.take(launcher, li, owns=(W(s_a.buf[li & 1, 0 : keep_hi(li < 2, 0, 2 * C)]),
                                                W(s_b.buf[li & 1, 0 : keep_hi(li < 2, 0, NB_ROWS + 16)])))
                    with txl.if_(li >= 2), txl.then_():
                        mk.take(l_akk, li - 2, at=(li & 1, ((li >> 1) - 1) & 1), owns=ab_slot)
                    _rng_end(tk)
                    tk = _rng("prep-tiles")
                    txl.ptx[FENCE_ASYNC]()
                    kq_t = s_k[stage]
                    qq_t = s_q[stage]
                    sa = s_a[li & 1]
                    sb = s_b[li & 1]
                    yrow0 = ROW_Y0 + NB_ROWS * blk + grp * 8
                    zrow0 = ROW_Z0 - (ROW_Z0 - ROW_Z1) * blk + grp * 8
                    qzrow0 = ROW_QZ0 + (ROW_QZ1 - ROW_QZ0) * blk + grp * 8
                    gbase = (itb * txl.int64(C) + txl.cast(rowbase, "int64")) * txl.int64(D) + k064
                    for t in range(8):
                        txl.ptx["ld.shared.v2.b32"](
                            kws[2 * t], kws[2 * t + 1], kq_t.ptr_to(rowbase + t, k0)
                        )
                        txl.ptx["ld.shared.v2.b32"](
                            qws[2 * t], qws[2 * t + 1], qq_t.ptr_to(rowbase + t, k0)
                        )
                    sc = txl.alloc_local([2], "uint32")
                    oa = txl.alloc_local([2], "uint32")
                    ob_ = txl.alloc_local([2], "uint32")
                    for t in range(8):
                        row = rowbase + t

                        for p in range(2):
                            txl.ptx.mul.rn.bf16x2(oa[p], kws[2 * t + p], ew[2 * t + p])
                            txl.ptx.mul.rn.bf16x2(ob_[p], qws[2 * t + p], ew[2 * t + p])
                        txl.ptx["st.shared.v2.b32"](sa.ptr_to(row, k0), oa[0], oa[1])
                        txl.ptx["st.shared.v2.b32"](sa.ptr_to(C + row, k0), ob_[0], ob_[1])

                        for p in range(2):
                            txl.ptx.mul.rn.bf16x2(sc[p], ew[2 * t + p], pfw[p])
                            txl.ptx.mul.rn.bf16x2(oa[p], qws[2 * t + p], sc[p])
                        txl.ptx["st.global.v2.b32"](qt_g.ptr_to([gbase + t * D]), oa[0], oa[1])

                        for p in range(2):
                            txl.ptx.mul.rn.bf16x2(sc[p], fw[2 * t + p], rfw[p])
                            txl.ptx.mul.rn.bf16x2(oa[p], kws[2 * t + p], sc[p])
                        txl.ptx["st.global.v2.b32"](kbar_g.ptr_to([gbase + t * D]), oa[0], oa[1])

                        for p in range(2):
                            txl.ptx.mul.rn.bf16x2(oa[p], kws[2 * t + p], fw[2 * t + p])
                        txl.ptx["st.shared.v2.b32"](sb.ptr_to(yrow0 + t, k0), oa[0], oa[1])

                        for p in range(2):
                            txl.ptx.mul.rn.bf16x2(sc[p], fw[2 * t + p], rbw[p])
                            txl.ptx.mul.rn.bf16x2(oa[p], kws[2 * t + p], sc[p])
                            txl.ptx.mul.rn.bf16x2(ob_[p], qws[2 * t + p], sc[p])
                        txl.ptx["st.shared.v2.b32"](sb.ptr_to(zrow0 + t, k0), oa[0], oa[1])
                        txl.ptx["st.shared.v2.b32"](sb.ptr_to(qzrow0 + t, k0), ob_[0], ob_[1])
                    _rng_end(tk)

                    tk = _rng("prep-wait-w1")
                    kt_slot = W(s_kt[li & 3])
                    mk.take(launcher, li, owns=W(s_kt.buf[li & 3, 0 : keep_hi(li < 4, 0, C)]))
                    # Port difference (MK only): the fence that follows the m_w1 wait below also orders the reads
                    # of the raw Q/K stage before the TMA rewrites it (PTX 9.7.9.26.2), but MK counts a lane's
                    # proxy fence only before its next wait (records/kda_forward_portfolio_multishape/plan.md); the same fence before the wait.
                    txl.ptx[FENCE_ASYNC]()
                    with txl.if_(li >= 4), txl.then_():
                        mk.take(l_w1, li - 4, at=(li & 3, ((li - 4) >> 2) & 1), owns=kt_slot)
                    txl.ptx[FENCE_ASYNC]()
                    _rng_end(tk)
                    tk = _rng("prep-kt")
                    ktq = s_kt[li & 3]
                    for t in range(8):
                        for p in range(2):
                            txl.ptx.mul.rn.bf16x2(sc[p], ew[2 * t + p], pfw[p])
                            txl.ptx.mul.rn.bf16x2(oa[p], kws[2 * t + p], sc[p])
                        txl.ptx["st.shared.v2.b32"](ktq.ptr_to(rowbase + t, k0), oa[0], oa[1])
                    txl.ptx[FENCE_ASYNC]()
                    txl.ptx.bar.sync(bar_id, txl.uint32(128))
                    with txl.if_(tidp == 0), txl.then_():
                        with txl.if_(li >= PDONE_SLOTS - 2), txl.then_():
                            mk.take(l_sfree, li - (PDONE_SLOTS - 2), at=(
                                (li + 2) & (PDONE_SLOTS - 1), ((li - (PDONE_SLOTS - 2)) >> 4) & 1
                            ), owns=())
                        # The operand tiles, and on to the solver and the W1 MMA: K^T, and this group's read of
                        # the constants slot (the aux warp reloads it after the solver's m_bdone).
                        mk.give(l_tiles, li, at=(li & 1,), owns=(*ab_slot, kt_slot, *beta_slot(slot8, "ha")))
                        mk.give(l_raw_empty, li, at=(stage,), owns=(W(s_q[stage]), W(s_k[stage])))
                        mk.give(l_pdone, li, at=(li & (PDONE_SLOTS - 1),), owns=outputs(li, "prep"))
                    mk.give(launcher, li, owns=bslot_cols)
                _rng_end(tk)

        with rdo:
            tid1 = txl.tid_in_role()
            lanebits = (tid1 << 16) & 0x600000
            wid1 = txl.warp_id_in_role()
            with txl.if_(wid1 == 0), txl.then_():
                txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                    txl.address_of(s_tmem_addr[0]), txl.uint32(TMEM1_COLS)
                )
            tm = _tmem_preamble(s_tmem_addr, BAR_TMEM_N1)

            blk1 = wid1 & 1
            is_x = wid1 < 2
            i_row = blk1 * 16 + lane
            active = lane < 16
            col_a = txl.int32(32) - blk1 * 32
            av = txl.alloc_local([32], "float32")
            zv = txl.alloc_local([16], "float32")
            knv = txl.alloc_local([32], "float32")
            pw = txl.alloc_local([16], "uint32")

            def select_tree(src, base, n):
                """src[base + lane] for lane < n (dynamic register index by a select chain)."""
                v = txl.local_scalar("float32", init=src[base])
                for c in range(1, n):
                    txl.assign(v, txl.Select(lane == c, src[base + c], v))
                return v

            def apass(li):
                """Read the A chain of item li: L rows (+ k norms) -> s_l / s_kn slot li&3 ; Aqk rows (+ q norms) -> global."""
                aslot = li & 1
                lslot = li & 3
                with mk.task("front_apass", li):
                    tk = _rng("rdo-wait-akk")
                    slot8 = li & (NSLOT - 1)
                    # The A columns, and the prep group's relays (K^T, its constants read).
                    relays = (W(s_kt[li & 3]), *beta_slot(slot8, "ha"))
                    mk.take(l_akk, li, at=(aslot, (li >> 1) & 1), owns=(a_cols(aslot), *relays))
                    l_slot = (W(s_l[lslot]), W(s_kn[lslot, :]))
                    mk.take(launcher, li, owns=(W(s_l.buf[lslot, 0 : keep_hi(li < 4, 0, C)]),
                                                W(s_kn[lslot, 0 : keep_hi(li < 4, 0, C)])))
                    with txl.if_(li >= 4), txl.then_():
                        mk.take(l_lfree, li - 4, at=(lslot, ((li >> 2) - 1) & 1), owns=l_slot)
                    mk.take(l_beta, li, at=(slot8, (li >> 3) & 1), owns=beta_slot(slot8, "bt"))
                    mk.take(launcher, li, owns=outputs(li, "apass"))
                    _rng_end(tk)
                    # Repair: the A chain's commit is observed by the wait above; the loads below follow
                    # tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.2).
                    txl.ptx[FENCE_AFTER]()
                    tk = _rng("rdo-apass")
                    txl.ptx[TC_LD32](
                        *(av[i] for i in range(32)),
                        _taddr(tm, TM_A + TM_A_STRIDE * aslot + col_a, lanebits),
                    )
                    with txl.if_(wid1 == 3), txl.then_():
                        txl.ptx[TC_LD16](
                            *(zv[i] for i in range(16)),
                            _taddr(tm, TM_A + TM_A_STRIDE * aslot + ROW_QZ1, lanebits),
                        )
                    txl.ptx[WAIT_LD]()
                    # Repair: the loads are waited; fence them before the join that the m_afree arrive follows
                    # (PTX 9.7.17.6.4.4).
                    txl.ptx[FENCE_BEFORE]()

                    dsel = txl.local_scalar("float32")
                    with txl.if_(wid1 == 0), txl.then_():
                        txl.assign(dsel, select_tree(av, 0, 16))
                    with txl.if_((wid1 == 1) | (wid1 == 2)), txl.then_():
                        txl.assign(dsel, select_tree(av, 16, 16))
                    with txl.if_(wid1 == 3), txl.then_():
                        txl.assign(dsel, select_tree(zv, 0, 16))
                    nrm = txl.local_scalar("float32")
                    txl.ptx.rsqrt.approx.ftz.f32(nrm, dsel + txl.float32(1e-6))
                    with txl.if_(active), txl.then_():
                        with txl.if_(is_x):
                            with txl.then_():
                                txl.ptx.st.shared.f32(txl.address_of(s_kn[lslot, i_row]), nrm)
                            with txl.else_():
                                txl.ptx.st.global_.f32(
                                    vec.ptr_to(
                                        [
                                            it64(li) * txl.int64(VEC_F32)
                                            + txl.int64(D)
                                            + txl.cast(i_row, "int64")
                                        ]
                                    ),
                                    nrm,
                                )
                    txl.ptx.bar.sync(txl.uint32(BAR_RDO), txl.uint32(128))
                    rbase = (it64(li) * txl.int64(C) + txl.cast(i_row, "int64")) * txl.int64(C)
                    with txl.if_(active), txl.then_():
                        with txl.if_(is_x):
                            with txl.then_():
                                bi = txl.local_scalar("float32")
                                txl.ptx.ld.shared.f32(bi, txl.address_of(s_bt[li & (NSLOT - 1), i_row]))
                                coef = bi * nrm
                                for p_ in range(8):
                                    txl.ptx["ld.shared.v4.f32"](
                                        knv[4 * p_],
                                        knv[4 * p_ + 1],
                                        knv[4 * p_ + 2],
                                        knv[4 * p_ + 3],
                                        txl.address_of(s_kn[lslot, 4 * p_]),
                                    )
                                prod = txl.local_scalar("uint64")
                                for p_ in range(16):
                                    j0 = 2 * p_
                                    txl.ptx.mul.rn.f32x2(
                                        prod, _f2(knv[j0], knv[j0 + 1]), _f2(coef, coef)
                                    )
                                    txl.ptx.mul.rn.f32x2(
                                        prod,
                                        _f2(txl.cuda.float2_x(prod), txl.cuda.float2_y(prod)),
                                        _f2(av[j0], av[j0 + 1]),
                                    )
                                    v0 = txl.Select(
                                        txl.int32(j0) < i_row, txl.cuda.float2_x(prod), txl.float32(0.0)
                                    )
                                    v1 = txl.Select(
                                        txl.int32(j0 + 1) < i_row,
                                        txl.cuda.float2_y(prod),
                                        txl.float32(0.0),
                                    )
                                    _pack_bf16x2(pw[p_], v0, v1)
                                sl = s_l[lslot]
                                for q_ in range(4):
                                    txl.ptx["st.shared.v4.b32"](
                                        sl.ptr_to(i_row, 8 * q_),
                                        pw[4 * q_],
                                        pw[4 * q_ + 1],
                                        pw[4 * q_ + 2],
                                        pw[4 * q_ + 3],
                                    )
                            with txl.else_():
                                for p_ in range(16):
                                    j0 = 2 * p_
                                    v0 = txl.Select(txl.int32(j0) <= i_row, av[j0], txl.float32(0.0))
                                    v1 = txl.Select(
                                        txl.int32(j0 + 1) <= i_row, av[j0 + 1], txl.float32(0.0)
                                    )
                                    _pack_bf16x2(pw[p_], v0, v1)
                                for q_ in range(2):
                                    txl.ptx.st.global_.L2__evict_last.v8.b32(
                                        aqk_g.ptr_to([rbase + q_ * 16]),
                                        *(pw[8 * q_ + j] for j in range(8)),
                                    )
                    txl.ptx.bar.sync(txl.uint32(BAR_RDO), txl.uint32(128))
                    with txl.if_(tid1 == 0), txl.then_():
                        mk.give(l_afree, li, at=(aslot,), owns=a_cols(aslot))
                        mk.give(l_lready, li, at=(lslot,), owns=(*l_slot, *beta_slot(slot8, "bt"), *relays))
                    with txl.if_(tid1 == 0), txl.then_():
                        mk.give(l_pdone, li, at=(li & (PDONE_SLOTS - 1),), owns=outputs(li, "apass"))
                _rng_end(tk)

            def w1_readout(lw):
                """W1' fp32 [k][i] of item lw (lane k) -> bf16 row k of the global tile w1_g[it][k][i]."""
                wslot = lw & 3
                with mk.task("front_w1_readout", lw):
                    tk = _rng("rdo-wait-w1")
                    mk.take(l_w1, lw, at=(wslot, (lw >> 2) & 1), owns=w1_cols(wslot))
                    mk.take(launcher, lw, owns=outputs(lw, "w1"))
                    _rng_end(tk)
                    # Repair: as in the A pass.
                    txl.ptx[FENCE_AFTER]()
                    tk = _rng("rdo-w1")
                    txl.ptx[TC_LD32](
                        *(av[i] for i in range(32)), _taddr(tm, TM_W1 + 32 * wslot, lanebits)
                    )
                    txl.ptx[WAIT_LD]()
                    # Repair: as in the A pass (m_w1free; the last ones also precede the deallocation).
                    txl.ptx[FENCE_BEFORE]()
                    for p_ in range(16):
                        _pack_bf16x2(pw[p_], av[2 * p_], av[2 * p_ + 1])
                    wbase = (it64(lw) * txl.int64(D) + txl.cast(tid1, "int64")) * txl.int64(C)
                    for p_ in range(2):
                        txl.ptx.st.global_.L2__evict_last.v8.b32(
                            w1_g.ptr_to([wbase + p_ * 16]), *(pw[8 * p_ + j] for j in range(8))
                        )
                    txl.ptx.bar.sync(txl.uint32(BAR_RDO), txl.uint32(128))
                    with txl.if_(tid1 == 0), txl.then_():
                        mk.give(l_w1free, lw, at=(wslot,), owns=w1_cols(wslot))
                    with txl.if_(tid1 == 0), txl.then_():
                        mk.give(l_pdone, lw, at=(lw & (PDONE_SLOTS - 1),), owns=outputs(lw, "w1"))
                _rng_end(tk)

            with txl.serial(n_cta) as li:
                with txl.if_(li >= W1_LAG), txl.then_():
                    w1_readout(li - W1_LAG)
                apass(li)
            for kk in range(W1_LAG, 0, -1):
                with txl.if_(n_cta >= kk), txl.then_():
                    w1_readout(n_cta - kk)
            txl.cuda.warpgroup_sync(BAR_RDO)
            with txl.if_(wid1 == 0), txl.then_():
                txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
                txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                    txl.cast(tm[0], "uint32"), txl.uint32(TMEM1_COLS)
                )

        with solve:
            sidx = txl.warp_id_in_role()

            def ldm_x4(insn, dst, av_, base_row, base_col):
                lm = lane >> 3
                row = base_row + (lane & 7) + (lm & 1) * 8
                col = base_col + (lm >> 1) * 8
                txl.ptx[insn](dst[0], dst[1], dst[2], dst[3], av_.ptr_to(row, col))

            def stm_x4(src, av_, base_row, base_col):
                lm = lane >> 3
                row = base_row + (lane & 7) + (lm & 1) * 8
                col = base_col + (lm >> 1) * 8
                txl.ptx[STM_X4](av_.ptr_to(row, col), src[0], src[1], src[2], src[3])

            def neg_pack(dst_word, a, b):
                neg = txl.local_scalar("uint64")
                txl.ptx.sub.rn.f32x2(neg, _f2(txl.float32(0.0), txl.float32(0.0)), _f2(a, b))
                _pack_bf16x2(dst_word, txl.cuda.float2_x(neg), txl.cuda.float2_y(neg))

            def mma_k8_zero(acc, a, b):
                txl.ptx[MMA_K8](
                    acc[0],
                    acc[1],
                    acc[2],
                    acc[3],
                    a[0],
                    a[1],
                    b[0],
                    txl.float32(0.0),
                    txl.float32(0.0),
                    txl.float32(0.0),
                    txl.float32(0.0),
                )

            def mma_k16(acc, a, b, acc_off, b_off, accumulate):
                cc = [acc[acc_off + i] for i in range(4)] if accumulate else [txl.float32(0.0)] * 4
                txl.ptx[MMA_K16](
                    *(acc[acc_off + i] for i in range(4)),
                    a[0],
                    a[1],
                    a[2],
                    a[3],
                    b[b_off],
                    b[b_off + 1],
                    *cc,
                )

            def invert_diag_8x8(av_, block8):
                r = block8 + (lane & 7)
                words = txl.alloc_local([4], "uint32")
                txl.ptx["ld.shared.v4.b32"](
                    words[0], words[1], words[2], words[3], av_.ptr_to(r, block8)
                )
                row = [txl.local_scalar("float32") for _ in range(8)]
                for p in range(4):
                    unpack(row, p, words[p])
                for i in range(8):
                    with txl.if_((lane & 7) == i), txl.then_():
                        txl.assign(row[i], txl.float32(1.0))
                rs = txl.local_scalar("float32")
                pv = txl.local_scalar("uint32")
                for src in range(7):
                    txl.ptx.neg.f32(rs, row[src])
                    for i in range(7):
                        if i < src:
                            txl.ptx.shfl_sync.idx.b32(
                                pv,
                                txl.reinterpret(row[i], ty="uint32"),
                                txl.uint32(src),
                                txl.uint32(0x181F),
                                txl.uint32(0xFFFFFFFF),
                            )
                            with txl.if_((lane & 7) > src), txl.then_():
                                txl.assign(row[i], row[i] + rs * txl.reinterpret(pv, ty="float32"))
                    with txl.if_((lane & 7) > src), txl.then_():
                        txl.assign(row[src], rs)
                for p in range(4):
                    _pack_bf16x2(words[p], row[2 * p], row[2 * p + 1])
                txl.ptx["st.shared.v4.b32"](
                    av_.ptr_to(r, block8), words[0], words[1], words[2], words[3]
                )

            def inverse_8_to_16(av_, b16):
                a = txl.alloc_local([2], "uint32")
                b = txl.alloc_local([1], "uint32")
                acc = txl.alloc_local([4], "float32")
                dm = txl.local_scalar("uint32")
                cm = txl.local_scalar("uint32")
                txl.ptx[LDM_X1](dm, av_.ptr_to(b16 + 8 + (lane & 7), b16 + 8))
                txl.ptx[LDM_X1T](cm, av_.ptr_to(b16 + 8 + (lane & 7), b16))
                txl.assign(a[0], dm)
                txl.assign(a[1], dm)
                txl.assign(b[0], cm)
                mma_k8_zero(acc, a, b)
                neg_pack(a[0], acc[0], acc[1])
                neg_pack(a[1], acc[2], acc[3])
                txl.ptx[LDM_X1T](b[0], av_.ptr_to(b16 + (lane & 7), b16))
                mma_k8_zero(acc, a, b)
                _pack_bf16x2(dm, acc[0], acc[1])
                txl.ptx[STM_X1](av_.ptr_to(b16 + 8 + (lane & 7), b16), dm)

            def inverse_16_to_32(av_, b32):
                a = txl.alloc_local([4], "uint32")
                b = txl.alloc_local([4], "uint32")
                acc = txl.alloc_local([8], "float32")
                outw = txl.alloc_local([4], "uint32")
                ldm_x4(LDM_X4, a, av_, b32 + 16, b32 + 16)
                ldm_x4(LDM_X4T, b, av_, b32 + 16, b32)
                mma_k16(acc, a, b, 0, 0, False)
                mma_k16(acc, a, b, 4, 2, False)
                for p in range(4):
                    neg_pack(a[p], acc[2 * p], acc[2 * p + 1])
                ldm_x4(LDM_X4T, b, av_, b32, b32)
                mma_k16(acc, a, b, 0, 0, False)
                mma_k16(acc, a, b, 4, 2, False)
                for p in range(4):
                    _pack_bf16x2(outw[p], acc[2 * p], acc[2 * p + 1])
                stm_x4(outw, av_, b32 + 16, b32)

            sl = s_l[sidx]
            st2 = s_t2[sidx]
            tw = txl.alloc_local([8], "uint32")
            tv = txl.alloc_local([16], "float32")
            bq = txl.alloc_local([16], "float32")
            n_mine = (n_cta - sidx + 3) >> 2
            with txl.serial(n_mine) as ci:
                li = ci * 4 + sidx
                slot8 = li & (NSLOT - 1)
                with mk.task("front_solve", li):
                    tk = _rng("solve-wait-l")
                    # The L slot, the constants read shares (rdo's and the prep group's) and K^T, relayed by rdo.
                    l_slot = (W(sl), W(s_kn[sidx, :]))
                    relays = (*beta_slot(slot8, "bt"), W(s_kt[sidx]), *beta_slot(slot8, "ha"))
                    mk.take(l_lready, li, at=(sidx, ci & 1), owns=(*l_slot, *relays))
                    # The constants reach this warp through rdo's handoff above; this wait hands over nothing.
                    mk.take(l_beta, li, at=(slot8, (li >> 3) & 1), owns=())
                    _rng_end(tk)
                    tk = _rng("solve-inv")
                    invert_diag_8x8(sl, (lane >> 3) * 8)
                    txl.cuda.warp_sync()
                    inverse_8_to_16(sl, 0)
                    inverse_8_to_16(sl, 16)
                    txl.cuda.warp_sync()
                    inverse_16_to_32(sl, 0)
                    txl.cuda.warp_sync()
                    _rng_end(tk)
                    tk = _rng("solve-t")

                    kni = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(kni, txl.address_of(s_kn[sidx, lane]))
                    tbase = (it64(li) * txl.int64(C) + txl.cast(lane, "int64")) * txl.int64(C)
                    mk.take(launcher, li, owns=(W(s_t2.buf[sidx, 0 : keep_hi(li < 4, 0, C)]), *outputs(li, "solve")))
                    with txl.if_(li >= 4), txl.then_():
                        mk.take(l_w1, li - 4, at=(sidx, ((li - 4) >> 2) & 1), owns=W(st2))
                    txl.ptx[FENCE_ASYNC]()
                    for half in range(2):
                        c0 = 16 * half
                        txl.ptx["ld.shared.v4.b32"](tw[0], tw[1], tw[2], tw[3], sl.ptr_to(lane, c0))
                        for p in range(4):
                            unpack(tv, p, tw[p])
                        txl.ptx["ld.shared.v4.b32"](tw[0], tw[1], tw[2], tw[3], sl.ptr_to(lane, c0 + 8))
                        for p in range(4):
                            unpack(tv, 4 + p, tw[p])
                        for p in range(4):
                            txl.ptx["ld.shared.v4.f32"](
                                bq[4 * p],
                                bq[4 * p + 1],
                                bq[4 * p + 2],
                                bq[4 * p + 3],
                                txl.address_of(s_bt[slot8, c0 + 4 * p]),
                            )
                        prod = txl.local_scalar("uint64")
                        for p in range(8):
                            txl.ptx.mul.rn.f32x2(
                                prod,
                                _f2(tv[2 * p] * kni, tv[2 * p + 1] * kni),
                                _f2(bq[2 * p], bq[2 * p + 1]),
                            )
                            txl.assign(tv[2 * p], txl.cuda.float2_x(prod))
                            txl.assign(tv[2 * p + 1], txl.cuda.float2_y(prod))
                        for p in range(8):
                            _pack_bf16x2(tw[p], tv[2 * p], tv[2 * p + 1])
                        txl.ptx.st.global_.L2__evict_last.v8.b32(
                            t1_g.ptr_to([tbase + c0]), *(tw[p] for p in range(8))
                        )
                        for p in range(4):
                            txl.ptx["ld.shared.v4.f32"](
                                bq[4 * p],
                                bq[4 * p + 1],
                                bq[4 * p + 2],
                                bq[4 * p + 3],
                                txl.address_of(s_kn[sidx, c0 + 4 * p]),
                            )
                        for p in range(8):
                            txl.ptx.mul.rn.f32x2(
                                prod, _f2(tv[2 * p], tv[2 * p + 1]), _f2(bq[2 * p], bq[2 * p + 1])
                            )
                            _pack_bf16x2(tw[p % 4], txl.cuda.float2_x(prod), txl.cuda.float2_y(prod))
                            if p % 4 == 3:
                                txl.ptx["st.shared.v4.b32"](
                                    st2.ptr_to(lane, c0 + 8 * (p // 4)), tw[0], tw[1], tw[2], tw[3]
                                )
                    txl.ptx[FENCE_ASYNC]()
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(l_tp, li, at=(sidx,), owns=(W(st2), W(s_kt[sidx])))
                        mk.give(l_lfree, li, at=(sidx,), owns=l_slot)
                        mk.give(l_bdone, li, at=(slot8,), owns=(*beta_slot(slot8, "bt"), *beta_slot(slot8, "ha")))
                        mk.give(l_pdone, li, at=(li & (PDONE_SLOTS - 1),), owns=outputs(li, "solve"))
                _rng_end(tk)

        with mma2:
            tm = _tmem_preamble(s_tmem_addr, BAR_TMEM_N1)
            e = elect_local()
            with txl.serial(n_cta) as li:
                aslot = li & 1
                tk = _rng("mma2-wait-tiles")
                with mk.task("front_mma_a", li):
                    slot8 = li & (NSLOT - 1)
                    relays = (W(s_kt[li & 3]), *beta_slot(slot8, "ha"))
                    ab_slot = (W(s_a[aslot]), W(s_b[aslot]))
                    mk.take(l_tiles, li, at=(aslot, (li >> 1) & 1), owns=(*ab_slot, *relays))
                    mk.take(launcher, li, owns=tmem(TM_A + TM_A_STRIDE * aslot, keep_hi(li < 2, 0, TM_A_STRIDE)))
                    with txl.if_(li >= 2), txl.then_():
                        mk.take(l_afree, li - 2, at=(aslot, ((li >> 1) - 1) & 1), owns=a_cols(aslot))
                    _rng_end(tk)
                    # Repair: the A columns are handed over by rdo's thread arrival; the MMA that overwrites them
                    # follows tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.4).
                    txl.ptx[FENCE_AFTER]()
                    tk = _rng("mma2-A")
                    _chain(
                        tm[0] + TM_A + TM_A_STRIDE * aslot,
                        s_a[aslot],
                        s_b[aslot],
                        IDESC_M64_N80,
                        False,
                        e,
                    )
                    mk.give(l_akk, li, at=(aslot,), completion="tcgen05",
                            owns=(a_cols(aslot), *ab_slot, *relays), pred=elect())
                    _rng_end(tk)

        with mma3:
            tm = _tmem_preamble(s_tmem_addr, BAR_TMEM_N1)
            e = elect_local()
            with txl.serial(n_cta) as lw:
                wslot = lw & 3
                tk = _rng("mma3-wait-tp")
                with mk.task("front_mma_w1", lw):
                    ops = (W(s_t2[wslot]), W(s_kt[wslot]))
                    mk.take(l_tp, lw, at=(wslot, (lw >> 2) & 1), owns=ops)
                    mk.take(launcher, lw, owns=tmem(TM_W1 + 32 * wslot, keep_hi(lw < 4, 0, 32)))
                    with txl.if_(lw >= 4), txl.then_():
                        mk.take(l_w1free, lw - 4, at=(wslot, ((lw >> 2) - 1) & 1), owns=w1_cols(wslot))
                    _rng_end(tk)
                    # Repair: as for the A chain.
                    txl.ptx[FENCE_AFTER]()
                    tk = _rng("mma3-W1")
                    _chain(tm[0] + TM_W1 + 32 * wslot, s_kt[wslot], s_t2[wslot], IDESC_N32_TA, False, e)
                    mk.give(l_w1, lw, at=(wslot,), completion="tcgen05", owns=(w1_cols(wslot), *ops), pred=elect())
                    _rng_end(tk)

        with tma:
            for m_ in (q_map, k_map, g_map):
                txl.ptx.prefetch.tensormap(txl.address_of(m_))
            st_rawp = txl.PipelineState(STAGES1, phase=1)
            st_gp = txl.PipelineState(GSTAGES, phase=1)

            with txl.serial(n_cta) as li:
                it = item_of(li)
                head = it % H
                tok0 = (it // H) * C
                with mk.task("front_load", li):
                    tk = _rng("tma-wait-empty")
                    raw = (W(s_q[st_rawp.stage]), W(s_k[st_rawp.stage]))
                    mk.take(l_raw_empty, li - STAGES1, at=(st_rawp.stage, st_rawp.phase), owns=raw)
                    mk.take(launcher, li, owns=(R(q_v[tok0 : tok0 + C, head, :]), R(k_v[tok0 : tok0 + C, head, :]),
                                                R(g_v[tok0 : tok0 + C, head, :])))
                    _rng_end(tk)
                    with txl.if_(elected()), txl.then_():
                        mk.give(l_raw_full, li, at=(st_rawp.stage,), completion="target", tx=2 * C * D * 2, owns=())
                        for d in (0, 64):
                            for m_, tile in ((q_map, s_q), (k_map, s_k)):
                                txl.ptx[TMA_G2S_HINT](
                                    tile[st_rawp.stage].ptr_to(0, d),
                                    txl.address_of(m_),
                                    txl.int32(d),
                                    tok0,
                                    head,
                                    p_raw.full.ptr_to([st_rawp.stage]),
                                    txl.uint64(0x12F0000000000000),
                                )
                        mk.give(l_raw_full, li, at=(st_rawp.stage,), completion="target", owns=raw)
                    tk = _rng("tma-wait-gempty")
                    mk.take(l_g_empty, li - GSTAGES, at=(st_gp.stage, st_gp.phase), owns=W(s_g[st_gp.stage]))
                    _rng_end(tk)
                    with txl.if_(elected()), txl.then_():
                        mk.give(l_g_full, li, at=(st_gp.stage,), completion="target", tx=C * D * 2, owns=())
                        for d in (0, 64):
                            txl.ptx[TMA_G2S_HINT](
                                s_g[st_gp.stage].ptr_to(0, d),
                                txl.address_of(g_map),
                                txl.int32(d),
                                tok0,
                                head,
                                p_g.full.ptr_to([st_gp.stage]),
                                txl.uint64(0x12F0000000000000),
                            )
                        mk.give(l_g_full, li, at=(st_gp.stage,), completion="target", owns=W(s_g[st_gp.stage]))
                st_gp.advance()
                st_rawp.advance()

        with aux:
            bw = txl.local_scalar("uint16")

            def load_beta(cc, recycled):
                """b = sigmoid(beta) of the item's 32 tokens, and the gate constants ha / hadt[k] of its head."""
                with mk.task("front_beta", cc):
                    it_ = item_of(cc)
                    head_ = it_ % H
                    slot_ = cc & (NSLOT - 1)
                    slot_all = (*beta_slot(slot_, "bt", W), *beta_slot(slot_, "ha", W))
                    if recycled:
                        # The solver returns the slot once its readers are done (rdo's and the prep group's
                        # shares relayed with its own).
                        tk = _rng("aux-wait-bdone")
                        mk.take(l_bdone, cc - NSLOT, at=(slot_, ((cc - NSLOT) >> 3) & 1), owns=slot_all)
                        _rng_end(tk)
                    else:
                        mk.take(launcher, cc, owns=slot_all)
                    tok0_ = (it_ // H) * C
                    mk.take(launcher, cc, owns=(R(beta_v[tok0_ : tok0_ + C, head_]), R(a_log[head_ : head_ + 1]),
                                                R(dt_bias[head_ * D : head_ * D + D])))
                    tok = txl.cast((it_ // H) * C + lane, "int64")
                    txl.ptx.ld.global_.u16(
                        bw, beta.ptr_to([tok * txl.int64(H) + txl.cast(head_, "int64")])
                    )
                    a_h = txl.local_scalar("float32")
                    txl.ptx.ld.global_.f32(a_h, a_log.ptr_to([head_]))
                    dt4 = txl.alloc_local([4], "float32")
                    txl.ptx["ld.global.v4.f32"](
                        dt4[0], dt4[1], dt4[2], dt4[3], dt_bias.ptr_to([head_ * D + lane * 4])
                    )
                    bf = txl.reinterpret(txl.cast(bw, "uint32") << txl.uint32(16), ty="float32")
                    tb = txl.local_scalar("float32")
                    txl.ptx.tanh.approx.f32(tb, bf * txl.float32(0.5))
                    txl.ptx.st.shared.f32(
                        txl.address_of(s_bt[slot_, lane]), tb * txl.float32(0.5) + txl.float32(0.5)
                    )
                    txl.ptx.ex2.approx.ftz.f32(a_h, a_h * txl.float32(LOG2E))
                    ha = txl.local_scalar("float32", init=a_h * txl.float32(0.5))
                    txl.ptx["st.shared.v4.f32"](
                        txl.address_of(s_hadt[slot_, lane * 4]),
                        ha * dt4[0],
                        ha * dt4[1],
                        ha * dt4[2],
                        ha * dt4[3],
                    )
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.st.shared.f32(txl.address_of(s_ha[slot_, 0]), ha)
                    mk.give(l_beta, cc, at=(slot_,), owns=slot_all)

            for cc0 in range(NSLOT):
                with txl.if_(n_cta > cc0), txl.then_():
                    load_beta(txl.int32(cc0), False)
            with txl.serial(n_cta) as li:
                with txl.if_(li + NSLOT < n_cta), txl.then_():
                    load_beta(li + NSLOT, True)

                with (
                    txl.if_(((li & (SIG_BATCH - 1)) == SIG_BATCH - 1) | (li == n_cta - 1)),
                    txl.then_(),
                ):
                    li0 = li & ~(SIG_BATCH - 1)
                    with mk.task("front_signal", li):
                        tk = _rng("sig-wait")
                        # Each item's global outputs from its four producers; the flags it raises (the split
                        # route's chain kernel polls them).
                        for u in range(SIG_BATCH):
                            with txl.if_(li0 + u <= li), txl.then_():
                                mk.take(l_pdone, li0 + u, at=((li0 + u) & (PDONE_SLOTS - 1), ((li0 + u) >> 4) & 1),
                                        owns=outputs(li0 + u, "all"))
                        flag_words = tuple(
                            W(flags[item_of(li0 + u) : item_of(li0 + u) + keep_hi(li0 + u <= li, 0, 1)])
                            for u in range(SIG_BATCH)
                        )
                        mk.take(launcher, li, owns=flag_words)
                        _rng_end(tk)
                        with txl.if_((do_signal != 0) & (lane == 0)), txl.then_():
                            txl.ptx.fence.acq_rel.gpu()
                            for u in range(SIG_BATCH):
                                with txl.if_(li0 + u <= li), txl.then_():
                                    txl.ptx.red.relaxed.gpu.global_.add.s32(
                                        flags.ptr_to([item_of(li0 + u)]), txl.int32(1)
                                    )
                        txl.cuda.warp_sync()
                        with txl.if_(lane == 0), txl.then_():
                            for u in range(SIG_BATCH):
                                with txl.if_(li0 + u <= li), txl.then_():
                                    mk.give(l_sfree, li0 + u, at=((li0 + u) & (PDONE_SLOTS - 1),), owns=())
                        for u in range(SIG_BATCH):
                            with txl.if_(li0 + u <= li), txl.then_():
                                mk.give(launcher, li, owns=outputs(li0 + u, "all"))
                        mk.give(launcher, li, owns=flag_words)

    return kda_front


def make_chain(H: int, hpc: int = 2, *, backend_config=None):
    """Recurrence kernel: grid = H/hpc, one persistent CTA per group of hpc heads (hpc = 2: the two heads' chains
    are interleaved so that one chain's latency hides behind the other's work, freeing SMs for the concurrent
    front end; hpc = 1: one head per CTA, for head counts that leave the front end enough SMs anyway)."""
    assert H % hpc == 0 and hpc in (1, 2)

    @txl.kernel()
    def kda_chain(
        v: txl.Tensor((txl.int64(),), "bfloat16"),
        state_in: txl.Tensor((txl.int64(),), "float32"),
        state_out: txl.Tensor((txl.int64(),), "float32"),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        vec: txl.Tensor((txl.int64(),), "float32"),
        kbar_g: txl.Tensor((txl.int64(),), "bfloat16"),
        qt_g: txl.Tensor((txl.int64(),), "bfloat16"),
        t1_g: txl.Tensor((txl.int64(),), "bfloat16"),
        aqk_g: txl.Tensor((txl.int64(),), "bfloat16"),
        w1_g: txl.Tensor((txl.int64(),), "bfloat16"),
        v_map: txl.Ptr(txl.TensorMap),
        kbar_map: txl.Ptr(txl.TensorMap),
        qt_map: txl.Ptr(txl.TensorMap),
        t1_map: txl.Ptr(txl.TensorMap),
        aqk_map: txl.Ptr(txl.TensorMap),
        w1_map: txl.Ptr(txl.TensorMap),
        o_map: txl.Ptr(txl.TensorMap),
        flags: txl.Tensor((txl.int64(),), "int32"),
        scale: "float32",
        num_chunks: "int32",
        flag_from: "int32",
        flag_target: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=H // hpc, block=24 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        for buf in (v, out, kbar_g, qt_g, t1_g, aqk_g, w1_g):
            txl.keep_alive(buf.ptr_to([0]))

        pair = txl.cta_id()
        head0 = pair * hpc
        tid = txl.thread_id()
        lane = txl.lane_id()

        sp = txl.specialize()

        st = sp.role("st", warps=list(range(16)), regs=88)
        epi = sp.role("epi", warps=[16, 17, 18, 19], regs=88)
        mma = sp.role("mma", warps=[20, 21], regs=40)
        tma = sp.role("tma", warps=[22], regs=40)
        idle = sp.role("idle", warps=[23], regs=40)

        smem = txl.smem_pool()
        s_tmem_addr = smem.alloc((1,), "int32", align=4)
        p_ring = txl.Pipeline(smem, STAGES2, full="tma", empty="tcgen05", init_empty=1)
        m_snap = txl.MBarrier(smem, 2)
        m_decay = txl.MBarrier(smem, 2)
        m_u = txl.TCGen05Bar(smem, 2)
        m_ub = txl.MBarrier(smem, 2)
        m_s = txl.TCGen05Bar(smem, 2)
        m_o = txl.TCGen05Bar(smem, 2)
        m_ofree = txl.MBarrier(smem, 2)
        m_dfree = txl.MBarrier(smem, STAGES2)
        for bar, cnt in (
            (m_snap, 2),
            (m_decay, 2),
            (m_u, 1),
            (m_ub, 1),
            (m_s, 1),
            (m_o, 1),
            (m_ofree, 1),
            (m_dfree, 1),
        ):
            bar.init(cnt)

        s_v = smem.alloc((STAGES2, C, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_kbar = smem.alloc((STAGES2, C, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_qt = smem.alloc((STAGES2, C, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_w1 = smem.alloc((STAGES2, D, C), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM)
        s_t1 = smem.alloc((STAGES2, C, C), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM)
        s_aqkT = smem.alloc((STAGES2, C, C), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM)
        s_dec = smem.alloc((STAGES2, D), "float32", align=16)
        s_qn = smem.alloc((STAGES2, C), "float32", align=16)
        s_o = smem.alloc((2, C, D), "bfloat16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_qne = smem.alloc((4, C), "float32", align=16)

        launcher = mk.link()
        l_full = mk.link(mk.contracts.Mbarrier, p_ring.full)
        l_empty = mk.link(mk.contracts.Mbarrier, p_ring.empty)
        l_snap = mk.link(mk.contracts.Mbarrier, m_snap)
        l_decay = mk.link(mk.contracts.Mbarrier, m_decay)
        l_u = mk.link(mk.contracts.Mbarrier, m_u)
        l_ub = mk.link(mk.contracts.Mbarrier, m_ub)
        l_s = mk.link(mk.contracts.Mbarrier, m_s)
        l_o = mk.link(mk.contracts.Mbarrier, m_o)
        l_ofree = mk.link(mk.contracts.Mbarrier, m_ofree)
        l_dfree = mk.link(mk.contracts.Mbarrier, m_dfree)
        l_stored = mk.link(mk.contracts.BulkGroup)

        T_tok = num_chunks * C
        v_v = txl.decl_tensor((T_tok, H, D), "bfloat16", data=v.data)
        out_v = txl.decl_tensor((T_tok, H, D), "bfloat16", data=out.data)
        si_v = txl.decl_tensor((H, D, D), "float32", data=state_in.data)
        so_v = txl.decl_tensor((H, D, D), "float32", data=state_out.data)

        def tmem(lo, width, access=W):
            """Tensor Memory columns [lo, lo + width) of all 128 lanes."""
            return access((s_tmem_addr, 0, 128, lo, lo + width))

        def keep_hi(keep, lo, hi):
            if isinstance(keep, bool):
                return hi if keep else lo
            return txl.if_then_else(keep, hi, lo)

        def stage_tiles(stage, access=W):
            return tuple(access(a[stage]) for a in (s_v, s_kbar, s_qt, s_w1, s_t1, s_aqkT))

        def stage_vec(stage, access=W):
            return (access(s_dec[stage, :]), access(s_qn[stage, :]))

        def scratch(itp):
            """The front's global outputs of item itp, which the ring's TMA reads (W: the idle warp discards them)."""
            t = txl.cast(itp, "int64")
            return (
                W(kbar_g[t * (C * D) : (t + 1) * (C * D)]),
                W(qt_g[t * (C * D) : (t + 1) * (C * D)]),
                W(w1_g[t * (C * D) : (t + 1) * (C * D)]),
                W(t1_g[t * (C * C) : (t + 1) * (C * C)]),
                W(aqk_g[t * (C * C) : (t + 1) * (C * C)]),
                W(vec[t * VEC_F32 : (t + 1) * VEC_F32]),
            )

        def qne(c, h, keep=True):
            slot = (c & 1) * 2 + h
            return W(s_qne[slot, 0 : keep_hi(keep, 0, C)])

        # The ring's first round is the launch's: its stages start empty.
        for slot in range(STAGES2):
            mk.give(l_empty, slot - STAGES2, at=(slot, 1), completion="init",
                    owns=stage_tiles(slot) + stage_vec(slot))

        with txl.if_(tid == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        def elect():
            return txl.cuda.elect_sync()

        def elected():
            return txl.cuda.elect_sync() != txl.uint32(0)

        def elect_local():
            e = txl.local_scalar("uint32")
            txl.assign(e, txl.cuda.elect_sync())
            return e

        def snapshot_quarter(tm, tm_s, tm_sb, c0, lanebits, stage, sv, sw, dvec, arrive_snap):
            """Lanes = v.  Columns [c0, c0+32) of ST(h): bf16 copy -> TM_SB(h) columns [c0/2, c0/2+16), then ST *= D
            (in place).  arrive_snap(): called once the packed copy is stored (before the decay)."""
            txl.ptx[TC_LD32](*(sv[i] for i in range(32)), _taddr(tm, tm_s + c0, lanebits))
            for vec_ in range(4):
                txl.ptx["ld.shared.v4.f32"](
                    dvec[vec_ * 4],
                    dvec[vec_ * 4 + 1],
                    dvec[vec_ * 4 + 2],
                    dvec[vec_ * 4 + 3],
                    txl.address_of(s_dec[stage, c0 + vec_ * 4]),
                )
            txl.ptx[WAIT_LD]()
            for p in range(16):
                _pack_bf16x2(sw[p], sv[2 * p], sv[2 * p + 1])
            txl.ptx[TC_ST16](_taddr(tm, tm_sb + c0 // 2, lanebits), *(sw[i] for i in range(16)))
            if arrive_snap is not None:
                txl.ptx[WAIT_ST]()
                arrive_snap()
            for p in range(8):
                prod = txl.local_scalar("uint64")
                txl.ptx.mul.rn.f32x2(
                    prod, _f2(sv[2 * p], sv[2 * p + 1]), _f2(dvec[2 * p], dvec[2 * p + 1])
                )
                txl.assign(sv[2 * p], txl.cuda.float2_x(prod))
                txl.assign(sv[2 * p + 1], txl.cuda.float2_y(prod))
            for vec_ in range(4):
                txl.ptx["ld.shared.v4.f32"](
                    dvec[vec_ * 4],
                    dvec[vec_ * 4 + 1],
                    dvec[vec_ * 4 + 2],
                    dvec[vec_ * 4 + 3],
                    txl.address_of(s_dec[stage, c0 + 16 + vec_ * 4]),
                )
            for p in range(8):
                prod = txl.local_scalar("uint64")
                txl.ptx.mul.rn.f32x2(
                    prod, _f2(sv[16 + 2 * p], sv[16 + 2 * p + 1]), _f2(dvec[2 * p], dvec[2 * p + 1])
                )
                txl.assign(sv[16 + 2 * p], txl.cuda.float2_x(prod))
                txl.assign(sv[16 + 2 * p + 1], txl.cuda.float2_y(prod))
            txl.ptx[TC_ST32](_taddr(tm, tm_s + c0, lanebits), *(sv[i] for i in range(32)))

        with st:
            wid_all = txl.warp_id_in_role()
            h = wid_all >> 3
            half = (wid_all >> 2) & 1
            bar_id = (
                txl.uint32(BAR_ST[0])
                + txl.cast(h, "uint32") * txl.uint32(BAR_ST[2] - BAR_ST[0])
                + txl.cast(half, "uint32") * txl.uint32(BAR_ST[1] - BAR_ST[0])
            )
            tid1 = txl.tid_in_role() & 127
            lanebits = (tid1 << 16) & 0x600000
            tm_s = TM_S0 + 128 * h
            tm_sb = TM_SB0 + 64 * h
            tm_u = TM_U0 + 32 * h
            tm_ub = tm_u
            cbase = half * 64
            with txl.if_(wid_all == 0), txl.then_():
                txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                    txl.address_of(s_tmem_addr[0]), txl.uint32(TMEM2_COLS)
                )
            tm = _tmem_preamble(s_tmem_addr, BAR_TMEM_N2)
            sv = txl.alloc_local([32], "float32")
            sw = txl.alloc_local([16], "uint32")
            dvec = txl.alloc_local([16], "float32")
            sbase = (
                txl.cast(head0 + h, "int64") * txl.int64(D) + txl.cast(tid1, "int64")
            ) * txl.int64(D) + txl.cast(cbase, "int64")
            # This half's state columns and snapshot columns (all 128 lanes: its four warps' quadrants).
            # One task instance per head: both halves (their two 128-thread groups) hold the head's state and
            # snapshot columns; each half's leader arrival is one of the barrier's two.
            st_cols = tmem(tm_s, 128)
            sb_cols = tmem(tm_sb, 64)
            # The lanes and columns this warp loads and stores (its quadrant of its half): what it returns to
            # the launch on its own.
            quad = (wid_all & 3) * 32
            st_quad = W((s_tmem_addr, quad, quad + 32, tm_s + cbase, tm_s + cbase + 64))
            if hpc == 1:
                # head-1 warps have no chain: skip the per-head work but still join the CTA-wide TMEM barriers
                st_if = txl.if_(h < hpc)
                st_if.__enter__()
                st_then = txl.then_()
                st_then.__enter__()
            with mk.task("chain_initial_state", h):
                mk.take(launcher, h, owns=(R(si_v[head0 + h, :, cbase : cbase + 64]), st_quad))
                for s4 in range(2):
                    for vec_ in range(4):
                        txl.ptx["ld.global.L1::no_allocate.L2::evict_first.v8.f32"](
                            *(sv[vec_ * 8 + j] for j in range(8)),
                            state_in.ptr_to([sbase + s4 * 32 + vec_ * 8]),
                        )
                    txl.ptx[TC_ST32](
                        _taddr(tm, tm_s + cbase + s4 * 32, lanebits), *(sv[i] for i in range(32))
                    )
                txl.ptx[WAIT_ST]()
                mk.give(launcher, h, owns=st_quad)
            st_ring = txl.PipelineState(STAGES2, phase=0)
            if hpc == 2:
                with txl.if_(h == 1), txl.then_():
                    st_ring.advance()
            with txl.serial(num_chunks) as c:
                stage = txl.local_scalar("int32", init=st_ring.stage)
                with mk.task("chain_state", c * hpc + h):
                    tk = _rng("st-wait-s")
                    # Chunk 0's state columns come back from the launch (this half wrote them); chunk 0's and
                    # 1's s_qne slots are fresh; later ones come back through the MMA's previous m_s commit.
                    mk.take(launcher, c * hpc + h,
                            owns=(W((s_tmem_addr, quad, quad + 32, tm_s + cbase, tm_s + cbase + keep_hi(c == 0, 0, 64))),
                                  tmem(tm_sb, keep_hi(c == 0, 0, 64)),
                                  qne(c, h, keep=c < 2)))
                    with txl.if_(c > 0), txl.then_():
                        mk.take(l_s, (c - 1) * hpc + h, at=(h, (c - 1) & 1),
                                owns=(st_cols, sb_cols, qne(c, h, keep=c >= 2)))
                    mk.take(l_full, c * hpc + h, at=(stage, st_ring.phase), owns=stage_vec(stage, R))
                    _rng_end(tk)
                    # Repair: the MMA's m_s commit is observed by the wait above; the state columns are then
                    # read by this thread's tcgen05.ld (PTX 9.7.17.6.4.2).
                    txl.ptx[FENCE_AFTER]()
                    with txl.if_((half == 0) & (tid1 < 32)), txl.then_():
                        qv = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(qv, txl.address_of(s_qn[stage, tid1]))
                        txl.ptx.st.shared.f32(txl.address_of(s_qne[(c & 1) * 2 + h, tid1]), qv * scale)
                    tk = _rng("st-snap")

                    def arrive_snap():
                        # Repair: the snapshot stores are waited; fence them before the join (PTX 9.7.17.6.4.4).
                        txl.ptx[FENCE_BEFORE]()
                        txl.ptx.bar.sync(_bid(bar_id), txl.uint32(128))
                        with txl.if_(tid1 == 0), txl.then_():
                            mk.give(l_snap, c * hpc + h, at=(h,), owns=sb_cols)

                    snapshot_quarter(tm, tm_s, tm_sb, cbase, lanebits, stage, sv, sw, dvec, None)
                    snapshot_quarter(
                        tm,
                        tm_s,
                        tm_sb,
                        cbase + 32,
                        lanebits,
                        stage,
                        sv,
                        sw,
                        dvec,
                        arrive_snap,
                    )
                    txl.ptx[WAIT_ST]()

                    txl.ptx[FENCE_ASYNC]()
                    # Repair: as for m_snap.
                    txl.ptx[FENCE_BEFORE]()
                    txl.ptx.bar.sync(_bid(bar_id), txl.uint32(128))
                    with txl.if_(tid1 == 0), txl.then_():
                        mk.give(l_decay, c * hpc + h, at=(h,),
                                owns=(st_cols, *stage_vec(stage, R), qne(c, h)))
                    _rng_end(tk)
                    with txl.if_(half == 0), txl.then_():
                        tk = _rng("st-wait-u")
                        mk.take(l_u, c * hpc + h, at=(h, c & 1), owns=tmem(tm_u, 32))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        _rng_end(tk)
                        tk = _rng("st-ub")
                        txl.ptx[TC_LD32](*(sv[i] for i in range(32)), _taddr(tm, tm_u, lanebits))
                        txl.ptx[WAIT_LD]()
                        for p in range(16):
                            _pack_bf16x2(sw[p], sv[2 * p], sv[2 * p + 1])
                        txl.ptx[TC_ST16](_taddr(tm, tm_ub, lanebits), *(sw[i] for i in range(16)))
                        txl.ptx[WAIT_ST]()
                        # Repair: as for m_snap.
                        txl.ptx[FENCE_BEFORE]()
                        txl.ptx.bar.sync(_bid(bar_id), txl.uint32(128))
                        with txl.if_(tid1 == 0), txl.then_():
                            mk.give(l_ub, c * hpc + h, at=(h,), owns=tmem(tm_u, 32))
                        _rng_end(tk)
                for _ in range(hpc):
                    st_ring.advance()
            with mk.task("chain_final_state", h):
                mk.take(l_s, (num_chunks - 1) * hpc + h, at=(h, (num_chunks - 1) & 1), owns=st_cols)
                mk.take(launcher, h, owns=W(so_v[head0 + h, :, cbase : cbase + 64]))
                # Repair: as after the loop's m_s wait.
                txl.ptx[FENCE_AFTER]()
                for s4 in range(2):
                    txl.ptx[TC_LD32](
                        *(sv[i] for i in range(32)), _taddr(tm, tm_s + cbase + s4 * 32, lanebits)
                    )
                    txl.ptx[WAIT_LD]()
                    for vec_ in range(4):
                        txl.ptx["st.global.L1::no_allocate.L2::evict_first.v8.f32"](
                            state_out.ptr_to([sbase + s4 * 32 + vec_ * 8]),
                            *(sv[vec_ * 8 + j] for j in range(8)),
                        )
                # Repair: the last tcgen05.ld is fenced before the barrier that precedes the deallocation
                # (PTX 9.7.17.6.4.4, 9.7.17.7.1).
                txl.ptx[FENCE_BEFORE]()
            if hpc == 1:
                st_then.__exit__(None, None, None)
                st_if.__exit__(None, None, None)
            txl.ptx.bar.sync(txl.uint32(BAR_DONE2), txl.uint32(BAR_TMEM_N2))
            with txl.if_(wid_all == 0), txl.then_():
                txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
                txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                    txl.cast(tm[0], "uint32"), txl.uint32(TMEM2_COLS)
                )

        with epi:
            tid3 = txl.tid_in_role()
            wq = tid3 >> 5
            lane3 = tid3 & 31
            lanebits3 = (tid3 << 16) & 0x600000
            tm = _tmem_preamble(s_tmem_addr, BAR_TMEM_N2)
            txl.ptx.prefetch.tensormap(txl.address_of(o_map))

            fr = txl.alloc_local([32], "float32")
            qs = txl.alloc_local([8], "float32")
            pk = txl.alloc_local([16], "uint32")

            i_l = ((lane3 >> 4) & 1) * 8 + (lane3 & 7)
            v_l = wq * 32 + ((lane3 >> 3) & 1) * 8
            ci = (lane3 & 3) * 2

            def epilogue(c, h):
                """o[i][v] = scale * qn_i * O^T[v][i] for chunk c of head h (TM_O(h), staging slot h)."""
                j = c * hpc + h
                o_cols = tmem(TM_O0 + 32 * h, 32)
                staging = W(s_o[h])
                with mk.task("chain_output", j):
                    tk = _rng("epi-wait-o")
                    mk.take(l_o, j, at=(h, c & 1), owns=(o_cols, qne(c, h)))
                    _rng_end(tk)
                    # Repair: the MMA's m_o commit is observed by the wait above (PTX 9.7.17.6.4.2).
                    txl.ptx[FENCE_AFTER]()
                    tk = _rng("epi")
                    for hh in range(2):
                        txl.ptx[TC_LD256_X4](
                            *(fr[16 * hh + i] for i in range(16)),
                            _taddr(tm, TM_O0 + 32 * h, lanebits3 + txl.int32(hh << 20)),
                        )
                    for rep in range(4):
                        txl.ptx["ld.shared.v2.f32"](
                            qs[2 * rep],
                            qs[2 * rep + 1],
                            txl.address_of(s_qne[(c & 1) * 2 + h, 8 * rep + ci]),
                        )
                    txl.ptx[WAIT_LD]()
                    # Repair: the O loads are waited; fence them before the join that the m_ofree arrive
                    # follows (PTX 9.7.17.6.4.4).
                    txl.ptx[FENCE_BEFORE]()

                    # The staging tile of chunk c - 1 (head h) returns when its store has read it; the first
                    # chunk's comes from the launch.
                    mk.take(launcher, j, owns=W(s_o.buf[h, 0 : keep_hi(c == 0, 0, C)]))
                    with txl.if_(tid3 == 0), txl.then_():
                        with txl.if_(c > 0):
                            with txl.then_():
                                mk.take(l_stored, j - hpc, at=(hpc - 1, "read"), owns=staging)
                            with txl.else_():
                                txl.ptx[BULK_WAIT_READ](hpc - 1)
                    txl.ptx.bar.sync(txl.uint32(BAR_EPI2), txl.uint32(128))
                    with txl.if_(tid3 == 0), txl.then_():
                        mk.give(l_ofree, j, at=(h,), owns=(o_cols, qne(c, h)))
                    txl.ptx[FENCE_ASYNC]()
                    for hh in range(2):
                        for rep in range(4):
                            for rb in range(2):
                                k = 16 * hh + 4 * rep + 2 * rb
                                _pack_bf16x2(
                                    pk[8 * hh + 2 * rep + rb],
                                    fr[k] * qs[2 * rep],
                                    fr[k + 1] * qs[2 * rep + 1],
                                )
                    ot = s_o[h]
                    for hh in range(2):
                        for r0 in range(2):
                            txl.ptx[STM_X4T](
                                ot.ptr_to(16 * r0 + i_l, 16 * hh + v_l),
                                pk[8 * hh + 4 * r0],
                                pk[8 * hh + 4 * r0 + 1],
                                pk[8 * hh + 4 * r0 + 2],
                                pk[8 * hh + 4 * r0 + 3],
                            )
                    txl.ptx[FENCE_ASYNC]()
                    txl.ptx.bar.sync(txl.uint32(BAR_EPI2), txl.uint32(128))
                    with txl.if_(tid3 == 0), txl.then_():
                        # The output rows are written by the bulk store until the final full wait (Residual):
                        # they stay with this task.
                        mk.take(launcher, j, owns=W(out_v[c * C : c * C + C, head0 + h, :]))
                        for d in (0, 64):
                            txl.ptx[TMA_S2G](
                                txl.address_of(o_map), txl.int32(d), c * C, head0 + h, ot.ptr_to(0, d)
                            )
                        # The store reads the staging tile: an R piece, released on the group's `.read` milestone.
                        mk.give(l_stored, j, owns=R(s_o[h]))
                    _rng_end(tk)

            with txl.serial(num_chunks) as c:
                for hh_ in range(hpc):
                    epilogue(c, txl.int32(hh_))
            with txl.if_(tid3 == 0), txl.then_():
                txl.ptx[BULK_WAIT](0)
            txl.ptx.bar.sync(txl.uint32(BAR_DONE2), txl.uint32(BAR_TMEM_N2))

        with mma:
            tm = _tmem_preamble(s_tmem_addr, BAR_TMEM_N2)
            hm = txl.warp_id_in_role()
            tm_s = TM_S0 + 128 * hm
            tm_u = TM_U0 + 32 * hm
            tm_ub = tm_u
            tm_o = TM_O0 + 32 * hm
            tm_sb = TM_SB0 + 64 * hm
            st_r = txl.PipelineState(STAGES2, phase=0)
            if hpc == 2:
                with txl.if_(hm == 1), txl.then_():
                    st_r.advance()
            e = elect_local()
            if hpc == 1:
                mma_if = txl.if_(hm < hpc)
                mma_if.__enter__()
                mma_then = txl.then_()
                mma_then.__enter__()
            with txl.serial(num_chunks) as c:
                stage = txl.local_scalar("int32", init=st_r.stage)
                j = c * hpc + hm
                with mk.task("chain_mma", j):
                    # U and, on the first chunk, O come from the launch (U: this warp's own A reads of the
                    # previous chunk are pipeline predecessors of the next U MMA).
                    mk.take(launcher, j, owns=(tmem(tm_u, 32), tmem(tm_o, keep_hi(c == 0, 0, 32))))
                    tk = _rng("mma-wait-ring")
                    mk.take(l_full, j, at=(stage, st_r.phase), owns=stage_tiles(stage))
                    _rng_end(tk)
                    tk = _rng("mma-U1")
                    _chain(tm[0] + tm_u, s_v[stage], s_t1[stage], IDESC_N32_TA, False, e)
                    _rng_end(tk)
                    tk = _rng("mma-wait-snap")
                    mk.take(l_snap, j, at=(hm, c & 1), owns=tmem(tm_sb, 64))
                    with txl.if_(c >= 1), txl.then_():
                        mk.take(l_ofree, j - hpc, at=(hm, (c - 1) & 1), owns=(tmem(tm_o, 32), qne(c - 1, hm)))
                    _rng_end(tk)
                    # Repair: the snapshot (and O columns) are handed over by thread arrivals; the MMAs that
                    # read and write them follow tcgen05.fence::after_thread_sync (PTX 9.7.17.6.4.4).
                    txl.ptx[FENCE_AFTER]()
                    tk = _rng("mma-U2O1")
                    _chain(tm[0] + tm_u, tm[0] + tm_sb, s_w1[stage], IDESC_N32_TB_NEG, True, e)
                    mk.give(l_u, j, at=(hm,), completion="tcgen05", owns=tmem(tm_u, 32), pred=elect())
                    _chain(tm[0] + tm_o, tm[0] + tm_sb, s_qt[stage], IDESC_N32, False, e)
                    _rng_end(tk)
                    tk = _rng("mma-wait-ub")
                    mk.take(l_ub, j, at=(hm, c & 1), owns=tmem(tm_u, 32))
                    mk.take(l_decay, j, at=(hm, c & 1),
                            owns=(tmem(tm_s, 128), *stage_vec(stage, R), qne(c, hm)))
                    _rng_end(tk)
                    # Repair: as above.
                    txl.ptx[FENCE_AFTER]()
                    tk = _rng("mma-SO2")
                    _chain(tm[0] + tm_s, tm[0] + tm_ub, s_kbar[stage], IDESC_N128_TB, True, e)
                    mk.give(l_s, j, at=(hm,), completion="tcgen05",
                            owns=(tmem(tm_s, 128), tmem(tm_sb, 64), qne(c - 1, hm, keep=c >= 1)), pred=elect())
                    _chain(tm[0] + tm_o, tm[0] + tm_ub, s_aqkT[stage], IDESC_N32, True, e)
                    mk.give(l_o, j, at=(hm,), completion="tcgen05", owns=(tmem(tm_o, 32), qne(c, hm)),
                            pred=elect())
                    mk.give(l_empty, j, at=(stage,), completion="tcgen05",
                            owns=stage_tiles(stage) + stage_vec(stage, R), pred=elect())
                    mk.give(launcher, j, owns=tmem(tm_u, 32))
                    _rng_end(tk)
                for _ in range(hpc):
                    st_r.advance()
            if hpc == 1:
                mma_then.__exit__(None, None, None)
                mma_if.__exit__(None, None, None)
            txl.ptx.bar.sync(txl.uint32(BAR_DONE2), txl.uint32(BAR_TMEM_N2))

        with tma:
            for m_ in (v_map, kbar_map, qt_map, t1_map, aqk_map, w1_map):
                txl.ptx.prefetch.tensormap(txl.address_of(m_))
            st_p = txl.PipelineState(STAGES2, phase=1)

            ready_upto = txl.local_scalar("int32", init=txl.int32(0))
            n_items = num_chunks * hpc
            with txl.serial(n_items) as j:
                c = j // hpc
                hh = j % hpc
                it = c * H + head0 + hh
                tk = _rng("tma-wait-flag")
                with txl.if_((it >= flag_from) & (j >= ready_upto)), txl.then_():
                    jj = j + lane
                    itl = (jj // hpc) * H + head0 + (jj % hpc)
                    in_range = (jj < n_items) & (itl >= flag_from)
                    fl = txl.local_scalar("int32", init=flag_target)
                    nready = txl.local_scalar("int32", init=txl.int32(0))
                    with txl.while_(nready == 0):
                        with txl.if_(in_range), txl.then_():
                            txl.ptx.ld.acquire.gpu.global_.s32(fl, flags.ptr_to([itl]))
                        ballot = txl.local_scalar("uint32")
                        txl.ptx.vote_sync.ballot.b32(
                            ballot, txl.ptx.pred(fl >= flag_target), txl.uint32(0xFFFFFFFF)
                        )

                        trail = ballot & ~(ballot + txl.uint32(1))
                        txl.assign(nready, txl.cast(txl.popcount(trail), "int32"))
                        with txl.if_(nready == 0), txl.then_():
                            txl.cuda.nano_sleep(txl.uint64(SLOW_WAIT_NS))
                    txl.ptx.fence.proxy.async_.global_()

                    with txl.if_((lane < nready) & in_range), txl.then_():
                        txl.ptx.st.global_.s32(flags.ptr_to([itl]), txl.int32(0))
                    txl.assign(ready_upto, j + nready)
                _rng_end(tk)
                with mk.task("chain_load", j):
                    tk = _rng("tma-wait-empty")
                    with txl.if_(j >= STAGES2), txl.then_():
                        mk.take(l_dfree, j - STAGES2, at=(st_p.stage, ((j - STAGES2) // STAGES2) & 1), owns=())
                    mk.take(l_empty, j - STAGES2, at=(st_p.stage, st_p.phase),
                            owns=stage_tiles(st_p.stage) + stage_vec(st_p.stage))
                    _rng_end(tk)
                    stg = st_p.stage
                    vbase = txl.cast(it, "int64") * txl.int64(VEC_F32)
                    mk.take(launcher, j, owns=(R(v_v[c * C : c * C + C, head0 + hh, :]), *scratch(it)))
                    with txl.if_(elected()), txl.then_():
                        mk.give(l_full, j, at=(stg,), completion="target", tx=TX2, owns=())
                        for d in (0, 64):
                            txl.ptx[TMA_G2S_HINT](
                                s_v[stg].ptr_to(0, d),
                                txl.address_of(v_map),
                                txl.int32(d),
                                c * C,
                                head0 + hh,
                                p_ring.full.ptr_to([stg]),
                                txl.uint64(0x12F0000000000000),
                            )
                            txl.ptx[TMA_G2S](
                                s_kbar[stg].ptr_to(0, d),
                                txl.address_of(kbar_map),
                                txl.int32(d),
                                txl.int32(0),
                                it,
                                p_ring.full.ptr_to([stg]),
                            )
                            txl.ptx[TMA_G2S](
                                s_qt[stg].ptr_to(0, d),
                                txl.address_of(qt_map),
                                txl.int32(d),
                                txl.int32(0),
                                it,
                                p_ring.full.ptr_to([stg]),
                            )
                        txl.ptx[TMA_G2S](
                            s_t1[stg].ptr_to(0, 0),
                            txl.address_of(t1_map),
                            txl.int32(0),
                            txl.int32(0),
                            it,
                            p_ring.full.ptr_to([stg]),
                        )
                        txl.ptx[TMA_G2S](
                            s_aqkT[stg].ptr_to(0, 0),
                            txl.address_of(aqk_map),
                            txl.int32(0),
                            txl.int32(0),
                            it,
                            p_ring.full.ptr_to([stg]),
                        )
                        txl.ptx[TMA_G2S](
                            s_w1[stg].ptr_to(0, 0),
                            txl.address_of(w1_map),
                            txl.int32(0),
                            txl.int32(0),
                            it,
                            p_ring.full.ptr_to([stg]),
                        )
                        txl.ptx[BULK_G2S](
                            txl.address_of(s_dec[stg, 0]),
                            vec.ptr_to([vbase]),
                            txl.uint32(D * 4),
                            p_ring.full.ptr_to([stg]),
                        )
                        txl.ptx[BULK_G2S](
                            txl.address_of(s_qn[stg, 0]),
                            vec.ptr_to([vbase + txl.int64(D)]),
                            txl.uint32(C * 4),
                            p_ring.full.ptr_to([stg]),
                        )
                        mk.give(l_full, j, at=(stg,), completion="target",
                                owns=stage_tiles(stg) + stage_vec(stg) + scratch(it))

                st_p.advance()

        with idle:
            # Scratch is dead as soon as its TMA transfer completes.  Keep destructive L2
            # eviction off the latency-sensitive TMA issuer by having the otherwise-idle
            # warp observe the same full-barrier generation and discard the completed item.
            st_d = txl.PipelineState(STAGES2, phase=0)
            with txl.serial(num_chunks * hpc) as j:
                itp = txl.cast((j // hpc) * H + head0 + (j % hpc), "int64")
                with mk.task("chain_discard", j):
                    mk.take(l_full, j, at=(st_d.stage, st_d.phase), owns=scratch(itp))
                    l64 = txl.cast(lane, "int64")
                    for tile_g, nlines in ((kbar_g, 64), (qt_g, 64), (w1_g, 64)):
                        for base_ in range(0, nlines, 32):
                            txl.ptx["discard.global.L2"](
                                tile_g.ptr_to([itp * txl.int64(C * D) + (l64 + base_) * txl.int64(64)])
                            )
                    for tile_g in (t1_g, aqk_g):
                        with txl.if_(lane < 16), txl.then_():
                            txl.ptx["discard.global.L2"](
                                tile_g.ptr_to([itp * txl.int64(C * C) + l64 * txl.int64(64)])
                            )
                    with txl.if_(lane < 5), txl.then_():
                        txl.ptx["discard.global.L2"](
                            vec.ptr_to([itp * txl.int64(VEC_F32) + l64 * txl.int64(32)])
                        )
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(l_dfree, j, at=(st_d.stage,), completion="thread", owns=())
                    mk.give(launcher, j, owns=scratch(itp))
                st_d.advance()

    return kda_chain
