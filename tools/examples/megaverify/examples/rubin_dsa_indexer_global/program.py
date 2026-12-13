# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Rubin DSA indexer global path port (records/rubin_dsa_indexer_global/plan.md): the score exchange is a Lamport
link with the validity-reporting copy take; the CTA's roles are Tasks."""

import tirx_kernels.tirx_lite as txl
from tirx_harness import megaverify as mk
from tirx_kernels.dsa_indexer.rubin_dsa_indexer import (
    _BACKEND,
    _HC,
    _MMA,
    _TLD32,
    _TMA_3D,
    CMAX,
    FULL,
    NAN_BITS,
    NEG_INF_BITS,
    NQ,
    POS_INF_BITS,
    D,
    H,
    _all,
    _any,
    _ballot,
    _encode_maps,
    _f32,
    _fmax,
    _fmax3,
    _fmin,
    _fmin3,
    _from_ordered,
    _i,
    _ik_begin,
    _ik_end,
    _lds,
    _lds_f32,
    _lds_i32,
    _not_nan,
    _pack64,
    _popc,
    _redux,
    _redux_f32,
    _RowInfo,
    _shfl_bfly,
    _shfl_down,
    _shfl_idx,
    _sts,
    _to_ordered,
    _u32,
    _unpack64,
)

R = Rd = mk.permission.R  # Rd inside _make_global, whose R is the rows per CTA
W, APPEND = mk.permission.W, mk.permission.APPEND

class _Bar(txl.TCGen05Bar):
    """Barrier words of the source's ``bars`` array as the Mbarrier contract names them: a shared view, no
    instruction. Its arrive is the source's ``mbarrier.arrive.shared::cta.b64`` of count 1."""

    def __init__(self, buf, depth):
        self.buf, self.depth = buf, depth
        self._remote_cta_id, self.phase_offset, self.leader = None, 0, None

    def _arrive(self, bar, pred=None, count=None):
        if pred is None and count is None:
            txl.ptx.mbarrier.arrive.shared__cta.b64(bar, txl.uint32(1))
        else:
            super()._arrive(bar, pred=pred, count=count)


class _Scorer:

    def __init__(self, smem, R, halves):
        self.R = R
        self.NCOL = R * H
        self.halves = halves
        self.TMEM_COLS = max(32, 1 << (self.NCOL - 1).bit_length())
        self.ks = smem.alloc((128 * 128,), "bfloat16", align=1024)
        self.qs = smem.alloc((self.NCOL * 128,), "bfloat16", align=1024)
        # The source's six barrier words bars[0..5], at the same offsets; words 1..2 are the per-half commits.
        words = [smem.alloc((n,), "uint64", align=8) for n in (1, 2, 1, 1, 1)]
        self._words = {0: (words[0], 0), 1: (words[1], 0), 2: (words[1], 1), 3: (words[2], 0), 4: (words[3], 0),
                       5: (words[4], 0)}
        self.tslot = smem.alloc((4,), "uint32", align=16)
        self.wsm = smem.alloc((R * 32,), "float32", align=16)
        self.wv = txl.alloc_local((4,), "float32", align=16)
        self.launcher = mk.link()
        self.loaded = [mk.link(mk.contracts.Mbarrier, _Bar(words[0], 1)),
                       mk.link(mk.contracts.Mbarrier, _Bar(words[4], 1))]
        self.scored = mk.link(mk.contracts.Mbarrier, _Bar(words[1], halves))
        self.meta = mk.link(mk.contracts.Mbarrier, _Bar(words[2], 1))
        self.freed = mk.link(mk.contracts.Mbarrier, _Bar(words[3], 1))

    def bar(self, b):
        buf, i = self._words[b]
        return buf.ptr_to([i])

    def k_half(self, d):
        return W(self.ks[d * 128 * 64:(d + 1) * 128 * 64])

    def q_half(self, d):
        return W(self.qs[d * self.NCOL * 64:(d + 1) * self.NCOL * 64])

    def q_rows(self, h):
        """The Q rows the MMAs of row half h read, in both halves of the head dimension."""
        NH = self.NCOL // self.halves
        return tuple(W(self.qs[d * self.NCOL * 64 + h * NH * 64:d * self.NCOL * 64 + (h + 1) * NH * 64])
                     for d in range(2))

    def columns(self, lo, hi, own=W):
        return own((self.tslot, lo, hi))

    def issue_loads(self, kmap, qmap, krow, grp, tid, inputs, meta_count=0, rel_count=0):

        with txl.if_(tid == 32), txl.then_():
            for b in (0, 5) + tuple(range(1, 1 + self.halves)):
                txl.ptx.mbarrier.init.shared.b64(self.bar(b), txl.uint32(1))
            if meta_count:
                txl.ptx.mbarrier.init.shared.b64(self.bar(3), txl.uint32(meta_count))
            if rel_count:
                txl.ptx.mbarrier.init.shared.b64(self.bar(4), txl.uint32(rel_count))
            txl.ptx.fence.mbarrier_init.release.cluster()
            with mk.task("load", 0):
                mk.take(self.launcher, 0, owns=(*inputs, self.k_half(0), self.k_half(1), self.q_half(0),
                                                     self.q_half(1)))
                for d, b in ((0, 0), (1, 5)):
                    txl.ptx[_TMA_3D](
                        self.ks.ptr_to([d * 128 * 64]), txl.address_of(kmap), txl.int32(0),
                        txl.cast(krow, "int32"), txl.int32(d), self.bar(b),
                    )
                    txl.ptx[_TMA_3D](
                        self.qs.ptr_to([d * self.NCOL * 64]), txl.address_of(qmap), txl.int32(0),
                        txl.cast(grp * self.NCOL, "int32"), txl.int32(d), self.bar(b),
                    )
                    # Port: armed after its copies (records/rubin_dsa_indexer_global/plan.md, difference 1).
                    mk.give(self.loaded[d], 0, at=(0, 0), completion="target", tx=(128 + self.NCOL) * 128,
                            owns=(self.k_half(d), self.q_half(d)))

    def alloc_tmem(self, warp, tid, tbase, owner=0):

        with txl.if_(warp == owner), txl.then_(), mk.task("allocate", 0):
            mk.take(self.launcher, 0, owns=W(self.tslot[0:1]))
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(self.tslot[0]), txl.uint32(self.TMEM_COLS)
            )
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.warp_sync()
            # Port: thread 32 reads the address before warp 1 gives it away (plan.md, difference 3).
            with txl.if_(tid == 32), txl.then_():
                txl.ptx.ld.shared.u32(tbase, self.tslot.ptr_to([0]))
            mk.give(self.meta, 0, at=(0, 0), owns=W(self.tslot[0:1]))

    def _w_thread(self, tid, first_tid):
        i = tid - first_tid
        return i, _all(i >= 0, i < self.R * 8)

    def w_piece(self, tid, first_tid):
        """The four weights thread ``tid`` stores, or none."""
        i, ok = self._w_thread(tid, first_tid)
        at = txl.if_then_else(ok, (i // 8) * 32 + (i % 8) * 4, 0)
        return W(self.wsm[at:at + txl.if_then_else(ok, 4, 0)])

    def load_w(self, w, grp, tid, first_tid, task):

        i, ok = self._w_thread(tid, first_tid)
        with txl.if_(ok), txl.then_(), mk.task(*task):
            mk.take(self.launcher, 0, owns=(R(w[grp * self.R + i // 8, (i % 8) * 4:(i % 8) * 4 + 4]),
                                            self.w_piece(tid, first_tid)))
            wv = self.wv
            txl.ptx.ld.global_.v4.f32(wv[0], wv[1], wv[2], wv[3], w.ptr_to([grp * self.R + i // 8, (i % 8) * 4]))

    def store_w(self, tid, first_tid, task):
        i, ok = self._w_thread(tid, first_tid)
        with txl.if_(ok), txl.then_(), mk.task(*task):
            wv = self.wv
            txl.ptx["st.shared.v4.f32"](self.wsm.ptr_to([(i // 8) * 32 + (i % 8) * 4]), wv[0], wv[1], wv[2], wv[3])

    def issue_mma(self, tid, tbase):
        NCOL = self.NCOL
        NH = NCOL // self.halves
        with txl.if_(tid == 32), txl.then_(), mk.task("mma", 0):
            mk.take(self.launcher, 0, owns=self.columns(0, NCOL))
            desc_a = txl.SmemDescriptor()
            desc_a.init(self.ks.ptr_to([0]), ldo=128 * 8, sdo=64, swizzle=3)
            idesc = txl.alloc_local((1,), "uint32")
            txl.cuda.tcgen05.encode_instr_descriptor(
                txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
                b_dtype="bfloat16", M=128, N=NH, K=16, trans_a=False, trans_b=False,
                n_cta_groups=1,
            )
            descs_b = []
            for h in range(self.halves):
                desc_b = txl.SmemDescriptor()
                desc_b.init(self.qs.ptr_to([h * NH * 64]), ldo=NCOL * 8, sdo=64, swizzle=3)
                descs_b.append(desc_b)
            for d, b in ((0, 0), (1, 5)):
                mk.take(self.loaded[d], 0, at=(0, 0), owns=(self.k_half(d), self.q_half(d)))
                txl.ptx.tcgen05.fence__after_thread_sync()
                for h in range(self.halves):
                    for ki in range(4 * d, 4 * d + 4):
                        da = desc_a.desc + txl.cast(ki // 4 * 128 * 8 + 2 * (ki % 4), "uint64")
                        db = descs_b[h].desc + txl.cast(ki // 4 * NCOL * 8 + 2 * (ki % 4), "uint64")
                        txl.ptx[_MMA](
                            tbase + txl.uint32(h * NH), da, db, idesc[0], txl.uint32(0),
                            txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.ptx.pred(1 if ki else 0),
                        )
                    if d == 1:
                        mk.give(self.scored, h, at=(h, 0), completion="tcgen05",
                                owns=(self.columns(h * NH, (h + 1) * NH), *self.q_rows(h)))

    def epilogue(self, rows_of_warp, half_of_warp, emit, meta=False, done_lane=None, meta_owns=()):

        cols = tuple(self.columns(rl * 32, rl * 32 + 32, R) for rl in rows_of_warp)
        mk.take(self.scored, half_of_warp, at=(half_of_warp, 0), owns=cols)
        if meta:
            mk.take(self.meta, 0, at=(0, 0), owns=meta_owns)
        tk_epi = _ik_begin("epilogue")
        txl.ptx.tcgen05.fence__after_thread_sync()
        NR = len(rows_of_warp)
        acc = txl.alloc_local((32 * NR,), "float32")
        wv = txl.alloc_local((32,), "float32", align=16)
        s0 = txl.alloc_local((1,), "uint64")
        s1 = txl.alloc_local((1,), "uint64")
        rp = txl.local_scalar("uint64")
        wp = txl.local_scalar("uint64")
        alo = txl.local_scalar("float32")
        ahi = txl.local_scalar("float32")
        tot = txl.local_scalar("uint64")
        tlo = txl.local_scalar("float32")
        thi = txl.local_scalar("float32")
        res = txl.local_scalar("float32")

        tb_ = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(tb_, self.tslot.ptr_to([0]))
        for j, rl in enumerate(rows_of_warp):
            txl.ptx[_TLD32](*[acc[32 * j + h] for h in range(32)], tb_ + txl.cast(rl * 32, "uint32"))
        txl.ptx.tcgen05.wait__ld.sync.aligned()
        if done_lane is not None:
            self.tmem_done(done_lane, cols)
        for j, rl in enumerate(rows_of_warp):
            for h4 in range(8):
                txl.ptx["ld.shared.v4.f32"](
                    wv[4 * h4], wv[4 * h4 + 1], wv[4 * h4 + 2], wv[4 * h4 + 3],
                    self.wsm.ptr_to([rl * 32 + 4 * h4]),
                )
            txl.ptx.mov.b64(s0[0], txl.float32(0), txl.float32(0))
            txl.ptx.mov.b64(s1[0], txl.float32(0), txl.float32(0))
            for hh in range(0, 32, 4):
                for p, sacc in ((hh, s0), (hh + 2, s1)):

                    txl.ptx.max.f32(alo, acc[32 * j + p], txl.float32(0))
                    txl.ptx.max.f32(ahi, acc[32 * j + p + 1], txl.float32(0))
                    txl.ptx.mov.b64(rp, alo, ahi)
                    txl.ptx.mov.b64(wp, wv[p], wv[p + 1])
                    txl.ptx.fma.rn.f32x2(sacc[0], rp, wp, sacc[0])
            txl.ptx.add.rn.f32x2(tot, s0[0], s1[0])
            txl.ptx.mov.b64(tlo, thi, tot)
            txl.ptx.add.rn.f32(res, tlo, thi)
            emit(j, rl, res)
        _ik_end(tk_epi)

    def tmem_done(self, lane, cols):

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.warp_sync()
        with txl.if_(lane == 0), txl.then_():
            mk.give(self.freed, 0, at=(0, 0), owns=(*cols, R(self.tslot[0:1])))

    def dealloc_after(self, warp, owner):

        with txl.if_(warp == owner), txl.then_(), mk.task("release", 0):
            mk.take(self.freed, 0, at=(0, 0), owns=(self.columns(0, self.NCOL), W(self.tslot[0:1])))
            txl.ptx.tcgen05.fence__after_thread_sync()
            tb = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tb, self.tslot.ptr_to([0]))
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tb, txl.uint32(self.TMEM_COLS))


def _make_global(N, B, S, R=8, *, backend_config=_BACKEND):
    NT = (N + 127) // 128

    SEL = N > B + 1
    assert NT > 1 and R in ((4, 8) if SEL else (2, 4, 8))
    NG = NQ // R
    G = NT * NG

    THREADS = 256 if R == 2 else 512
    NW = THREADS // 32
    RPW = R // (NW // 4)
    HALVES = 2 if R == 8 else 1
    NP4 = NT * 128
    MAXE = 4 * ((((N + 3) // 4) * 4 + 4 * THREADS - 1) // (4 * THREADS))
    NV = MAXE // 4
    CH = MAXE * 32
    NW4 = NT * 4
    NC = (NW4 + 31) // 32
    NB2 = 512
    assert NB2 == THREADS or not SEL
    HC = _HC
    HC_SH = {4: 3, 8: 2, 16: 1, 32: 0}[HC]

    HADD = (-(0x4B000000 * 4 * HC)) & 0xFFFFFFFF
    assert NB2 * HC % (4 * THREADS) == 0
    assert NW * CH <= R * 32 * 64 or not SEL
    NPADI = (B + NT * 128 - 1) // (NT * 128)

    KB_LAST = (N - 128 + 3) // 4 * 4 if SEL else N - 128

    CLAMP = R == 2 and N % 128 != 0

    SMAP = SEL and NT >= R
    SPR = (4 if NT >= 4 * R else (2 if NT >= 2 * R else 1)) if SMAP else 1
    WPS = NW // SPR
    SL = NW * CH // SPR
    SUB = SL // NW
    KS = SUB // 32
    assert SUB % 32 == 0
    assert N < 65535

    CLU = (not SEL) and NT <= 24
    assert RPW == 1 or not CLU
    assert SEL, "the port covers the selection path (plan.md, Scope)"

    def record_id(epoch, row):
        """The Lamport handoff of row ``row`` in launch ``epoch``: every record of the row carries it."""
        return txl.cast(epoch, "int64") * txl.int64(NQ) + txl.cast(row, "int64")

    def kern(q, k, w, cu_q, cu_k, offsets, ids, scores, scratch, tmin, tmin1, counter):
        qmap, kmap = _encode_maps(q, k, N, R * H)
        if CLU:
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=G, block=THREADS, cluster=NT),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
                backend_config=backend_config,
            )
        else:
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=G, block=THREADS),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
                backend_config=backend_config,
            )
        cta = txl.cta_id()
        tile = cta % NT
        grp = cta // NT
        tid = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        smem = txl.smem_pool()
        sc = _Scorer(smem, R, HALVES)

        if not CLU:
            dom0 = txl.local_scalar("int32", init=_i(txl.bitwise_and(txl.cuda.mov_sreg(32, "locality_domain_id"),
                                                                  txl.uint32(1)) == txl.uint32(0)))
        else:
            dw = smem.alloc((R * NW4 * 2,), "uint32", align=16)
            dbar = smem.alloc((R,), "uint64", align=8)
        if SEL:
            hist = smem.alloc((NB2 * HC,), "uint32", align=16)
            pbar = smem.alloc((NW,), "uint64", align=8)
            wsum = smem.alloc((NW,), "uint32", align=16)
            wcnt = smem.alloc((2 * NW,), "uint32", align=16)
            wbc = smem.alloc((2 * NW,), "uint32", align=16)
            wfmn = smem.alloc((NW,), "float32", align=16)
            wfmx = smem.alloc((NW,), "float32", align=16)
            cpair = smem.alloc((2 * (CMAX + 32),), "uint32", align=16)
            smm = smem.alloc((8,), "float32", align=16)
            smc = smem.alloc((4,), "uint32", align=16)
            sbar = smem.alloc((1,), "uint64", align=8)
        resb = smem.alloc((16,), "uint32", align=16)
        rinfo = smem.alloc((32,), "int32", align=16)
        dsel = smem.alloc((R,), "int32", align=16)
        ri = _RowInfo(S)
        is_ri = _all(tid >= 128, tid < 128 + NQ)
        launcher = sc.launcher
        lam = mk.link(mk.contracts.Lamport, scope="gpu", report=True)
        poll_phase = txl.local_scalar("uint32", init=txl.uint32(0))  # the phase of the warp's report barrier
        if SMAP:
            sampled = mk.link(mk.contracts.Mbarrier, _Bar(sbar, 1))
        tbase = txl.local_scalar("uint32")
        # The selection's own shared words: the CTA's select Task holds them from the prologue on.
        select_words = (W(hist[:]), W(resb[0:8]), W(wsum[:]), W(wcnt[:]), W(wbc[:]), W(wfmn[:]), W(wfmx[:]),
                        W(cpair[:]))

        def rows_out(row):
            return (APPEND(ids[row, 0:B]), APPEND(scores[row, 0:B]))

        tk_pro = _ik_begin("prologue", warp == 0)

        if SEL:
            with txl.if_(tid == 64), txl.then_():
                for w2 in range(NW):
                    txl.ptx["mbarrier.init.layout::v1.shared.b64"](pbar.ptr_to([w2]), txl.uint32(1))
                if SMAP:
                    txl.ptx.mbarrier.init.shared.b64(sbar.ptr_to([0]), txl.uint32(4))
            with mk.task("select", cta):
                mk.take(launcher, 0, owns=select_words)
                if SMAP:
                    z = txl.uint32(0)
                    for i4 in range(NB2 * HC // (4 * THREADS)):
                        txl.ptx["st.shared.v4.b32"](hist.ptr_to([(i4 * THREADS + tid) * 4]), z, z, z, z)
        if CLU:
            with txl.if_(tid == 64), txl.then_():
                for j in range(R):
                    txl.ptx.mbarrier.init.shared.b64(dbar.ptr_to([j]), txl.uint32(1))
                txl.ptx.fence.mbarrier_init.release.cluster()
        kbase = txl.min(tile * 128, txl.int32(KB_LAST)) if CLAMP else tile * 128
        inputs = (Rd(k[kbase:txl.min(kbase + 128, N), :]), Rd(q[grp * R:grp * R + R, :, :]))
        sc.issue_loads(kmap, qmap, kbase, grp, tid, inputs, meta_count=160, rel_count=NW)
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.cuda.cta_sync()
        if CLU:

            txl.ptx.barrier.cluster.arrive.relaxed()
        _ik_end(tk_pro)
        # Warp 1's meta arrive is the allocate Task's give (plan.md, Tasks).
        sc.alloc_tmem(warp, tid, tbase, owner=1)
        sc.issue_mma(tid, tbase)
        # Each lane's meta words: thread 0 the epoch, threads 64.. the weights, threads 128..143 the row ranges.
        n_ep = txl.if_then_else(tid == 0, 1, 0)
        n_ri = txl.if_then_else(is_ri, 1, 0)
        slot = txl.if_then_else(is_ri, tid - 128, 0)
        meta_piece = (W(resb[15:15 + n_ep]), sc.w_piece(tid, 64), W(rinfo[slot:slot + n_ri]),
                      W(rinfo[16 + slot:16 + slot + n_ri]))
        with txl.if_(tid == (-1 if CLU else 0)), txl.then_(), mk.task("meta", warp):
            mk.take(launcher, 0, owns=(W(counter[cta:cta + 1]), W(resb[15:16])))

            ep = txl.local_scalar("uint32")
            txl.ptx.ld.relaxed.gpu.global_.u32(ep, counter.ptr_to([cta]))
            txl.ptx.st.relaxed.gpu.global_.u32(counter.ptr_to([cta]), ep + txl.uint32(1))
            _sts(resb, 15, ep)
        sc.load_w(w, grp, tid, 64, ("meta", warp))
        sc.store_w(tid, 64, ("meta", warp))
        with txl.if_(is_ri), txl.then_(), mk.task("meta", warp):
            mk.take(launcher, 0, owns=(Rd(cu_q[0:S + 1]), Rd(cu_k[0:S + 1]), Rd(offsets[0:S]), W(rinfo[slot:slot + 1]),
                                       W(rinfo[16 + slot:16 + slot + 1])))
            ri.load(cu_q, cu_k, offsets)
            ri.store(tid - 128, rinfo, tid - 128)
        with txl.if_(_any(warp == 0, _all(warp >= 2, warp <= 4))), txl.then_(), mk.task("meta", warp):
            mk.give(sc.meta, 0, at=(0, 0), owns=meta_piece)

        quad = warp % 4
        part = warp // 4
        key_g = kbase + quad * 32 + lane
        own = key_g >= tile * 128 if CLAMP else True
        sres = txl.alloc_local((RPW,), "float32")

        def emit(j, rl, res):
            txl.assign(sres[j], res)

        my_rows = [grp * R + part * RPW + jj for jj in range(RPW)]
        score = mk.task("score", warp)
        score.__enter__()
        mk.take(launcher, 0, owns=sum((rows_out(row) for row in my_rows), ()))
        sc.epilogue([part * RPW + jj for jj in range(RPW)], part // 2 if HALVES == 2 else 0, emit,
                    meta=True, done_lane=lane,
                    meta_owns=(Rd(resb[15:16]), Rd(sc.wsm[part * RPW * 32:(part + 1) * RPW * 32]), Rd(rinfo[0:32]),
                               Rd(sc.tslot[0:1])))
        epoch = txl.local_scalar("uint32", init=_lds(resb, 15))
        ep16 = txl.bitwise_and(epoch, txl.uint32(0xFFFF))
        par = txl.cast(txl.bitwise_and(epoch, txl.uint32(1)), "int32")

        tk_pub = _ik_begin("publish", lane == 0)
        visv = txl.alloc_local((RPW,), "int32")
        xv = txl.alloc_local((RPW,), "int32")
        for jj in range(RPW):
            rl = part * RPW + jj
            row = grp * R + rl
            res = sres[jj]
            bits = _u32(res)
            base = _lds_i32(rinfo, row)
            count = _lds_i32(rinfo, 16 + row)
            txl.assign(xv[jj], key_g - base)
            x = xv[jj]
            txl.assign(visv[jj], _i(_all(key_g < N, own, x >= 0, x < count)))
            vis = visv[jj] != 0
            if SEL:
                c0 = kbase + quad * 32 + lane * 4
                cw = txl.min(c0, txl.int32(NP4 - 4))
                own4 = c0 >= tile * 128 if CLAMP else True

                with txl.if_(_all(lane < 8, own4)), txl.then_():
                    mk.init(lam, at=scratch.ptr_to([row + (1 - par) * NQ, cw]))
                with txl.if_(count > B + 1), txl.then_():

                    cv = txl.local_scalar("float32")
                    txl.ptx.add.rn.f32(cv, res, txl.float32(0))
                    val = txl.Select(vis, _u32(cv), txl.uint32(NEG_INF_BITS))
                    src = txl.shift_left(txl.bitwise_and(lane, txl.int32(7)), txl.int32(2))
                    g = [_shfl_idx(val, src + j) for j in range(4)]
                    lo4 = txl.bitwise_and(base, txl.int32(-4))
                    hi4 = txl.bitwise_and(base + count + 3, txl.int32(-4))
                    with txl.if_(_all(lane < 8, own4, c0 >= lo4, c0 < hi4)), txl.then_():
                        mk.give(lam, record_id(epoch, row), at=(scratch.ptr_to([row + par * NQ, cw]), g), owns=())
            with txl.if_(count == B + 1), txl.then_():

                fm = _redux_f32("min", txl.Select(vis, res, _f32(txl.uint32(POS_INF_BITS))))
                xm = _redux("min", txl.Select(_all(vis, res == fm), txl.cast(x, "uint32"), txl.uint32(0xFFFF)))
                if CLU:
                    rl = part * RPW + jj
                    with txl.if_(_all(quad == 0, lane == 0)), txl.then_():
                        txl.ptx.mbarrier.arrive.expect_tx.shared.b64(dbar.ptr_to([rl]), txl.uint32(NW4 * 8))
                    txl.ptx.barrier.cluster.wait()
                    with txl.if_(lane < NT), txl.then_():
                        pa = txl.local_scalar("uint32")
                        pb = txl.local_scalar("uint32")
                        txl.ptx.mapa.shared__cluster.u32(
                            pa, txl.cuda.cvta_generic_to_shared(dw.ptr_to([(rl * NW4 + tile * 4 + quad) * 2])),
                            txl.cast(lane, "uint32"))
                        txl.ptx.mapa.shared__cluster.u32(
                            pb, txl.cuda.cvta_generic_to_shared(dbar.ptr_to([rl])), txl.cast(lane, "uint32"))
                        txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v2.b32(pa, xm, _u32(fm), pb)
                else:
                    with txl.if_(lane == 0), txl.then_():
                        lo = txl.bitwise_or(txl.shift_left(xm, txl.uint32(16)), ep16)
                        for tbuf in (tmin, tmin1):
                            txl.ptx.st.relaxed.gpu.global_.u64(tbuf.ptr_to([row, tile * 4 + quad]), _pack64(lo, _u32(fm)))
            with txl.if_(count <= B), txl.then_():
                with txl.if_(vis), txl.then_():
                    txl.ptx.st.global_.s32(ids.ptr_to([row, x]), x)
                    txl.ptx.st.global_.b32(scores.ptr_to([row, x]), bits)
                for i in range(NPADI):
                    p = tile * 128 + quad * 32 + lane + i * NT * 128
                    with txl.if_(_all(p >= count, p < B)), txl.then_():
                        txl.ptx.st.global_.s32(ids.ptr_to([row, p]), txl.int32(-1))
                        txl.ptx.st.global_.b32(scores.ptr_to([row, p]), txl.uint32(NEG_INF_BITS))
        _ik_end(tk_pub)
        score.__exit__(None, None, None)

        tk_rel = _ik_begin("release", lane == 0)
        sc.dealloc_after(warp, owner=1)
        _ik_end(tk_rel)
        if SEL and SMAP:

            rl_s = tile % R
            with txl.if_(_all(tile < R * SPR, part == rl_s // RPW)), txl.then_(), mk.task("sample", cta):
                js = rl_s % RPW
                sv = sres[0]
                vv = visv[0]
                for jj in range(1, RPW):
                    sv = txl.Select(js == jj, sres[jj], sv)
                    vv = txl.Select(js == jj, visv[jj], vv)
                smn_w = _redux_f32("min", txl.Select(vv != 0, sv, _f32(txl.uint32(POS_INF_BITS))))
                smx_w = _redux_f32("max", txl.Select(vv != 0, sv, _f32(txl.uint32(NEG_INF_BITS))))
                nvis = _popc(_ballot(vv != 0))
                with txl.if_(lane == 0), txl.then_():
                    sample = (W(smm[quad:quad + 1]), W(smm[4 + quad:5 + quad]), W(smc[quad:quad + 1]))
                    mk.take(launcher, 0, owns=sample)
                    txl.ptx.st.shared.f32(smm.ptr_to([quad]), smn_w)
                    txl.ptx.st.shared.f32(smm.ptr_to([4 + quad]), smx_w)
                    _sts(smc, quad, nvis)
                    mk.give(sampled, 0, at=(0, 0), owns=sample)

        score = mk.task("score", warp)
        score.__enter__()
        any_d1 = txl.local_scalar("int32", init=txl.int32(0))
        for jj in range(RPW):
            txl.assign(any_d1, txl.bitwise_or(any_d1, _i(_lds_i32(rinfo, 16 + grp * R + part * RPW + jj) == B + 1)))
        with txl.if_(any_d1 != 0), txl.then_():
            need = []
            for jj in range(RPW):
                row = grp * R + part * RPW + jj
                need.append(_lds_i32(rinfo, 16 + row) == B + 1)
            if CLU:
                dloc = []
                for jj in range(RPW):
                    rl = part * RPW + jj
                    dj = txl.local_scalar("int32", init=txl.int32(0))
                    with txl.if_(need[jj]), txl.then_():
                        txl.cuda.mbarrier_wait(dbar.ptr_to([rl]), 0)
                        lmin = txl.local_scalar("float32", init=_f32(txl.uint32(POS_INF_BITS)))
                        los = []
                        his = []
                        for c in range(NC):
                            idx = txl.min(lane + 32 * c, txl.int32(NW4 - 1))
                            lo_ = txl.local_scalar("uint32")
                            hi_ = txl.local_scalar("uint32")
                            txl.ptx["ld.shared.v2.b32"](lo_, hi_, dw.ptr_to([(rl * NW4 + idx) * 2]))
                            los.append(lo_)
                            his.append(hi_)
                            txl.assign(lmin, txl.min(lmin, _f32(hi_)))
                        gf = _redux_f32("min", lmin)
                        lx = txl.local_scalar("uint32", init=txl.uint32(0xFFFF))
                        for c in range(NC):
                            txl.assign(lx, txl.min(lx, txl.Select(_f32(his[c]) == gf, los[c], txl.uint32(0xFFFF))))
                        txl.assign(dj, txl.cast(_redux("min", lx), "int32"))
                    dloc.append(dj)
            if not CLU:
                with txl.if_(quad == 0), txl.then_():
                    tk_d1 = _ik_begin("drop1-poll", lane == 0)
                    vals = txl.alloc_local((RPW * NC,), "uint64")
                    tptr = []
                    for jj in range(RPW):
                        row = grp * R + part * RPW + jj
                        for c in range(NC):
                            tptr.append((row, txl.min(lane + 32 * c, txl.int32(NW4 - 1))))

                    def tload(dst, rw):

                        with txl.if_(dom0 != 0):
                            with txl.then_():
                                txl.ptx.ld.relaxed.gpu.global_.u64(dst, tmin.ptr_to([rw[0], rw[1]]))
                            with txl.else_():
                                txl.ptx.ld.relaxed.gpu.global_.u64(dst, tmin1.ptr_to([rw[0], rw[1]]))
                    bad = txl.local_scalar("int32", init=txl.int32(0))
                    for jj in range(RPW):
                        with txl.if_(need[jj]), txl.then_():
                            txl.assign(bad, txl.int32(1))
                            for c in range(NC):
                                tload(vals[jj * NC + c], tptr[jj * NC + c])
                    with txl.while_(bad != 0):

                        txl.assign(bad, txl.int32(0))
                        for jj in range(RPW):
                            for c in range(NC):
                                lo, hi = _unpack64(vals[jj * NC + c])
                                stale = _all(need[jj], txl.bitwise_and(lo, txl.uint32(0xFFFF)) != ep16)
                                txl.assign(bad, txl.bitwise_or(bad, _i(stale)))
                                with txl.if_(stale), txl.then_():
                                    tload(vals[jj * NC + c], tptr[jj * NC + c])
                    for jj in range(RPW):
                        with txl.if_(need[jj]), txl.then_():
                            lmin = txl.local_scalar("float32", init=_f32(txl.uint32(POS_INF_BITS)))
                            for c in range(NC):
                                lo, hi = _unpack64(vals[jj * NC + c])
                                txl.assign(lmin, txl.min(lmin, _f32(hi)))
                            gf = _redux_f32("min", lmin)
                            lx = txl.local_scalar("uint32", init=txl.uint32(0xFFFF))
                            for c in range(NC):
                                lo, hi = _unpack64(vals[jj * NC + c])
                                cand = txl.Select(_f32(hi) == gf, txl.shift_right(lo, txl.uint32(16)), txl.uint32(0xFFFF))
                                txl.assign(lx, txl.min(lx, cand))
                            d = _redux("min", lx)
                            with txl.if_(lane == 0), txl.then_():
                                txl.ptx.st.shared.s32(dsel.ptr_to([part * RPW + jj]), txl.cast(d, "int32"))
                    _ik_end(tk_d1)
            if not CLU:
                txl.ptx.bar.sync(txl.cast(1 + part, "uint32"), txl.uint32(128))
            tk_dw = _ik_begin("d1-write", lane == 0)
            for jj in range(RPW):
                row = grp * R + part * RPW + jj
                with txl.if_(need[jj]), txl.then_():
                    d = dloc[jj] if CLU else _lds_i32(dsel, part * RPW + jj)
                    x = xv[jj]
                    with txl.if_(_all(visv[jj] != 0, x != d)), txl.then_():
                        slot = x - _i(x > d)
                        txl.ptx.st.global_.s32(ids.ptr_to([row, slot]), x)
                        txl.ptx.st.global_.b32(scores.ptr_to([row, slot]), _u32(sres[jj]))
            _ik_end(tk_dw)
        # The row ranges go back to the launch, for the select Task of the same threads; port: after a warp sync
        # that orders the warp's reads of them (plan.md, difference 5).
        txl.cuda.warp_sync()
        mk.give(launcher, 0, owns=Rd(rinfo[0:32]))
        score.__exit__(None, None, None)

        PW = (NV + 3) // 4

        def select_row(row, sj):
            base = _lds_i32(rinfo, row)
            count = _lds_i32(rinfo, 16 + row)
            with txl.if_(count > B + 1), txl.then_():
                mk.take(launcher, 0, owns=rows_out(row))
                srow = row + par * NQ
                haddr = txl.local_scalar("uint32", init=txl.cuda.cvta_generic_to_shared(hist.ptr_to([0]))
                                         + txl.cast(txl.bitwise_and(lane, txl.int32(HC - 1)), "uint32") * txl.uint32(4)
                                         + txl.uint32(HADD))
                pos0 = txl.local_scalar("int32", init=warp * CH + lane * 4)
                lo4 = txl.local_scalar("int32", init=txl.bitwise_and(base, txl.int32(-4)))
                hi4 = txl.local_scalar("int32", init=txl.bitwise_and(base + count + 3, txl.int32(-4)))
                s0 = txl.local_scalar("int32", init=lo4 + pos0)
                vb = txl.alloc_local((MAXE,), "uint32", align=16)

                z = txl.uint32(0)
                if not SMAP:
                    for i4 in range(NB2 * HC // (4 * THREADS)):
                        txl.ptx["st.shared.v4.b32"](hist.ptr_to([(i4 * THREADS + tid) * 4]), z, z, z, z)
                with txl.if_(tid == 0), txl.then_():
                    _sts(resb, 4, z)

                tk_poll = _ik_begin("sel-poll", warp == 0)
                wlo = lo4 + warp * CH
                nel = txl.local_scalar("int32", init=txl.min(hi4 - wlo, txl.int32(CH)))
                with txl.if_(nel > 0), txl.then_():
                    mk.take(lam, record_id(epoch, row), at=(scratch.ptr_to([srow, wlo]), sc.qs.ptr_to([2 * warp * CH]),
                                                            nel * 4, pbar.ptr_to([warp]), poll_phase), owns=())
                for v in range(NV):
                    txl.ptx["ld.shared.v4.b32"](vb[4 * v], vb[4 * v + 1], vb[4 * v + 2], vb[4 * v + 3],
                                               sc.qs.ptr_to([2 * (warp * CH + v * 128 + lane * 4)]))
                _ik_end(tk_poll)

                allv = _i(_all(s0 >= base, s0 + ((NV - 1) * 128 + 3) < base + count))
                with txl.if_(allv == txl.int32(0)), txl.then_():
                    for v in range(NV):
                        for j in range(4):
                            sl = s0 + (v * 128 + j)
                            txl.assign(vb[4 * v + j], txl.Select(_all(sl >= base, sl < base + count),
                                                                 vb[4 * v + j], txl.uint32(NAN_BITS)))
                def minmax_path():
                    _minmax_path(count, base, lo4, s0, vb, allv, haddr, pos0)

                if SMAP:
                    mk.take(sampled, 0, at=(0, 0), owns=(Rd(smm[:]), Rd(smc[:])))
                    smn = txl.local_scalar("float32", init=_fmin(_fmin(_lds_f32(smm, 0), _lds_f32(smm, 1)),
                                                                  _fmin(_lds_f32(smm, 2), _lds_f32(smm, 3))))
                    smx = txl.local_scalar("float32", init=_fmax(_fmax(_lds_f32(smm, 4), _lds_f32(smm, 5)),
                                                                  _fmax(_lds_f32(smm, 6), _lds_f32(smm, 7))))
                    srng = txl.local_scalar("float32", init=smx - smn)
                    snv = txl.cast(_lds(smc, 0) + _lds(smc, 1) + _lds(smc, 2) + _lds(smc, 3), "int32")

                    with txl.if_(_all(srng > txl.float32(1e-30), srng < txl.float32(1e30),
                                      snv * txl.min(txl.int32(B), count - B) >= 16 * count)):
                        with txl.then_():
                            linear_threshold(count, base, lo4, s0, vb, smn, txl.float32(NB2 - 1) / srng, allv, haddr,
                                             pos0, clamp=True)
                        with txl.else_():
                            minmax_path()
                else:
                    minmax_path()
                tk_e = _ik_begin("emit", warp == 0)
                tfb = txl.local_scalar("uint32", init=_lds(resb, 5))
                tx = txl.local_scalar("int32", init=txl.cast(_lds(resb, 6), "int32"))
                emit_slice(row, base, count, lo4, s0, vb, tfb, tx, sj)
                _ik_end(tk_e)
                if G < NQ:
                    # Repair: the next row's copy writes the Q buffer this row read (plan.md, difference 6).
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.cta_sync()

        def _minmax_path(count, base, lo4, s0, vb, allv, haddr, pos0):

            if True:
                tk_mm = _ik_begin("minmax", warp == 0)
                fmn = txl.local_scalar("float32", init=_fmin3(_f32(vb[0]), _f32(vb[1]), _f32(vb[2])))
                fmx = txl.local_scalar("float32", init=_fmax3(_f32(vb[0]), _f32(vb[1]), _f32(vb[2])))
                k_ = 3
                while k_ + 1 < MAXE:
                    txl.assign(fmn, _fmin3(fmn, _f32(vb[k_]), _f32(vb[k_ + 1])))
                    txl.assign(fmx, _fmax3(fmx, _f32(vb[k_]), _f32(vb[k_ + 1])))
                    k_ += 2
                if k_ < MAXE:
                    txl.assign(fmn, _fmin(fmn, _f32(vb[k_])))
                    txl.assign(fmx, _fmax(fmx, _f32(vb[k_])))
                a_mn = _redux_f32("min", fmn)
                a_mx = _redux_f32("max", fmx)
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.f32(wfmn.ptr_to([warp]), a_mn)
                    txl.ptx.st.shared.f32(wfmx.ptr_to([warp]), a_mx)
                txl.cuda.cta_sync()
                wl = txl.min(lane, txl.int32(NW - 1))
                gmn = txl.local_scalar("float32", init=_redux_f32("min", _lds_f32(wfmn, wl)))
                gmx = txl.local_scalar("float32", init=_redux_f32("max", _lds_f32(wfmx, wl)))
                _ik_end(tk_mm)
                rng = txl.local_scalar("float32", init=gmx - gmn)
                scale = txl.local_scalar("float32", init=txl.float32(NB2 - 1) / rng)
                fast = _all(rng > txl.float32(1e-30), rng < txl.float32(1e30))
                with txl.if_(fast):
                    with txl.then_():
                        linear_threshold(count, base, lo4, s0, vb, gmn, scale, allv, haddr, pos0)
                    with txl.else_():
                        bisect_threshold(count, base, s0, vb)

        def emit_slice(row, base, count, lo4, s0, vb, tfb, tx, sj):

            tf = _f32(tfb)
            cb = txl.local_scalar("uint32", init=txl.uint32(0))
            with txl.if_(warp < sj * WPS), txl.then_():
                c = txl.local_scalar("uint32", init=txl.uint32(0))
                xt = txl.local_scalar("int32", init=tx - (s0 - base))
                for k in range(MAXE):
                    f = _f32(vb[k])
                    hit = _any(f > tf, _all(f == tf, txl.int32((k // 4) * 128 + k % 4) >= xt))
                    txl.assign(c, c + txl.Select(hit, txl.uint32(1), txl.uint32(0)))
                txl.assign(cb, _redux("add", c))
            xb = lo4 - base
            e0 = sj * SL + warp * SUB + lane
            bl = []
            vs = []
            for kk in range(KS):
                e = e0 + kk * 32
                v = txl.local_scalar("uint32")
                txl.ptx.ld.shared.b32(v, sc.qs.ptr_to([2 * e]))
                x = e + xb
                f = _f32(v)
                sel = _all(x >= 0, x < count, _any(f > tf, _all(f == tf, x >= tx)))
                bl.append(txl.local_scalar("uint32", init=_ballot(sel)))
                vs.append(v)
            tot = txl.local_scalar("uint32", init=_popc(bl[0]))
            for kk in range(1, KS):
                txl.assign(tot, tot + _popc(bl[kk]))
            with txl.if_(lane == 0), txl.then_():
                _sts(wcnt, warp, cb)
                _sts(wcnt, NW + warp, tot)
            txl.cuda.cta_sync()
            wl = txl.min(lane, txl.int32(NW - 1))
            a_ = txl.Select(_all(lane < NW, lane < sj * WPS), _lds(wcnt, wl), txl.uint32(0))
            b_ = txl.Select(lane < warp, _lds(wcnt, NW + wl), txl.uint32(0))
            run = txl.local_scalar("uint32", init=_redux("add", a_ + b_))
            lt = txl.shift_left(txl.uint32(1), txl.cast(lane, "uint32")) - txl.uint32(1)
            for kk in range(KS):
                b = bl[kk]
                p = txl.cast(run + _popc(txl.bitwise_and(b, lt)), "int32")
                s = txl.cast(txl.bitwise_and(txl.shift_right(b, txl.cast(lane, "uint32")), txl.uint32(1)), "int32")
                x = e0 + kk * 32 + xb
                txl.ptx.st.global_.b32(ids.ptr_to([row, p]), txl.cast(x, "uint32"), pred=s)
                txl.ptx.st.global_.b32(scores.ptr_to([row, p]), vs[kk], pred=s)
                txl.assign(run, run + _popc(b))

        def linear_threshold(count, base, lo4, s0, vb, gmn, scale, allv, haddr, pos0, clamp=False):
            tk_h = _ik_begin("lin-hist", warp == 0)
            bits = txl.alloc_local((MAXE,), "uint32")

            def hist_pass(clean):
                for k_ in range(MAXE):
                    d = txl.local_scalar("float32")
                    txl.ptx.sub.rn.f32(d, _f32(vb[k_]), gmn)
                    if clamp or not clean:
                        txl.ptx.max.f32(d, d, txl.float32(0))
                    t = txl.local_scalar("float32")

                    txl.ptx.fma.rn.f32(t, d, scale, txl.float32(8388608.0))
                    if clamp:
                        txl.ptx.min.f32(t, t, txl.float32(8388608.0 + NB2 - 1))
                    txl.assign(bits[k_], _u32(t))
                    txl.ptx.red.shared.add.u32(bits[k_] * txl.uint32(4 * HC) + haddr, txl.uint32(1))

            with txl.if_(allv != txl.int32(0)):
                with txl.then_():
                    hist_pass(True)
                with txl.else_():
                    hist_pass(False)
                    for k_ in range(MAXE):
                        txl.assign(bits[k_], txl.Select(_not_nan(vb[k_]), bits[k_], txl.uint32(0)))
            txl.cuda.cta_sync()
            _ik_end(tk_h)
            tk_s = _ik_begin("lin-scan", warp == 0)

            c = txl.local_scalar("uint32", init=txl.uint32(0))
            h4 = txl.alloc_local((4,), "uint32", align=16)
            for i in range(HC // 4):
                ci = txl.bitwise_and(txl.shift_right(lane, txl.int32(HC_SH)) + i, txl.int32(HC // 4 - 1))
                txl.ptx["ld.shared.v4.b32"](h4[0], h4[1], h4[2], h4[3], hist.ptr_to([tid * HC + 4 * ci]))
                txl.assign(c, c + h4[0] + h4[1] + h4[2] + h4[3])

            txl.assign(c, c - txl.Select(tid == 0, txl.cast(MAXE * THREADS - count, "uint32"), txl.uint32(0)))
            vs = txl.local_scalar("uint32", init=c)
            for dd in (1, 2, 4, 8, 16):
                n = _shfl_down(vs, dd)
                txl.assign(vs, vs + txl.Select(lane + dd < 32, n, txl.uint32(0)))
            with txl.if_(lane == 0), txl.then_():
                _sts(wsum, warp, vs)
            txl.cuda.cta_sync()
            wl = txl.min(lane, txl.int32(NW - 1))
            above = _redux("add", txl.Select(_all(lane > warp, lane < NW), _lds(wsum, wl), txl.uint32(0)))
            ex = txl.local_scalar("uint32", init=above + vs - c)
            with txl.if_(_all(ex < txl.uint32(B), ex + c >= txl.uint32(B))), txl.then_():
                _sts(resb, 0, txl.cast(tid, "uint32"))
                _sts(resb, 1, txl.uint32(B) - ex)
                _sts(resb, 2, c)
            txl.cuda.cta_sync()
            bstar = _lds(resb, 0)
            rem = _lds(resb, 1)
            cin = _lds(resb, 2)
            _ik_end(tk_s)
            with txl.if_(cin > txl.uint32(CMAX)):
                with txl.then_():
                    if clamp:
                        z = txl.uint32(0)
                        for i4 in range(NB2 * HC // (4 * THREADS)):
                            txl.ptx["st.shared.v4.b32"](hist.ptr_to([(i4 * THREADS + tid) * 4]), z, z, z, z)
                        _minmax_path(count, base, lo4, s0, vb, allv, haddr, pos0)
                    else:
                        bisect_threshold(count, base, s0, vb)
                with txl.else_():
                    tk_c = _ik_begin("cand", warp == 0)

                    tb = txl.local_scalar("uint32", init=txl.uint32(0x4B000000) + bstar)
                    m = txl.local_scalar("uint32", init=txl.uint32(0))
                    for k_ in range(MAXE):
                        txl.assign(m, txl.bitwise_or(m, txl.Select(bits[k_] == tb, txl.uint32(1 << k_), txl.uint32(0))))

                    with txl.if_(m != txl.uint32(0)), txl.then_():
                        sl = txl.local_scalar("uint32")
                        txl.ptx.atom.shared.add.u32(sl, resb.ptr_to([4]), _popc(m))
                        with txl.while_(m != txl.uint32(0)):
                            kb = _popc(txl.bitwise_and(m - txl.uint32(1), txl.bitwise_xor(m, txl.uint32(FULL))))
                            txl.assign(m, txl.bitwise_and(m, m - txl.uint32(1)))
                            e = pos0 + txl.cast(txl.shift_left(txl.shift_right(kb, txl.uint32(2)), txl.uint32(7))
                                                + txl.bitwise_and(kb, txl.uint32(3)), "int32")
                            key = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.b32(key, sc.qs.ptr_to([2 * e]))
                            txl.ptx["st.shared.v2.b32"](cpair.ptr_to([2 * sl]), key, txl.cast(lo4 + e - base, "uint32"))
                            txl.assign(sl, sl + txl.uint32(1))
                    txl.cuda.cta_sync()

                    cin_i = txl.cast(cin, "int32")
                    jn_ = (cin_i + 7) // 8
                    s8 = txl.bitwise_and(lane, txl.int32(7))
                    j0 = s8 * jn_
                    jcnt = txl.local_scalar("int32", init=txl.max(txl.min(j0 + jn_, cin_i) - j0, txl.int32(0)))
                    def rank_one(ci_, fast):
                        cc = txl.min(ci_, cin_i - 1)
                        mkb = txl.local_scalar("uint32")
                        mib = txl.local_scalar("uint32")
                        txl.ptx["ld.shared.v2.b32"](mkb, mib, cpair.ptr_to([2 * cc]))
                        mk = _f32(mkb)
                        mi = txl.cast(mib, "int32")
                        rk = txl.local_scalar("uint32", init=txl.uint32(0))

                        def cmp(j, ok):
                            kb_ = txl.local_scalar("uint32")
                            ib_ = txl.local_scalar("uint32")
                            txl.ptx["ld.shared.v2.b32"](kb_, ib_, cpair.ptr_to([2 * j]))
                            ku = _f32(kb_)
                            hit = txl.bitwise_or(_i(ku > mk), txl.bitwise_and(_i(ku == mk), _i(txl.cast(ib_, "int32") > mi)))
                            txl.assign(rk, rk + txl.cast(txl.bitwise_and(hit, ok), "uint32"))

                        if fast:
                            for jj in range(8):
                                cmp(txl.min(j0 + jj, cin_i - 1), _i(jj < jcnt))
                        else:
                            with txl.serial(0, jcnt) as jj:
                                cmp(j0 + jj, txl.int32(1))
                        for dd in (1, 2, 4):
                            txl.assign(rk, rk + _shfl_bfly(rk, dd))
                        lead = _all(ci_ < cin_i, s8 == 0)
                        with txl.if_(_all(lead, rk == rem - txl.uint32(1))), txl.then_():
                            _sts(resb, 5, mkb)
                            _sts(resb, 6, mib)
                            _sts(resb, 7, txl.uint32(0))

                    with txl.if_(cin_i <= txl.int32(THREADS // 8)):
                        with txl.then_():
                            with txl.if_(warp * 4 < cin_i), txl.then_():
                                rank_one(txl.shift_right(tid, txl.int32(3)), True)
                        with txl.else_():
                            with txl.serial(0, (cin_i + (THREADS // 8 - 1)) // (THREADS // 8)) as it:
                                rank_one(txl.shift_right(tid, txl.int32(3)) + it * (THREADS // 8), False)
                    txl.cuda.cta_sync()
                    _ik_end(tk_c)

        def bisect_threshold(count, base, s0, vb):

            tk_b = _ik_begin("bisect", warp == 0)
            keys = txl.alloc_local((MAXE,), "uint32")
            vld = txl.alloc_local((MAXE,), "int32")
            kmn = txl.local_scalar("uint32", init=txl.uint32(FULL))
            kmx = txl.local_scalar("uint32", init=txl.uint32(0))
            for m in range(MAXE):
                txl.assign(vld[m], _i(_not_nan(vb[m])))
                txl.assign(keys[m], _to_ordered(vb[m]))
                txl.assign(kmn, txl.min(kmn, txl.Select(vld[m] != 0, keys[m], txl.uint32(FULL))))
                txl.assign(kmx, txl.max(kmx, txl.Select(vld[m] != 0, keys[m], txl.uint32(0))))
            xs_ = [s0 + ((m // 4) * 128 + m % 4) - base for m in range(MAXE)]
            par = txl.local_scalar("int32", init=txl.int32(0))

            def block_count(pred):
                c = txl.local_scalar("uint32", init=txl.uint32(0))
                for m in range(MAXE):
                    txl.assign(c, c + txl.Select(_all(vld[m] != 0, pred(m)), txl.uint32(1), txl.uint32(0)))
                wc = _redux("add", c)
                with txl.if_(lane == 0), txl.then_():
                    _sts(wbc, par * NW + warp, wc)
                txl.cuda.cta_sync()
                t = txl.local_scalar("uint32", init=txl.uint32(0))
                for w2 in range(NW):
                    txl.assign(t, t + _lds(wbc, par * NW + w2))
                txl.assign(par, txl.int32(1) - par)
                return t

            gk_mn = _redux("min", kmn)
            gk_mx = _redux("max", kmx)
            with txl.if_(lane == 0), txl.then_():
                _sts(wbc, warp, gk_mn)
                _sts(wbc, NW + warp, gk_mx)
            txl.cuda.cta_sync()
            lo = txl.local_scalar("uint32", init=_lds(wbc, 0))
            hi = txl.local_scalar("uint32", init=_lds(wbc, NW))
            for w2 in range(1, NW):
                txl.assign(lo, txl.min(lo, _lds(wbc, w2)))
                txl.assign(hi, txl.max(hi, _lds(wbc, NW + w2)))
            txl.cuda.cta_sync()
            with txl.while_(lo < hi):
                mid = txl.local_scalar("uint32", init=hi - txl.shift_right(hi - lo, txl.uint32(1)))
                c = block_count(lambda m: keys[m] >= mid)
                with txl.if_(c >= txl.uint32(B)):
                    with txl.then_():
                        txl.assign(lo, mid)
                    with txl.else_():
                        txl.assign(hi, mid - txl.uint32(1))
            tkey = txl.local_scalar("uint32", init=lo)
            above = block_count(lambda m: keys[m] > tkey)
            need = txl.cast(txl.uint32(B) - above, "int32")
            lo2 = txl.local_scalar("int32", init=txl.int32(0))
            hi2 = txl.local_scalar("int32", init=count - 1)
            with txl.while_(lo2 < hi2):
                mid2 = txl.local_scalar("int32", init=hi2 - txl.shift_right(hi2 - lo2, txl.int32(1)))
                c2 = block_count(lambda m: _all(keys[m] == tkey, xs_[m] >= mid2))
                with txl.if_(txl.cast(c2, "int32") >= need):
                    with txl.then_():
                        txl.assign(lo2, mid2)
                    with txl.else_():
                        txl.assign(hi2, mid2 - txl.int32(1))
            with txl.if_(tid == 0), txl.then_():
                _sts(resb, 5, _from_ordered(tkey))
                _sts(resb, 6, txl.cast(lo2, "uint32"))
                _sts(resb, 7, txl.uint32(1))
            txl.cuda.cta_sync()
            _ik_end(tk_b)

        r_lo = (cta * NQ + (G - 1)) // G
        r_hi = ((cta + 1) * NQ + (G - 1)) // G
        select = mk.task("select", cta)
        select.__enter__()
        mk.take(launcher, 0, owns=Rd(rinfo[0:32]))
        # Port: every lane waits for the commits once, before the CTA's rows (plan.md, difference 4).
        for h in range(HALVES):
            mk.take(sc.scored, h, at=(h, 0), owns=sc.q_rows(h))
        if not SEL:
            pass
        elif SMAP:
            with txl.if_(tile < R * SPR), txl.then_():
                select_row(grp * R + tile % R, tile // R)
        elif G >= NQ:
            with txl.if_(r_lo < r_hi), txl.then_():
                select_row(r_lo, 0)
        else:
            with txl.serial(0, (NQ + G - 1) // G) as i:
                with txl.if_(r_lo + i < r_hi), txl.then_():
                    select_row(r_lo + i, 0)
        select.__exit__(None, None, None)

    kern.__annotations__ = {
        "q": txl.Tensor((NQ, H, D), "bfloat16"),
        "k": txl.Tensor((N, D), "bfloat16"),
        "w": txl.Tensor((NQ, H), "float32"),
        "cu_q": txl.Tensor((S + 1,), "int32"),
        "cu_k": txl.Tensor((S + 1,), "int32"),
        "offsets": txl.Tensor((S,), "int64"),
        "ids": txl.Tensor((NQ, B), "int32"),
        "scores": txl.Tensor((NQ, B), "float32"),
        "scratch": txl.Tensor((2 * NQ, NT * 128), "int32"),
        "tmin": txl.Tensor((NQ, NT * 4), "int64"),
        "tmin1": txl.Tensor((NQ, NT * 4), "int64"),
        "counter": txl.Tensor((G,), "int32"),
    }
    return txl.kernel()(kern), G
