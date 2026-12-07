# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Paged GQA decode with split-KV partial-result reduction."""

import bisect
import math
import shutil

import torch

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import compile_kernel

KERNEL_META = {
    "name": "rubin_paged_decode",
    "category": "dense_attention",
    "runtime_cuda_archs": ["sm_107a"],
}

ARCH = "sm_107a"

BACKEND = {"cuda": {"arch": ARCH, "compiler": "nvcc" if shutil.which("nvcc") else "nvrtc"}}

NH, NKV, HPG, HD, PS = 32, 4, 8, 128, 16
LOG2E = 1.4426950408889634
SCALE_LOG2 = LOG2E / math.sqrt(HD)
THRESH = 8.0
NCW = 8
NSW = 3
NST = NCW * NSW
HEAD_ELEMS = PS * HD
STAGE_BYTES = 2 * HEAD_ELEMS * 2
SEGW = 8
NPID = 2
WPID = 3
CL = 8
SENT = 0x7FBADBAD

MAX_WAIT_NS = 1 << 35
DH = True
LOC = True
DHL = True

MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
TMA5 = "cp.async.bulk.tensor.5d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
TMA5H = TMA5 + ".L2::cache_hint"
NEG_INF = -math.inf
FULL = 0xFFFFFFFF

def _encode_head_map(desc, tensor):

    txl.cu_tensor_map_encode_tiled(
        desc, "bfloat16", 5, tensor.data,
        64, PS, NKV, 2, tensor.shape[0],
        NKV * HD * 2, HD * 2, 128, PS * NKV * HD * 2,
        64, PS, 1, 2, 1,
        1, 1, 1, 1, 1,
        0, 3, 2, 0,
    )

def _xor_f32(val, xo, scratch):
    txl.ptx.shfl_sync.bfly.b32(
        scratch, txl.reinterpret(val, ty="uint32"), txl.uint32(xo), txl.uint32(31),
        txl.uint32(FULL),
    )
    return txl.reinterpret(scratch, ty="float32")

def _is_sent(val):
    return txl.reinterpret(val, ty="int32") == txl.int32(SENT)

def _mref(m):

    return txl.Select(m == txl.float32(NEG_INF), txl.float32(0.0), m)

def _ex2_diff(dst, x, m):

    txl.ptx.ex2.approx.ftz.f32(dst, x - _mref(m))

def _lnorm(l):

    return txl.Select(l > txl.float32(0.0), l, txl.float32(1.0))

def _bar_wait(bar_ptr, phase):

    done = txl.local_scalar("uint32", init=txl.uint32(0))
    with txl.while_(done == txl.uint32(0)):
        txl.ptx["mbarrier.test_wait.parity.acquire.cta.shared::cta.b64"](done, bar_ptr, txl.cast(phase, "uint32"))

def _build_partial():
    @txl.kernel()
    def paged_partial(
        q: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        k: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        v: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        pages: txl.Tensor((txl.int32(),), "int32"),
        seg: txl.Tensor((txl.int32(), txl.int32(), SEGW), "int32"),
        o_part: txl.Tensor((txl.int32(), 8, 32, 4), "float32"),
        ml_part: txl.Tensor((txl.int32(), HPG, 2), "float32"),
        total: "int32",
        nph: "int32",
        maxs: "int32",
    ):
        k_map = txl.stack_alloca("tensormap", 1)
        v_map = txl.stack_alloca("tensormap", 1)
        _encode_head_map(k_map, k)
        _encode_head_map(v_map, v)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=nph * NKV, block=NCW * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=BACKEND,
        )
        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        g = cta & 3
        jr = cta >> 2
        lo = (total * jr) // nph
        nloc = (total * (jr + 1)) // nph - lo

        smem = txl.smem_pool()
        kbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        vbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        xch = smem.alloc((4, 36, 32), "float32", align=16)
        full = smem.alloc((NST,), "uint64", align=8)

        txl.ptx.griddepcontrol.launch_dependents()

        w = warp
        r = lane >> 2
        c = lane & 3

        row = txl.alloc_local([SEGW], "int32")
        rown = txl.alloc_local([SEGW], "int32")
        txl.ptx.ld.global_.nc.v4.s32(row[0], row[1], row[2], row[3], seg.ptr_to([cta, 0, 0]))
        txl.ptx.ld.global_.nc.v4.s32(row[4], row[5], row[6], row[7], seg.ptr_to([cta, 0, 4]))

        pid = [txl.local_scalar("int32", init=0) for _ in range(NPID)]
        for p in range(NPID):
            with txl.if_(w + NCW * (lane + 32 * p) < nloc), txl.then_():
                txl.ptx.ld.global_.nc.s32(pid[p], pages.ptr_to([lo + w + NCW * (lane + 32 * p)]))
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))

        with txl.if_(lane < NSW), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([w + NCW * lane]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()

        def issue(st, pg):

            with txl.if_(lane == 0), txl.then_():
                z = txl.int32(0)
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    full.ptr_to([st]), txl.uint32(STAGE_BYTES)
                )
                txl.ptx[TMA5](
                    kbuf.ptr_to([st, 0]), txl.address_of(k_map), z, z, g, z, pg,
                    full.ptr_to([st]),
                )
                txl.ptx[TMA5](
                    vbuf.ptr_to([st, 0]), txl.address_of(v_map), z, z, g, z, pg,
                    full.ptr_to([st]),
                )

        for kk in range(NSW):
            pg0 = txl.local_scalar("int32")
            txl.ptx.shfl_sync.idx.b32(
                pg0, pid[0], txl.uint32(kk), txl.uint32(31), txl.uint32(FULL)
            )
            with txl.if_(w + NCW * kk < nloc), txl.then_():
                issue(w + NCW * kk, pg0)

        qa = txl.alloc_local([16], "uint32")
        qn = txl.alloc_local([16], "uint32")

        def load_q(dst, bq):

            for ks in range(8):
                txl.ptx.ld.global_.nc.b32(dst[2 * ks], q.ptr_to([bq, g * HPG + r, 16 * ks + 2 * c]))
                txl.ptx.ld.global_.nc.b32(
                    dst[2 * ks + 1], q.ptr_to([bq, g * HPG + r, 16 * ks + 8 + 2 * c])
                )

        load_q(qa, row[0])

        o = txl.alloc_local([32], "float32")
        sa = txl.alloc_local([4], "float32")
        sb = txl.alloc_local([4], "float32")
        x = txl.alloc_local([4], "float32")
        kf = txl.alloc_local([32], "uint32")
        vf = txl.alloc_local([32], "uint32")
        pw = txl.alloc_local([2], "uint32")
        pb = txl.alloc_local([2], "uint32")
        m_a = txl.local_scalar("float32")
        m_b = txl.local_scalar("float32")
        l_a = txl.local_scalar("float32")
        l_b = txl.local_scalar("float32")
        peer = txl.local_scalar("uint32")

        k_tok = (lane & 7) + ((lane >> 3) & 1) * 8
        k_chk = lane >> 4
        v_tok = (lane & 7) + (lane >> 4) * 8
        v_chk = (lane >> 3) & 1

        with txl.serial(maxs) as si:
            b = row[0]
            n0 = row[1]
            n1 = row[2]
            lv = row[3]
            slot = row[4]
            bn = row[5]

            with txl.if_(si + 1 < maxs), txl.then_():
                txl.ptx.ld.global_.nc.v4.s32(
                    rown[0], rown[1], rown[2], rown[3], seg.ptr_to([cta, si + 1, 0])
                )
                txl.ptx.ld.global_.nc.v4.s32(
                    rown[4], rown[5], rown[6], rown[7], seg.ptr_to([cta, si + 1, 4])
                )
            with txl.if_(bn >= 0), txl.then_():
                load_q(qn, bn)
            with txl.if_(n1 > n0), txl.then_():
                for i in range(32):
                    txl.assign(o[i], txl.float32(0.0))
                txl.assign(m_a, txl.float32(NEG_INF))
                txl.assign(m_b, txl.float32(NEG_INF))
                txl.assign(l_a, txl.float32(0.0))
                txl.assign(l_b, txl.float32(0.0))

                first = n0 + ((w - n0) & 7)
                with txl.serial((n1 - first + 7) >> 3) as it:
                    n = first + it * 8
                    st = n % NST
                    kw = (n - w) >> 3

                    kn = kw + NSW
                    src = pid[NPID - 1]
                    for p in range(NPID - 2, -1, -1):
                        src = txl.Select(kn < 32 * (p + 1), pid[p], src)
                    nxt = txl.local_scalar("int32", init=0)
                    txl.ptx.shfl_sync.idx.b32(
                        nxt, src, txl.cast(kn & 31, "uint32"), txl.uint32(31), txl.uint32(FULL)
                    )
                    with txl.if_(txl.And(kn >= 32 * NPID, n + NST < nloc)), txl.then_():
                        txl.ptx.ld.global_.nc.s32(nxt, pages.ptr_to([lo + n + NST]))
                    _bar_wait(full.ptr_to([st]), (n // NST) & 1)

                    for ks in range(8):
                        half = ks // 4
                        chk = (2 * (ks % 4) + k_chk) ^ (k_tok & 7)
                        off = half * 1024 + k_tok * 64 + chk * 8
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            kf[4 * ks], kf[4 * ks + 1], kf[4 * ks + 2], kf[4 * ks + 3],
                            kbuf.ptr_to([st, off]),
                        )
                    for mt in range(8):
                        hf = mt // 4
                        chk = (2 * (mt % 4) + v_chk) ^ (v_tok & 7)
                        off = hf * 1024 + v_tok * 64 + chk * 8
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                            vf[4 * mt], vf[4 * mt + 1], vf[4 * mt + 2], vf[4 * mt + 3],
                            vbuf.ptr_to([st, off]),
                        )

                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.warp_sync()
                    with txl.if_(n + NST < nloc), txl.then_():
                        issue(st, nxt)

                    for i in range(4):
                        txl.assign(sa[i], txl.float32(0.0))
                        txl.assign(sb[i], txl.float32(0.0))
                    for ks in range(8):
                        acc = sa if ks % 2 == 0 else sb
                        txl.ptx[MMA](
                            acc[0], acc[1], acc[2], acc[3],
                            kf[4 * ks], kf[4 * ks + 1], kf[4 * ks + 2], kf[4 * ks + 3],
                            qa[2 * ks], qa[2 * ks + 1],
                            acc[0], acc[1], acc[2], acc[3],
                        )

                    lim = txl.Select(n == n1 - 1, lv, txl.int32(PS))
                    for i in range(4):
                        tok = r + (i >> 1) * 8
                        txl.assign(
                            x[i],
                            txl.Select(
                                tok < lim, (sa[i] + sb[i]) * txl.float32(SCALE_LOG2),
                                txl.float32(NEG_INF),
                            ),
                        )

                    ta = m_a + txl.float32(THRESH)
                    tb = m_b + txl.float32(THRESH)
                    need = txl.local_scalar("int32", init=0)
                    with txl.if_(
                        txl.Or(txl.Or(x[0] > ta, x[2] > ta), txl.Or(x[1] > tb, x[3] > tb))
                    ), txl.then_():
                        txl.assign(need, 1)
                    any_need = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        any_need, txl.ptx.pred(need), txl.uint32(FULL)
                    )
                    with txl.if_(any_need != 0), txl.then_():
                        tm_a = txl.local_scalar("float32")
                        tm_b = txl.local_scalar("float32")
                        txl.ptx.max.f32(tm_a, x[0], x[2])
                        txl.ptx.max.f32(tm_b, x[1], x[3])
                        for xo in (4, 8, 16):
                            txl.ptx.max.f32(tm_a, tm_a, _xor_f32(tm_a, xo, peer))
                            txl.ptx.max.f32(tm_b, tm_b, _xor_f32(tm_b, xo, peer))
                        txl.ptx.max.f32(tm_a, tm_a, m_a)
                        txl.ptx.max.f32(tm_b, tm_b, m_b)
                        al_a = txl.local_scalar("float32")
                        al_b = txl.local_scalar("float32")
                        txl.ptx.ex2.approx.ftz.f32(al_a, m_a - tm_a)
                        txl.ptx.ex2.approx.ftz.f32(al_b, m_b - tm_b)
                        for mt in range(8):
                            txl.assign(o[4 * mt + 0], o[4 * mt + 0] * al_a)
                            txl.assign(o[4 * mt + 1], o[4 * mt + 1] * al_b)
                            txl.assign(o[4 * mt + 2], o[4 * mt + 2] * al_a)
                            txl.assign(o[4 * mt + 3], o[4 * mt + 3] * al_b)
                        txl.assign(l_a, l_a * al_a)
                        txl.assign(l_b, l_b * al_b)
                        txl.assign(m_a, tm_a)
                        txl.assign(m_b, tm_b)

                    for i in range(4):
                        mref = m_a if i % 2 == 0 else m_b
                        _ex2_diff(x[i], x[i], mref)
                    txl.assign(l_a, l_a + (x[0] + x[2]))
                    txl.assign(l_b, l_b + (x[1] + x[3]))
                    txl.ptx.cvt.rn.bf16x2.f32(pw[0], x[1], x[0])
                    txl.ptx.cvt.rn.bf16x2.f32(pw[1], x[3], x[2])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[0], pw[0])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[1], pw[1])

                    for mt in range(8):
                        txl.ptx[MMA](
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                            vf[4 * mt], vf[4 * mt + 1], vf[4 * mt + 2], vf[4 * mt + 3],
                            pb[0], pb[1],
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                        )

                for xo in (4, 8, 16):
                    txl.assign(l_a, l_a + _xor_f32(l_a, xo, peer))
                    txl.assign(l_b, l_b + _xor_f32(l_b, xo, peer))
                state = [m_a, m_b, l_a, l_b]

                def put(slot_idx):
                    for i, val in enumerate(state):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, 32 + i, lane]), val)
                    for i in range(32):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, i, lane]), o[i])

                with txl.if_(w >= 4), txl.then_():
                    put(w - 4)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))
                with txl.if_(w < 4), txl.then_():
                    om_a = txl.local_scalar("float32")
                    om_b = txl.local_scalar("float32")
                    ol_a = txl.local_scalar("float32")
                    ol_b = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(om_a, xch.ptr_to([w, 32, lane]))
                    txl.ptx.ld.shared.f32(om_b, xch.ptr_to([w, 33, lane]))
                    txl.ptx.ld.shared.f32(ol_a, xch.ptr_to([w, 34, lane]))
                    txl.ptx.ld.shared.f32(ol_b, xch.ptr_to([w, 35, lane]))
                    nm_a = txl.local_scalar("float32")
                    nm_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(nm_a, m_a, om_a)
                    txl.ptx.max.f32(nm_b, m_b, om_b)
                    wa0 = txl.local_scalar("float32")
                    wb0 = txl.local_scalar("float32")
                    wa1 = txl.local_scalar("float32")
                    wb1 = txl.local_scalar("float32")
                    _ex2_diff(wa0, m_a, nm_a)
                    _ex2_diff(wb0, m_b, nm_b)
                    _ex2_diff(wa1, om_a, nm_a)
                    _ex2_diff(wb1, om_b, nm_b)
                    ov = txl.local_scalar("float32")
                    for i in range(32):
                        txl.ptx.ld.shared.f32(ov, xch.ptr_to([w, i, lane]))
                        if i % 2 == 0:
                            txl.assign(o[i], o[i] * wa0 + ov * wa1)
                        else:
                            txl.assign(o[i], o[i] * wb0 + ov * wb1)
                    txl.assign(l_a, l_a * wa0 + ol_a * wa1)
                    txl.assign(l_b, l_b * wb0 + ol_b * wb1)
                    txl.assign(m_a, nm_a)
                    txl.assign(m_b, nm_b)

                    put(w)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))
                with txl.if_(w < 4), txl.then_():

                    sm = txl.alloc_local([16], "float32")
                    for s in range(4):
                        for i in range(4):
                            txl.ptx.ld.shared.f32(sm[4 * s + i], xch.ptr_to([s, 32 + i, lane]))
                    mx_a = txl.local_scalar("float32")
                    mx_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(mx_a, sm[0], sm[4])
                    txl.ptx.max.f32(mx_a, mx_a, sm[8])
                    txl.ptx.max.f32(mx_a, mx_a, sm[12])
                    txl.ptx.max.f32(mx_b, sm[1], sm[5])
                    txl.ptx.max.f32(mx_b, mx_b, sm[9])
                    txl.ptx.max.f32(mx_b, mx_b, sm[13])
                    wts = txl.alloc_local([8], "float32")
                    for s in range(4):
                        _ex2_diff(wts[2 * s], sm[4 * s], mx_a)
                        _ex2_diff(wts[2 * s + 1], sm[4 * s + 1], mx_b)
                    la = txl.local_scalar("float32", init=txl.float32(0.0))
                    lb = txl.local_scalar("float32", init=txl.float32(0.0))
                    for s in range(4):
                        txl.assign(la, la + sm[4 * s + 2] * wts[2 * s])
                        txl.assign(lb, lb + sm[4 * s + 3] * wts[2 * s + 1])
                    res = txl.alloc_local([8], "float32")
                    ov2 = txl.local_scalar("float32")
                    for i in range(8):
                        txl.assign(res[i], txl.float32(0.0))
                    for s in range(4):
                        for i in range(8):
                            txl.ptx.ld.shared.f32(ov2, xch.ptr_to([s, 8 * w + i, lane]))
                            txl.assign(res[i], res[i] + ov2 * wts[2 * s + (i % 2)])
                    for h2 in range(2):
                        txl.ptx.st.global_.v4.f32(
                            o_part.ptr_to([slot, 2 * w + h2, lane, 0]),
                            res[4 * h2 + 0], res[4 * h2 + 1],
                            res[4 * h2 + 2], res[4 * h2 + 3],
                        )
                    with txl.if_(txl.And(w == 0, r == 0)), txl.then_():
                        txl.ptx.st.global_.v4.f32(
                            ml_part.ptr_to([slot, 2 * c, 0]), mx_a, la, mx_b, lb
                        )

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))

            for i in range(SEGW):
                txl.assign(row[i], rown[i])
            for i in range(16):
                txl.assign(qa[i], qn[i])

    return paged_partial

def _build_partial_lat():
    @txl.kernel()
    def paged_partial_lat(
        q: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        k: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        v: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        pages: txl.Tensor((txl.int32(),), "int32"),
        seg: txl.Tensor((txl.int32(), txl.int32(), SEGW), "int32"),
        o_part: txl.Tensor((txl.int32(), 8, 32, 4), "float32"),
        ml_part: txl.Tensor((txl.int32(), HPG, 2), "float32"),
        total: "int32",
        nph: "int32",
        maxs: "int32",
    ):
        k_map = txl.stack_alloca("tensormap", 1)
        v_map = txl.stack_alloca("tensormap", 1)
        _encode_head_map(k_map, k)
        _encode_head_map(v_map, v)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=nph * NKV, block=NCW * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=BACKEND,
        )
        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        g = cta & 3
        jr = cta >> 2
        lo = (total * jr) // nph
        nloc = (total * (jr + 1)) // nph - lo

        smem = txl.smem_pool()
        kbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        vbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        xch = smem.alloc((4, 36, 32), "float32", align=16)
        full = smem.alloc((NST,), "uint64", align=8)

        txl.ptx.griddepcontrol.launch_dependents()

        w = warp
        r = lane >> 2
        c = lane & 3

        row = txl.alloc_local([SEGW], "int32")
        qa = txl.alloc_local([16], "uint32")
        txl.ptx.ld.global_.nc.v4.s32(row[0], row[1], row[2], row[3], seg.ptr_to([cta, 0, 0]))
        txl.ptx.ld.global_.nc.v4.s32(row[4], row[5], row[6], row[7], seg.ptr_to([cta, 0, 4]))

        pid = txl.local_scalar("int32", init=0)
        with txl.if_(w + 8 * lane < nloc), txl.then_():
            txl.ptx.ld.global_.nc.s32(pid, pages.ptr_to([lo + w + 8 * lane]))
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))

        with txl.if_(lane < NSW), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([w + NCW * lane]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()

        def issue(st, pg):

            with txl.if_(lane == 0), txl.then_():
                z = txl.int32(0)
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    full.ptr_to([st]), txl.uint32(STAGE_BYTES)
                )
                txl.ptx[TMA5](
                    kbuf.ptr_to([st, 0]), txl.address_of(k_map), z, z, g, z, pg,
                    full.ptr_to([st]),
                )
                txl.ptx[TMA5](
                    vbuf.ptr_to([st, 0]), txl.address_of(v_map), z, z, g, z, pg,
                    full.ptr_to([st]),
                )

        def load_q(bq):

            for ks in range(8):
                txl.ptx.ld.global_.nc.b32(
                    qa[2 * ks], q.ptr_to([bq, g * HPG + r, 16 * ks + 2 * c])
                )
                txl.ptx.ld.global_.nc.b32(
                    qa[2 * ks + 1], q.ptr_to([bq, g * HPG + r, 16 * ks + 8 + 2 * c])
                )

        for kk in range(NSW):
            pg0 = txl.local_scalar("int32")
            txl.ptx.shfl_sync.idx.b32(
                pg0, pid, txl.uint32(kk), txl.uint32(31), txl.uint32(FULL)
            )
            with txl.if_(w + NCW * kk < nloc), txl.then_():
                issue(w + NCW * kk, pg0)
            if kk == 0:
                load_q(row[0])

        o = txl.alloc_local([32], "float32")
        sa = txl.alloc_local([4], "float32")
        sb = txl.alloc_local([4], "float32")
        x = txl.alloc_local([4], "float32")
        af = txl.alloc_local([4], "uint32")
        bf = txl.alloc_local([4], "uint32")
        pw = txl.alloc_local([2], "uint32")
        pb = txl.alloc_local([2], "uint32")
        m_a = txl.local_scalar("float32")
        m_b = txl.local_scalar("float32")
        l_a = txl.local_scalar("float32")
        l_b = txl.local_scalar("float32")
        peer = txl.local_scalar("uint32")

        k_tok = (lane & 7) + ((lane >> 3) & 1) * 8
        k_chk = lane >> 4
        v_tok = (lane & 7) + (lane >> 4) * 8
        v_chk = (lane >> 3) & 1

        with txl.serial(maxs) as si:
            with txl.if_(si > 0), txl.then_():
                txl.ptx.ld.global_.nc.v4.s32(
                    row[0], row[1], row[2], row[3], seg.ptr_to([cta, si, 0])
                )
                txl.ptx.ld.global_.nc.v4.s32(
                    row[4], row[5], row[6], row[7], seg.ptr_to([cta, si, 4])
                )
                load_q(row[0])
            n0 = row[1]
            n1 = row[2]
            lv = row[3]
            slot = row[4]
            with txl.if_(n1 > n0), txl.then_():
                for i in range(32):
                    txl.assign(o[i], txl.float32(0.0))
                txl.assign(m_a, txl.float32(NEG_INF))
                txl.assign(m_b, txl.float32(NEG_INF))
                txl.assign(l_a, txl.float32(0.0))
                txl.assign(l_b, txl.float32(0.0))

                first = n0 + ((w - n0) & 7)
                with txl.serial((n1 - first + 7) >> 3) as it:
                    n = first + it * 8
                    st = n % NST
                    kw = (n - w) >> 3

                    nxt = txl.local_scalar("int32", init=0)
                    txl.ptx.shfl_sync.idx.b32(
                        nxt, pid, txl.cast((kw + NSW) & 31, "uint32"), txl.uint32(31),
                        txl.uint32(FULL),
                    )
                    with txl.if_(
                        txl.And(kw + NSW >= 32, n + NST < nloc)
                    ), txl.then_():
                        txl.ptx.ld.global_.nc.s32(nxt, pages.ptr_to([lo + n + NST]))
                    _bar_wait(full.ptr_to([st]), (n // NST) & 1)

                    for i in range(4):
                        txl.assign(sa[i], txl.float32(0.0))
                        txl.assign(sb[i], txl.float32(0.0))
                    for ks in range(8):
                        half = ks // 4
                        chk = (2 * (ks % 4) + k_chk) ^ (k_tok & 7)
                        off = half * 1024 + k_tok * 64 + chk * 8
                        frag = af if ks % 2 == 0 else bf
                        acc = sa if ks % 2 == 0 else sb
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            frag[0], frag[1], frag[2], frag[3], kbuf.ptr_to([st, off])
                        )
                        txl.ptx[MMA](
                            acc[0], acc[1], acc[2], acc[3],
                            frag[0], frag[1], frag[2], frag[3],
                            qa[2 * ks], qa[2 * ks + 1],
                            acc[0], acc[1], acc[2], acc[3],
                        )

                    lim = txl.Select(n == n1 - 1, lv, txl.int32(PS))
                    for i in range(4):
                        tok = r + (i >> 1) * 8
                        txl.assign(
                            x[i],
                            txl.Select(
                                tok < lim, (sa[i] + sb[i]) * txl.float32(SCALE_LOG2),
                                txl.float32(NEG_INF),
                            ),
                        )

                    ta = m_a + txl.float32(THRESH)
                    tb = m_b + txl.float32(THRESH)
                    need = txl.local_scalar("int32", init=0)
                    with txl.if_(
                        txl.Or(txl.Or(x[0] > ta, x[2] > ta), txl.Or(x[1] > tb, x[3] > tb))
                    ), txl.then_():
                        txl.assign(need, 1)
                    any_need = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        any_need, txl.ptx.pred(need), txl.uint32(FULL)
                    )
                    with txl.if_(any_need != 0), txl.then_():
                        tm_a = txl.local_scalar("float32")
                        tm_b = txl.local_scalar("float32")
                        txl.ptx.max.f32(tm_a, x[0], x[2])
                        txl.ptx.max.f32(tm_b, x[1], x[3])
                        for xo in (4, 8, 16):
                            txl.ptx.max.f32(tm_a, tm_a, _xor_f32(tm_a, xo, peer))
                            txl.ptx.max.f32(tm_b, tm_b, _xor_f32(tm_b, xo, peer))
                        txl.ptx.max.f32(tm_a, tm_a, m_a)
                        txl.ptx.max.f32(tm_b, tm_b, m_b)
                        al_a = txl.local_scalar("float32")
                        al_b = txl.local_scalar("float32")
                        txl.ptx.ex2.approx.ftz.f32(al_a, m_a - tm_a)
                        txl.ptx.ex2.approx.ftz.f32(al_b, m_b - tm_b)
                        for mt in range(8):
                            txl.assign(o[4 * mt + 0], o[4 * mt + 0] * al_a)
                            txl.assign(o[4 * mt + 1], o[4 * mt + 1] * al_b)
                            txl.assign(o[4 * mt + 2], o[4 * mt + 2] * al_a)
                            txl.assign(o[4 * mt + 3], o[4 * mt + 3] * al_b)
                        txl.assign(l_a, l_a * al_a)
                        txl.assign(l_b, l_b * al_b)
                        txl.assign(m_a, tm_a)
                        txl.assign(m_b, tm_b)

                    for i in range(4):
                        mref = m_a if i % 2 == 0 else m_b
                        _ex2_diff(x[i], x[i], mref)
                    txl.assign(l_a, l_a + (x[0] + x[2]))
                    txl.assign(l_b, l_b + (x[1] + x[3]))
                    txl.ptx.cvt.rn.bf16x2.f32(pw[0], x[1], x[0])
                    txl.ptx.cvt.rn.bf16x2.f32(pw[1], x[3], x[2])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[0], pw[0])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[1], pw[1])

                    for mt in range(8):
                        hf = mt // 4
                        chk = (2 * (mt % 4) + v_chk) ^ (v_tok & 7)
                        off = hf * 1024 + v_tok * 64 + chk * 8
                        frag = af if mt % 2 == 0 else bf
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                            frag[0], frag[1], frag[2], frag[3], vbuf.ptr_to([st, off])
                        )
                        txl.ptx[MMA](
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                            frag[0], frag[1], frag[2], frag[3],
                            pb[0], pb[1],
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                        )

                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.warp_sync()
                    with txl.if_(n + NST < nloc), txl.then_():
                        issue(st, nxt)

                for xo in (4, 8, 16):
                    txl.assign(l_a, l_a + _xor_f32(l_a, xo, peer))
                    txl.assign(l_b, l_b + _xor_f32(l_b, xo, peer))
                state = [m_a, m_b, l_a, l_b]

                def put(slot_idx):
                    for i, val in enumerate(state):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, 32 + i, lane]), val)
                    for i in range(32):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, i, lane]), o[i])

                with txl.if_(w >= 4), txl.then_():
                    put(w - 4)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))
                with txl.if_(w < 4), txl.then_():
                    om_a = txl.local_scalar("float32")
                    om_b = txl.local_scalar("float32")
                    ol_a = txl.local_scalar("float32")
                    ol_b = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(om_a, xch.ptr_to([w, 32, lane]))
                    txl.ptx.ld.shared.f32(om_b, xch.ptr_to([w, 33, lane]))
                    txl.ptx.ld.shared.f32(ol_a, xch.ptr_to([w, 34, lane]))
                    txl.ptx.ld.shared.f32(ol_b, xch.ptr_to([w, 35, lane]))
                    nm_a = txl.local_scalar("float32")
                    nm_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(nm_a, m_a, om_a)
                    txl.ptx.max.f32(nm_b, m_b, om_b)
                    wa0 = txl.local_scalar("float32")
                    wb0 = txl.local_scalar("float32")
                    wa1 = txl.local_scalar("float32")
                    wb1 = txl.local_scalar("float32")
                    _ex2_diff(wa0, m_a, nm_a)
                    _ex2_diff(wb0, m_b, nm_b)
                    _ex2_diff(wa1, om_a, nm_a)
                    _ex2_diff(wb1, om_b, nm_b)
                    ov = txl.local_scalar("float32")
                    for i in range(32):
                        txl.ptx.ld.shared.f32(ov, xch.ptr_to([w, i, lane]))
                        if i % 2 == 0:
                            txl.assign(o[i], o[i] * wa0 + ov * wa1)
                        else:
                            txl.assign(o[i], o[i] * wb0 + ov * wb1)
                    txl.assign(l_a, l_a * wa0 + ol_a * wa1)
                    txl.assign(l_b, l_b * wb0 + ol_b * wb1)
                    txl.assign(m_a, nm_a)
                    txl.assign(m_b, nm_b)

                    put(w)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))
                with txl.if_(w < 4), txl.then_():

                    sm = txl.alloc_local([16], "float32")
                    for s in range(4):
                        for i in range(4):
                            txl.ptx.ld.shared.f32(sm[4 * s + i], xch.ptr_to([s, 32 + i, lane]))
                    mx_a = txl.local_scalar("float32")
                    mx_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(mx_a, sm[0], sm[4])
                    txl.ptx.max.f32(mx_a, mx_a, sm[8])
                    txl.ptx.max.f32(mx_a, mx_a, sm[12])
                    txl.ptx.max.f32(mx_b, sm[1], sm[5])
                    txl.ptx.max.f32(mx_b, mx_b, sm[9])
                    txl.ptx.max.f32(mx_b, mx_b, sm[13])
                    wts = txl.alloc_local([8], "float32")
                    for s in range(4):
                        _ex2_diff(wts[2 * s], sm[4 * s], mx_a)
                        _ex2_diff(wts[2 * s + 1], sm[4 * s + 1], mx_b)
                    la = txl.local_scalar("float32", init=txl.float32(0.0))
                    lb = txl.local_scalar("float32", init=txl.float32(0.0))
                    for s in range(4):
                        txl.assign(la, la + sm[4 * s + 2] * wts[2 * s])
                        txl.assign(lb, lb + sm[4 * s + 3] * wts[2 * s + 1])
                    res = txl.alloc_local([8], "float32")
                    ov2 = txl.local_scalar("float32")
                    for i in range(8):
                        txl.assign(res[i], txl.float32(0.0))
                    for s in range(4):
                        for i in range(8):
                            txl.ptx.ld.shared.f32(ov2, xch.ptr_to([s, 8 * w + i, lane]))
                            txl.assign(res[i], res[i] + ov2 * wts[2 * s + (i % 2)])
                    for h2 in range(2):
                        txl.ptx.st.global_.v4.f32(
                            o_part.ptr_to([slot, 2 * w + h2, lane, 0]),
                            res[4 * h2 + 0], res[4 * h2 + 1],
                            res[4 * h2 + 2], res[4 * h2 + 3],
                        )
                    with txl.if_(txl.And(w == 0, r == 0)), txl.then_():
                        txl.ptx.st.global_.v4.f32(
                            ml_part.ptr_to([slot, 2 * c, 0]), mx_a, la, mx_b, lb
                        )

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))

    return paged_partial_lat

def _build_fused(unroll, hs, dh=False):
    @txl.kernel()
    def paged_fused(
        q: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        k: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        v: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        pages: txl.Tensor((txl.int32(), txl.int32()), "int32"),
        seg: txl.Tensor((txl.int32(), txl.int32(), SEGW), "int32"),
        o_part: txl.Tensor((txl.int32(), 8, 4, 8, 4), "float32"),
        ml_part: txl.Tensor((txl.int32(), 8, HPG, 2), "float32"),
        rs_off: txl.Tensor((txl.int32(),), "int32"),
        rinfo: txl.Tensor((txl.int32(), 4), "int32"),
        phys: txl.Tensor((txl.int32(), 2), "int32"),
        out: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        total: "int32",
        nph: "int32",
        maxs: "int32",
        num_req: "int32",
    ):
        k_map = txl.stack_alloca("tensormap", 1)
        v_map = txl.stack_alloca("tensormap", 1)
        _encode_head_map(k_map, k)
        _encode_head_map(v_map, v)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=nph * NKV, block=NCW * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=BACKEND,
        )
        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        if dh:

            smi_r = txl.local_scalar("uint32", init=txl.cuda.mov_sreg(32, "smid"))
            prow = txl.reinterpret(smi_r, ty="int32")
            rinf = txl.alloc_local([4], "int32")
            txl.ptx.ld.global_.nc.v4.s32(rinf[0], rinf[1], rinf[2], rinf[3], rinfo.ptr_to([prow, 0]))
            g = rinf[3] & 3
            nloc = rinf[3] >> 2
            lo = 0
        else:
            prow = cta
            g = cta & 3
            jr = cta >> 2
            lo = (total * jr) // nph
            nloc = (total * (jr + 1)) // nph - lo

        smem = txl.smem_pool()
        kbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        vbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        xch = smem.alloc((4, 36, 32), "float32", align=16)
        full = smem.alloc((NST,), "uint64", align=8)

        w = warp
        r = lane >> 2
        c = lane & 3

        row = txl.alloc_local([SEGW], "int32")
        qa = txl.alloc_local([16], "uint32")
        txl.ptx.ld.global_.nc.v4.s32(row[0], row[1], row[2], row[3], seg.ptr_to([prow, 0, 0]))
        txl.ptx.ld.global_.nc.v4.s32(row[4], row[5], row[6], row[7], seg.ptr_to([prow, 0, 4]))

        pid = txl.local_scalar("int32", init=0)
        if dh:

            txl.ptx.ld.global_.nc.s32(pid, pages.ptr_to([prow, w + 8 * lane]))
        else:
            with txl.if_(w + 8 * lane < nloc), txl.then_():
                txl.ptx.ld.global_.nc.s32(pid, pages.ptr_to([g, lo + w + 8 * lane]))
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))

        with txl.if_(lane < NSW), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([w + NCW * lane]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()

        def issue(st, pg):

            with txl.if_(lane == 0), txl.then_():
                z = txl.int32(0)
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    full.ptr_to([st]), txl.uint32(STAGE_BYTES)
                )
                txl.ptx[TMA5](
                    kbuf.ptr_to([st, 0]), txl.address_of(k_map), z, z, g, z, pg,
                    full.ptr_to([st]),
                )
                txl.ptx[TMA5](
                    vbuf.ptr_to([st, 0]), txl.address_of(v_map), z, z, g, z, pg,
                    full.ptr_to([st]),
                )

        def load_q(bq):

            for ks in range(8):
                txl.ptx.ld.global_.nc.b32(
                    qa[2 * ks], q.ptr_to([bq, g * HPG + r, 16 * ks + 2 * c])
                )
                txl.ptx.ld.global_.nc.b32(
                    qa[2 * ks + 1], q.ptr_to([bq, g * HPG + r, 16 * ks + 8 + 2 * c])
                )

        for kk in range(NSW):
            pg0 = txl.local_scalar("int32")
            txl.ptx.shfl_sync.idx.b32(
                pg0, pid, txl.uint32(kk), txl.uint32(31), txl.uint32(FULL)
            )
            with txl.if_(w + NCW * kk < nloc), txl.then_():
                issue(w + NCW * kk, pg0)
            if kk == 0:
                load_q(row[0])

        o = txl.alloc_local([32], "float32")
        sa = txl.alloc_local([4], "float32")
        sb = txl.alloc_local([4], "float32")
        x = txl.alloc_local([4], "float32")
        af = txl.alloc_local([4], "uint32")
        bf = txl.alloc_local([4], "uint32")
        pw = txl.alloc_local([2], "uint32")
        pb = txl.alloc_local([2], "uint32")
        m_a = txl.local_scalar("float32")
        m_b = txl.local_scalar("float32")
        l_a = txl.local_scalar("float32")
        l_b = txl.local_scalar("float32")
        peer = txl.local_scalar("uint32")

        k_tok = (lane & 7) + ((lane >> 3) & 1) * 8
        k_chk = lane >> 4
        v_tok = (lane & 7) + (lane >> 4) * 8
        v_chk = (lane >> 3) & 1

        with txl.serial(maxs) as si:
            with txl.if_(si > 0), txl.then_():
                txl.ptx.ld.global_.nc.v4.s32(
                    row[0], row[1], row[2], row[3], seg.ptr_to([prow, si, 0])
                )
                txl.ptx.ld.global_.nc.v4.s32(
                    row[4], row[5], row[6], row[7], seg.ptr_to([prow, si, 4])
                )
                load_q(row[0])
            n0 = row[1]
            n1 = row[2]
            lv = row[3]
            slot = row[4]
            slot_m = row[6] if dh else slot
            with txl.if_(n1 > n0), txl.then_():
                for i in range(32):
                    txl.assign(o[i], txl.float32(0.0))
                txl.assign(m_a, txl.float32(NEG_INF))
                txl.assign(m_b, txl.float32(NEG_INF))
                txl.assign(l_a, txl.float32(0.0))
                txl.assign(l_b, txl.float32(0.0))

                first = n0 + ((w - n0) & 7)
                with txl.serial((n1 - first + 7) >> 3) as it:
                    n = first + it * 8
                    st = n % NST
                    kw = (n - w) >> 3

                    nxt = txl.local_scalar("int32", init=0)
                    txl.ptx.shfl_sync.idx.b32(
                        nxt, pid, txl.cast((kw + NSW) & 31, "uint32"), txl.uint32(31),
                        txl.uint32(FULL),
                    )
                    with txl.if_(
                        txl.And(kw + NSW >= 32, n + NST < nloc)
                    ), txl.then_():
                        txl.ptx.ld.global_.nc.s32(nxt, pages.ptr_to([prow if dh else g, lo + n + NST]))
                    _bar_wait(full.ptr_to([st]), (n // NST) & 1)

                    for i in range(4):
                        txl.assign(sa[i], txl.float32(0.0))
                        txl.assign(sb[i], txl.float32(0.0))
                    for ks in range(8):
                        half = ks // 4
                        chk = (2 * (ks % 4) + k_chk) ^ (k_tok & 7)
                        off = half * 1024 + k_tok * 64 + chk * 8
                        frag = af if ks % 2 == 0 else bf
                        acc = sa if ks % 2 == 0 else sb
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            frag[0], frag[1], frag[2], frag[3], kbuf.ptr_to([st, off])
                        )
                        txl.ptx[MMA](
                            acc[0], acc[1], acc[2], acc[3],
                            frag[0], frag[1], frag[2], frag[3],
                            qa[2 * ks], qa[2 * ks + 1],
                            acc[0], acc[1], acc[2], acc[3],
                        )

                    lim = txl.Select(n == n1 - 1, lv, txl.int32(PS))
                    for i in range(4):
                        tok = r + (i >> 1) * 8
                        txl.assign(
                            x[i],
                            txl.Select(
                                tok < lim, (sa[i] + sb[i]) * txl.float32(SCALE_LOG2),
                                txl.float32(NEG_INF),
                            ),
                        )

                    ta = m_a + txl.float32(THRESH)
                    tb = m_b + txl.float32(THRESH)
                    need = txl.local_scalar("int32", init=0)
                    with txl.if_(
                        txl.Or(txl.Or(x[0] > ta, x[2] > ta), txl.Or(x[1] > tb, x[3] > tb))
                    ), txl.then_():
                        txl.assign(need, 1)
                    any_need = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        any_need, txl.ptx.pred(need), txl.uint32(FULL)
                    )
                    with txl.if_(any_need != 0), txl.then_():
                        tm_a = txl.local_scalar("float32")
                        tm_b = txl.local_scalar("float32")
                        txl.ptx.max.f32(tm_a, x[0], x[2])
                        txl.ptx.max.f32(tm_b, x[1], x[3])
                        for xo in (4, 8, 16):
                            txl.ptx.max.f32(tm_a, tm_a, _xor_f32(tm_a, xo, peer))
                            txl.ptx.max.f32(tm_b, tm_b, _xor_f32(tm_b, xo, peer))
                        txl.ptx.max.f32(tm_a, tm_a, m_a)
                        txl.ptx.max.f32(tm_b, tm_b, m_b)
                        al_a = txl.local_scalar("float32")
                        al_b = txl.local_scalar("float32")
                        txl.ptx.ex2.approx.ftz.f32(al_a, m_a - tm_a)
                        txl.ptx.ex2.approx.ftz.f32(al_b, m_b - tm_b)
                        for mt in range(8):
                            txl.assign(o[4 * mt + 0], o[4 * mt + 0] * al_a)
                            txl.assign(o[4 * mt + 1], o[4 * mt + 1] * al_b)
                            txl.assign(o[4 * mt + 2], o[4 * mt + 2] * al_a)
                            txl.assign(o[4 * mt + 3], o[4 * mt + 3] * al_b)
                        txl.assign(l_a, l_a * al_a)
                        txl.assign(l_b, l_b * al_b)
                        txl.assign(m_a, tm_a)
                        txl.assign(m_b, tm_b)

                    for i in range(4):
                        mref = m_a if i % 2 == 0 else m_b
                        _ex2_diff(x[i], x[i], mref)
                    txl.assign(l_a, l_a + (x[0] + x[2]))
                    txl.assign(l_b, l_b + (x[1] + x[3]))
                    txl.ptx.cvt.rn.bf16x2.f32(pw[0], x[1], x[0])
                    txl.ptx.cvt.rn.bf16x2.f32(pw[1], x[3], x[2])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[0], pw[0])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[1], pw[1])

                    for mt in range(8):
                        hf = mt // 4
                        chk = (2 * (mt % 4) + v_chk) ^ (v_tok & 7)
                        off = hf * 1024 + v_tok * 64 + chk * 8
                        frag = af if mt % 2 == 0 else bf
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                            frag[0], frag[1], frag[2], frag[3], vbuf.ptr_to([st, off])
                        )
                        txl.ptx[MMA](
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                            frag[0], frag[1], frag[2], frag[3],
                            pb[0], pb[1],
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                        )

                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.warp_sync()
                    with txl.if_(n + NST < nloc), txl.then_():
                        issue(st, nxt)

                for xo in (4, 8, 16):
                    txl.assign(l_a, l_a + _xor_f32(l_a, xo, peer))
                    txl.assign(l_b, l_b + _xor_f32(l_b, xo, peer))
                state = [m_a, m_b, l_a, l_b]

                def put(slot_idx):
                    for i, val in enumerate(state):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, 32 + i, lane]), val)
                    for i in range(32):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, i, lane]), o[i])

                rk = (n1 - 1 - w) & 7
                pr = rk & 3
                pbar = txl.uint32(2) + txl.cast(pr, "uint32")
                with txl.if_(rk >= 4), txl.then_():
                    put(pr)
                    txl.ptx.bar.arrive(pbar, txl.uint32(64))
                with txl.if_(rk < 4), txl.then_():
                    txl.ptx.bar.sync(pbar, txl.uint32(64))
                    om_a = txl.local_scalar("float32")
                    om_b = txl.local_scalar("float32")
                    ol_a = txl.local_scalar("float32")
                    ol_b = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(om_a, xch.ptr_to([pr, 32, lane]))
                    txl.ptx.ld.shared.f32(om_b, xch.ptr_to([pr, 33, lane]))
                    txl.ptx.ld.shared.f32(ol_a, xch.ptr_to([pr, 34, lane]))
                    txl.ptx.ld.shared.f32(ol_b, xch.ptr_to([pr, 35, lane]))
                    nm_a = txl.local_scalar("float32")
                    nm_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(nm_a, m_a, om_a)
                    txl.ptx.max.f32(nm_b, m_b, om_b)
                    wa0 = txl.local_scalar("float32")
                    wb0 = txl.local_scalar("float32")
                    wa1 = txl.local_scalar("float32")
                    wb1 = txl.local_scalar("float32")
                    _ex2_diff(wa0, m_a, nm_a)
                    _ex2_diff(wb0, m_b, nm_b)
                    _ex2_diff(wa1, om_a, nm_a)
                    _ex2_diff(wb1, om_b, nm_b)
                    ov = txl.local_scalar("float32")
                    for i in range(32):
                        txl.ptx.ld.shared.f32(ov, xch.ptr_to([pr, i, lane]))
                        if i % 2 == 0:
                            txl.assign(o[i], o[i] * wa0 + ov * wa1)
                        else:
                            txl.assign(o[i], o[i] * wb0 + ov * wb1)
                    txl.assign(l_a, l_a * wa0 + ol_a * wa1)
                    txl.assign(l_b, l_b * wb0 + ol_b * wb1)
                    txl.assign(m_a, nm_a)
                    txl.assign(m_b, nm_b)

                    put(pr)
                    txl.ptx.bar.sync(txl.uint32(6), txl.uint32(128))

                    sm = txl.alloc_local([16], "float32")
                    for s in range(4):
                        for i in range(4):
                            txl.ptx.ld.shared.f32(sm[4 * s + i], xch.ptr_to([s, 32 + i, lane]))
                    mx_a = txl.local_scalar("float32")
                    mx_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(mx_a, sm[0], sm[4])
                    txl.ptx.max.f32(mx_a, mx_a, sm[8])
                    txl.ptx.max.f32(mx_a, mx_a, sm[12])
                    txl.ptx.max.f32(mx_b, sm[1], sm[5])
                    txl.ptx.max.f32(mx_b, mx_b, sm[9])
                    txl.ptx.max.f32(mx_b, mx_b, sm[13])
                    wts = txl.alloc_local([8], "float32")
                    for s in range(4):
                        _ex2_diff(wts[2 * s], sm[4 * s], mx_a)
                        _ex2_diff(wts[2 * s + 1], sm[4 * s + 1], mx_b)
                    la = txl.local_scalar("float32", init=txl.float32(0.0))
                    lb = txl.local_scalar("float32", init=txl.float32(0.0))
                    for s in range(4):
                        txl.assign(la, la + sm[4 * s + 2] * wts[2 * s])
                        txl.assign(lb, lb + sm[4 * s + 3] * wts[2 * s + 1])
                    res = txl.alloc_local([8], "float32")
                    ov2 = txl.local_scalar("float32")
                    for i in range(8):
                        txl.assign(res[i], txl.float32(0.0))
                    for s in range(4):
                        for i in range(8):
                            txl.ptx.ld.shared.f32(ov2, xch.ptr_to([s, 8 * pr + i, lane]))
                            txl.assign(res[i], res[i] + ov2 * wts[2 * s + (i % 2)])

                    for h2 in range(2):
                        txl.ptx.st.relaxed.gpu.global_.v4.f32(
                            o_part.ptr_to([slot, 2 * pr + h2, c, r, 0]),
                            res[4 * h2 + 0], res[4 * h2 + 1],
                            res[4 * h2 + 2], res[4 * h2 + 3],
                        )
                    with txl.if_(r == 0), txl.then_():
                        for h2 in range(2):
                            txl.ptx.st.relaxed.gpu.global_.v4.f32(
                                ml_part.ptr_to([slot_m, 2 * pr + h2, 2 * c, 0]), mx_a, la, mx_b, lb
                            )

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))

        LHS = {1: 0, 2: 1, 4: 2}[hs]
        NCH = 32 // hs
        LCH = 5 - LHS
        SG = NCW * 32 // NCH
        role = rinf[0] if dh else cta
        with txl.if_(txl.And(role >= 0, role < num_req * (32 * hs))), txl.then_():
            U = unroll
            hq = role & (hs - 1)
            mt = (role >> LHS) & 7
            bg = role >> (LHS + 3)
            mb = role >> (LHS + 5)
            mg = (role >> (LHS + 3)) & 3
            ch = lane & (NCH - 1)
            cc = hq * (4 // hs) + (ch >> 3)
            rr = ch & 7
            sg = w * (32 // NCH) + (lane >> LCH)
            s_lo = txl.local_scalar("int32")
            s_hi = txl.local_scalar("int32")
            po = txl.alloc_local([U], "int32")
            pm = txl.alloc_local([U], "int32")
            if dh:
                txl.assign(s_lo, rinf[1])
                txl.assign(s_hi, rinf[2])
            else:
                txl.ptx.ld.global_.nc.s32(s_lo, rs_off.ptr_to([bg]))
                txl.ptx.ld.global_.nc.s32(s_hi, rs_off.ptr_to([bg + 1]))
            for u in range(U):
                sl0 = s_lo + sg + u * SG
                slc0 = txl.Select(sl0 < s_hi, sl0, s_hi - 1)
                if dh:
                    txl.ptx.ld.global_.nc.s32(po[u], phys.ptr_to([slc0, 0]))
                    txl.ptx.ld.global_.nc.s32(pm[u], phys.ptr_to([slc0, 1]))
                else:
                    txl.assign(po[u], slc0)
                    txl.assign(pm[u], slc0)
            ml = txl.alloc_local([4 * U], "float32")
            ov = txl.alloc_local([4 * U], "float32")

            pend = txl.local_scalar("int32", init=1)
            t_now = txl.local_scalar("int64", init=txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))
            t_lim = txl.local_scalar("int64", init=t_now + txl.int64(MAX_WAIT_NS))
            with txl.while_(txl.And(pend > 0, t_now < t_lim)):
                for u in range(U):
                    txl.ptx.ld.relaxed.gpu.global_.v4.f32(
                        ml[4 * u + 0], ml[4 * u + 1], ml[4 * u + 2], ml[4 * u + 3],
                        ml_part.ptr_to([pm[u], mt, 2 * cc, 0]),
                    )
                    txl.ptx.ld.relaxed.gpu.global_.v4.f32(
                        ov[4 * u + 0], ov[4 * u + 1], ov[4 * u + 2], ov[4 * u + 3],
                        o_part.ptr_to([po[u], mt, cc, rr, 0]),
                    )
                txl.assign(pend, 0)
                for u in range(U):
                    bad = txl.Or(
                        txl.Or(
                            txl.Or(_is_sent(ml[4 * u + 0]), _is_sent(ml[4 * u + 1])),
                            txl.Or(_is_sent(ml[4 * u + 2]), _is_sent(ml[4 * u + 3])),
                        ),
                        txl.Or(
                            txl.Or(_is_sent(ov[4 * u + 0]), _is_sent(ov[4 * u + 1])),
                            txl.Or(_is_sent(ov[4 * u + 2]), _is_sent(ov[4 * u + 3])),
                        ),
                    )

                    inr0 = s_lo + sg + u * SG < s_hi
                    txl.assign(pend, pend + txl.Select(txl.And(bad, inr0), txl.int32(1), txl.int32(0)))
                txl.assign(t_now, txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))

            for u in range(U):
                inr = s_lo + sg + u * SG < s_hi
                txl.assign(ml[4 * u + 0], txl.Select(inr, ml[4 * u + 0], txl.float32(NEG_INF)))
                txl.assign(ml[4 * u + 1], txl.Select(inr, ml[4 * u + 1], txl.float32(0.0)))
                txl.assign(ml[4 * u + 2], txl.Select(inr, ml[4 * u + 2], txl.float32(NEG_INF)))
                txl.assign(ml[4 * u + 3], txl.Select(inr, ml[4 * u + 3], txl.float32(0.0)))
                for i in range(4):
                    txl.assign(ov[4 * u + i], txl.Select(inr, ov[4 * u + i], txl.float32(0.0)))

            txl.cuda.warp_sync()
            sti = txl.local_scalar("int32", init=txl.int32(SENT))
            snt = txl.reinterpret(sti, ty="float32")
            for u in range(U):
                sl = s_lo + sg + u * SG
                with txl.if_(sl < s_hi), txl.then_():
                    txl.ptx.st.relaxed.gpu.global_.v4.f32(
                        o_part.ptr_to([po[u], mt, cc, rr, 0]), snt, snt, snt, snt
                    )
                    with txl.if_(rr == 0), txl.then_():
                        txl.ptx.st.relaxed.gpu.global_.v4.f32(
                            ml_part.ptr_to([pm[u], mt, 2 * cc, 0]), snt, snt, snt, snt
                        )
            m_a = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            m_b = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            for u in range(U):
                txl.ptx.max.f32(m_a, m_a, ml[4 * u + 0])
                txl.ptx.max.f32(m_b, m_b, ml[4 * u + 2])
            l_a = txl.local_scalar("float32", init=txl.float32(0.0))
            l_b = txl.local_scalar("float32", init=txl.float32(0.0))
            acc = txl.alloc_local([4], "float32")
            for i in range(4):
                txl.assign(acc[i], txl.float32(0.0))
            wa = txl.local_scalar("float32")
            wb = txl.local_scalar("float32")
            for u in range(U):
                _ex2_diff(wa, ml[4 * u + 0], m_a)
                _ex2_diff(wb, ml[4 * u + 2], m_b)
                txl.assign(l_a, l_a + ml[4 * u + 1] * wa)
                txl.assign(l_b, l_b + ml[4 * u + 3] * wb)
                txl.assign(acc[0], acc[0] + ov[4 * u + 0] * wa)
                txl.assign(acc[1], acc[1] + ov[4 * u + 1] * wb)
                txl.assign(acc[2], acc[2] + ov[4 * u + 2] * wa)
                txl.assign(acc[3], acc[3] + ov[4 * u + 3] * wb)

            peer = txl.local_scalar("uint32")
            xo = NCH
            while xo < 32:
                om_a = txl.local_scalar("float32", init=_xor_f32(m_a, xo, peer))
                om_b = txl.local_scalar("float32", init=_xor_f32(m_b, xo, peer))
                ol_a = txl.local_scalar("float32", init=_xor_f32(l_a, xo, peer))
                ol_b = txl.local_scalar("float32", init=_xor_f32(l_b, xo, peer))
                oa = txl.alloc_local([4], "float32")
                for i in range(4):
                    txl.assign(oa[i], _xor_f32(acc[i], xo, peer))
                nm_a = txl.local_scalar("float32")
                nm_b = txl.local_scalar("float32")
                txl.ptx.max.f32(nm_a, m_a, om_a)
                txl.ptx.max.f32(nm_b, m_b, om_b)
                wa0 = txl.local_scalar("float32")
                wb0 = txl.local_scalar("float32")
                wa1 = txl.local_scalar("float32")
                wb1 = txl.local_scalar("float32")
                _ex2_diff(wa0, m_a, nm_a)
                _ex2_diff(wb0, m_b, nm_b)
                _ex2_diff(wa1, om_a, nm_a)
                _ex2_diff(wb1, om_b, nm_b)
                txl.assign(l_a, l_a * wa0 + ol_a * wa1)
                txl.assign(l_b, l_b * wb0 + ol_b * wb1)
                txl.assign(acc[0], acc[0] * wa0 + oa[0] * wa1)
                txl.assign(acc[1], acc[1] * wb0 + oa[1] * wb1)
                txl.assign(acc[2], acc[2] * wa0 + oa[2] * wa1)
                txl.assign(acc[3], acc[3] * wb0 + oa[3] * wb1)
                txl.assign(m_a, nm_a)
                txl.assign(m_b, nm_b)
                xo *= 2

            red = txl.decl_tensor((8, NCW, 32), "float32", data=xch.data, scope="shared.dyn", align=16)
            vals = (m_a, m_b, l_a, l_b, acc[0], acc[1], acc[2], acc[3])
            for i, val in enumerate(vals):
                txl.ptx.st.shared.f32(red.ptr_to([i, w, lane]), val)
            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))
            with txl.if_(txl.And(w < 4, lane < NCH)), txl.then_():
                hb = w & 1
                mm = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                ms = txl.alloc_local([NCW], "float32")
                for wi in range(NCW):
                    txl.ptx.ld.shared.f32(ms[wi], red.ptr_to([hb, wi, lane]))
                    txl.ptx.max.f32(mm, mm, ms[wi])
                lsum = txl.local_scalar("float32", init=txl.float32(0.0))
                osum = txl.local_scalar("float32", init=txl.float32(0.0))
                lw = txl.local_scalar("float32")
                aw = txl.local_scalar("float32")
                wt = txl.local_scalar("float32")
                for wi in range(NCW):
                    txl.ptx.ld.shared.f32(lw, red.ptr_to([2 + hb, wi, lane]))
                    txl.ptx.ld.shared.f32(aw, red.ptr_to([4 + w, wi, lane]))
                    _ex2_diff(wt, ms[wi], mm)
                    txl.assign(lsum, lsum + lw * wt)
                    txl.assign(osum, osum + aw * wt)
                rl = txl.local_scalar("float32")
                txl.ptx.rcp.approx.ftz.f32(rl, _lnorm(lsum))
                resv = osum * rl
                hh = mg * HPG + 2 * cc + hb
                dd = mt * 16 + rr + (w >> 1) * 8
                txl.ptx.st.global_.b16(
                    out.ptr_to([mb, hh, dd]), txl.reinterpret(txl.cast(resv, "bfloat16"), ty="uint16")
                )

    return paged_fused

KOFF = (0, 576, 1152, 1728)
VOFF = (2240, 2816, 3328, 3904)
LSTG = 4416

def _encode_sub_map(desc, tensor):

    txl.cu_tensor_map_encode_tiled(
        desc, "bfloat16", 5, tensor.data,
        64, 2, PS, NKV, tensor.shape[0],
        128, NKV * HD * 2, HD * 2, PS * NKV * HD * 2,
        64, 2, 4, 1, 1,
        1, 1, 1, 1, 1,
        0, 3, 2, 0,
    )

def _merge_role_whole(cta, w, lane, num_req, unroll, o_part, ml_part, rs_off, out, dh=None):

    role = cta if dh is None else dh[0]
    with txl.if_(txl.And(role >= 0, role < num_req * NKV)), txl.then_():
        U = unroll
        bg = role
        mb = role >> 2
        mg = role & 3
        mt = w
        cc = lane >> 3
        rr = lane & 7
        s_lo = txl.local_scalar("int32")
        s_hi = txl.local_scalar("int32")
        if dh is None:
            txl.ptx.ld.global_.nc.s32(s_lo, rs_off.ptr_to([bg]))
            txl.ptx.ld.global_.nc.s32(s_hi, rs_off.ptr_to([bg + 1]))
        else:
            txl.assign(s_lo, dh[1])
            txl.assign(s_hi, dh[2])
        ml = txl.alloc_local([4 * U], "float32")
        ov = txl.alloc_local([4 * U], "float32")
        pend = txl.local_scalar("int32", init=1)
        t_now = txl.local_scalar("int64", init=txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))
        t_lim = txl.local_scalar("int64", init=t_now + txl.int64(MAX_WAIT_NS))
        with txl.while_(txl.And(pend > 0, t_now < t_lim)):
            for u in range(U):
                sl = s_lo + u
                slc = txl.Select(sl < s_hi, sl, s_hi - 1)
                txl.ptx.ld.relaxed.gpu.global_.v4.f32(
                    ml[4 * u + 0], ml[4 * u + 1], ml[4 * u + 2], ml[4 * u + 3],
                    ml_part.ptr_to([slc if dh is None else dh[4][u], mt, 2 * cc, 0]),
                )
                txl.ptx.ld.relaxed.gpu.global_.v4.f32(
                    ov[4 * u + 0], ov[4 * u + 1], ov[4 * u + 2], ov[4 * u + 3],
                    o_part.ptr_to([slc if dh is None else dh[3][u], mt, cc, rr, 0]),
                )
            txl.assign(pend, 0)
            for u in range(U):
                bad = txl.Or(
                    txl.Or(
                        txl.Or(_is_sent(ml[4 * u + 0]), _is_sent(ml[4 * u + 1])),
                        txl.Or(_is_sent(ml[4 * u + 2]), _is_sent(ml[4 * u + 3])),
                    ),
                    txl.Or(
                        txl.Or(_is_sent(ov[4 * u + 0]), _is_sent(ov[4 * u + 1])),
                        txl.Or(_is_sent(ov[4 * u + 2]), _is_sent(ov[4 * u + 3])),
                    ),
                )
                inr0 = s_lo + u < s_hi
                txl.assign(pend, pend + txl.Select(txl.And(bad, inr0), txl.int32(1), txl.int32(0)))
            txl.assign(t_now, txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))
        for u in range(U):
            inr = s_lo + u < s_hi
            txl.assign(ml[4 * u + 0], txl.Select(inr, ml[4 * u + 0], txl.float32(NEG_INF)))
            txl.assign(ml[4 * u + 1], txl.Select(inr, ml[4 * u + 1], txl.float32(0.0)))
            txl.assign(ml[4 * u + 2], txl.Select(inr, ml[4 * u + 2], txl.float32(NEG_INF)))
            txl.assign(ml[4 * u + 3], txl.Select(inr, ml[4 * u + 3], txl.float32(0.0)))
            for i in range(4):
                txl.assign(ov[4 * u + i], txl.Select(inr, ov[4 * u + i], txl.float32(0.0)))

        txl.cuda.warp_sync()
        sti = txl.local_scalar("int32", init=txl.int32(SENT))
        snt = txl.reinterpret(sti, ty="float32")
        for u in range(U):
            sl = s_lo + u
            with txl.if_(sl < s_hi), txl.then_():
                txl.ptx.st.relaxed.gpu.global_.v4.f32(
                    o_part.ptr_to([sl if dh is None else dh[3][u], mt, cc, rr, 0]), snt, snt, snt, snt
                )
                with txl.if_(rr == 0), txl.then_():
                    txl.ptx.st.relaxed.gpu.global_.v4.f32(
                        ml_part.ptr_to([sl if dh is None else dh[4][u], mt, 2 * cc, 0]), snt, snt, snt, snt
                    )
        m_a = txl.local_scalar("float32", init=txl.float32(NEG_INF))
        m_b = txl.local_scalar("float32", init=txl.float32(NEG_INF))
        for u in range(U):
            txl.ptx.max.f32(m_a, m_a, ml[4 * u + 0])
            txl.ptx.max.f32(m_b, m_b, ml[4 * u + 2])
        l_a = txl.local_scalar("float32", init=txl.float32(0.0))
        l_b = txl.local_scalar("float32", init=txl.float32(0.0))
        acc = txl.alloc_local([4], "float32")
        for i in range(4):
            txl.assign(acc[i], txl.float32(0.0))
        wa = txl.local_scalar("float32")
        wb = txl.local_scalar("float32")
        for u in range(U):
            _ex2_diff(wa, ml[4 * u + 0], m_a)
            _ex2_diff(wb, ml[4 * u + 2], m_b)
            txl.assign(l_a, l_a + ml[4 * u + 1] * wa)
            txl.assign(l_b, l_b + ml[4 * u + 3] * wb)
            txl.assign(acc[0], acc[0] + ov[4 * u + 0] * wa)
            txl.assign(acc[1], acc[1] + ov[4 * u + 1] * wb)
            txl.assign(acc[2], acc[2] + ov[4 * u + 2] * wa)
            txl.assign(acc[3], acc[3] + ov[4 * u + 3] * wb)
        ra = txl.local_scalar("float32")
        rb = txl.local_scalar("float32")
        txl.ptx.rcp.approx.ftz.f32(ra, _lnorm(l_a))
        txl.ptx.rcp.approx.ftz.f32(rb, _lnorm(l_b))
        for i in range(4):
            hh = mg * HPG + 2 * cc + (i & 1)
            dd = mt * 16 + rr + (i >> 1) * 8
            val = acc[i] * (ra if i % 2 == 0 else rb)
            txl.ptx.st.global_.b16(
                out.ptr_to([mb, hh, dd]), txl.reinterpret(txl.cast(val, "bfloat16"), ty="uint16")
            )

KSH = 29
PMASK = (1 << 25) - 1
SPLIT = "auto"
FSPLIT = 0.6
DSHARE = 0.5

def _any_sent(vals, n):
    c = _is_sent(vals[0])
    for i in range(1, n):
        c = txl.Or(c, _is_sent(vals[i]))
    return c

def _build_loc(unroll, hs, tpr, dh=False):
    @txl.kernel()
    def paged_loc(
        q: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        k: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        v: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        ents: txl.Tensor((txl.int32(), txl.int32()), "int32"),
        seg: txl.Tensor((txl.int32(), txl.int32(), SEGW), "int32"),
        o_part: txl.Tensor((txl.int32(), 8, 4, 8, 4), "float32"),
        ml_part: txl.Tensor((txl.int32(), 8, HPG, 2), "float32"),
        rs_off: txl.Tensor((txl.int32(),), "int32"),
        rinfo: txl.Tensor((txl.int32(), 4), "int32"),
        rslot: txl.Tensor((txl.int32(), txl.int32(), 2), "int32"),
        out: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        nrow: "int32",
        ncta: "int32",
        maxs: "int32",
        num_req: "int32",
    ):
        k_map = txl.stack_alloca("tensormap", 1)
        v_map = txl.stack_alloca("tensormap", 1)
        _encode_sub_map(k_map, k)
        _encode_sub_map(v_map, v)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=ncta, block=NCW * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=BACKEND,
        )
        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()

        smi = txl.local_scalar("uint32", init=txl.cuda.mov_sreg(32, "smid"))
        smv = txl.reinterpret(smi, ty="int32")
        srow = txl.local_scalar("int32", init=txl.Select(smv < nrow, smv, cta % nrow))

        smem = txl.smem_pool()
        ring = smem.alloc((NST * LSTG,), "bfloat16", align=1024)
        xch = smem.alloc((4, 36, 32), "float32", align=16)
        full = smem.alloc((NST,), "uint64", align=8)

        w = warp
        r = lane >> 2
        c = lane & 3

        row = txl.alloc_local([SEGW], "int32")
        qa = txl.alloc_local([16], "uint32")
        txl.ptx.ld.global_.nc.v4.s32(row[0], row[1], row[2], row[3], seg.ptr_to([srow, 0, 0]))
        txl.ptx.ld.global_.nc.v4.s32(row[4], row[5], row[6], row[7], seg.ptr_to([srow, 0, 4]))

        ef = txl.alloc_local([4 * NSW], "int32")
        with txl.if_(lane == 0), txl.then_():
            for kk in range(NSW):
                txl.ptx.ld.global_.nc.v4.s32(
                    ef[4 * kk + 0], ef[4 * kk + 1], ef[4 * kk + 2], ef[4 * kk + 3],
                    ents.ptr_to([srow, 4 * (w + NCW * kk)]),
                )
        nloc = txl.local_scalar("int32", init=row[6])

        kv_pol = txl.local_scalar("uint64")
        txl.ptx.createpolicy.fractional.L2__evict_first.b64(kv_pol, txl.float32(1.0))
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))

        with txl.if_(lane < NSW), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([w + NCW * lane]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()

        def issue(st, es):

            with txl.if_(lane == 0), txl.then_():
                z = txl.int32(0)
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    full.ptr_to([st]), txl.uint32(STAGE_BYTES)
                )
                for j in range(4):
                    pgj = es[j] >> 4
                    gj = (es[j] >> 2) & 3
                    tj = (es[j] & 3) * 4
                    txl.ptx[TMA5H](
                        ring.ptr_to([st * LSTG + KOFF[j]]), txl.address_of(k_map), z, z, tj, gj, pgj,
                        full.ptr_to([st]), kv_pol,
                    )
                    txl.ptx[TMA5H](
                        ring.ptr_to([st * LSTG + VOFF[j]]), txl.address_of(v_map), z, z, tj, gj, pgj,
                        full.ptr_to([st]), kv_pol,
                    )

        def load_q(bq, gq, dst):

            for ks in range(8):
                txl.ptx.ld.global_.nc.b32(
                    dst[2 * ks], q.ptr_to([bq, gq * HPG + r, 16 * ks + 2 * c])
                )
                txl.ptx.ld.global_.nc.b32(
                    dst[2 * ks + 1], q.ptr_to([bq, gq * HPG + r, 16 * ks + 8 + 2 * c])
                )

        for kk in range(NSW):
            with txl.if_(w + NCW * kk < nloc), txl.then_():
                issue(w + NCW * kk, [ef[4 * kk + j] for j in range(4)])
            if kk == 0:
                load_q(row[0], row[1], qa)

        LHS = {1: 0, 2: 1, 4: 2}[hs]
        NCH = 32 // hs
        LCH = 5 - LHS
        SG = NCW * 32 // NCH
        if dh:
            rinf = txl.alloc_local([4], "int32")
            txl.ptx.ld.global_.nc.v4.s32(rinf[0], rinf[1], rinf[2], rinf[3], rinfo.ptr_to([srow, 0]))
            po = txl.alloc_local([unroll], "int32")
            pm = txl.alloc_local([unroll], "int32")
            sg_e = w * (32 // NCH) + (lane >> LCH)
            for u in range(unroll):
                txl.ptx.ld.global_.nc.v2.s32(
                    po[u], pm[u], rslot.ptr_to([srow, u if tpr == 8 else sg_e + u * SG, 0])
                )

        o = txl.alloc_local([32], "float32")
        sa = txl.alloc_local([4], "float32")
        sb = txl.alloc_local([4], "float32")
        x = txl.alloc_local([4], "float32")
        af = txl.alloc_local([4], "uint32")
        bf = txl.alloc_local([4], "uint32")
        pw = txl.alloc_local([2], "uint32")
        pb = txl.alloc_local([2], "uint32")
        m_a = txl.local_scalar("float32")
        m_b = txl.local_scalar("float32")
        l_a = txl.local_scalar("float32")
        l_b = txl.local_scalar("float32")
        peer = txl.local_scalar("uint32")

        k_tok = (lane & 7) + ((lane >> 3) & 1) * 8
        k_chk = lane >> 4
        v_tok = (lane & 7) + (lane >> 4) * 8
        v_chk = (lane >> 3) & 1

        k_base = (k_tok >> 2) * KOFF[1] + (k_tok & 3) * 128
        k_ph = (k_base >> 6) & 7
        vj = v_tok >> 2
        v_base = txl.Select(vj < 2, VOFF[0] + vj * (VOFF[1] - VOFF[0]), VOFF[2] + (vj - 2) * (VOFF[3] - VOFF[2])) + (v_tok & 3) * 128
        v_ph = (v_base >> 6) & 7
        nrw = txl.alloc_local([SEGW], "int32")
        qn = txl.alloc_local([16], "uint32")

        with txl.serial(maxs) as si:
            with txl.if_(si > 0), txl.then_():
                for i in range(SEGW):
                    txl.assign(row[i], nrw[i])
                for i in range(16):
                    txl.assign(qa[i], qn[i])

            with txl.if_(si + 1 < maxs), txl.then_():
                txl.ptx.ld.global_.nc.v4.s32(
                    nrw[0], nrw[1], nrw[2], nrw[3], seg.ptr_to([srow, si + 1, 0])
                )
                txl.ptx.ld.global_.nc.v4.s32(
                    nrw[4], nrw[5], nrw[6], nrw[7], seg.ptr_to([srow, si + 1, 4])
                )
            n0 = row[2]
            n1 = row[3]
            tv = row[4]
            slot = row[5]
            slot_m = row[7] if dh else slot
            with txl.if_(n1 > n0), txl.then_():
                for i in range(32):
                    txl.assign(o[i], txl.float32(0.0))
                txl.assign(m_a, txl.float32(NEG_INF))
                txl.assign(m_b, txl.float32(NEG_INF))
                txl.assign(l_a, txl.float32(0.0))
                txl.assign(l_b, txl.float32(0.0))

                first = n0 + ((w - n0) & 7)
                with txl.serial((n1 - first + 7) >> 3) as it:
                    n = first + it * 8
                    st = n % NST

                    nx = txl.alloc_local([4], "int32")
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.ld.global_.nc.v4.s32(
                            nx[0], nx[1], nx[2], nx[3], ents.ptr_to([srow, 4 * (n + NST)])
                        )
                    sp = (st * (LSTG // 64)) & 7
                    _bar_wait(full.ptr_to([st]), (n // NST) & 1)

                    for i in range(4):
                        txl.assign(sa[i], txl.float32(0.0))
                        txl.assign(sb[i], txl.float32(0.0))
                    for ks in range(8):
                        half = ks // 4
                        chk = (2 * (ks % 4) + k_chk) ^ ((sp + k_ph + half) & 7)
                        off = st * LSTG + k_base + half * 64 + chk * 8
                        frag = af if ks % 2 == 0 else bf
                        acc = sa if ks % 2 == 0 else sb
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            frag[0], frag[1], frag[2], frag[3], ring.ptr_to([off])
                        )
                        txl.ptx[MMA](
                            acc[0], acc[1], acc[2], acc[3],
                            frag[0], frag[1], frag[2], frag[3],
                            qa[2 * ks], qa[2 * ks + 1],
                            acc[0], acc[1], acc[2], acc[3],
                        )

                    lim = tv - (n - n0) * 16
                    for i in range(4):
                        tok = r + (i >> 1) * 8
                        txl.assign(
                            x[i],
                            txl.Select(
                                tok < lim, (sa[i] + sb[i]) * txl.float32(SCALE_LOG2),
                                txl.float32(NEG_INF),
                            ),
                        )

                    ta = m_a + txl.float32(THRESH)
                    tb = m_b + txl.float32(THRESH)
                    need = txl.local_scalar("int32", init=0)
                    with txl.if_(
                        txl.Or(txl.Or(x[0] > ta, x[2] > ta), txl.Or(x[1] > tb, x[3] > tb))
                    ), txl.then_():
                        txl.assign(need, 1)
                    any_need = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        any_need, txl.ptx.pred(need), txl.uint32(FULL)
                    )
                    with txl.if_(any_need != 0), txl.then_():
                        tm_a = txl.local_scalar("float32")
                        tm_b = txl.local_scalar("float32")
                        txl.ptx.max.f32(tm_a, x[0], x[2])
                        txl.ptx.max.f32(tm_b, x[1], x[3])
                        for xo in (4, 8, 16):
                            txl.ptx.max.f32(tm_a, tm_a, _xor_f32(tm_a, xo, peer))
                            txl.ptx.max.f32(tm_b, tm_b, _xor_f32(tm_b, xo, peer))
                        txl.ptx.max.f32(tm_a, tm_a, m_a)
                        txl.ptx.max.f32(tm_b, tm_b, m_b)
                        al_a = txl.local_scalar("float32")
                        al_b = txl.local_scalar("float32")
                        txl.ptx.ex2.approx.ftz.f32(al_a, m_a - tm_a)
                        txl.ptx.ex2.approx.ftz.f32(al_b, m_b - tm_b)
                        for mt in range(8):
                            txl.assign(o[4 * mt + 0], o[4 * mt + 0] * al_a)
                            txl.assign(o[4 * mt + 1], o[4 * mt + 1] * al_b)
                            txl.assign(o[4 * mt + 2], o[4 * mt + 2] * al_a)
                            txl.assign(o[4 * mt + 3], o[4 * mt + 3] * al_b)
                        txl.assign(l_a, l_a * al_a)
                        txl.assign(l_b, l_b * al_b)
                        txl.assign(m_a, tm_a)
                        txl.assign(m_b, tm_b)

                    for i in range(4):
                        mref = m_a if i % 2 == 0 else m_b
                        _ex2_diff(x[i], x[i], mref)
                    txl.assign(l_a, l_a + (x[0] + x[2]))
                    txl.assign(l_b, l_b + (x[1] + x[3]))
                    txl.ptx.cvt.rn.bf16x2.f32(pw[0], x[1], x[0])
                    txl.ptx.cvt.rn.bf16x2.f32(pw[1], x[3], x[2])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[0], pw[0])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[1], pw[1])

                    for mt in range(8):
                        hf = mt // 4
                        chk = (2 * (mt % 4) + v_chk) ^ ((sp + v_ph + hf) & 7)
                        off = st * LSTG + v_base + hf * 64 + chk * 8
                        frag = af if mt % 2 == 0 else bf
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                            frag[0], frag[1], frag[2], frag[3], ring.ptr_to([off])
                        )
                        txl.ptx[MMA](
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                            frag[0], frag[1], frag[2], frag[3],
                            pb[0], pb[1],
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                        )

                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.warp_sync()
                    with txl.if_(n + NST < nloc), txl.then_():
                        issue(st, [nx[0], nx[1], nx[2], nx[3]])

                with txl.if_(si + 1 < maxs), txl.then_():
                    with txl.if_(nrw[3] > nrw[2]), txl.then_():
                        load_q(nrw[0], nrw[1], qn)

                for xo in (4, 8, 16):
                    txl.assign(l_a, l_a + _xor_f32(l_a, xo, peer))
                    txl.assign(l_b, l_b + _xor_f32(l_b, xo, peer))
                state = [m_a, m_b, l_a, l_b]

                def put(slot_idx):
                    for i, val in enumerate(state):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, 32 + i, lane]), val)
                    for i in range(32):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, i, lane]), o[i])

                rk = (n1 - 1 - w) & 7
                pr = rk & 3
                pbar = txl.uint32(2) + txl.cast(pr, "uint32")
                with txl.if_(rk >= 4), txl.then_():
                    put(pr)
                    txl.ptx.bar.arrive(pbar, txl.uint32(64))
                with txl.if_(rk < 4), txl.then_():
                    txl.ptx.bar.sync(pbar, txl.uint32(64))
                    om_a = txl.local_scalar("float32")
                    om_b = txl.local_scalar("float32")
                    ol_a = txl.local_scalar("float32")
                    ol_b = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(om_a, xch.ptr_to([pr, 32, lane]))
                    txl.ptx.ld.shared.f32(om_b, xch.ptr_to([pr, 33, lane]))
                    txl.ptx.ld.shared.f32(ol_a, xch.ptr_to([pr, 34, lane]))
                    txl.ptx.ld.shared.f32(ol_b, xch.ptr_to([pr, 35, lane]))
                    nm_a = txl.local_scalar("float32")
                    nm_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(nm_a, m_a, om_a)
                    txl.ptx.max.f32(nm_b, m_b, om_b)
                    wa0 = txl.local_scalar("float32")
                    wb0 = txl.local_scalar("float32")
                    wa1 = txl.local_scalar("float32")
                    wb1 = txl.local_scalar("float32")
                    _ex2_diff(wa0, m_a, nm_a)
                    _ex2_diff(wb0, m_b, nm_b)
                    _ex2_diff(wa1, om_a, nm_a)
                    _ex2_diff(wb1, om_b, nm_b)
                    ov = txl.local_scalar("float32")
                    for i in range(32):
                        txl.ptx.ld.shared.f32(ov, xch.ptr_to([pr, i, lane]))
                        if i % 2 == 0:
                            txl.assign(o[i], o[i] * wa0 + ov * wa1)
                        else:
                            txl.assign(o[i], o[i] * wb0 + ov * wb1)
                    txl.assign(l_a, l_a * wa0 + ol_a * wa1)
                    txl.assign(l_b, l_b * wb0 + ol_b * wb1)
                    txl.assign(m_a, nm_a)
                    txl.assign(m_b, nm_b)

                    put(pr)
                    txl.ptx.bar.sync(txl.uint32(6), txl.uint32(128))

                    sm = txl.alloc_local([16], "float32")
                    for s in range(4):
                        for i in range(4):
                            txl.ptx.ld.shared.f32(sm[4 * s + i], xch.ptr_to([s, 32 + i, lane]))
                    mx_a = txl.local_scalar("float32")
                    mx_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(mx_a, sm[0], sm[4])
                    txl.ptx.max.f32(mx_a, mx_a, sm[8])
                    txl.ptx.max.f32(mx_a, mx_a, sm[12])
                    txl.ptx.max.f32(mx_b, sm[1], sm[5])
                    txl.ptx.max.f32(mx_b, mx_b, sm[9])
                    txl.ptx.max.f32(mx_b, mx_b, sm[13])
                    wts = txl.alloc_local([8], "float32")
                    for s in range(4):
                        _ex2_diff(wts[2 * s], sm[4 * s], mx_a)
                        _ex2_diff(wts[2 * s + 1], sm[4 * s + 1], mx_b)
                    la = txl.local_scalar("float32", init=txl.float32(0.0))
                    lb = txl.local_scalar("float32", init=txl.float32(0.0))
                    for s in range(4):
                        txl.assign(la, la + sm[4 * s + 2] * wts[2 * s])
                        txl.assign(lb, lb + sm[4 * s + 3] * wts[2 * s + 1])
                    res = txl.alloc_local([8], "float32")
                    ov2 = txl.local_scalar("float32")
                    for i in range(8):
                        txl.assign(res[i], txl.float32(0.0))
                    for s in range(4):
                        for i in range(8):
                            txl.ptx.ld.shared.f32(ov2, xch.ptr_to([s, 8 * pr + i, lane]))
                            txl.assign(res[i], res[i] + ov2 * wts[2 * s + (i % 2)])

                    for h2 in range(2):
                        txl.ptx.st.relaxed.gpu.global_.v4.f32(
                            o_part.ptr_to([slot, 2 * pr + h2, c, r, 0]),
                            res[4 * h2 + 0], res[4 * h2 + 1],
                            res[4 * h2 + 2], res[4 * h2 + 3],
                        )
                    with txl.if_(r == 0), txl.then_():
                        for h2 in range(2):
                            txl.ptx.st.relaxed.gpu.global_.v4.f32(
                                ml_part.ptr_to([slot_m, 2 * pr + h2, 2 * c, 0]), mx_a, la, mx_b, lb
                            )

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))

        if tpr == 8:
            _merge_role_whole(
                cta, w, lane, num_req, unroll, o_part, ml_part, rs_off, out,
                (rinf[0], rinf[1], rinf[2], po, pm) if dh else None,
            )
        else:
            role = rinf[0] if dh else cta
            with txl.if_(txl.And(role >= 0, role < num_req * (32 * hs))), txl.then_():
                U = unroll
                hq = role & (hs - 1)
                mt = (role >> LHS) & 7
                bg = role >> (LHS + 3)
                mb = role >> (LHS + 5)
                mg = (role >> (LHS + 3)) & 3
                ch = lane & (NCH - 1)
                cc = hq * (4 // hs) + (ch >> 3)
                rr = ch & 7
                sg = w * (32 // NCH) + (lane >> LCH)
                s_lo = txl.local_scalar("int32")
                s_hi = txl.local_scalar("int32")
                if dh:
                    txl.assign(s_lo, rinf[1])
                    txl.assign(s_hi, rinf[2])
                else:
                    txl.ptx.ld.global_.nc.s32(s_lo, rs_off.ptr_to([bg]))
                    txl.ptx.ld.global_.nc.s32(s_hi, rs_off.ptr_to([bg + 1]))
                ml = txl.alloc_local([4 * U], "float32")
                ov = txl.alloc_local([4 * U], "float32")

                pend = txl.local_scalar("int32", init=1)
                t_now = txl.local_scalar("int64", init=txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))
                t_lim = txl.local_scalar("int64", init=t_now + txl.int64(MAX_WAIT_NS))
                with txl.while_(txl.And(pend > 0, t_now < t_lim)):
                    for u in range(U):
                        sl = s_lo + sg + u * SG
                        slc = txl.Select(sl < s_hi, sl, s_hi - 1)
                        txl.ptx.ld.relaxed.gpu.global_.v4.f32(
                            ml[4 * u + 0], ml[4 * u + 1], ml[4 * u + 2], ml[4 * u + 3],
                            ml_part.ptr_to([pm[u] if dh else slc, mt, 2 * cc, 0]),
                        )
                        txl.ptx.ld.relaxed.gpu.global_.v4.f32(
                            ov[4 * u + 0], ov[4 * u + 1], ov[4 * u + 2], ov[4 * u + 3],
                            o_part.ptr_to([po[u] if dh else slc, mt, cc, rr, 0]),
                        )
                    txl.assign(pend, 0)
                    for u in range(U):
                        bad = txl.Or(
                            txl.Or(
                                txl.Or(_is_sent(ml[4 * u + 0]), _is_sent(ml[4 * u + 1])),
                                txl.Or(_is_sent(ml[4 * u + 2]), _is_sent(ml[4 * u + 3])),
                            ),
                            txl.Or(
                                txl.Or(_is_sent(ov[4 * u + 0]), _is_sent(ov[4 * u + 1])),
                                txl.Or(_is_sent(ov[4 * u + 2]), _is_sent(ov[4 * u + 3])),
                            ),
                        )

                        inr0 = s_lo + sg + u * SG < s_hi
                        txl.assign(pend, pend + txl.Select(txl.And(bad, inr0), txl.int32(1), txl.int32(0)))
                    txl.assign(t_now, txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))

                for u in range(U):
                    inr = s_lo + sg + u * SG < s_hi
                    txl.assign(ml[4 * u + 0], txl.Select(inr, ml[4 * u + 0], txl.float32(NEG_INF)))
                    txl.assign(ml[4 * u + 1], txl.Select(inr, ml[4 * u + 1], txl.float32(0.0)))
                    txl.assign(ml[4 * u + 2], txl.Select(inr, ml[4 * u + 2], txl.float32(NEG_INF)))
                    txl.assign(ml[4 * u + 3], txl.Select(inr, ml[4 * u + 3], txl.float32(0.0)))
                    for i in range(4):
                        txl.assign(ov[4 * u + i], txl.Select(inr, ov[4 * u + i], txl.float32(0.0)))

                txl.cuda.warp_sync()
                sti = txl.local_scalar("int32", init=txl.int32(SENT))
                snt = txl.reinterpret(sti, ty="float32")
                for u in range(U):
                    sl = s_lo + sg + u * SG
                    with txl.if_(sl < s_hi), txl.then_():
                        txl.ptx.st.relaxed.gpu.global_.v4.f32(
                            o_part.ptr_to([po[u] if dh else sl, mt, cc, rr, 0]), snt, snt, snt, snt
                        )
                        with txl.if_(rr == 0), txl.then_():
                            txl.ptx.st.relaxed.gpu.global_.v4.f32(
                                ml_part.ptr_to([pm[u] if dh else sl, mt, 2 * cc, 0]), snt, snt, snt, snt
                            )
                m_a = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                m_b = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                for u in range(U):
                    txl.ptx.max.f32(m_a, m_a, ml[4 * u + 0])
                    txl.ptx.max.f32(m_b, m_b, ml[4 * u + 2])
                l_a = txl.local_scalar("float32", init=txl.float32(0.0))
                l_b = txl.local_scalar("float32", init=txl.float32(0.0))
                acc = txl.alloc_local([4], "float32")
                for i in range(4):
                    txl.assign(acc[i], txl.float32(0.0))
                wa = txl.local_scalar("float32")
                wb = txl.local_scalar("float32")
                for u in range(U):
                    _ex2_diff(wa, ml[4 * u + 0], m_a)
                    _ex2_diff(wb, ml[4 * u + 2], m_b)
                    txl.assign(l_a, l_a + ml[4 * u + 1] * wa)
                    txl.assign(l_b, l_b + ml[4 * u + 3] * wb)
                    txl.assign(acc[0], acc[0] + ov[4 * u + 0] * wa)
                    txl.assign(acc[1], acc[1] + ov[4 * u + 1] * wb)
                    txl.assign(acc[2], acc[2] + ov[4 * u + 2] * wa)
                    txl.assign(acc[3], acc[3] + ov[4 * u + 3] * wb)

                peer = txl.local_scalar("uint32")
                xo = NCH
                while xo < 32:
                    om_a = txl.local_scalar("float32", init=_xor_f32(m_a, xo, peer))
                    om_b = txl.local_scalar("float32", init=_xor_f32(m_b, xo, peer))
                    ol_a = txl.local_scalar("float32", init=_xor_f32(l_a, xo, peer))
                    ol_b = txl.local_scalar("float32", init=_xor_f32(l_b, xo, peer))
                    oa = txl.alloc_local([4], "float32")
                    for i in range(4):
                        txl.assign(oa[i], _xor_f32(acc[i], xo, peer))
                    nm_a = txl.local_scalar("float32")
                    nm_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(nm_a, m_a, om_a)
                    txl.ptx.max.f32(nm_b, m_b, om_b)
                    wa0 = txl.local_scalar("float32")
                    wb0 = txl.local_scalar("float32")
                    wa1 = txl.local_scalar("float32")
                    wb1 = txl.local_scalar("float32")
                    _ex2_diff(wa0, m_a, nm_a)
                    _ex2_diff(wb0, m_b, nm_b)
                    _ex2_diff(wa1, om_a, nm_a)
                    _ex2_diff(wb1, om_b, nm_b)
                    txl.assign(l_a, l_a * wa0 + ol_a * wa1)
                    txl.assign(l_b, l_b * wb0 + ol_b * wb1)
                    txl.assign(acc[0], acc[0] * wa0 + oa[0] * wa1)
                    txl.assign(acc[1], acc[1] * wb0 + oa[1] * wb1)
                    txl.assign(acc[2], acc[2] * wa0 + oa[2] * wa1)
                    txl.assign(acc[3], acc[3] * wb0 + oa[3] * wb1)
                    txl.assign(m_a, nm_a)
                    txl.assign(m_b, nm_b)
                    xo *= 2

                red = txl.decl_tensor((8, NCW, 32), "float32", data=xch.data, scope="shared.dyn", align=16)
                vals = (m_a, m_b, l_a, l_b, acc[0], acc[1], acc[2], acc[3])
                for i, val in enumerate(vals):
                    txl.ptx.st.shared.f32(red.ptr_to([i, w, lane]), val)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))
                with txl.if_(txl.And(w < 4, lane < NCH)), txl.then_():
                    hb = w & 1
                    mm = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                    ms = txl.alloc_local([NCW], "float32")
                    for wi in range(NCW):
                        txl.ptx.ld.shared.f32(ms[wi], red.ptr_to([hb, wi, lane]))
                        txl.ptx.max.f32(mm, mm, ms[wi])
                    lsum = txl.local_scalar("float32", init=txl.float32(0.0))
                    osum = txl.local_scalar("float32", init=txl.float32(0.0))
                    lw = txl.local_scalar("float32")
                    aw = txl.local_scalar("float32")
                    wt = txl.local_scalar("float32")
                    for wi in range(NCW):
                        txl.ptx.ld.shared.f32(lw, red.ptr_to([2 + hb, wi, lane]))
                        txl.ptx.ld.shared.f32(aw, red.ptr_to([4 + w, wi, lane]))
                        _ex2_diff(wt, ms[wi], mm)
                        txl.assign(lsum, lsum + lw * wt)
                        txl.assign(osum, osum + aw * wt)
                    rl = txl.local_scalar("float32")
                    txl.ptx.rcp.approx.ftz.f32(rl, _lnorm(lsum))
                    resv = osum * rl
                    hh = mg * HPG + 2 * cc + hb
                    dd = mt * 16 + rr + (w >> 1) * 8
                    txl.ptx.st.global_.b16(
                        out.ptr_to([mb, hh, dd]), txl.reinterpret(txl.cast(resv, "bfloat16"), ty="uint16")
                    )

    return paged_loc

def _build_locs(unroll, hs, tpr):
    @txl.kernel()
    def paged_locs(
        q: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        k: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        v: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        ents: txl.Tensor((txl.int32(), txl.int32()), "int32"),
        info: txl.Tensor((txl.int32(), txl.int32()), "int32"),
        qtab: txl.Tensor((txl.int32(), 8), "int32"),
        seg: txl.Tensor((txl.int32(), txl.int32(), SEGW), "int32"),
        o_part: txl.Tensor((txl.int32(), 8, 4, 8, 4), "float32"),
        ml_part: txl.Tensor((txl.int32(), 8, HPG, 2), "float32"),
        s_buf: txl.Tensor((txl.int32(), 2, 32, 4), "float32"),
        rs_off: txl.Tensor((txl.int32(),), "int32"),
        out: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        nrow: "int32",
        ncta: "int32",
        maxs: "int32",
        num_req: "int32",
    ):
        k_map = txl.stack_alloca("tensormap", 1)
        v_map = txl.stack_alloca("tensormap", 1)
        _encode_sub_map(k_map, k)
        _encode_sub_map(v_map, v)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=ncta, block=NCW * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=BACKEND,
        )
        cta = txl.cta_id()
        warp = txl.warp_id()
        lane = txl.lane_id()

        smi = txl.local_scalar("uint32", init=txl.cuda.mov_sreg(32, "smid"))
        smv = txl.reinterpret(smi, ty="int32")
        srow = txl.local_scalar("int32", init=txl.Select(smv < nrow, smv, cta % nrow))

        smem = txl.smem_pool()
        ring = smem.alloc((NST * LSTG,), "bfloat16", align=1024)
        xch = smem.alloc((4, 36, 32), "float32", align=16)
        full = smem.alloc((NST,), "uint64", align=8)

        w = warp
        r = lane >> 2
        c = lane & 3

        row = txl.alloc_local([SEGW], "int32")
        qa = txl.alloc_local([16], "uint32")
        txl.ptx.ld.global_.nc.v4.s32(row[0], row[1], row[2], row[3], seg.ptr_to([srow, 0, 0]))
        txl.ptx.ld.global_.nc.v4.s32(row[4], row[5], row[6], row[7], seg.ptr_to([srow, 0, 4]))

        ef = txl.alloc_local([8 * NSW], "int32")
        with txl.if_(lane == 0), txl.then_():
            for kk in range(NSW):
                for hh in range(2):
                    txl.ptx.ld.global_.nc.v4.s32(
                        ef[8 * kk + 4 * hh + 0], ef[8 * kk + 4 * hh + 1],
                        ef[8 * kk + 4 * hh + 2], ef[8 * kk + 4 * hh + 3],
                        ents.ptr_to([srow, 8 * (w + NCW * kk) + 4 * hh]),
                    )

        cinf = txl.local_scalar("int32")
        txl.ptx.ld.global_.nc.s32(cinf, info.ptr_to([srow, w]))

        qsl = txl.local_scalar("int32")
        txl.ptx.ld.global_.nc.s32(qsl, qtab.ptr_to([srow, w]))
        nloc = txl.local_scalar("int32", init=row[6] & 0xFFFF)
        qlen = txl.local_scalar("int32", init=row[6] >> 16)

        kv_pol = txl.local_scalar("uint64")
        txl.ptx.createpolicy.fractional.L2__evict_first.b64(kv_pol, txl.float32(1.0))
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))

        with txl.if_(lane < NSW), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([w + NCW * lane]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()

        def issue(st, es):

            with txl.if_(lane == 0), txl.then_():
                z = txl.int32(0)
                knd = (es[0] >> KSH) & 3
                ma = txl.Select(knd == 2, txl.address_of(v_map), txl.address_of(k_map))
                mb = txl.Select(knd == 1, txl.address_of(k_map), txl.address_of(v_map))
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    full.ptr_to([st]), txl.uint32(STAGE_BYTES)
                )
                for j in range(4):
                    pgj = (es[j] >> 4) & PMASK
                    gj = (es[j] >> 2) & 3
                    tj = (es[j] & 3) * 4
                    txl.ptx[TMA5H](
                        ring.ptr_to([st * LSTG + KOFF[j]]), ma, z, z, tj, gj, pgj,
                        full.ptr_to([st]), kv_pol,
                    )
                    pgv = (es[4 + j] >> 4) & PMASK
                    gv = (es[4 + j] >> 2) & 3
                    tw = (es[4 + j] & 3) * 4
                    txl.ptx[TMA5H](
                        ring.ptr_to([st * LSTG + VOFF[j]]), mb, z, z, tw, gv, pgv,
                        full.ptr_to([st]), kv_pol,
                    )

        def load_q(bq, gq, dst):

            for ks in range(8):
                txl.ptx.ld.global_.nc.b32(
                    dst[2 * ks], q.ptr_to([bq, gq * HPG + r, 16 * ks + 2 * c])
                )
                txl.ptx.ld.global_.nc.b32(
                    dst[2 * ks + 1], q.ptr_to([bq, gq * HPG + r, 16 * ks + 8 + 2 * c])
                )

        for kk in range(NSW):
            with txl.if_(w + NCW * kk < nloc), txl.then_():
                issue(w + NCW * kk, [ef[8 * kk + j] for j in range(8)])
            if kk == 0:
                load_q(row[0] >> 2, row[0] & 3, qa)

        o = txl.alloc_local([32], "float32")
        sa = txl.alloc_local([4], "float32")
        sb = txl.alloc_local([4], "float32")
        x = txl.alloc_local([8], "float32")
        xn = txl.alloc_local([8], "float32")
        af = txl.alloc_local([4], "uint32")
        bf = txl.alloc_local([4], "uint32")
        pw = txl.alloc_local([2], "uint32")
        pb = txl.alloc_local([2], "uint32")
        m_a = txl.local_scalar("float32")
        m_b = txl.local_scalar("float32")
        l_a = txl.local_scalar("float32")
        l_b = txl.local_scalar("float32")
        peer = txl.local_scalar("uint32")

        k_tok = (lane & 7) + ((lane >> 3) & 1) * 8
        k_chk = lane >> 4
        v_tok = (lane & 7) + (lane >> 4) * 8
        v_chk = (lane >> 3) & 1

        k_base = (k_tok >> 2) * KOFF[1] + (k_tok & 3) * 128
        k_ph = (k_base >> 6) & 7
        vj = v_tok >> 2
        v_base = txl.Select(vj < 2, VOFF[0] + vj * (VOFF[1] - VOFF[0]), VOFF[2] + (vj - 2) * (VOFF[3] - VOFF[2])) + (v_tok & 3) * 128
        v_ph = (v_base >> 6) & 7

        kj = k_tok >> 2
        kv_base = txl.Select(kj < 2, VOFF[0] + kj * (VOFF[1] - VOFF[0]), VOFF[2] + (kj - 2) * (VOFF[3] - VOFF[2])) + (k_tok & 3) * 128
        kv_ph = (kv_base >> 6) & 7
        vk_base = vj * KOFF[1] + (v_tok & 3) * 128
        vk_ph = (vk_base >> 6) & 7
        nrw = txl.alloc_local([SEGW], "int32")
        qn = txl.alloc_local([16], "uint32")

        def qk(st, sp, base, ph, qf):

            for i in range(4):
                txl.assign(sa[i], txl.float32(0.0))
                txl.assign(sb[i], txl.float32(0.0))
            for ks in range(8):
                half = ks // 4
                chk = (2 * (ks % 4) + k_chk) ^ ((sp + ph + half) & 7)
                off = st * LSTG + base + half * 64 + chk * 8
                frag = af if ks % 2 == 0 else bf
                acc = sa if ks % 2 == 0 else sb
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                    frag[0], frag[1], frag[2], frag[3], ring.ptr_to([off])
                )
                txl.ptx[MMA](
                    acc[0], acc[1], acc[2], acc[3],
                    frag[0], frag[1], frag[2], frag[3],
                    qf[2 * ks], qf[2 * ks + 1],
                    acc[0], acc[1], acc[2], acc[3],
                )

        def online(nb):

            ta = m_a + txl.float32(THRESH)
            tb = m_b + txl.float32(THRESH)
            need = txl.local_scalar("int32", init=0)
            cnd = txl.Or(txl.Or(x[0] > ta, x[2] > ta), txl.Or(x[1] > tb, x[3] > tb))
            for bk in range(1, nb):
                cnd = txl.Or(cnd, txl.Or(txl.Or(x[4 * bk + 0] > ta, x[4 * bk + 2] > ta), txl.Or(x[4 * bk + 1] > tb, x[4 * bk + 3] > tb)))
            with txl.if_(cnd), txl.then_():
                txl.assign(need, 1)
            any_need = txl.local_scalar("uint32")
            txl.ptx.vote_sync.any.pred(any_need, txl.ptx.pred(need), txl.uint32(FULL))
            with txl.if_(any_need != 0), txl.then_():
                tm_a = txl.local_scalar("float32")
                tm_b = txl.local_scalar("float32")
                txl.ptx.max.f32(tm_a, x[0], x[2])
                txl.ptx.max.f32(tm_b, x[1], x[3])
                for bk in range(1, nb):
                    txl.ptx.max.f32(tm_a, tm_a, x[4 * bk + 0])
                    txl.ptx.max.f32(tm_a, tm_a, x[4 * bk + 2])
                    txl.ptx.max.f32(tm_b, tm_b, x[4 * bk + 1])
                    txl.ptx.max.f32(tm_b, tm_b, x[4 * bk + 3])
                for xo in (4, 8, 16):
                    txl.ptx.max.f32(tm_a, tm_a, _xor_f32(tm_a, xo, peer))
                    txl.ptx.max.f32(tm_b, tm_b, _xor_f32(tm_b, xo, peer))
                txl.ptx.max.f32(tm_a, tm_a, m_a)
                txl.ptx.max.f32(tm_b, tm_b, m_b)
                al_a = txl.local_scalar("float32")
                al_b = txl.local_scalar("float32")
                txl.ptx.ex2.approx.ftz.f32(al_a, m_a - tm_a)
                txl.ptx.ex2.approx.ftz.f32(al_b, m_b - tm_b)
                for mt in range(8):
                    txl.assign(o[4 * mt + 0], o[4 * mt + 0] * al_a)
                    txl.assign(o[4 * mt + 1], o[4 * mt + 1] * al_b)
                    txl.assign(o[4 * mt + 2], o[4 * mt + 2] * al_a)
                    txl.assign(o[4 * mt + 3], o[4 * mt + 3] * al_b)
                txl.assign(l_a, l_a * al_a)
                txl.assign(l_b, l_b * al_b)
                txl.assign(m_a, tm_a)
                txl.assign(m_b, tm_b)
            for i in range(4 * nb):
                mref = m_a if i % 2 == 0 else m_b
                _ex2_diff(x[i], x[i], mref)
            for bk in range(nb):
                txl.assign(l_a, l_a + (x[4 * bk + 0] + x[4 * bk + 2]))
                txl.assign(l_b, l_b + (x[4 * bk + 1] + x[4 * bk + 3]))

        def pv(st, sp, base, ph, xo):

            txl.ptx.cvt.rn.bf16x2.f32(pw[0], x[xo + 1], x[xo + 0])
            txl.ptx.cvt.rn.bf16x2.f32(pw[1], x[xo + 3], x[xo + 2])
            txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[0], pw[0])
            txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[1], pw[1])
            for mt in range(8):
                hf = mt // 4
                chk = (2 * (mt % 4) + v_chk) ^ ((sp + ph + hf) & 7)
                off = st * LSTG + base + hf * 64 + chk * 8
                frag = af if mt % 2 == 0 else bf
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                    frag[0], frag[1], frag[2], frag[3], ring.ptr_to([off])
                )
                txl.ptx[MMA](
                    o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                    frag[0], frag[1], frag[2], frag[3],
                    pb[0], pb[1],
                    o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                )

        qsm = txl.decl_tensor((8, 16, 32), "uint32", data=xch.data, scope="shared.dyn", align=16)
        with txl.if_(qsl >= 0), txl.then_():
            load_q(qsl >> 2, qsl & 3, qn)
            for i in range(16):
                txl.ptx.st.shared.b32(qsm.ptr_to([w, i, lane]), qn[i])
        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))
        with txl.serial((qlen - w + 7) >> 3) as it:
            n = w + it * 8
            st = n % NST
            nx = txl.alloc_local([8], "int32")
            with txl.if_(lane == 0), txl.then_():
                for hh in range(2):
                    txl.ptx.ld.global_.nc.v4.s32(
                        nx[4 * hh + 0], nx[4 * hh + 1], nx[4 * hh + 2], nx[4 * hh + 3],
                        ents.ptr_to([srow, 8 * (n + NST) + 4 * hh]),
                    )
            ninf = txl.local_scalar("int32")
            txl.ptx.ld.global_.nc.s32(ninf, info.ptr_to([srow, n + 8]))
            qs = txl.local_scalar("int32", init=(cinf >> 2) & 63)
            gq = txl.local_scalar("int32", init=cinf >> 8)
            for i in range(16):
                txl.ptx.ld.shared.b32(qn[i], qsm.ptr_to([qs, i, lane]))
            sp = (st * (LSTG // 64)) & 7
            _bar_wait(full.ptr_to([st]), (n // NST) & 1)
            for hb in range(2):
                qk(st, sp, k_base if hb == 0 else kv_base, k_ph if hb == 0 else kv_ph, qn)
                for i in range(4):
                    txl.assign(x[4 * hb + i], (sa[i] + sb[i]) * txl.float32(SCALE_LOG2))
            txl.ptx.fence.proxy.async_.shared__cta()
            txl.cuda.warp_sync()
            with txl.if_(n + NST < nloc), txl.then_():
                issue(st, [nx[j] for j in range(8)])
            for hb in range(2):
                txl.ptx.st.relaxed.gpu.global_.v4.f32(
                    s_buf.ptr_to([gq, hb, lane, 0]), x[4 * hb + 0], x[4 * hb + 1], x[4 * hb + 2], x[4 * hb + 3]
                )
            txl.assign(cinf, ninf)

        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))

        with txl.serial(maxs) as si:
            with txl.if_(si > 0), txl.then_():
                for i in range(SEGW):
                    txl.assign(row[i], nrw[i])
                for i in range(16):
                    txl.assign(qa[i], qn[i])

            with txl.if_(si + 1 < maxs), txl.then_():
                txl.ptx.ld.global_.nc.v4.s32(
                    nrw[0], nrw[1], nrw[2], nrw[3], seg.ptr_to([srow, si + 1, 0])
                )
                txl.ptx.ld.global_.nc.v4.s32(
                    nrw[4], nrw[5], nrw[6], nrw[7], seg.ptr_to([srow, si + 1, 4])
                )
            n0 = row[2]
            n1 = row[3]
            tv = row[4]
            slot = row[5]
            smid = row[1]
            gbase = row[7]
            with txl.if_(n1 > n0), txl.then_():
                for i in range(32):
                    txl.assign(o[i], txl.float32(0.0))
                txl.assign(m_a, txl.float32(NEG_INF))
                txl.assign(m_b, txl.float32(NEG_INF))
                txl.assign(l_a, txl.float32(0.0))
                txl.assign(l_b, txl.float32(0.0))

                first = n0 + ((w - n0) & 7)
                with txl.serial((smid - first + 7) >> 3) as it:
                    n = first + it * 8
                    st = n % NST

                    nx = txl.alloc_local([8], "int32")
                    with txl.if_(lane == 0), txl.then_():
                        for hh in range(2):
                            txl.ptx.ld.global_.nc.v4.s32(
                                nx[4 * hh + 0], nx[4 * hh + 1], nx[4 * hh + 2], nx[4 * hh + 3],
                                ents.ptr_to([srow, 8 * (n + NST) + 4 * hh]),
                            )
                    sp = (st * (LSTG // 64)) & 7
                    _bar_wait(full.ptr_to([st]), (n // NST) & 1)

                    for i in range(4):
                        txl.assign(sa[i], txl.float32(0.0))
                        txl.assign(sb[i], txl.float32(0.0))
                    for ks in range(8):
                        half = ks // 4
                        chk = (2 * (ks % 4) + k_chk) ^ ((sp + k_ph + half) & 7)
                        off = st * LSTG + k_base + half * 64 + chk * 8
                        frag = af if ks % 2 == 0 else bf
                        acc = sa if ks % 2 == 0 else sb
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                            frag[0], frag[1], frag[2], frag[3], ring.ptr_to([off])
                        )
                        txl.ptx[MMA](
                            acc[0], acc[1], acc[2], acc[3],
                            frag[0], frag[1], frag[2], frag[3],
                            qa[2 * ks], qa[2 * ks + 1],
                            acc[0], acc[1], acc[2], acc[3],
                        )

                    lim = tv - (n - n0) * 16
                    for i in range(4):
                        tok = r + (i >> 1) * 8
                        txl.assign(
                            x[i],
                            txl.Select(
                                tok < lim, (sa[i] + sb[i]) * txl.float32(SCALE_LOG2),
                                txl.float32(NEG_INF),
                            ),
                        )

                    ta = m_a + txl.float32(THRESH)
                    tb = m_b + txl.float32(THRESH)
                    need = txl.local_scalar("int32", init=0)
                    with txl.if_(
                        txl.Or(txl.Or(x[0] > ta, x[2] > ta), txl.Or(x[1] > tb, x[3] > tb))
                    ), txl.then_():
                        txl.assign(need, 1)
                    any_need = txl.local_scalar("uint32")
                    txl.ptx.vote_sync.any.pred(
                        any_need, txl.ptx.pred(need), txl.uint32(FULL)
                    )
                    with txl.if_(any_need != 0), txl.then_():
                        tm_a = txl.local_scalar("float32")
                        tm_b = txl.local_scalar("float32")
                        txl.ptx.max.f32(tm_a, x[0], x[2])
                        txl.ptx.max.f32(tm_b, x[1], x[3])
                        for xo in (4, 8, 16):
                            txl.ptx.max.f32(tm_a, tm_a, _xor_f32(tm_a, xo, peer))
                            txl.ptx.max.f32(tm_b, tm_b, _xor_f32(tm_b, xo, peer))
                        txl.ptx.max.f32(tm_a, tm_a, m_a)
                        txl.ptx.max.f32(tm_b, tm_b, m_b)
                        al_a = txl.local_scalar("float32")
                        al_b = txl.local_scalar("float32")
                        txl.ptx.ex2.approx.ftz.f32(al_a, m_a - tm_a)
                        txl.ptx.ex2.approx.ftz.f32(al_b, m_b - tm_b)
                        for mt in range(8):
                            txl.assign(o[4 * mt + 0], o[4 * mt + 0] * al_a)
                            txl.assign(o[4 * mt + 1], o[4 * mt + 1] * al_b)
                            txl.assign(o[4 * mt + 2], o[4 * mt + 2] * al_a)
                            txl.assign(o[4 * mt + 3], o[4 * mt + 3] * al_b)
                        txl.assign(l_a, l_a * al_a)
                        txl.assign(l_b, l_b * al_b)
                        txl.assign(m_a, tm_a)
                        txl.assign(m_b, tm_b)

                    for i in range(4):
                        mref = m_a if i % 2 == 0 else m_b
                        _ex2_diff(x[i], x[i], mref)
                    txl.assign(l_a, l_a + (x[0] + x[2]))
                    txl.assign(l_b, l_b + (x[1] + x[3]))
                    txl.ptx.cvt.rn.bf16x2.f32(pw[0], x[1], x[0])
                    txl.ptx.cvt.rn.bf16x2.f32(pw[1], x[3], x[2])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[0], pw[0])
                    txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[1], pw[1])

                    for mt in range(8):
                        hf = mt // 4
                        chk = (2 * (mt % 4) + v_chk) ^ ((sp + v_ph + hf) & 7)
                        off = st * LSTG + v_base + hf * 64 + chk * 8
                        frag = af if mt % 2 == 0 else bf
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                            frag[0], frag[1], frag[2], frag[3], ring.ptr_to([off])
                        )
                        txl.ptx[MMA](
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                            frag[0], frag[1], frag[2], frag[3],
                            pb[0], pb[1],
                            o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                        )

                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.warp_sync()
                    with txl.if_(n + NST < nloc), txl.then_():
                        issue(st, [nx[j] for j in range(8)])

                firstp = smid + ((w - smid) & 7)
                npit = (n1 - firstp + 7) >> 3
                with txl.if_(npit > 0), txl.then_():
                    g0 = gbase + (firstp - smid)
                    txl.ptx.ld.relaxed.gpu.global_.v4.f32(x[0], x[1], x[2], x[3], s_buf.ptr_to([g0, 0, lane, 0]))
                    txl.ptx.ld.relaxed.gpu.global_.v4.f32(x[4], x[5], x[6], x[7], s_buf.ptr_to([g0, 1, lane, 0]))
                with txl.serial(npit) as it:
                    n = firstp + it * 8
                    st = n % NST
                    gid = gbase + (n - smid)
                    nx = txl.alloc_local([8], "int32")
                    with txl.if_(lane == 0), txl.then_():
                        for hh in range(2):
                            txl.ptx.ld.global_.nc.v4.s32(
                                nx[4 * hh + 0], nx[4 * hh + 1], nx[4 * hh + 2], nx[4 * hh + 3],
                                ents.ptr_to([srow, 8 * (n + NST) + 4 * hh]),
                            )
                    with txl.if_(n + 8 < n1), txl.then_():
                        txl.ptx.ld.relaxed.gpu.global_.v4.f32(xn[0], xn[1], xn[2], xn[3], s_buf.ptr_to([gid + 8, 0, lane, 0]))
                        txl.ptx.ld.relaxed.gpu.global_.v4.f32(xn[4], xn[5], xn[6], xn[7], s_buf.ptr_to([gid + 8, 1, lane, 0]))
                    sp = (st * (LSTG // 64)) & 7
                    _bar_wait(full.ptr_to([st]), (n // NST) & 1)
                    pend = txl.local_scalar("int32", init=txl.Select(_any_sent(x, 8), txl.int32(1), txl.int32(0)))
                    with txl.if_(pend != 0), txl.then_():
                        t_now = txl.local_scalar("int64", init=txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))
                        t_lim = txl.local_scalar("int64", init=t_now + txl.int64(MAX_WAIT_NS))
                        with txl.while_(txl.And(pend != 0, t_now < t_lim)):
                            txl.ptx.ld.relaxed.gpu.global_.v4.f32(x[0], x[1], x[2], x[3], s_buf.ptr_to([gid, 0, lane, 0]))
                            txl.ptx.ld.relaxed.gpu.global_.v4.f32(x[4], x[5], x[6], x[7], s_buf.ptr_to([gid, 1, lane, 0]))
                            txl.assign(pend, txl.Select(_any_sent(x, 8), txl.int32(1), txl.int32(0)))
                            txl.assign(t_now, txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))
                    txl.cuda.warp_sync()
                    online(2)
                    pv(st, sp, vk_base, vk_ph, 0)
                    pv(st, sp, v_base, v_ph, 4)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.warp_sync()
                    with txl.if_(n + NST < nloc), txl.then_():
                        issue(st, [nx[j] for j in range(8)])
                    sti = txl.local_scalar("int32", init=txl.int32(SENT))
                    snt = txl.reinterpret(sti, ty="float32")
                    txl.ptx.st.relaxed.gpu.global_.v4.f32(s_buf.ptr_to([gid, 0, lane, 0]), snt, snt, snt, snt)
                    txl.ptx.st.relaxed.gpu.global_.v4.f32(s_buf.ptr_to([gid, 1, lane, 0]), snt, snt, snt, snt)
                    with txl.if_(n + 8 < n1), txl.then_():
                        for i in range(8):
                            txl.assign(x[i], xn[i])

                with txl.if_(si + 1 < maxs), txl.then_():
                    with txl.if_(nrw[3] > nrw[2]), txl.then_():
                        load_q(nrw[0] >> 2, nrw[0] & 3, qn)

                for xo in (4, 8, 16):
                    txl.assign(l_a, l_a + _xor_f32(l_a, xo, peer))
                    txl.assign(l_b, l_b + _xor_f32(l_b, xo, peer))
                state = [m_a, m_b, l_a, l_b]

                def put(slot_idx):
                    for i, val in enumerate(state):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, 32 + i, lane]), val)
                    for i in range(32):
                        txl.ptx.st.shared.f32(xch.ptr_to([slot_idx, i, lane]), o[i])

                rk = (n1 - 1 - w) & 7
                pr = rk & 3
                pbar = txl.uint32(2) + txl.cast(pr, "uint32")
                with txl.if_(rk >= 4), txl.then_():
                    put(pr)
                    txl.ptx.bar.arrive(pbar, txl.uint32(64))
                with txl.if_(rk < 4), txl.then_():
                    txl.ptx.bar.sync(pbar, txl.uint32(64))
                    om_a = txl.local_scalar("float32")
                    om_b = txl.local_scalar("float32")
                    ol_a = txl.local_scalar("float32")
                    ol_b = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(om_a, xch.ptr_to([pr, 32, lane]))
                    txl.ptx.ld.shared.f32(om_b, xch.ptr_to([pr, 33, lane]))
                    txl.ptx.ld.shared.f32(ol_a, xch.ptr_to([pr, 34, lane]))
                    txl.ptx.ld.shared.f32(ol_b, xch.ptr_to([pr, 35, lane]))
                    nm_a = txl.local_scalar("float32")
                    nm_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(nm_a, m_a, om_a)
                    txl.ptx.max.f32(nm_b, m_b, om_b)
                    wa0 = txl.local_scalar("float32")
                    wb0 = txl.local_scalar("float32")
                    wa1 = txl.local_scalar("float32")
                    wb1 = txl.local_scalar("float32")
                    _ex2_diff(wa0, m_a, nm_a)
                    _ex2_diff(wb0, m_b, nm_b)
                    _ex2_diff(wa1, om_a, nm_a)
                    _ex2_diff(wb1, om_b, nm_b)
                    ov = txl.local_scalar("float32")
                    for i in range(32):
                        txl.ptx.ld.shared.f32(ov, xch.ptr_to([pr, i, lane]))
                        if i % 2 == 0:
                            txl.assign(o[i], o[i] * wa0 + ov * wa1)
                        else:
                            txl.assign(o[i], o[i] * wb0 + ov * wb1)
                    txl.assign(l_a, l_a * wa0 + ol_a * wa1)
                    txl.assign(l_b, l_b * wb0 + ol_b * wb1)
                    txl.assign(m_a, nm_a)
                    txl.assign(m_b, nm_b)

                    put(pr)
                    txl.ptx.bar.sync(txl.uint32(6), txl.uint32(128))

                    sm = txl.alloc_local([16], "float32")
                    for s in range(4):
                        for i in range(4):
                            txl.ptx.ld.shared.f32(sm[4 * s + i], xch.ptr_to([s, 32 + i, lane]))
                    mx_a = txl.local_scalar("float32")
                    mx_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(mx_a, sm[0], sm[4])
                    txl.ptx.max.f32(mx_a, mx_a, sm[8])
                    txl.ptx.max.f32(mx_a, mx_a, sm[12])
                    txl.ptx.max.f32(mx_b, sm[1], sm[5])
                    txl.ptx.max.f32(mx_b, mx_b, sm[9])
                    txl.ptx.max.f32(mx_b, mx_b, sm[13])
                    wts = txl.alloc_local([8], "float32")
                    for s in range(4):
                        _ex2_diff(wts[2 * s], sm[4 * s], mx_a)
                        _ex2_diff(wts[2 * s + 1], sm[4 * s + 1], mx_b)
                    la = txl.local_scalar("float32", init=txl.float32(0.0))
                    lb = txl.local_scalar("float32", init=txl.float32(0.0))
                    for s in range(4):
                        txl.assign(la, la + sm[4 * s + 2] * wts[2 * s])
                        txl.assign(lb, lb + sm[4 * s + 3] * wts[2 * s + 1])
                    res = txl.alloc_local([8], "float32")
                    ov2 = txl.local_scalar("float32")
                    for i in range(8):
                        txl.assign(res[i], txl.float32(0.0))
                    for s in range(4):
                        for i in range(8):
                            txl.ptx.ld.shared.f32(ov2, xch.ptr_to([s, 8 * pr + i, lane]))
                            txl.assign(res[i], res[i] + ov2 * wts[2 * s + (i % 2)])

                    for h2 in range(2):
                        txl.ptx.st.relaxed.gpu.global_.v4.f32(
                            o_part.ptr_to([slot, 2 * pr + h2, c, r, 0]),
                            res[4 * h2 + 0], res[4 * h2 + 1],
                            res[4 * h2 + 2], res[4 * h2 + 3],
                        )
                    with txl.if_(r == 0), txl.then_():
                        for h2 in range(2):
                            txl.ptx.st.relaxed.gpu.global_.v4.f32(
                                ml_part.ptr_to([slot, 2 * pr + h2, 2 * c, 0]), mx_a, la, mx_b, lb
                            )

                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))

        if tpr == 8:
            _merge_role_whole(cta, w, lane, num_req, unroll, o_part, ml_part, rs_off, out)
        else:
            LHS = {1: 0, 2: 1, 4: 2}[hs]
            NCH = 32 // hs
            LCH = 5 - LHS
            SG = NCW * 32 // NCH
            with txl.if_(cta < num_req * (32 * hs)), txl.then_():
                U = unroll
                hq = cta & (hs - 1)
                mt = (cta >> LHS) & 7
                bg = cta >> (LHS + 3)
                mb = cta >> (LHS + 5)
                mg = (cta >> (LHS + 3)) & 3
                ch = lane & (NCH - 1)
                cc = hq * (4 // hs) + (ch >> 3)
                rr = ch & 7
                sg = w * (32 // NCH) + (lane >> LCH)
                s_lo = txl.local_scalar("int32")
                s_hi = txl.local_scalar("int32")
                txl.ptx.ld.global_.nc.s32(s_lo, rs_off.ptr_to([bg]))
                txl.ptx.ld.global_.nc.s32(s_hi, rs_off.ptr_to([bg + 1]))
                ml = txl.alloc_local([4 * U], "float32")
                ov = txl.alloc_local([4 * U], "float32")

                pend = txl.local_scalar("int32", init=1)
                t_now = txl.local_scalar("int64", init=txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))
                t_lim = txl.local_scalar("int64", init=t_now + txl.int64(MAX_WAIT_NS))
                with txl.while_(txl.And(pend > 0, t_now < t_lim)):
                    for u in range(U):
                        sl = s_lo + sg + u * SG
                        slc = txl.Select(sl < s_hi, sl, s_hi - 1)
                        txl.ptx.ld.relaxed.gpu.global_.v4.f32(
                            ml[4 * u + 0], ml[4 * u + 1], ml[4 * u + 2], ml[4 * u + 3],
                            ml_part.ptr_to([slc, mt, 2 * cc, 0]),
                        )
                        txl.ptx.ld.relaxed.gpu.global_.v4.f32(
                            ov[4 * u + 0], ov[4 * u + 1], ov[4 * u + 2], ov[4 * u + 3],
                            o_part.ptr_to([slc, mt, cc, rr, 0]),
                        )
                    txl.assign(pend, 0)
                    for u in range(U):
                        bad = txl.Or(
                            txl.Or(
                                txl.Or(_is_sent(ml[4 * u + 0]), _is_sent(ml[4 * u + 1])),
                                txl.Or(_is_sent(ml[4 * u + 2]), _is_sent(ml[4 * u + 3])),
                            ),
                            txl.Or(
                                txl.Or(_is_sent(ov[4 * u + 0]), _is_sent(ov[4 * u + 1])),
                                txl.Or(_is_sent(ov[4 * u + 2]), _is_sent(ov[4 * u + 3])),
                            ),
                        )

                        inr0 = s_lo + sg + u * SG < s_hi
                        txl.assign(pend, pend + txl.Select(txl.And(bad, inr0), txl.int32(1), txl.int32(0)))
                    txl.assign(t_now, txl.cuda.mov_sreg(64, "globaltimer", ty="int64"))

                for u in range(U):
                    inr = s_lo + sg + u * SG < s_hi
                    txl.assign(ml[4 * u + 0], txl.Select(inr, ml[4 * u + 0], txl.float32(NEG_INF)))
                    txl.assign(ml[4 * u + 1], txl.Select(inr, ml[4 * u + 1], txl.float32(0.0)))
                    txl.assign(ml[4 * u + 2], txl.Select(inr, ml[4 * u + 2], txl.float32(NEG_INF)))
                    txl.assign(ml[4 * u + 3], txl.Select(inr, ml[4 * u + 3], txl.float32(0.0)))
                    for i in range(4):
                        txl.assign(ov[4 * u + i], txl.Select(inr, ov[4 * u + i], txl.float32(0.0)))

                txl.cuda.warp_sync()
                sti = txl.local_scalar("int32", init=txl.int32(SENT))
                snt = txl.reinterpret(sti, ty="float32")
                for u in range(U):
                    sl = s_lo + sg + u * SG
                    with txl.if_(sl < s_hi), txl.then_():
                        txl.ptx.st.relaxed.gpu.global_.v4.f32(
                            o_part.ptr_to([sl, mt, cc, rr, 0]), snt, snt, snt, snt
                        )
                        with txl.if_(rr == 0), txl.then_():
                            txl.ptx.st.relaxed.gpu.global_.v4.f32(
                                ml_part.ptr_to([sl, mt, 2 * cc, 0]), snt, snt, snt, snt
                            )
                m_a = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                m_b = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                for u in range(U):
                    txl.ptx.max.f32(m_a, m_a, ml[4 * u + 0])
                    txl.ptx.max.f32(m_b, m_b, ml[4 * u + 2])
                l_a = txl.local_scalar("float32", init=txl.float32(0.0))
                l_b = txl.local_scalar("float32", init=txl.float32(0.0))
                acc = txl.alloc_local([4], "float32")
                for i in range(4):
                    txl.assign(acc[i], txl.float32(0.0))
                wa = txl.local_scalar("float32")
                wb = txl.local_scalar("float32")
                for u in range(U):
                    _ex2_diff(wa, ml[4 * u + 0], m_a)
                    _ex2_diff(wb, ml[4 * u + 2], m_b)
                    txl.assign(l_a, l_a + ml[4 * u + 1] * wa)
                    txl.assign(l_b, l_b + ml[4 * u + 3] * wb)
                    txl.assign(acc[0], acc[0] + ov[4 * u + 0] * wa)
                    txl.assign(acc[1], acc[1] + ov[4 * u + 1] * wb)
                    txl.assign(acc[2], acc[2] + ov[4 * u + 2] * wa)
                    txl.assign(acc[3], acc[3] + ov[4 * u + 3] * wb)

                peer = txl.local_scalar("uint32")
                xo = NCH
                while xo < 32:
                    om_a = txl.local_scalar("float32", init=_xor_f32(m_a, xo, peer))
                    om_b = txl.local_scalar("float32", init=_xor_f32(m_b, xo, peer))
                    ol_a = txl.local_scalar("float32", init=_xor_f32(l_a, xo, peer))
                    ol_b = txl.local_scalar("float32", init=_xor_f32(l_b, xo, peer))
                    oa = txl.alloc_local([4], "float32")
                    for i in range(4):
                        txl.assign(oa[i], _xor_f32(acc[i], xo, peer))
                    nm_a = txl.local_scalar("float32")
                    nm_b = txl.local_scalar("float32")
                    txl.ptx.max.f32(nm_a, m_a, om_a)
                    txl.ptx.max.f32(nm_b, m_b, om_b)
                    wa0 = txl.local_scalar("float32")
                    wb0 = txl.local_scalar("float32")
                    wa1 = txl.local_scalar("float32")
                    wb1 = txl.local_scalar("float32")
                    _ex2_diff(wa0, m_a, nm_a)
                    _ex2_diff(wb0, m_b, nm_b)
                    _ex2_diff(wa1, om_a, nm_a)
                    _ex2_diff(wb1, om_b, nm_b)
                    txl.assign(l_a, l_a * wa0 + ol_a * wa1)
                    txl.assign(l_b, l_b * wb0 + ol_b * wb1)
                    txl.assign(acc[0], acc[0] * wa0 + oa[0] * wa1)
                    txl.assign(acc[1], acc[1] * wb0 + oa[1] * wb1)
                    txl.assign(acc[2], acc[2] * wa0 + oa[2] * wa1)
                    txl.assign(acc[3], acc[3] * wb0 + oa[3] * wb1)
                    txl.assign(m_a, nm_a)
                    txl.assign(m_b, nm_b)
                    xo *= 2

                red = txl.decl_tensor((8, NCW, 32), "float32", data=xch.data, scope="shared.dyn", align=16)
                vals = (m_a, m_b, l_a, l_b, acc[0], acc[1], acc[2], acc[3])
                for i, val in enumerate(vals):
                    txl.ptx.st.shared.f32(red.ptr_to([i, w, lane]), val)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))
                with txl.if_(txl.And(w < 4, lane < NCH)), txl.then_():
                    hb = w & 1
                    mm = txl.local_scalar("float32", init=txl.float32(NEG_INF))
                    ms = txl.alloc_local([NCW], "float32")
                    for wi in range(NCW):
                        txl.ptx.ld.shared.f32(ms[wi], red.ptr_to([hb, wi, lane]))
                        txl.ptx.max.f32(mm, mm, ms[wi])
                    lsum = txl.local_scalar("float32", init=txl.float32(0.0))
                    osum = txl.local_scalar("float32", init=txl.float32(0.0))
                    lw = txl.local_scalar("float32")
                    aw = txl.local_scalar("float32")
                    wt = txl.local_scalar("float32")
                    for wi in range(NCW):
                        txl.ptx.ld.shared.f32(lw, red.ptr_to([2 + hb, wi, lane]))
                        txl.ptx.ld.shared.f32(aw, red.ptr_to([4 + w, wi, lane]))
                        _ex2_diff(wt, ms[wi], mm)
                        txl.assign(lsum, lsum + lw * wt)
                        txl.assign(osum, osum + aw * wt)
                    rl = txl.local_scalar("float32")
                    txl.ptx.rcp.approx.ftz.f32(rl, _lnorm(lsum))
                    resv = osum * rl
                    hh = mg * HPG + 2 * cc + hb
                    dd = mt * 16 + rr + (w >> 1) * 8
                    txl.ptx.st.global_.b16(
                        out.ptr_to([mb, hh, dd]), txl.reinterpret(txl.cast(resv, "bfloat16"), ty="uint16")
                    )

    return paged_locs

def _build_whole():

    @txl.kernel()
    def paged_whole(
        q: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        k: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        v: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        pt: txl.Tensor((txl.int32(), txl.int32()), "int32"),
        meta: txl.Tensor((txl.int32(), 4), "int32"),
        out: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        num_req: "int32",
    ):
        k_map = txl.stack_alloca("tensormap", 1)
        v_map = txl.stack_alloca("tensormap", 1)
        _encode_head_map(k_map, k)
        _encode_head_map(v_map, v)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_req * NKV, block=NCW * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=BACKEND,
        )
        cta = txl.cta_id()
        w = txl.warp_id()
        lane = txl.lane_id()
        b = cta >> 2
        g = cta & 3
        r = lane >> 2
        c = lane & 3

        smem = txl.smem_pool()
        kbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        vbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        xch = smem.alloc((4, 36, 32), "float32", align=16)
        full = smem.alloc((NST,), "uint64", align=8)

        mt4 = txl.alloc_local([4], "int32")
        txl.ptx.ld.global_.nc.v4.s32(mt4[0], mt4[1], mt4[2], mt4[3], meta.ptr_to([b, 0]))
        pid = [txl.local_scalar("int32") for _ in range(WPID)]
        for p in range(WPID):
            txl.ptx.ld.global_.nc.s32(pid[p], pt.ptr_to([cta, w + NCW * (lane + 32 * p)]))
        qa = txl.alloc_local([16], "uint32")
        for ks in range(8):
            txl.ptx.ld.global_.nc.b32(qa[2 * ks], q.ptr_to([b, g * HPG + r, 16 * ks + 2 * c]))
            txl.ptx.ld.global_.nc.b32(
                qa[2 * ks + 1], q.ptr_to([b, g * HPG + r, 16 * ks + 8 + 2 * c])
            )
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))
        with txl.if_(lane < NSW), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([w + NCW * lane]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()
        nloc = mt4[0]
        lv = mt4[1]

        kv_pol = txl.local_scalar("uint64")
        txl.ptx.createpolicy.fractional.L2__evict_first.b64(kv_pol, txl.float32(1.0))

        def issue(st, pg):

            with txl.if_(lane == 0), txl.then_():
                z = txl.int32(0)
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    full.ptr_to([st]), txl.uint32(STAGE_BYTES)
                )
                txl.ptx[TMA5H](
                    kbuf.ptr_to([st, 0]), txl.address_of(k_map), z, z, g, z, pg,
                    full.ptr_to([st]), kv_pol,
                )
                txl.ptx[TMA5H](
                    vbuf.ptr_to([st, 0]), txl.address_of(v_map), z, z, g, z, pg,
                    full.ptr_to([st]), kv_pol,
                )

        for kk in range(NSW):
            pg0 = txl.local_scalar("int32")
            txl.ptx.shfl_sync.idx.b32(
                pg0, pid[0], txl.uint32(kk), txl.uint32(31), txl.uint32(FULL)
            )
            with txl.if_(w + NCW * kk < nloc), txl.then_():
                issue(w + NCW * kk, pg0)

        o = txl.alloc_local([32], "float32")
        sa = txl.alloc_local([4], "float32")
        sb = txl.alloc_local([4], "float32")
        x = txl.alloc_local([4], "float32")
        kf = txl.alloc_local([32], "uint32")
        vf = txl.alloc_local([32], "uint32")
        pw = txl.alloc_local([2], "uint32")
        pb = txl.alloc_local([2], "uint32")
        m_a = txl.local_scalar("float32", init=txl.float32(NEG_INF))
        m_b = txl.local_scalar("float32", init=txl.float32(NEG_INF))
        l_a = txl.local_scalar("float32", init=txl.float32(0.0))
        l_b = txl.local_scalar("float32", init=txl.float32(0.0))
        peer = txl.local_scalar("uint32")
        for i in range(32):
            txl.assign(o[i], txl.float32(0.0))

        k_tok = (lane & 7) + ((lane >> 3) & 1) * 8
        k_chk = lane >> 4
        v_tok = (lane & 7) + (lane >> 4) * 8
        v_chk = (lane >> 3) & 1

        with txl.serial((nloc - w + NCW - 1) >> 3) as it:
            n = w + it * NCW
            st = n % NST

            kn = it + NSW
            src = pid[WPID - 1]
            for p in range(WPID - 2, -1, -1):
                src = txl.Select(kn < 32 * (p + 1), pid[p], src)
            nxt = txl.local_scalar("int32", init=0)
            txl.ptx.shfl_sync.idx.b32(
                nxt, src, txl.cast(kn & 31, "uint32"), txl.uint32(31), txl.uint32(FULL)
            )
            with txl.if_(txl.And(kn >= 32 * WPID, n + NST < nloc)), txl.then_():
                txl.ptx.ld.global_.nc.s32(nxt, pt.ptr_to([cta, n + NST]))
            _bar_wait(full.ptr_to([st]), (n // NST) & 1)

            for ks in range(8):
                half = ks // 4
                chk = (2 * (ks % 4) + k_chk) ^ (k_tok & 7)
                off = half * 1024 + k_tok * 64 + chk * 8
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                    kf[4 * ks], kf[4 * ks + 1], kf[4 * ks + 2], kf[4 * ks + 3],
                    kbuf.ptr_to([st, off]),
                )
            for mt in range(8):
                hf = mt // 4
                chk = (2 * (mt % 4) + v_chk) ^ (v_tok & 7)
                off = hf * 1024 + v_tok * 64 + chk * 8
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                    vf[4 * mt], vf[4 * mt + 1], vf[4 * mt + 2], vf[4 * mt + 3],
                    vbuf.ptr_to([st, off]),
                )

            txl.ptx.fence.proxy.async_.shared__cta()
            txl.cuda.warp_sync()
            with txl.if_(n + NST < nloc), txl.then_():
                issue(st, nxt)

            for i in range(4):
                txl.assign(sa[i], txl.float32(0.0))
                txl.assign(sb[i], txl.float32(0.0))
            for ks in range(8):
                acc = sa if ks % 2 == 0 else sb
                txl.ptx[MMA](
                    acc[0], acc[1], acc[2], acc[3],
                    kf[4 * ks], kf[4 * ks + 1], kf[4 * ks + 2], kf[4 * ks + 3],
                    qa[2 * ks], qa[2 * ks + 1],
                    acc[0], acc[1], acc[2], acc[3],
                )

            lim = txl.Select(n == nloc - 1, lv, txl.int32(PS))
            for i in range(4):
                tok = r + (i >> 1) * 8
                txl.assign(
                    x[i],
                    txl.Select(
                        tok < lim, (sa[i] + sb[i]) * txl.float32(SCALE_LOG2),
                        txl.float32(NEG_INF),
                    ),
                )

            ta = m_a + txl.float32(THRESH)
            tb = m_b + txl.float32(THRESH)
            need = txl.local_scalar("int32", init=0)
            with txl.if_(
                txl.Or(txl.Or(x[0] > ta, x[2] > ta), txl.Or(x[1] > tb, x[3] > tb))
            ), txl.then_():
                txl.assign(need, 1)
            any_need = txl.local_scalar("uint32")
            txl.ptx.vote_sync.any.pred(any_need, txl.ptx.pred(need), txl.uint32(FULL))
            with txl.if_(any_need != 0), txl.then_():
                tm_a = txl.local_scalar("float32")
                tm_b = txl.local_scalar("float32")
                txl.ptx.max.f32(tm_a, x[0], x[2])
                txl.ptx.max.f32(tm_b, x[1], x[3])
                for xo in (4, 8, 16):
                    txl.ptx.max.f32(tm_a, tm_a, _xor_f32(tm_a, xo, peer))
                    txl.ptx.max.f32(tm_b, tm_b, _xor_f32(tm_b, xo, peer))
                txl.ptx.max.f32(tm_a, tm_a, m_a)
                txl.ptx.max.f32(tm_b, tm_b, m_b)
                al_a = txl.local_scalar("float32")
                al_b = txl.local_scalar("float32")
                txl.ptx.ex2.approx.ftz.f32(al_a, m_a - tm_a)
                txl.ptx.ex2.approx.ftz.f32(al_b, m_b - tm_b)
                for mt in range(8):
                    txl.assign(o[4 * mt + 0], o[4 * mt + 0] * al_a)
                    txl.assign(o[4 * mt + 1], o[4 * mt + 1] * al_b)
                    txl.assign(o[4 * mt + 2], o[4 * mt + 2] * al_a)
                    txl.assign(o[4 * mt + 3], o[4 * mt + 3] * al_b)
                txl.assign(l_a, l_a * al_a)
                txl.assign(l_b, l_b * al_b)
                txl.assign(m_a, tm_a)
                txl.assign(m_b, tm_b)

            for i in range(4):
                mref = m_a if i % 2 == 0 else m_b
                _ex2_diff(x[i], x[i], mref)
            txl.assign(l_a, l_a + (x[0] + x[2]))
            txl.assign(l_b, l_b + (x[1] + x[3]))
            txl.ptx.cvt.rn.bf16x2.f32(pw[0], x[1], x[0])
            txl.ptx.cvt.rn.bf16x2.f32(pw[1], x[3], x[2])
            txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[0], pw[0])
            txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[1], pw[1])

            for mt in range(8):
                txl.ptx[MMA](
                    o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                    vf[4 * mt], vf[4 * mt + 1], vf[4 * mt + 2], vf[4 * mt + 3],
                    pb[0], pb[1],
                    o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                )

        for xo in (4, 8, 16):
            txl.assign(l_a, l_a + _xor_f32(l_a, xo, peer))
            txl.assign(l_b, l_b + _xor_f32(l_b, xo, peer))

        so = txl.decl_tensor((NST, 8, 32, 4), "float32", data=kbuf.data, scope="shared.dyn", align=1024)
        sml = txl.decl_tensor((NST, 256, 4), "float32", data=vbuf.data, scope="shared.dyn", align=1024)
        for t in range(8):
            txl.ptx.st.shared.v4.f32(
                so.ptr_to([w, t, lane, 0]), o[4 * t + 0], o[4 * t + 1], o[4 * t + 2], o[4 * t + 3]
            )
        txl.ptx.st.shared.v4.f32(sml.ptr_to([w, lane, 0]), m_a, m_b, l_a, l_b)
        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))

        sm = txl.alloc_local([4 * NCW], "float32")
        for s in range(NCW):
            txl.ptx.ld.shared.v4.f32(
                sm[4 * s + 0], sm[4 * s + 1], sm[4 * s + 2], sm[4 * s + 3], sml.ptr_to([s, lane, 0])
            )
        sv = txl.alloc_local([4 * NCW], "float32")
        for s in range(NCW):
            txl.ptx.ld.shared.v4.f32(
                sv[4 * s + 0], sv[4 * s + 1], sv[4 * s + 2], sv[4 * s + 3], so.ptr_to([s, w, lane, 0])
            )
        mx_a = txl.local_scalar("float32", init=sm[0])
        mx_b = txl.local_scalar("float32", init=sm[1])
        for s in range(1, NCW):
            txl.ptx.max.f32(mx_a, mx_a, sm[4 * s + 0])
            txl.ptx.max.f32(mx_b, mx_b, sm[4 * s + 1])
        la = txl.local_scalar("float32", init=txl.float32(0.0))
        lb = txl.local_scalar("float32", init=txl.float32(0.0))
        res = txl.alloc_local([4], "float32")
        for i in range(4):
            txl.assign(res[i], txl.float32(0.0))
        wa = txl.local_scalar("float32")
        wb = txl.local_scalar("float32")
        for s in range(NCW):
            _ex2_diff(wa, sm[4 * s + 0], mx_a)
            _ex2_diff(wb, sm[4 * s + 1], mx_b)
            txl.assign(la, la + sm[4 * s + 2] * wa)
            txl.assign(lb, lb + sm[4 * s + 3] * wb)
            txl.assign(res[0], res[0] + sv[4 * s + 0] * wa)
            txl.assign(res[1], res[1] + sv[4 * s + 1] * wb)
            txl.assign(res[2], res[2] + sv[4 * s + 2] * wa)
            txl.assign(res[3], res[3] + sv[4 * s + 3] * wb)
        ia = txl.local_scalar("float32")
        ib = txl.local_scalar("float32")
        txl.ptx.rcp.approx.ftz.f32(ia, _lnorm(la))
        txl.ptx.rcp.approx.ftz.f32(ib, _lnorm(lb))

        for i in range(4):
            val = res[i] * (ia if i % 2 == 0 else ib)
            txl.ptx.st.global_.b16(
                out.ptr_to([b, g * HPG + 2 * c + (i & 1), 16 * w + r + 8 * (i >> 1)]),
                txl.reinterpret(txl.cast(val, "bfloat16"), ty="uint16"),
            )

    return paged_whole

def _build_cluster():

    @txl.kernel()
    def paged_cluster(
        q: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        k: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        v: txl.Tensor((txl.int32(), PS, NKV, HD), "bfloat16"),
        ptc: txl.Tensor((txl.int32(), txl.int32()), "int32"),
        metac: txl.Tensor((txl.int32(), 4), "int32"),
        out: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        num_req: "int32",
    ):
        k_map = txl.stack_alloca("tensormap", 1)
        v_map = txl.stack_alloca("tensormap", 1)
        _encode_head_map(k_map, k)
        _encode_head_map(v_map, v)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_req * NKV * CL, block=NCW * 32, cluster=CL),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=BACKEND,
        )
        cta = txl.cta_id()
        w = txl.warp_id()
        lane = txl.lane_id()
        b = cta // (NKV * CL)
        g = (cta // CL) % NKV
        p = cta % CL
        bp = b * CL + p
        r = lane >> 2
        c = lane & 3

        smem = txl.smem_pool()
        kbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        vbuf = smem.alloc((NST, HEAD_ELEMS), "bfloat16", align=1024)
        xch = smem.alloc((4, 36, 32), "float32", align=16)
        full = smem.alloc((NST,), "uint64", align=8)
        recv = smem.alloc((CL, 32, 8), "float32", align=16)
        rbar = smem.alloc((1,), "uint64", align=8)

        mt4 = txl.alloc_local([4], "int32")
        txl.ptx.ld.global_.nc.v4.s32(mt4[0], mt4[1], mt4[2], mt4[3], metac.ptr_to([bp, 0]))
        pid = [txl.local_scalar("int32") for _ in range(WPID)]

        txl.ptx.ld.global_.nc.s32(pid[0], ptc.ptr_to([bp, w + NCW * lane]))
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))
        with txl.if_(lane < NSW), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(full.ptr_to([w + NCW * lane]), txl.uint32(1))
        with txl.if_(txl.And(w == 0, lane == 0)), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(rbar.ptr_to([0]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.warp_sync()

        txl.ptx.barrier.cluster.arrive.relaxed.aligned()
        nloc = mt4[0]
        lv = mt4[1]

        kv_pol = txl.local_scalar("uint64")
        txl.ptx.createpolicy.fractional.L2__evict_first.b64(kv_pol, txl.float32(1.0))

        def issue(st, pg):

            with txl.if_(lane == 0), txl.then_():
                z = txl.int32(0)
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    full.ptr_to([st]), txl.uint32(STAGE_BYTES)
                )
                txl.ptx[TMA5H](
                    kbuf.ptr_to([st, 0]), txl.address_of(k_map), z, z, g, z, pg,
                    full.ptr_to([st]), kv_pol,
                )
                txl.ptx[TMA5H](
                    vbuf.ptr_to([st, 0]), txl.address_of(v_map), z, z, g, z, pg,
                    full.ptr_to([st]), kv_pol,
                )

        for kk in range(NSW):
            pg0 = txl.local_scalar("int32")
            txl.ptx.shfl_sync.idx.b32(
                pg0, pid[0], txl.uint32(kk), txl.uint32(31), txl.uint32(FULL)
            )
            with txl.if_(w + NCW * kk < nloc), txl.then_():
                issue(w + NCW * kk, pg0)

        for pp in range(1, WPID):
            txl.ptx.ld.global_.nc.s32(pid[pp], ptc.ptr_to([bp, w + NCW * (lane + 32 * pp)]))
        qa = txl.alloc_local([16], "uint32")
        for ks in range(8):
            txl.ptx.ld.global_.nc.b32(qa[2 * ks], q.ptr_to([b, g * HPG + r, 16 * ks + 2 * c]))
            txl.ptx.ld.global_.nc.b32(
                qa[2 * ks + 1], q.ptr_to([b, g * HPG + r, 16 * ks + 8 + 2 * c])
            )
        o = txl.alloc_local([32], "float32")
        sa = txl.alloc_local([4], "float32")
        sb = txl.alloc_local([4], "float32")
        x = txl.alloc_local([4], "float32")
        kf = txl.alloc_local([32], "uint32")
        vf = txl.alloc_local([32], "uint32")
        pw = txl.alloc_local([2], "uint32")
        pb = txl.alloc_local([2], "uint32")
        m_a = txl.local_scalar("float32", init=txl.float32(NEG_INF))
        m_b = txl.local_scalar("float32", init=txl.float32(NEG_INF))
        l_a = txl.local_scalar("float32", init=txl.float32(0.0))
        l_b = txl.local_scalar("float32", init=txl.float32(0.0))
        peer = txl.local_scalar("uint32")
        for i in range(32):
            txl.assign(o[i], txl.float32(0.0))

        k_tok = (lane & 7) + ((lane >> 3) & 1) * 8
        k_chk = lane >> 4
        v_tok = (lane & 7) + (lane >> 4) * 8
        v_chk = (lane >> 3) & 1

        with txl.serial((nloc - w + NCW - 1) >> 3) as it:
            n = w + it * NCW
            st = n % NST

            kn = it + NSW
            src = pid[WPID - 1]
            for pp in range(WPID - 2, -1, -1):
                src = txl.Select(kn < 32 * (pp + 1), pid[pp], src)
            nxt = txl.local_scalar("int32", init=0)
            txl.ptx.shfl_sync.idx.b32(
                nxt, src, txl.cast(kn & 31, "uint32"), txl.uint32(31), txl.uint32(FULL)
            )
            with txl.if_(txl.And(kn >= 32 * WPID, n + NST < nloc)), txl.then_():
                txl.ptx.ld.global_.nc.s32(nxt, ptc.ptr_to([bp, n + NST]))
            _bar_wait(full.ptr_to([st]), (n // NST) & 1)

            for ks in range(8):
                half = ks // 4
                chk = (2 * (ks % 4) + k_chk) ^ (k_tok & 7)
                off = half * 1024 + k_tok * 64 + chk * 8
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(
                    kf[4 * ks], kf[4 * ks + 1], kf[4 * ks + 2], kf[4 * ks + 3],
                    kbuf.ptr_to([st, off]),
                )
            for mt in range(8):
                hf = mt // 4
                chk = (2 * (mt % 4) + v_chk) ^ (v_tok & 7)
                off = hf * 1024 + v_tok * 64 + chk * 8
                txl.ptx.ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                    vf[4 * mt], vf[4 * mt + 1], vf[4 * mt + 2], vf[4 * mt + 3],
                    vbuf.ptr_to([st, off]),
                )

            txl.ptx.fence.proxy.async_.shared__cta()
            txl.cuda.warp_sync()
            with txl.if_(n + NST < nloc), txl.then_():
                issue(st, nxt)

            for i in range(4):
                txl.assign(sa[i], txl.float32(0.0))
                txl.assign(sb[i], txl.float32(0.0))
            for ks in range(8):
                acc = sa if ks % 2 == 0 else sb
                txl.ptx[MMA](
                    acc[0], acc[1], acc[2], acc[3],
                    kf[4 * ks], kf[4 * ks + 1], kf[4 * ks + 2], kf[4 * ks + 3],
                    qa[2 * ks], qa[2 * ks + 1],
                    acc[0], acc[1], acc[2], acc[3],
                )

            lim = txl.Select(n == nloc - 1, lv, txl.int32(PS))
            for i in range(4):
                tok = r + (i >> 1) * 8
                txl.assign(
                    x[i],
                    txl.Select(
                        tok < lim, (sa[i] + sb[i]) * txl.float32(SCALE_LOG2),
                        txl.float32(NEG_INF),
                    ),
                )

            ta = m_a + txl.float32(THRESH)
            tb = m_b + txl.float32(THRESH)
            need = txl.local_scalar("int32", init=0)
            with txl.if_(
                txl.Or(txl.Or(x[0] > ta, x[2] > ta), txl.Or(x[1] > tb, x[3] > tb))
            ), txl.then_():
                txl.assign(need, 1)
            any_need = txl.local_scalar("uint32")
            txl.ptx.vote_sync.any.pred(any_need, txl.ptx.pred(need), txl.uint32(FULL))
            with txl.if_(any_need != 0), txl.then_():
                tm_a = txl.local_scalar("float32")
                tm_b = txl.local_scalar("float32")
                txl.ptx.max.f32(tm_a, x[0], x[2])
                txl.ptx.max.f32(tm_b, x[1], x[3])
                for xo in (4, 8, 16):
                    txl.ptx.max.f32(tm_a, tm_a, _xor_f32(tm_a, xo, peer))
                    txl.ptx.max.f32(tm_b, tm_b, _xor_f32(tm_b, xo, peer))
                txl.ptx.max.f32(tm_a, tm_a, m_a)
                txl.ptx.max.f32(tm_b, tm_b, m_b)
                al_a = txl.local_scalar("float32")
                al_b = txl.local_scalar("float32")
                txl.ptx.ex2.approx.ftz.f32(al_a, m_a - tm_a)
                txl.ptx.ex2.approx.ftz.f32(al_b, m_b - tm_b)
                for mt in range(8):
                    txl.assign(o[4 * mt + 0], o[4 * mt + 0] * al_a)
                    txl.assign(o[4 * mt + 1], o[4 * mt + 1] * al_b)
                    txl.assign(o[4 * mt + 2], o[4 * mt + 2] * al_a)
                    txl.assign(o[4 * mt + 3], o[4 * mt + 3] * al_b)
                txl.assign(l_a, l_a * al_a)
                txl.assign(l_b, l_b * al_b)
                txl.assign(m_a, tm_a)
                txl.assign(m_b, tm_b)

            for i in range(4):
                mref = m_a if i % 2 == 0 else m_b
                _ex2_diff(x[i], x[i], mref)
            txl.assign(l_a, l_a + (x[0] + x[2]))
            txl.assign(l_b, l_b + (x[1] + x[3]))
            txl.ptx.cvt.rn.bf16x2.f32(pw[0], x[1], x[0])
            txl.ptx.cvt.rn.bf16x2.f32(pw[1], x[3], x[2])
            txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[0], pw[0])
            txl.ptx.movmatrix.sync.aligned.m8n8.trans.b16(pb[1], pw[1])

            for mt in range(8):
                txl.ptx[MMA](
                    o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                    vf[4 * mt], vf[4 * mt + 1], vf[4 * mt + 2], vf[4 * mt + 3],
                    pb[0], pb[1],
                    o[4 * mt + 0], o[4 * mt + 1], o[4 * mt + 2], o[4 * mt + 3],
                )

        for xo in (4, 8, 16):
            txl.assign(l_a, l_a + _xor_f32(l_a, xo, peer))
            txl.assign(l_b, l_b + _xor_f32(l_b, xo, peer))

        so = txl.decl_tensor((NST, 8, 32, 4), "float32", data=kbuf.data, scope="shared.dyn", align=1024)
        sml = txl.decl_tensor((NST, 256, 4), "float32", data=vbuf.data, scope="shared.dyn", align=1024)
        for t in range(8):
            txl.ptx.st.shared.v4.f32(
                so.ptr_to([w, t, lane, 0]), o[4 * t + 0], o[4 * t + 1], o[4 * t + 2], o[4 * t + 3]
            )
        txl.ptx.st.shared.v4.f32(sml.ptr_to([w, lane, 0]), m_a, m_b, l_a, l_b)

        txl.ptx.barrier.cluster.wait.aligned()
        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(NCW * 32))

        sm = txl.alloc_local([4 * NCW], "float32")
        for s in range(NCW):
            txl.ptx.ld.shared.v4.f32(
                sm[4 * s + 0], sm[4 * s + 1], sm[4 * s + 2], sm[4 * s + 3], sml.ptr_to([s, lane, 0])
            )
        sv = txl.alloc_local([4 * NCW], "float32")
        for s in range(NCW):
            txl.ptx.ld.shared.v4.f32(
                sv[4 * s + 0], sv[4 * s + 1], sv[4 * s + 2], sv[4 * s + 3], so.ptr_to([s, w, lane, 0])
            )
        mx_a = txl.local_scalar("float32", init=sm[0])
        mx_b = txl.local_scalar("float32", init=sm[1])
        for s in range(1, NCW):
            txl.ptx.max.f32(mx_a, mx_a, sm[4 * s + 0])
            txl.ptx.max.f32(mx_b, mx_b, sm[4 * s + 1])
        la = txl.local_scalar("float32", init=txl.float32(0.0))
        lb = txl.local_scalar("float32", init=txl.float32(0.0))
        res = txl.alloc_local([4], "float32")
        for i in range(4):
            txl.assign(res[i], txl.float32(0.0))
        wa = txl.local_scalar("float32")
        wb = txl.local_scalar("float32")
        for s in range(NCW):
            _ex2_diff(wa, sm[4 * s + 0], mx_a)
            _ex2_diff(wb, sm[4 * s + 1], mx_b)
            txl.assign(la, la + sm[4 * s + 2] * wa)
            txl.assign(lb, lb + sm[4 * s + 3] * wb)
            txl.assign(res[0], res[0] + sv[4 * s + 0] * wa)
            txl.assign(res[1], res[1] + sv[4 * s + 1] * wb)
            txl.assign(res[2], res[2] + sv[4 * s + 2] * wa)
            txl.assign(res[3], res[3] + sv[4 * s + 3] * wb)

        dst = txl.local_scalar("uint32")
        txl.ptx.mapa.shared__cluster.u32(
            dst, txl.cuda.cvta_generic_to_shared(recv.ptr_to([p, lane, 0])), txl.cast(w, "uint32"),
        )
        dbar = txl.local_scalar("uint32")
        txl.ptx.mapa.shared__cluster.u32(
            dbar, txl.cuda.cvta_generic_to_shared(rbar.ptr_to([0])), txl.cast(w, "uint32"),
        )
        txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v4.f32(
            dst, res[0], res[1], res[2], res[3], dbar
        )
        txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v4.f32(
            dst + txl.uint32(16), mx_a, la, mx_b, lb, dbar
        )
        with txl.if_(w == 0), txl.then_():

            with txl.if_(lane == 0), txl.then_():
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    rbar.ptr_to([0]), txl.uint32(CL * 32 * 8 * 4)
                )
            _bar_wait(rbar.ptr_to([0]), 0)
            rv = txl.alloc_local([8 * CL], "float32")
            for s in range(CL):
                txl.ptx.ld.shared.v4.f32(
                    rv[8 * s + 0], rv[8 * s + 1], rv[8 * s + 2], rv[8 * s + 3], recv.ptr_to([s, lane, 0])
                )
                txl.ptx.ld.shared.v4.f32(
                    rv[8 * s + 4], rv[8 * s + 5], rv[8 * s + 6], rv[8 * s + 7], recv.ptr_to([s, lane, 4])
                )
            gm_a = txl.local_scalar("float32", init=rv[4])
            gm_b = txl.local_scalar("float32", init=rv[6])
            for s in range(1, CL):
                txl.ptx.max.f32(gm_a, gm_a, rv[8 * s + 4])
                txl.ptx.max.f32(gm_b, gm_b, rv[8 * s + 6])
            ga = txl.local_scalar("float32", init=txl.float32(0.0))
            gb = txl.local_scalar("float32", init=txl.float32(0.0))
            fo = txl.alloc_local([4], "float32")
            for i in range(4):
                txl.assign(fo[i], txl.float32(0.0))
            wa = txl.local_scalar("float32")
            wb = txl.local_scalar("float32")
            for s in range(CL):
                _ex2_diff(wa, rv[8 * s + 4], gm_a)
                _ex2_diff(wb, rv[8 * s + 6], gm_b)
                txl.assign(ga, ga + rv[8 * s + 5] * wa)
                txl.assign(gb, gb + rv[8 * s + 7] * wb)
                for i in range(4):
                    txl.assign(fo[i], fo[i] + rv[8 * s + i] * (wa if i % 2 == 0 else wb))
            ia = txl.local_scalar("float32")
            ib = txl.local_scalar("float32")
            txl.ptx.rcp.approx.ftz.f32(ia, _lnorm(ga))
            txl.ptx.rcp.approx.ftz.f32(ib, _lnorm(gb))

            for i in range(4):
                val = fo[i] * (ia if i % 2 == 0 else ib)
                txl.ptx.st.global_.b16(
                    out.ptr_to([b, g * HPG + 2 * c + (i & 1), 16 * p + r + 8 * (i >> 1)]),
                    txl.reinterpret(txl.cast(val, "bfloat16"), ty="uint16"),
                )

    return paged_cluster

def _build_merge(mw, unroll):
    @txl.kernel()
    def paged_merge(
        o_part: txl.Tensor((txl.int32(), 8, 32, 4), "float32"),
        ml_part: txl.Tensor((txl.int32(), HPG, 2), "float32"),
        rs_off: txl.Tensor((txl.int32(),), "int32"),
        out: txl.Tensor((txl.int32(), NH, HD), "bfloat16"),
        num_req: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=num_req * (NKV * 8), block=mw * 32, programmatic_stream_serialization=True
            ),
            backend_config=BACKEND,
        )
        cta = txl.cta_id()
        bg = cta >> 3
        b = cta >> 5
        g = (cta >> 3) & 3
        mt = cta & 7
        lane = txl.lane_id()
        sub = txl.warp_id()
        r = lane >> 2
        c = lane & 3
        smem = txl.smem_pool()
        red = smem.alloc((8, mw, 32), "float32", align=16)
        s_lo = txl.local_scalar("int32")
        s_hi = txl.local_scalar("int32")
        txl.ptx.ld.global_.nc.s32(s_lo, rs_off.ptr_to([bg]))
        txl.ptx.ld.global_.nc.s32(s_hi, rs_off.ptr_to([bg + 1]))
        txl.ptx.griddepcontrol.wait()

        U = unroll
        ml = txl.alloc_local([4 * U], "float32")
        ov = txl.alloc_local([4 * U], "float32")
        for u in range(U):
            s = s_lo + sub + u * mw
            txl.assign(ml[4 * u + 0], txl.float32(NEG_INF))
            txl.assign(ml[4 * u + 1], txl.float32(0.0))
            txl.assign(ml[4 * u + 2], txl.float32(NEG_INF))
            txl.assign(ml[4 * u + 3], txl.float32(0.0))
            for i in range(4):
                txl.assign(ov[4 * u + i], txl.float32(0.0))
            with txl.if_(s < s_hi), txl.then_():
                txl.ptx.ld.global_.v4.f32(
                    ml[4 * u + 0], ml[4 * u + 1], ml[4 * u + 2], ml[4 * u + 3],
                    ml_part.ptr_to([s, 2 * c, 0]),
                )
                txl.ptx.ld.global_.v4.f32(
                    ov[4 * u + 0], ov[4 * u + 1], ov[4 * u + 2], ov[4 * u + 3],
                    o_part.ptr_to([s, mt, lane, 0]),
                )
        m_a = txl.local_scalar("float32", init=txl.float32(NEG_INF))
        m_b = txl.local_scalar("float32", init=txl.float32(NEG_INF))
        for u in range(U):
            txl.ptx.max.f32(m_a, m_a, ml[4 * u + 0])
            txl.ptx.max.f32(m_b, m_b, ml[4 * u + 2])
        l_a = txl.local_scalar("float32", init=txl.float32(0.0))
        l_b = txl.local_scalar("float32", init=txl.float32(0.0))
        acc = txl.alloc_local([4], "float32")
        for i in range(4):
            txl.assign(acc[i], txl.float32(0.0))
        wa = txl.local_scalar("float32")
        wb = txl.local_scalar("float32")
        for u in range(U):
            _ex2_diff(wa, ml[4 * u + 0], m_a)
            _ex2_diff(wb, ml[4 * u + 2], m_b)
            txl.assign(l_a, l_a + ml[4 * u + 1] * wa)
            txl.assign(l_b, l_b + ml[4 * u + 3] * wb)
            txl.assign(acc[0], acc[0] + ov[4 * u + 0] * wa)
            txl.assign(acc[1], acc[1] + ov[4 * u + 1] * wb)
            txl.assign(acc[2], acc[2] + ov[4 * u + 2] * wa)
            txl.assign(acc[3], acc[3] + ov[4 * u + 3] * wb)

        vals = (m_a, m_b, l_a, l_b, acc[0], acc[1], acc[2], acc[3])
        for i, val in enumerate(vals):
            txl.ptx.st.shared.f32(red.ptr_to([i, sub, lane]), val)
        txl.cuda.cta_sync()
        with txl.if_(sub < 4), txl.then_():
            hb = sub & 1
            mm = txl.local_scalar("float32", init=txl.float32(NEG_INF))
            ms = txl.alloc_local([mw], "float32")
            for wi in range(mw):
                txl.ptx.ld.shared.f32(ms[wi], red.ptr_to([hb, wi, lane]))
                txl.ptx.max.f32(mm, mm, ms[wi])
            lsum = txl.local_scalar("float32", init=txl.float32(0.0))
            osum = txl.local_scalar("float32", init=txl.float32(0.0))
            lw = txl.local_scalar("float32")
            aw = txl.local_scalar("float32")
            wt = txl.local_scalar("float32")
            for wi in range(mw):
                txl.ptx.ld.shared.f32(lw, red.ptr_to([2 + hb, wi, lane]))
                txl.ptx.ld.shared.f32(aw, red.ptr_to([4 + sub, wi, lane]))
                _ex2_diff(wt, ms[wi], mm)
                txl.assign(lsum, lsum + lw * wt)
                txl.assign(osum, osum + aw * wt)
            res = txl.local_scalar("float32")
            txl.ptx.div.rn.f32(res, osum, _lnorm(lsum))
            hh = g * HPG + 2 * c + hb
            dd = mt * 16 + r + (sub >> 1) * 8
            txl.ptx.st.global_.b16(
                out.ptr_to([b, hh, dd]), txl.reinterpret(txl.cast(res, "bfloat16"), ty="uint16")
            )

    return paged_merge

_CACHE = {}

def _partial_kernel(latency=False):
    key = "partial_lat" if latency else "partial"
    if key not in _CACHE:
        build = _build_partial_lat if latency else _build_partial
        _CACHE[key] = compile_kernel(build().func, backend_config=BACKEND)
    return _CACHE[key]

def _merge_kernel(mw, unroll):
    key = ("merge", mw, unroll)
    if key not in _CACHE:
        _CACHE[key] = compile_kernel(_build_merge(mw, unroll).func, backend_config=BACKEND)
    return _CACHE[key]

def _fused_kernel(unroll, hs, dh=False):
    key = ("fused", unroll, hs, dh)
    if key not in _CACHE:
        _CACHE[key] = compile_kernel(_build_fused(unroll, hs, dh).func, backend_config=BACKEND)
    return _CACHE[key]

def _whole_kernel():
    if "whole" not in _CACHE:
        _CACHE["whole"] = compile_kernel(_build_whole().func, backend_config=BACKEND)
    return _CACHE["whole"]

def _cluster_kernel():
    if "cluster" not in _CACHE:
        _CACHE["cluster"] = compile_kernel(_build_cluster().func, backend_config=BACKEND)
    return _CACHE["cluster"]

def _kernels():
    return (
        _partial_kernel(), _partial_kernel(True), _merge_kernel(8, 7), _merge_kernel(4, 1),
        _whole_kernel(), _cluster_kernel(), _fused_kernel(2, 4), _fused_kernel(2, 4, True),
    )

def _plan(ptr, last, nph):

    import bisect

    nreq = len(last)
    total = ptr[nreq]
    ranges = []
    for j in range(nph):
        lo, hi = (total * j) // nph, (total * (j + 1)) // nph
        segs = []
        p = lo
        while p < hi:
            b = bisect.bisect_right(ptr, p) - 1
            end = min(hi, ptr[b + 1])
            lv = last[b] if end == ptr[b + 1] else PS
            segs.append((b, p - lo, end - lo, lv))
            p = end
        ranges.append(segs)
    maxs = max(1, max(len(s) for s in ranges))

    cover = [[] for _ in range(nreq)]
    for j, segs in enumerate(ranges):
        for k, (b, *_rest) in enumerate(segs):
            cover[b].append((j, k))
    slot_of = {}
    rs_off = [0]
    for b in range(nreq):
        for g in range(NKV):
            for j, k in cover[b]:
                slot_of[(j, k, g)] = len(slot_of)
            rs_off.append(len(slot_of))

    table = [[[0, 0, 0, 0, 0, -1, 0, 0] for _ in range(maxs)] for _ in range(nph * NKV)]
    for j, segs in enumerate(ranges):
        for g in range(NKV):
            cta = j * NKV + g
            for k, (b, n0, n1, lv) in enumerate(segs):
                bn = segs[k + 1][0] if k + 1 < len(segs) else -1
                table[cta][k] = [b, n0, n1, lv, slot_of[(j, k, g)], bn, 0, 0]
    maxper = max(len(cv) for cv in cover)
    return table, rs_off, len(slot_of), maxs, maxper, total

PNJ = 672
PROBE_LOG = []

def _build_probe():
    @txl.kernel()
    def dom_probe(
        base: txl.Tensor((txl.int32(),), "int32"),
        offs: txl.Tensor((txl.int32(), PNJ), "int64"),
        lat: txl.Tensor((txl.int32(), PNJ), "int32"),
        smo: txl.Tensor((txl.int32(),), "int32"),
        nj: "int32",
        ncta: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=ncta, block=32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=BACKEND,
        )
        cta = txl.cta_id()
        lane = txl.lane_id()
        smem = txl.smem_pool()
        so = smem.alloc((PNJ,), "int64", align=16)
        pad = smem.alloc((30 * 1024,), "int32", align=16)
        with txl.serial((PNJ + 31) // 32) as i:
            with txl.if_(i * 32 + lane < PNJ), txl.then_():
                ov = txl.local_scalar("int64")
                txl.ptx.ld.global_.nc.s64(ov, offs.ptr_to([cta, i * 32 + lane]))
                txl.ptx.st.shared.s64(so.ptr_to([i * 32 + lane]), ov)
        txl.ptx.st.shared.s32(pad.ptr_to([lane]), lane)
        txl.cuda.warp_sync()
        with txl.if_(lane == 0), txl.then_():
            smi = txl.local_scalar("uint32", init=txl.cuda.mov_sreg(32, "smid"))
            txl.ptx.st.global_.s32(smo.ptr_to([cta]), txl.reinterpret(smi, ty="int32"))
            acc = txl.local_scalar("int64", init=0)
            with txl.serial(nj) as j:
                off = txl.local_scalar("int64")
                txl.ptx.ld.shared.s64(off, so.ptr_to([j]))
                txl.assign(off, off + acc)
                t0 = txl.local_scalar("int64", init=txl.cuda.mov_sreg(64, "clock64", ty="int64"))
                vv = txl.local_scalar("int32")
                txl.ptx.ld.relaxed.gpu.global_.s32(vv, base.ptr_to([off]))
                txl.assign(acc, acc + txl.cast(vv & 0, "int64"))

                t1 = txl.local_scalar("int64", init=txl.int64(0))
                with txl.if_(vv != txl.int32(0x7FFFFFF1)), txl.then_():
                    txl.assign(t1, txl.cuda.mov_sreg(64, "clock64", ty="int64"))
                txl.ptx.st.global_.s32(lat.ptr_to([cta, j]), txl.cast(t1 - t0, "int32"))

    return dom_probe

def _probe_kernel():
    if "probe" not in _CACHE:
        _CACHE["probe"] = compile_kernel(_build_probe().func, backend_config=BACKEND)
    return _CACHE["probe"]

def _split2(vals):

    s = sorted(vals)
    lo, hi = s[len(s) // 10], s[(9 * len(s)) // 10]
    for _ in range(20):
        thr = (lo + hi) / 2
        a = [x for x in s if x < thr]
        b = [x for x in s if x >= thr]
        if not a or not b:
            break
        lo, hi = a[len(a) // 2], b[len(b) // 2]
    return (lo + hi) / 2, lo, hi

def _probe_domains(k, v, pages_used, nsm):

    dev = k.device
    probe = _probe_kernel()
    l2 = torch.cuda.get_device_properties(dev).L2_cache_size
    if "flush" not in _CACHE:
        _CACHE["flush"] = torch.empty(3 * l2 // 4, dtype=torch.int32, device=dev)
    flush = _CACHE["flush"]
    kb, vb = k.data_ptr(), v.data_ptr()
    if kb % 256 or vb % 256:
        PROBE_LOG.append(("align", kb % 4096, vb % 4096))
        return None
    base = k.view(torch.int32).reshape(-1)
    ref = torch.zeros(PNJ * 1024 + 1024, dtype=torch.int32, device=dev)
    rb = (ref.data_ptr() + 4095) // 4096 * 4096

    def off(addr):
        return (addr - kb) // 4

    def run(rows):
        n = len(rows)
        offs = torch.tensor(rows, dtype=torch.int64, device=dev)
        lat = torch.zeros((n, PNJ), dtype=torch.int32, device=dev)
        smo = torch.zeros((n,), dtype=torch.int32, device=dev)
        flush.fill_(n)
        probe(base, offs, lat, smo, PNJ, n)
        torch.cuda.synchronize(dev)
        return lat.cpu().tolist(), smo.cpu().tolist()

    lat, _ = run([[off(rb + c * 4096) for c in range(PNJ)]])
    thr, lo, hi = _split2(lat[0])
    near = [c for c in range(PNJ) if lat[0][c] < thr]
    far = [c for c in range(PNJ) if lat[0][c] >= thr]
    if hi - lo < 200 or len(near) < 64 or len(far) < 64:
        PROBE_LOG.append(("ref", lo, hi, len(near), len(far)))
        return None

    def ref_line(cls, i):
        return off(rb + cls[i % len(cls)] * 4096 + (1 + i // len(cls)) * 128)

    chunks = {}
    for t in (kb, vb):
        for p in pages_used:
            s = t + p * 16384
            for c in range(s // 4096, (s + 16383) // 4096 + 1):
                if c not in chunks:
                    lo_, hi_ = max(s, c * 4096), min(s + 16384, c * 4096 + 4096)
                    chunks[c] = (lo_, lo_ + (hi_ - lo_) // 256 * 128)
    cids = list(chunks)
    targets = []
    for c in cids:
        targets += [off(chunks[c][0]), off(chunks[c][1])]
    nt = PNJ - 32
    ncta = max(nsm, (len(targets) + nt - 1) // nt)
    if 16 * ncta > 31 * min(len(near), len(far)):
        PROBE_LOG.append(("reflines", ncta, len(near), len(far)))
        return None
    rows = []
    for c in range(ncta):
        r = [ref_line(near, 16 * c + i) for i in range(16)] + [ref_line(far, 16 * c + i) for i in range(16)]
        tl = targets[c * nt:(c + 1) * nt]
        rows.append(r + tl + [r[0]] * (nt - len(tl)))
    lat, smo = run(rows)
    smdom = {}
    dom = [0] * len(cids)
    for c in range(ncta):
        a = sorted(lat[c][:16])[8]
        b = sorted(lat[c][16:32])[8]
        if abs(a - b) < 150:
            PROBE_LOG.append(("ambig", c, smo[c], a, b, sorted(lat[c][:16]), sorted(lat[c][16:32]), ncta))
            return None
        d = 0 if a < b else 1
        if smdom.setdefault(smo[c], d) != d:
            PROBE_LOG.append(("smflip", c, smo[c], a, b))
            return None

        thr_c = (a + b) / 2
        for j in range(0, min(nt, len(targets) - c * nt), 2):
            fast = min(lat[c][32 + j], lat[c][33 + j])
            dom[(c * nt + j) // 2] = d if fast < thr_c else 1 - d
    if len(smdom) < nsm:
        PROBE_LOG.append(("smcount", len(smdom)))
        return None
    cd = dict(zip(cids, dom))

    def subs(t, p):
        s = t + p * 16384
        if s % 4096 == 0:
            return [cd[s // 4096 + qq] for qq in range(4) for _g in range(NKV)]
        res = []
        for qq in range(4):
            for g in range(NKV):
                ds = [cd[(s + (4 * qq + tt) * 1024 + g * 256) // 4096] for tt in range(4)]
                n1 = sum(ds)
                res.append(1 if n1 > 2 else 0 if n1 < 2 else ds[0])
        return res

    pd = {p: (subs(kb, p), subs(vb, p)) for p in pages_used}
    return smdom, pd

def _plan_dh(table, rs_off, nslot, nreq, hs, nph, rot, total, nsm, dev):

    nroles = nreq * 32 * hs
    per = 8 * hs
    no = 2 * nslot + 16
    nmc = 2 * ((nslot + 7) // 8) + 16
    nch = (no + nmc + 3) // 4 * 4
    raw = torch.empty(nch * 1024 + 1024, dtype=torch.float32, device=dev)
    eo = ((raw.data_ptr() + 4095) // 4096 * 4096 - raw.data_ptr()) // 4

    pool = torch.as_strided(raw.view(torch.bfloat16), (nch // 4, PS, NKV, HD), (PS * NKV * HD, NKV * HD, HD, 1), 2 * eo)
    res = None
    for _attempt in range(3):
        res = _probe_domains(pool, pool, list(range(nch // 4)), nsm)
        if res is not None:
            break
    if res is None or len(res[0]) != nsm:
        return None
    smdom, pd = res
    cdom = [pd[c // 4][0][NKV * (c % 4)] for c in range(nch)]
    sms = {d: sorted(x for x in smdom if smdom[x] == d) for d in (0, 1)}
    big = 0 if len(sms[0]) >= len(sms[1]) else 1
    hdom = [big, big, 1 - big, 1 - big]

    pfree = {d: list(sms[d]) for d in (0, 1)}
    vsm = {}
    for g in range(NKV):
        for j in range(nph):
            d = hdom[g] if pfree[hdom[g]] else 1 - hdom[g]
            vsm[j * NKV + g] = pfree[d].pop(0)

    rfree = {d: sms[d][0::2] + sms[d][1::2] for d in (0, 1)}
    nrow = max(smdom) + 1
    rinfo = [[-1, 0, 0, 0] for _ in range(nrow)]
    gdom = []
    for bg in range(nroles // per):
        d = hdom[bg % NKV] if len(rfree[hdom[bg % NKV]]) >= per else 1 - hdom[bg % NKV]
        if len(rfree[d]) < per:
            return None
        gdom.append(d)
        for r in range(bg * per, (bg + 1) * per):
            rinfo[rfree[d].pop(0)][:3] = [r, rs_off[bg], rs_off[bg + 1]]
    ofree = {d: [c for c in range(no) if cdom[c] == d] for d in (0, 1)}
    mfree = {d: [8 * (c - no) + i for c in range(no, no + nmc) if cdom[c] == d for i in range(8)] for d in (0, 1)}
    phys = [[0, 0] for _ in range(nslot)]
    for bg, d in enumerate(gdom):
        for sl in range(rs_off[bg], rs_off[bg + 1]):
            if not ofree[d] or not mfree[d]:
                return None
            phys[sl] = [ofree[d].pop(0), mfree[d].pop(0)]
    o_part = raw[eo : eo + no * 1024].view(no, 8, 4, 8, 4)
    ml_part = raw[eo + no * 1024 : eo + (no + nmc) * 1024].view(nmc * 8, 8, HPG, 2)
    nl = [(total * (j + 1)) // nph - (total * j) // nph for j in range(nph)]
    cols = max(NCW * 32, max(nl) + NST)
    seg_sm = [[[0, 0, 0, 0, 0, -1, 0, 0] for _ in range(len(table[0]))] for _ in range(nrow)]
    pages_sm = [[0] * cols for _ in range(nrow)]
    for vc, sm in vsm.items():
        j, g = vc // NKV, vc % NKV
        lo = (total * j) // nph
        rows = [list(rw) for rw in table[vc]]
        for rw in rows:
            if rw[2] > rw[1]:
                rw[4], rw[6] = phys[rw[4]]
        seg_sm[sm] = rows
        pages_sm[sm][: nl[j]] = rot[g][lo : lo + nl[j]]
        rinfo[sm][3] = nl[j] * 4 + g
    return o_part, ml_part, rinfo, phys, seg_sm, pages_sm

RLOC = 0.4
RLOCS = 0.37
RLOCC = 0.45
CB_EPI = 12.0

def _cut(keys, nd, wt, cb):

    n = len(keys)
    if n == 0:
        return [(0, 0)] * nd
    runs = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and keys[j] == keys[i]:
            j += 1
        runs.append((i, j - i))
        i = j

    def fill(cap):
        cuts = [0]
        acc = 0.0
        for s0, m in runs:
            if s0 > cuts[-1] and acc + cb + wt > cap:
                if len(cuts) == nd:
                    return None
                cuts.append(s0)
                acc = 0.0
            acc += cb
            pos = 0
            while pos < m:
                k = min(m - pos, int((cap - acc) / wt + 1e-9))
                if k <= 0:
                    if len(cuts) == nd:
                        return None
                    cuts.append(s0 + pos)
                    acc = cb
                    continue
                acc += k * wt
                pos += k
        return cuts

    lo = (n * wt + cb * len(runs)) / nd
    hi = n * wt + cb * (len(runs) + nd) + wt
    best = fill(hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        cuts = fill(mid)
        if cuts is None:
            lo = mid
        else:
            hi = mid
            best = cuts
    cuts = best + [n] * (nd + 1 - len(best))
    return [(cuts[i], cuts[i + 1]) for i in range(nd)]

def _plan_loc(ptr_l, last_l, pages_l, smdom, pd, nsm):

    nreq = len(last_l)
    smids = sorted(smdom)
    nrow = max(smids) + 1
    sms = {d: [s for s in smids if smdom[s] == d] for d in (0, 1)}

    same = {0: [], 1: []}
    mixed = []
    for b in range(nreq):
        cnt = ptr_l[b + 1] - ptr_l[b]
        items = []
        for j in range(cnt):
            p = pages_l[ptr_l[b] + j]
            ntok = PS if j < cnt - 1 else last_l[b]
            for qq in range((ntok + 3) // 4):
                items.append((p, qq, min(4, ntok - 4 * qq)))
        ni = len(items)
        nfull = ni - (1 if items[-1][2] < 4 else 0)
        for g in range(NKV):
            sh = g * nfull // NKV
            for i, (p, qq, val) in enumerate(items):
                rank = (i - sh) % nfull if i < nfull else nfull
                kd, vd = pd[p][0][4 * qq + g], pd[p][1][4 * qq + g]
                sb = (b, g, rank, (p << 4) | (g << 2) | qq, val)
                if kd == vd:
                    same[kd].append(sb)
                else:
                    mixed.append(sb)
    total = len(same[0]) + len(same[1]) + len(mixed)
    tgt0 = total * len(sms[0]) / (len(sms[0]) + len(sms[1]))
    pool = {0: same[0], 1: same[1]}
    x0 = min(len(mixed), max(0, int(round(tgt0 - len(same[0])))))

    mixed.sort(key=lambda s: (s[0], s[1], s[2]))
    acc = 0.0
    fr = x0 / len(mixed) if mixed else 0.0
    for s in mixed:
        acc += fr
        if acc >= 1.0 - 1e-9:
            acc -= 1.0
            pool[0].append(s)
        else:
            pool[1].append(s)

    for d in (0, 1):
        cap = total * len(sms[d]) / (len(sms[0]) + len(sms[1]))
        pool[d].sort(key=lambda s: (s[0], s[1], s[2]))
        while len(pool[d]) > cap + 4 * NKV and len(pool[1 - d]) < total - cap:
            pool[1 - d].append(pool[d].pop())
    nrem = 0
    for d in (0, 1):
        for x in pool[d]:
            p_, g_, qq_ = x[3] >> 4, (x[3] >> 2) & 3, x[3] & 3
            nrem += (pd[p_][0][4 * qq_ + g_] != d) + (pd[p_][1][4 * qq_ + g_] != d)
    rem = nrem / (2.0 * max(1, total))
    rows_e = [[] for _ in range(nrow)]
    rows_s = [[] for _ in range(nrow)]
    segs_bg = {}
    for d in (0, 1):
        pl = sorted(pool[d], key=lambda s: (s[0], s[1], s[2]))
        ss = sms[d]
        rng = _cut([x[:2] for x in pl], len(ss), 0.25, CB_EPI)
        for i, s in enumerate(ss):
            part = pl[rng[i][0]:rng[i][1]]
            k0 = 0
            while k0 < len(part):
                k1 = k0
                while k1 < len(part) and part[k1][:2] == part[k0][:2]:
                    k1 += 1
                b, g = part[k0][:2]
                ents = [x[3] for x in part[k0:k1]]
                tv = 4 * (len(ents) - 1) + part[k1 - 1][4]
                ents += [ents[0]] * ((-len(ents)) % 4)
                s0 = len(rows_e[s]) // 4
                rows_e[s] += ents
                s1 = len(rows_e[s]) // 4
                seg = [b, g, s0, s1, tv, -1, 0, 0]
                rows_s[s].append(seg)
                segs_bg.setdefault((b, g), []).append(seg)
                k0 = k1
    rs_off = [0]
    nslot = 0
    for b in range(nreq):
        for g in range(NKV):
            for seg in segs_bg.get((b, g), []):
                seg[5] = nslot
                nslot += 1
            rs_off.append(nslot)
    maxs = max(1, max(len(r) for r in rows_s))
    maxper = max(rs_off[i + 1] - rs_off[i] for i in range(nreq * NKV))
    maxst = max(len(r) // 4 for r in rows_e)
    width = 4 * (maxst + NST)
    ents_t = [r + [0] * (width - len(r)) for r in rows_e]
    seg_t = []
    for r in rows_s:
        nloc = r[-1][3] if r else 0
        rr = [x[:6] + [nloc, 0] for x in r]
        rr += [[0, 0, nloc, nloc, 0, 0, nloc, 0]] * (maxs - len(rr))
        seg_t.append(rr)
    return ents_t, seg_t, rs_off, nslot, maxs, maxper, nrow, rem

def _loc_kernel(unroll, hs, tpr, dh=False):
    key = ("loc", unroll, hs, tpr, dh)
    if key not in _CACHE:
        _CACHE[key] = compile_kernel(_build_loc(unroll, hs, tpr, dh).func, backend_config=BACKEND)
    return _CACHE[key]

def _plan_loc_dh(seg_l, rs_off, nslot, nreq, hs, tpr, mp, nrow, nsm, dev):

    per = 8 * hs if tpr != 8 else 1
    npair = nreq * NKV
    no = 2 * nslot + 16
    nmc = 2 * ((nslot + 7) // 8) + 16
    nch = (no + nmc + 3) // 4 * 4
    raw = torch.empty(nch * 1024 + 1024, dtype=torch.float32, device=dev)
    eo = ((raw.data_ptr() + 4095) // 4096 * 4096 - raw.data_ptr()) // 4

    pool = torch.as_strided(raw.view(torch.bfloat16), (nch // 4, PS, NKV, HD), (PS * NKV * HD, NKV * HD, HD, 1), 2 * eo)
    res = None
    for _attempt in range(3):
        res = _probe_domains(pool, pool, list(range(nch // 4)), nsm)
        if res is not None:
            break
    if res is None or len(res[0]) != nsm:
        return None
    smdom, pd = res
    cdom = [pd[c // 4][0][NKV * (c % 4)] for c in range(nch)]
    sms = {d: sorted(x for x in smdom if smdom[x] == d) for d in (0, 1)}
    vote = [[0, 0] for _ in range(npair)]
    for sm, rows in enumerate(seg_l):
        if sm in smdom:
            for x in rows:
                if x[3] > x[2]:
                    vote[x[0] * NKV + x[1]][smdom[sm]] += x[3] - x[2]
    cap = {d: len(sms[d]) // per for d in (0, 1)}
    if cap[0] + cap[1] < npair:
        return None
    gdom = [0] * npair
    for bg in sorted(range(npair), key=lambda i: -abs(vote[i][0] - vote[i][1])):
        d = 0 if vote[bg][0] >= vote[bg][1] else 1
        if cap[d] == 0:
            d = 1 - d
        cap[d] -= 1
        gdom[bg] = d
    rfree = {d: sms[d][0::2] + sms[d][1::2] for d in (0, 1)}
    ofree = {d: [c for c in range(no) if cdom[c] == d] for d in (0, 1)}
    mfree = {d: [8 * (c - no) + i for c in range(no, no + nmc) if cdom[c] == d for i in range(8)] for d in (0, 1)}
    phys = [[0, 0] for _ in range(nslot)]
    rinfo = [[-1, 0, 0, 0] for _ in range(nrow)]
    rslot = [[[0, 0] for _ in range(mp)] for _ in range(nrow)]
    for bg in range(npair):
        d = gdom[bg]
        s_lo, s_hi = rs_off[bg], rs_off[bg + 1]
        if s_hi <= s_lo or s_hi - s_lo > mp:
            return None
        for sl in range(s_lo, s_hi):
            if not ofree[d] or not mfree[d]:
                return None
            phys[sl] = [ofree[d].pop(0), mfree[d].pop(0)]
        for r in range(bg * per, (bg + 1) * per):
            sm = rfree[d].pop(0)
            rinfo[sm] = [r, s_lo, s_hi, 0]
            rslot[sm] = [list(phys[min(s_lo + i, s_hi - 1)]) for i in range(mp)]
    for rows in seg_l:
        for x in rows:
            if x[3] > x[2]:
                x[5], x[7] = phys[x[5]]
    o_part = raw[eo : eo + no * 1024].view(no, 8, 4, 8, 4)
    ml_part = raw[eo + no * 1024 : eo + (no + nmc) * 1024].view(nmc * 8, 8, HPG, 2)
    return o_part, ml_part, rinfo, rslot

def _cutw(keys, wts, nd, cb):

    n = len(keys)
    if n == 0:
        return [(0, 0)] * nd
    pre = [0.0]
    for x in wts:
        pre.append(pre[-1] + x)
    runs = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and keys[j] == keys[i]:
            j += 1
        runs.append((i, j - i))
        i = j

    def fill(cap):
        cuts = [0]
        acc = 0.0
        for s0, m in runs:
            if s0 > cuts[-1] and acc + cb + wts[s0] > cap:
                if len(cuts) == nd:
                    return None
                cuts.append(s0)
                acc = 0.0
            acc += cb
            pos, end = s0, s0 + m
            while pos < end:
                lim = pre[pos] + (cap - acc) + 1e-9
                k = min(end, bisect.bisect_right(pre, lim) - 1) - pos
                if k <= 0:
                    if len(cuts) == nd:
                        return None
                    cuts.append(pos)
                    acc = cb
                    if wts[pos] + cb > cap:
                        return None
                    continue
                acc += pre[pos + k] - pre[pos]
                pos += k
        return cuts

    lo = (pre[-1] + cb * len(runs)) / nd
    hi = pre[-1] + cb * (len(runs) + nd) + max(wts) + 1.0
    best = fill(hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        cuts = fill(mid)
        if cuts is None:
            lo = mid
        else:
            hi = mid
            best = cuts
    cuts = best + [n] * (nd + 1 - len(best))
    return [(cuts[i], cuts[i + 1]) for i in range(nd)]

def _plan_locs(ptr_l, last_l, pages_l, smdom, pd, fsplit=1.0, stats=None):

    nreq = len(last_l)
    smids = sorted(smdom)
    nrow = max(smids) + 1
    sms = {d: [s for s in smids if smdom[s] == d] for d in (0, 1)}
    nsd = {d: len(sms[d]) for d in (0, 1)}
    if not nsd[0] or not nsd[1]:
        return None
    same = {0: [], 1: []}
    mixed = []
    groups = []
    for b in range(nreq):
        cnt = ptr_l[b + 1] - ptr_l[b]
        items = []
        for j in range(cnt):
            p = pages_l[ptr_l[b] + j]
            ntok = PS if j < cnt - 1 else last_l[b]
            for qq in range((ntok + 3) // 4):
                items.append((p, qq, min(4, ntok - 4 * qq)))
        ni = len(items)
        nfull = ni - (1 if items[-1][2] < 4 else 0)
        for g in range(NKV):
            sh = g * nfull // NKV
            mk = {0: [], 1: []}
            for i, (p, qq, val) in enumerate(items):
                rank = (i - sh) % nfull if i < nfull else nfull
                kd, vd = pd[p][0][4 * qq + g], pd[p][1][4 * qq + g]
                sb = (b, g, rank, (p << 4) | (g << 2) | qq, val)
                if kd == vd:
                    same[kd].append(sb)
                elif val == 4:
                    mk[kd].append(sb)
                else:
                    mixed.append(sb)
            for kd in (0, 1):
                lst = sorted(mk[kd], key=lambda s: s[2])
                ng = int(len(lst) * fsplit + 1e-9) // 8
                for t in range(ng):
                    grp = lst[8 * t:8 * t + 8]
                    groups.append([b, g, grp[0][2], kd, [x[3] for x in grp], grp])
                mixed.extend(lst[8 * ng:])
    nsub = len(same[0]) + len(same[1]) + len(mixed) + 8 * len(groups)
    sh0 = nsd[0] / (nsd[0] + nsd[1])
    if abs(sh0 - 0.5) <= 0.1:
        sh0 = DSHARE * sh0 + (1.0 - DSHARE) * 0.5
    tgt = {0: nsub * sh0, 1: nsub * (1.0 - sh0)}

    def need(G):
        return {d: tgt[d] - 4 * G - len(same[d]) for d in (0, 1)}

    nd_ = need(len(groups))
    short = max(0.0, -min(nd_[0], nd_[1]))
    nun = min(len(groups), int(short / 4.0 + 0.999))
    if nun:
        G0 = len(groups)
        drop = set(int(i * G0 / nun) for i in range(nun))
        keep = []
        for i, gr in enumerate(groups):
            if i in drop:
                mixed.extend(gr[5])
            else:
                keep.append(gr)
        groups = keep
    G = len(groups)
    nd_ = need(G)
    x0 = min(len(mixed), max(0, int(round(nd_[0]))))
    pool = {0: list(same[0]), 1: list(same[1])}
    mixed.sort(key=lambda s: (s[0], s[1], s[2]))
    acc = 0.0
    fr = x0 / len(mixed) if mixed else 0.0
    for s in mixed:
        acc += fr
        if acc >= 1.0 - 1e-9:
            acc -= 1.0
            pool[0].append(s)
        else:
            pool[1].append(s)
    for d in (0, 1):
        cap = tgt[d] - 4 * G
        pool[d].sort(key=lambda s: (s[0], s[1], s[2]))
        while len(pool[d]) > cap + 4 * NKV and len(pool[1 - d]) < (tgt[1 - d] - 4 * G):
            pool[1 - d].append(pool[d].pop())
    nrem = 0
    for d in (0, 1):
        for x in pool[d]:
            p_, g_, qq_ = x[3] >> 4, (x[3] >> 2) & 3, x[3] & 3
            nrem += (pd[p_][0][4 * qq_ + g_] != d) + (pd[p_][1][4 * qq_ + g_] != d)
    rem = nrem / (2.0 * max(1, nsub))
    for gr in groups:
        gr.append(-1)

    rows_e = [[] for _ in range(nrow)]
    rows_i = [[] for _ in range(nrow)]
    rows_s = [[] for _ in range(nrow)]
    segs_bg = {}
    cons = {}

    qlen = {}
    for d in (0, 1):
        ss = sms[d]
        ql = [gr for gr in groups if gr[3] == d]
        ql.sort(key=lambda gr: (gr[0], gr[1], gr[2]))
        for i, s in enumerate(ss):
            qlen[s] = (i + 1) * len(ql) // len(ss) - i * len(ql) // len(ss)
    sparts = {}
    ngid = 0
    for d in (0, 1):
        ss = sms[d]
        items = [(x[0], x[1], 0, x[2], x) for x in pool[d]]
        items += [(gr[0], gr[1], 1, gr[2], gr) for gr in groups if gr[3] != d]
        items.sort(key=lambda t: t[:4])
        wts = [0.25 if t[2] == 0 else 1.0 for t in items]
        rng = _cutw([t[:2] for t in items], wts, len(ss), CB_EPI)
        for i, s in enumerate(ss):
            part = items[rng[i][0]:rng[i][1]]
            segs = []
            k0 = 0
            pos = qlen[s]
            while k0 < len(part):
                k1 = k0
                while k1 < len(part) and part[k1][:2] == part[k0][:2]:
                    k1 += 1
                b, g = part[k0][:2]
                wl = [t[4] for t in part[k0:k1] if t[2] == 0]
                pl = [t[4] for t in part[k0:k1] if t[2] == 1]
                se = []
                for t in range(0, len(wl), 4):
                    ch = wl[t:t + 4]
                    es = [x[3] for x in ch]
                    es += [es[0]] * (4 - len(es))
                    se += es + es
                nw = (len(wl) + 3) // 4
                tvw = 4 * (len(wl) - 1) + wl[-1][4] if wl else 0
                gbase = ngid
                for gr in pl:
                    se += [e | (2 << KSH) for e in gr[4]]
                    gr[6] = ngid
                    ngid += 1
                    cons[gr[6]] = (s, pos + nw + (gr[6] - gbase))
                segs.append((b, g, se, nw, len(pl), tvw, gbase if pl else 0))
                pos += nw + len(pl)
                k0 = k1
            sparts[s] = segs
    assert ngid == G
    prod = {}
    nloc_s = {s: 0 for s in range(nrow)}
    qtab = [[-1] * 8 for _ in range(nrow)]
    for d in (0, 1):
        ss = sms[d]
        ql = [gr for gr in groups if gr[3] == d]
        ql.sort(key=lambda gr: (gr[0], gr[1], gr[2]))
        for i, s in enumerate(ss):
            part = ql[i * len(ql) // len(ss):(i + 1) * len(ql) // len(ss)]

            part.sort(key=lambda gr: (cons[gr[6]][1], gr[0], gr[1], gr[2]))
            keys = []
            for gr in part:
                if gr[0] * NKV + gr[1] not in keys:
                    keys.append(gr[0] * NKV + gr[1])
            if len(keys) > 8:
                return None
            qtab[s][:len(keys)] = keys
            for gr in part:
                prod[gr[6]] = (s, len(rows_i[s]))
                rows_e[s] += [e | (1 << KSH) for e in gr[4]]
                rows_i[s].append(1 | (keys.index(gr[0] * NKV + gr[1]) << 2) | (gr[6] << 8))
    for s in smids:
        assert len(rows_i[s]) == qlen[s]
        nst = qlen[s]
        for b, g, se, nw, npv, tvw, gbase in sparts.get(s, []):
            s0 = nst
            rows_e[s] += se
            nst += nw + npv
            seg = [b * NKV + g, s0 + nw, s0, nst, tvw, -1, 0, gbase]
            rows_s[s].append(seg)
            segs_bg.setdefault((b, g), []).append(seg)
        nloc_s[s] = nst
    rs_off = [0]
    nslot = 0
    for b in range(nreq):
        for g in range(NKV):
            for seg in segs_bg.get((b, g), []):
                seg[5] = nslot
                nslot += 1
            rs_off.append(nslot)
    maxs = max(1, max(len(r) for r in rows_s))
    maxper = max(rs_off[i + 1] - rs_off[i] for i in range(nreq * NKV))
    maxst = max(nloc_s.values())
    maxq = max(len(r) for r in rows_i)
    for s in range(nrow):
        assert len(rows_e[s]) == 8 * nloc_s[s]

    if maxst >= (1 << 16) or maxq >= (1 << 15) or G >= (1 << 23):
        return None
    ents_t = [r + [0] * (8 * (maxst + NST + 1) - len(r)) for r in rows_e]
    info_t = [r + [0] * (maxq + 16 - len(r)) for r in rows_i]
    seg_t = []
    for s in range(nrow):
        r = rows_s[s]
        nloc = nloc_s[s]
        ql_ = qlen.get(s, 0)
        pk = nloc | (ql_ << 16)
        rr = [x[:6] + [pk, x[7]] for x in r]
        rr += [[0, nloc, nloc, nloc, 0, 0, pk, 0]] * (maxs - len(rr))
        seg_t.append(rr)
    if stats is not None:
        lags = sorted(cons[gid][1] - prod[gid][1] for gid in range(G))
        cost = [nloc_s[s] + CB_EPI * len(rows_s[s]) for s in smids]
        stats.update(
            G=G, nun=nun, rem=rem, maxst=maxst, maxs=maxs, maxper=maxper,
            lag_min=lags[0] if lags else None, lag_p1=lags[len(lags) // 100] if lags else None,
            lag_med=lags[len(lags) // 2] if lags else None,
            cost_min=min(cost), cost_max=max(cost),
            nq_max=max(sum(1 for x in qtab[s] if x >= 0) for s in smids),
            nsseg_max=max(len(rows_s[s]) for s in smids),
        )
        stats['dbg'] = (cons, prod, qlen, rows_s, groups)
    return ents_t, info_t, seg_t, qtab, rs_off, nslot, maxs, maxper, nrow, rem, G

def _locs_kernel(unroll, hs, tpr):
    key = ("locs", unroll, hs, tpr)
    if key not in _CACHE:
        _CACHE[key] = compile_kernel(_build_locs(unroll, hs, tpr).func, backend_config=BACKEND)
    return _CACHE[key]

def setup(data):
    q, k, v = data["q"], data["k"], data["v"]
    ptr, pages, last, out = data["ptr"], data["pages"], data["last"], data["output"]
    dev = q.device
    ptr_l = [int(x) for x in ptr.cpu().tolist()]
    last_l = [int(x) for x in last.cpu().tolist()]
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    nph = nsm // NKV
    nreq = q.shape[0]
    counts = [ptr_l[i + 1] - ptr_l[i] for i in range(nreq)]
    kv_bytes = ptr_l[nreq] * PS * NKV * HD * 2 * 2
    l2 = torch.cuda.get_device_properties(dev).L2_cache_size

    if LOC and kv_bytes > 0.75 * l2 and nreq * NKV <= nsm:
        pl_all = pages[: ptr_l[nreq]].cpu().tolist()
        used = sorted(set(pl_all))
        res = None
        for _attempt in range(3):
            res = _probe_domains(k, v, used, nsm)
            if res is not None:
                break
        if res is not None:
            smdom, pd = res
            ents_l, seg_l, rs_off, nslot, maxs, maxper, nrow, rem = _plan_loc(ptr_l, last_l, pl_all, smdom, pd, nsm)
            if nreq * 32 <= nsm:
                hs = max(h for h in (1, 2, 4) if nreq * 32 * h <= nsm)
                tpr, unroll = 1, (maxper + 8 * hs - 1) // (8 * hs)
            else:
                hs, tpr, unroll = 1, 8, maxper
            clus_ok = (
                nreq * NKV * CL <= nsm
                and nreq * NKV * CL * 5 >= nsm * 3
                and max(counts) * nreq <= 1.1 * sum(counts)
            )
            if SPLIT == "force" or (SPLIT == "auto" and not (unroll <= 12 and rem <= RLOCS) and not clus_ok):
                res2 = _plan_locs(ptr_l, last_l, pl_all, smdom, pd, FSPLIT)
                if res2 is not None:
                    ents2, info2, seg2, qtab2, rs2, nslot2, maxs2, maxper2, nrow2, rem2, ngrp = res2
                    if nreq * 32 <= nsm:
                        hs2 = max(h for h in (1, 2, 4) if nreq * 32 * h <= nsm)
                        tpr2, unroll2 = 1, (maxper2 + 8 * hs2 - 1) // (8 * hs2)
                    else:
                        hs2, tpr2, unroll2 = 1, 8, maxper2
                    if unroll2 <= 12 and rem2 <= RLOC:
                        locs = _locs_kernel(unroll2, hs2, tpr2)
                        ents_t = torch.tensor(ents2, dtype=torch.int32, device=dev)
                        info_t = torch.tensor(info2, dtype=torch.int32, device=dev)
                        qtab_t = torch.tensor(qtab2, dtype=torch.int32, device=dev)
                        segl_t = torch.tensor(seg2, dtype=torch.int32, device=dev)
                        rsl_t = torch.tensor(rs2, dtype=torch.int32, device=dev)
                        o_pl = torch.empty((nslot2, 8, 4, 8, 4), dtype=torch.float32, device=dev)
                        ml_pl = torch.empty((nslot2, 8, HPG, 2), dtype=torch.float32, device=dev)
                        s_bf = torch.empty((max(1, ngrp), 2, 32, 4), dtype=torch.float32, device=dev)
                        o_pl.view(torch.int32).fill_(SENT)
                        ml_pl.view(torch.int32).fill_(SENT)
                        s_bf.view(torch.int32).fill_(SENT)
                        torch.cuda.synchronize(dev)

                        def run_locs():
                            locs(q, k, v, ents_t, info_t, qtab_t, segl_t, o_pl, ml_pl, s_bf, rsl_t, out, nrow2, nsm, maxs2, nreq)

                        run_locs.parts = {"partial": run_locs}
                        run_locs.plan = (smdom, maxs2, maxper2, nslot2, rem2, rem, ngrp)
                        return run_locs
            if unroll <= 12 and rem <= (RLOCC if clus_ok else RLOC):
                dl = None
                if DHL:
                    mp = unroll if tpr == 8 else unroll * 8 * hs
                    dl = _plan_loc_dh(seg_l, rs_off, nslot, nreq, hs, tpr, mp, nrow, nsm, dev)
                loc = _loc_kernel(unroll, hs, tpr, dl is not None)
                if dl is not None:
                    o_pl, ml_pl, rinfo_l, rslot_l = dl
                else:
                    o_pl = torch.empty((nslot, 8, 4, 8, 4), dtype=torch.float32, device=dev)
                    ml_pl = torch.empty((nslot, 8, HPG, 2), dtype=torch.float32, device=dev)
                    rinfo_l, rslot_l = [[-1, 0, 0, 0]], [[[0, 0]]]
                ents_t = torch.tensor(ents_l, dtype=torch.int32, device=dev)
                segl_t = torch.tensor(seg_l, dtype=torch.int32, device=dev)
                rsl_t = torch.tensor(rs_off, dtype=torch.int32, device=dev)
                rinfo_t = torch.tensor(rinfo_l, dtype=torch.int32, device=dev)
                rslot_t = torch.tensor(rslot_l, dtype=torch.int32, device=dev)
                o_pl.view(torch.int32).fill_(SENT)
                ml_pl.view(torch.int32).fill_(SENT)
                torch.cuda.synchronize(dev)

                def run_loc():
                    loc(q, k, v, ents_t, segl_t, o_pl, ml_pl, rsl_t, rinfo_t, rslot_t, out, nrow, nsm, maxs, nreq)

                run_loc.parts = {"partial": run_loc}
                run_loc.plan = (smdom, maxs, maxper, nslot, rem)
                return run_loc

    if (
        nreq * NKV <= nsm
        and nreq * NKV * 5 >= nsm * 3
        and kv_bytes > 0.75 * l2
        and max(counts) * nreq <= 1.1 * sum(counts)
    ):
        whole = _whole_kernel()
        stride = max(max(counts), NCW * 32 * WPID)

        pt_l = [[0] * stride for _ in range(nreq * NKV)]
        for i in range(nreq):
            req = pages[ptr_l[i] : ptr_l[i + 1]].cpu().tolist()
            nf = counts[i] - 1
            for gg in range(NKV):
                sh = gg * nf // NKV
                pt_l[i * NKV + gg][: counts[i]] = req[sh:nf] + req[:sh] + req[nf:]
        pt_t = torch.tensor(pt_l, dtype=torch.int32, device=dev)
        meta_t = torch.tensor([[counts[i], last_l[i], 0, 0] for i in range(nreq)], dtype=torch.int32, device=dev)

        def run_whole():
            whole(q, k, v, pt_t, meta_t, out, nreq)

        run_whole.parts = {"partial": run_whole}
        return run_whole

    if (
        nreq * NKV * CL <= nsm
        and nreq * NKV * CL * 5 >= nsm * 3
        and kv_bytes > 0.75 * l2
        and max(counts) * nreq <= 1.1 * sum(counts)
    ):
        clus = _cluster_kernel()
        rows, metas = [], []
        for i in range(nreq):
            req = pages[ptr_l[i] : ptr_l[i + 1]].cpu().tolist()
            for part in range(CL):
                a, e = counts[i] * part // CL, counts[i] * (part + 1) // CL
                rows.append(req[a:e])
                metas.append([e - a, last_l[i] if e == counts[i] else PS, 0, 0])
        stride = max(len(x) for x in rows) + NCW * 32 * WPID
        ptc_t = torch.tensor([x + [0] * (stride - len(x)) for x in rows], dtype=torch.int32, device=dev)
        metac_t = torch.tensor(metas, dtype=torch.int32, device=dev)

        def run_cluster():
            clus(q, k, v, ptc_t, metac_t, out, nreq)

        run_cluster.parts = {"partial": run_cluster}
        return run_cluster
    table, rs_off, nslot, maxs, maxper, total = _plan(ptr_l, last_l, nph)
    if kv_bytes <= 0.75 * l2 and nreq * NKV * 8 <= nph * NKV:

        hs = max(h for h in (1, 2, 4) if nreq * NKV * 8 * h <= nph * NKV)

        pl = pages[:total].cpu().tolist()
        rot = [list(pl) for _ in range(NKV)]
        for j in range(nph):
            lo = total * j // nph
            for b, n0, n1, _lv, *_r in table[j * NKV]:
                if n1 <= n0:
                    continue
                s0, s1 = lo + n0, lo + n1
                nf = s1 - s0 - (1 if s1 == ptr_l[b + 1] else 0)
                chunk = pl[s0:s1]
                for gg in range(NKV):
                    sh = gg * nf // NKV
                    rot[gg][s0:s1] = chunk[sh:nf] + chunk[:sh] + chunk[nf:]
        dh = None
        if DH and nph * NKV == nsm:
            dh = _plan_dh(table, rs_off, nslot, nreq, hs, nph, rot, total, nsm, dev)
        if dh is not None:
            o_part, ml_part, rinfo_l, phys_l, seg_l, pages_l = dh
        else:
            o_part = torch.empty((nslot, 8, 4, 8, 4), dtype=torch.float32, device=dev)
            ml_part = torch.empty((nslot, 8, HPG, 2), dtype=torch.float32, device=dev)
            rinfo_l, phys_l = [[-1, 0, 0, 0]], [[0, 0]]
            seg_l, pages_l = table, rot
        fused = _fused_kernel((maxper + 8 * hs - 1) // (8 * hs), hs, dh is not None)
        rinfo_t = torch.tensor(rinfo_l, dtype=torch.int32, device=dev)
        phys_t = torch.tensor(phys_l, dtype=torch.int32, device=dev)
        seg_t = torch.tensor(seg_l, dtype=torch.int32, device=dev)
        rs_t = torch.tensor(rs_off, dtype=torch.int32, device=dev)
        o_part.view(torch.int32).fill_(SENT)
        ml_part.view(torch.int32).fill_(SENT)
        pages_c = torch.tensor(pages_l, dtype=torch.int32, device=dev)
        torch.cuda.synchronize(dev)

        def run_fused():
            fused(q, k, v, pages_c, seg_t, o_part, ml_part, rs_t, rinfo_t, phys_t, out, total, nph, maxs, nreq)

        run_fused.parts = {"partial": run_fused}
        return run_fused
    if maxper > 4:
        mw = 8
    else:
        mw = 4
    unroll = (maxper + mw - 1) // mw

    partial = _partial_kernel(latency=kv_bytes <= 0.75 * l2)
    merge = _merge_kernel(mw, unroll)
    seg_t = torch.tensor(table, dtype=torch.int32, device=dev)
    rs_t = torch.tensor(rs_off, dtype=torch.int32, device=dev)
    o_part = torch.empty((nslot, 8, 32, 4), dtype=torch.float32, device=dev)
    ml_part = torch.empty((nslot, HPG, 2), dtype=torch.float32, device=dev)
    pages_c = pages.contiguous()

    def run_partial():
        partial(q, k, v, pages_c, seg_t, o_part, ml_part, total, nph, maxs)

    def run_merge():
        merge(o_part, ml_part, rs_t, out, nreq)

    def run():
        run_partial()
        run_merge()

    run.parts = {"partial": run_partial, "merge": run_merge}
    return run


CONFIGS = [{"label": "full_suite"}]


def run_test(*, compare_baseline=False, **kwargs):
    """Run all correctness gates. Set compare_baseline=True to also time the baseline."""
    from tirx_kernels.dense_attention._paged_decode import benchmark
    from tirx_kernels.dense_attention import rubin_paged_decode as candidate

    rows = benchmark.run_suite(
        compare_baseline=compare_baseline,
        candidate_fn=benchmark.tirx_run,
        candidate_prepare_fn=lambda *args: benchmark.tirx_prepare(candidate, *args),
    )
    if not rows or not all(row["passed"] for row in rows):
        raise AssertionError("Workload correctness check failed")
    return rows
