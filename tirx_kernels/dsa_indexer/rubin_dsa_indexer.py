# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Signed DSA scoring with stable top-k selection."""

import torch

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import compile_kernel

KERNEL_META = {
    "name": "rubin_dsa_indexer",
    "category": "dsa_indexer",
    "runtime_cuda_archs": ["sm_107a"],
}

_BACKEND = {
    "cuda": {"arch": "sm_107a", "compiler": "nvcc", "target_format": "cubin", "nvcc": ["--ftz=false"]}
}
_TMA_3D = "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
_MMA = "tcgen05.mma.cta_group::1.kind::f16"
_TLD32 = "tcgen05.ld.sync.aligned.32x32b.x32.b32"
_COMMIT = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"

_POLL_COPY = ("cp.async.bulk.relaxed.gpu.shared::cta.global.mbarrier::complete_tx::bytes"
              ".mbarrier::report::validity::per_16bytes::80000000.b128")
NQ, H, D = 16, 32, 128
FULL = 0xFFFFFFFF
NEG_INF_BITS = 0xFF800000
POS_INF_BITS = 0x7F800000
CMAX = 256
SENT = 0x80000000
NAN_BITS = 0x7FC00000
EPOCHS = 65536
_HC = 8

def _ik_begin(name, cond=None):

    tok = txl.alloc_local([1], "uint32")
    if cond is None:
        txl.assign(tok[0], txl.cuda.iket.range_start(name))
    else:
        txl.assign(tok[0], txl.cuda.iket.sentinel_token(name))
        with txl.if_(cond), txl.then_():
            txl.assign(tok[0], txl.cuda.iket.range_start(name))
    return tok

def _ik_end(tok):
    txl.cuda.iket.range_end(tok[0])

def _to_ordered(bits):
    signed = txl.reinterpret(bits, ty="int32")
    mask = txl.Select(signed > txl.int32(-1), txl.uint32(0x80000000), txl.uint32(0xFFFFFFFF))
    return txl.bitwise_xor(mask, bits)

def _from_ordered(key):
    signed = txl.reinterpret(key, ty="int32")
    mask = txl.Select(signed > txl.int32(-1), txl.uint32(0xFFFFFFFF), txl.uint32(0x80000000))
    return txl.bitwise_xor(mask, key)

def _i(c):

    return txl.Select(c, txl.int32(1), txl.int32(0))

def _all(*cs):

    cs = [c for c in cs if c is not True]
    v = _i(cs[0])
    for c in cs[1:]:
        v = txl.bitwise_and(v, _i(c))
    return v != txl.int32(0)

def _any(*cs):

    v = _i(cs[0])
    for c in cs[1:]:
        v = txl.bitwise_or(v, _i(c))
    return v != txl.int32(0)

def _f32(bits):
    return txl.reinterpret(bits, ty="float32")

def _u32(f):
    return txl.reinterpret(f, ty="uint32")

def _shfl_down(v, d):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.down.b32(out, v, txl.uint32(d), txl.uint32(31), txl.uint32(FULL))
    return out

def _fmin(a, b):

    out = txl.local_scalar("float32")
    txl.ptx.min.f32(out, a, b)
    return out

def _fmax(a, b):
    out = txl.local_scalar("float32")
    txl.ptx.max.f32(out, a, b)
    return out

def _fmin3(a, b, c):
    out = txl.local_scalar("float32")
    txl.ptx.min.f32(out, a, b, c)
    return out

def _fmax3(a, b, c):
    out = txl.local_scalar("float32")
    txl.ptx.max.f32(out, a, b, c)
    return out

def _shfl_up(v, d):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.up.b32(out, v, txl.uint32(d), txl.uint32(0), txl.uint32(FULL))
    return out

def _not_nan(bits):

    return txl.bitwise_and(bits, txl.uint32(0x7FFFFFFF)) <= txl.uint32(POS_INF_BITS)

def _shfl_idx(v, src):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.idx.b32(out, v, txl.cast(src, "uint32"), txl.uint32(31), txl.uint32(FULL))
    return out

def _shfl_bfly(v, d):
    out = txl.local_scalar("uint32")
    txl.ptx.shfl_sync.bfly.b32(out, v, txl.uint32(d), txl.uint32(31), txl.uint32(FULL))
    return out

def _ballot(cond):
    out = txl.local_scalar("uint32")
    txl.ptx.vote_sync.ballot.b32(out, txl.ptx.pred(_i(cond)), txl.uint32(FULL))
    return out

def _popc(x):
    out = txl.local_scalar("uint32")
    txl.ptx.popc.b32(out, x)
    return out

def _redux(op, v):
    out = txl.local_scalar("uint32")
    getattr(txl.ptx.redux_sync, op).u32(out, v, txl.uint32(FULL))
    return out

def _redux_f32(op, v):
    out = txl.local_scalar("float32")
    getattr(txl.ptx.redux_sync, op).f32(out, v, txl.uint32(FULL))
    return out

def _lds(buf, idx):
    out = txl.local_scalar("uint32")
    txl.ptx.ld.shared.b32(out, buf.ptr_to([idx]))
    return out

def _lds_i32(buf, idx):
    out = txl.local_scalar("int32")
    txl.ptx.ld.shared.s32(out, buf.ptr_to([idx]))
    return out

def _lds_f32(buf, idx):
    out = txl.local_scalar("float32")
    txl.ptx.ld.shared.f32(out, buf.ptr_to([idx]))
    return out

def _sts(buf, idx, v):
    txl.ptx.st.shared.b32(buf.ptr_to([idx]), v)

def _pack64(lo, hi):
    out = txl.local_scalar("uint64")
    txl.ptx.mov.b64(out, lo, hi)
    return out

def _unpack64(v):
    lo = txl.local_scalar("uint32")
    hi = txl.local_scalar("uint32")
    txl.ptx.mov.b64(lo, hi, v)
    return lo, hi

class _RowInfo:

    def __init__(self, S):
        self.S = S
        self.qv = txl.alloc_local((S + 1,), "int32")
        self.kv = txl.alloc_local((S + 1,), "int32")
        self.ov = txl.alloc_local((max(S, 1),), "int64")

    def load(self, cu_q, cu_k, offsets):
        for s in range(self.S + 1):
            txl.ptx.ld.global_.s32(self.qv[s], cu_q.ptr_to([s]))
            txl.ptx.ld.global_.s32(self.kv[s], cu_k.ptr_to([s]))
        for s in range(self.S):
            txl.ptx.ld.global_.s64(self.ov[s], offsets.ptr_to([s]))

    def store(self, row, rinfo, slot):

        base = txl.local_scalar("int32", init=txl.int32(0))
        count = txl.local_scalar("int32", init=txl.int32(0))
        for s in range(self.S):
            with txl.if_(_all(row >= self.qv[s], row < self.qv[s + 1])), txl.then_():
                c = self.ov[s] + txl.cast(row - self.qv[s], "int64") + txl.int64(1)
                c = txl.Select(c < txl.int64(0), txl.int64(0), c)
                seg_len = txl.cast(self.kv[s + 1] - self.kv[s], "int64")
                c = txl.Select(c > seg_len, seg_len, c)
                txl.assign(base, self.kv[s])
                txl.assign(count, txl.cast(c, "int32"))
        txl.ptx.st.shared.s32(rinfo.ptr_to([slot]), base)
        txl.ptx.st.shared.s32(rinfo.ptr_to([16 + slot]), count)

def _encode_maps(q, k, N, NCOL):
    qmap = txl.stack_alloca("tensormap", 1)
    kmap = txl.stack_alloca("tensormap", 1)
    txl.cu_tensor_map_encode_tiled(
        kmap, "bfloat16", 3, k.data, 64, N, 2, 256, 128, 64, 128, 1, 1, 1, 1, 0, 3, 2, 0
    )
    txl.cu_tensor_map_encode_tiled(
        qmap, "bfloat16", 3, q.data, 64, NQ * H, 2, 256, 128, 64, NCOL, 1, 1, 1, 1, 0, 3, 2, 0
    )
    return qmap, kmap

class _Scorer:

    def __init__(self, smem, R, halves):
        self.R = R
        self.NCOL = R * H
        self.halves = halves
        self.TMEM_COLS = max(32, 1 << (self.NCOL - 1).bit_length())
        self.ks = smem.alloc((128 * 128,), "bfloat16", align=1024)
        self.qs = smem.alloc((self.NCOL * 128,), "bfloat16", align=1024)
        self.bars = smem.alloc((6,), "uint64", align=8)
        self.tslot = smem.alloc((4,), "uint32", align=16)
        self.wsm = smem.alloc((R * 32,), "float32", align=16)
        self.wv = txl.alloc_local((4,), "float32", align=16)

    def issue_loads(self, kmap, qmap, krow, grp, tid, meta_count=0, rel_count=0):

        bars = self.bars
        with txl.if_(tid == 32), txl.then_():
            for b in (0, 5) + tuple(range(1, 1 + self.halves)):
                txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([b]), txl.uint32(1))
            if meta_count:
                txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([3]), txl.uint32(meta_count))
            if rel_count:
                txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([4]), txl.uint32(rel_count))
            txl.ptx.fence.mbarrier_init.release.cluster()
            for d, b in ((0, 0), (1, 5)):
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                    bars.ptr_to([b]), txl.uint32((128 + self.NCOL) * 128)
                )
                txl.ptx[_TMA_3D](
                    self.ks.ptr_to([d * 128 * 64]), txl.address_of(kmap), txl.int32(0),
                    txl.cast(krow, "int32"), txl.int32(d), bars.ptr_to([b]),
                )
                txl.ptx[_TMA_3D](
                    self.qs.ptr_to([d * self.NCOL * 64]), txl.address_of(qmap), txl.int32(0),
                    txl.cast(grp * self.NCOL, "int32"), txl.int32(d), bars.ptr_to([b]),
                )

    def alloc_tmem(self, warp, owner=0):

        with txl.if_(warp == owner), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(self.tslot[0]), txl.uint32(self.TMEM_COLS)
            )
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.warp_sync()

    def _w_thread(self, tid, first_tid):
        i = tid - first_tid
        return i, _all(i >= 0, i < self.R * 8)

    def load_w(self, w, grp, tid, first_tid):

        i, ok = self._w_thread(tid, first_tid)
        with txl.if_(ok), txl.then_():
            wv = self.wv
            txl.ptx.ld.global_.v4.f32(wv[0], wv[1], wv[2], wv[3], w.ptr_to([grp * self.R + i // 8, (i % 8) * 4]))

    def store_w(self, tid, first_tid):
        i, ok = self._w_thread(tid, first_tid)
        with txl.if_(ok), txl.then_():
            wv = self.wv
            txl.ptx["st.shared.v4.f32"](self.wsm.ptr_to([(i // 8) * 32 + (i % 8) * 4]), wv[0], wv[1], wv[2], wv[3])

    def issue_mma(self, tid):
        bars = self.bars
        NCOL = self.NCOL
        NH = NCOL // self.halves
        with txl.if_(tid == 32), txl.then_():
            tbase = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tbase, self.tslot.ptr_to([0]))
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
                txl.cuda.mbarrier_wait(bars.ptr_to([b]), 0)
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
                        txl.ptx[_COMMIT](bars.ptr_to([1 + h]))

    def epilogue(self, rows_of_warp, half_of_warp, emit, meta=False, done_lane=None):

        txl.cuda.mbarrier_wait(self.bars.ptr_to([1 + half_of_warp]), 0)
        if meta:
            txl.cuda.mbarrier_wait(self.bars.ptr_to([3]), 0)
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
            self.tmem_done(done_lane)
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

    def tmem_done(self, lane):

        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.warp_sync()
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.mbarrier.arrive.shared__cta.b64(self.bars.ptr_to([4]), txl.uint32(1))

    def dealloc_after(self, warp, owner):

        with txl.if_(warp == owner), txl.then_():
            txl.cuda.mbarrier_wait(self.bars.ptr_to([4]), 0)
            txl.ptx.tcgen05.fence__after_thread_sync()
            tb = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tb, self.tslot.ptr_to([0]))
            txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tb, txl.uint32(self.TMEM_COLS))

_HMMA = txl.ptx.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32

def _row_base_count(ri, row):

    base = txl.local_scalar("int32", init=txl.int32(0))
    count = txl.local_scalar("int32", init=txl.int32(0))
    for s in range(ri.S):
        with txl.if_(_all(row >= ri.qv[s], row < ri.qv[s + 1])), txl.then_():
            c = ri.ov[s] + txl.cast(row - ri.qv[s], "int64") + txl.int64(1)
            c = txl.Select(c < txl.int64(0), txl.int64(0), c)
            seg_len = txl.cast(ri.kv[s + 1] - ri.kv[s], "int64")
            c = txl.Select(c > seg_len, seg_len, c)
            txl.assign(base, ri.kv[s])
            txl.assign(count, txl.cast(c, "int32"))
    return base, count

_LDM4 = txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16

def _make_local_tma(N, B, S):

    assert N <= 128
    MT = (N + 15) // 16
    MPW = (MT + 3) // 4
    KR = MT * 16
    THREADS = 128

    def kern(q, k, w, cu_q, cu_k, offsets, ids, scores):
        qmap = txl.stack_alloca("tensormap", 1)
        kmap = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(
            kmap, "bfloat16", 3, k.data, 64, N, 2, 256, 128, 64, KR, 1, 1, 1, 1, 0, 3, 2, 0
        )
        txl.cu_tensor_map_encode_tiled(
            qmap, "bfloat16", 3, q.data, 64, NQ * H, 2, 256, 128, 64, H, 1, 1, 1, 1, 0, 3, 2, 0
        )
        txl.device_entry(

            launch=txl.cuda.LaunchConfig(grid=NQ, block=THREADS, cluster=NQ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=_BACKEND,
        )
        row = txl.cta_id()
        tid = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        g = txl.shift_right(lane, txl.int32(2))
        t = txl.bitwise_and(lane, txl.int32(3))
        smem = txl.smem_pool()
        ks = smem.alloc((2 * KR * 64,), "bfloat16", align=1024)
        qs = smem.alloc((2 * H * 64,), "bfloat16", align=1024)
        bars = smem.alloc((2,), "uint64", align=8)
        keys_s = smem.alloc((128,), "uint32", align=16)
        red = smem.alloc((16,), "uint32", align=16)

        tk_pro = _ik_begin("prologue", warp == 0)

        with txl.if_(tid == 96), txl.then_():
            for d in range(2):
                txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([d]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
            for d in range(2):
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([d]), txl.uint32((KR + H) * 128))
                txl.ptx[_TMA_3D](ks.ptr_to([d * KR * 64]), txl.address_of(kmap), txl.int32(0), txl.int32(0),
                                 txl.int32(d), bars.ptr_to([d]))
                txl.ptx[_TMA_3D](qs.ptr_to([d * H * 64]), txl.address_of(qmap), txl.int32(0),
                                 txl.cast(row * H, "int32"), txl.int32(d), bars.ptr_to([d]))
        wv = [txl.local_scalar("float32") for _ in range(8)]
        for nt in range(4):
            txl.ptx.ld.global_.v2.f32(wv[2 * nt], wv[2 * nt + 1], w.ptr_to([row, 8 * nt + 2 * t]))
        ri = _RowInfo(S)
        ri.load(cu_q, cu_k, offsets)

        txl.cuda.cta_sync()
        base, count = _row_base_count(ri, row)
        _ik_end(tk_pro)

        tk_mma = _ik_begin("mma-epi", warp == 0)
        sc = [txl.local_scalar("float32", init=txl.float32(0)) for _ in range(2 * MPW)]
        acc = [[[txl.local_scalar("float32") for _ in range(4)] for _ in range(4)] for _ in range(2)]
        af = [txl.local_scalar("uint32") for _ in range(4)]
        bf = [[txl.local_scalar("uint32") for _ in range(2)] for _ in range(4)]
        for j in range(MPW):
            mt = warp + 4 * j

            with txl.if_(_all(mt < MT, mt * 16 < base + count, mt * 16 + 16 > base)), txl.then_():
                for d in range(2):
                    txl.cuda.mbarrier_wait(bars.ptr_to([d]), 0)
                    for nt in range(4):
                        for e in range(4):
                            txl.assign(acc[d][nt][e], txl.float32(0))
                    for s4 in range(4):

                        ar = mt * 16 + txl.bitwise_and(lane, txl.int32(15))
                        ac = 2 * s4 + txl.shift_right(lane, txl.int32(4))
                        _LDM4(*af, ks.ptr_to([d * KR * 64 + ar * 64 + txl.bitwise_xor(ac, txl.bitwise_and(ar, txl.int32(7))) * 8]))
                        for np_ in range(2):

                            br = 16 * np_ + 8 * txl.shift_right(lane, txl.int32(4)) + txl.bitwise_and(lane, txl.int32(7))
                            bc = 2 * s4 + txl.bitwise_and(txl.shift_right(lane, txl.int32(3)), txl.int32(1))
                            _LDM4(bf[2 * np_][0], bf[2 * np_][1], bf[2 * np_ + 1][0], bf[2 * np_ + 1][1],
                                  qs.ptr_to([d * H * 64 + br * 64 + txl.bitwise_xor(bc, txl.bitwise_and(br, txl.int32(7))) * 8]))
                        for nt in range(4):
                            _HMMA(*acc[d][nt], *af, *bf[nt], *acc[d][nt])

                for r in range(2):
                    p = txl.local_scalar("float32", init=txl.float32(0))
                    for nt in range(4):
                        for e in range(2):
                            a2 = txl.local_scalar("float32")
                            txl.ptx.add.rn.f32(a2, acc[0][nt][2 * r + e], acc[1][nt][2 * r + e])
                            txl.ptx.max.f32(a2, a2, txl.float32(0))
                            txl.ptx.fma.rn.f32(p, wv[2 * nt + e], a2, p)
                    for dd in (1, 2):
                        o = txl.local_scalar("uint32")
                        txl.ptx.shfl_sync.bfly.b32(o, _u32(p), txl.uint32(dd), txl.uint32(31), txl.uint32(FULL))
                        txl.ptx.add.rn.f32(p, p, _f32(o))
                    txl.ptx.add.rn.f32(p, p, txl.float32(0))
                    txl.assign(sc[2 * j + r], p)
        _ik_end(tk_mma)

        tk_sel = _ik_begin("local-select", warp == 0)
        if B == 1:

            km_l = txl.local_scalar("uint32", init=txl.uint32(0))
            for j in range(MPW):
                for r in range(2):
                    kk = (warp + 4 * j) * 16 + g + 8 * r
                    vis = _all(warp + 4 * j < MT, kk >= base, kk < base + count)
                    txl.assign(km_l, txl.max(km_l, txl.Select(vis, _to_ordered(_u32(sc[2 * j + r])), txl.uint32(0))))
            km = _redux("max", km_l)
            jm_l = txl.local_scalar("uint32", init=txl.uint32(0))
            for j in range(MPW):
                for r in range(2):
                    kk = (warp + 4 * j) * 16 + g + 8 * r
                    vis = _all(warp + 4 * j < MT, kk >= base, kk < base + count)
                    hit = _all(vis, _to_ordered(_u32(sc[2 * j + r])) == km)
                    txl.assign(jm_l, txl.max(jm_l, txl.Select(hit, txl.cast(kk - base + 1, "uint32"), txl.uint32(0))))
            jm = _redux("max", jm_l)

            mt_lo = txl.shift_right(base, txl.int32(4))
            mt_hi = txl.shift_right(base + count + txl.int32(15), txl.int32(4))
            single = _all(count > txl.int32(0), mt_hi - mt_lo == txl.int32(1))
            with txl.if_(single):
                with txl.then_():
                    with txl.if_(_all(lane == 0, warp == txl.bitwise_and(mt_lo, txl.int32(3)))), txl.then_():
                        txl.ptx.st.global_.s32(ids.ptr_to([row, 0]), txl.cast(jm, "int32") - 1)
                        txl.ptx.st.global_.b32(scores.ptr_to([row, 0]), _from_ordered(km))
                with txl.else_():
                    with txl.if_(lane == 0), txl.then_():
                        _sts(red, warp, km)
                        _sts(red, 4 + warp, jm)
                    with txl.if_(warp == 0):
                        with txl.then_():
                            txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                        with txl.else_():
                            txl.ptx.bar.arrive(txl.uint32(1), txl.uint32(128))
            with txl.if_(_all(tid == 0, _any(count <= txl.int32(0), mt_hi - mt_lo != txl.int32(1)))), txl.then_():
                gmax = txl.local_scalar("uint32", init=_lds(red, 0))
                for w2 in range(1, 4):
                    txl.assign(gmax, txl.max(gmax, _lds(red, w2)))
                best = txl.local_scalar("uint32", init=txl.uint32(0))
                for w2 in range(4):
                    txl.assign(best, txl.max(best, txl.Select(_lds(red, w2) == gmax, _lds(red, 4 + w2),
                                                              txl.uint32(0))))
                with txl.if_(best > txl.uint32(0)):
                    with txl.then_():
                        txl.ptx.st.global_.s32(ids.ptr_to([row, 0]), txl.cast(best, "int32") - 1)
                        txl.ptx.st.global_.b32(scores.ptr_to([row, 0]), _from_ordered(gmax))
                    with txl.else_():
                        txl.ptx.st.global_.s32(ids.ptr_to([row, 0]), txl.int32(-1))
                        txl.ptx.st.global_.b32(scores.ptr_to([row, 0]), txl.uint32(NEG_INF_BITS))
        else:
            for j in range(MPW):
                with txl.if_(_all(warp + 4 * j < MT, t == 0)), txl.then_():
                    for r in range(2):
                        _sts(keys_s, (warp + 4 * j) * 16 + g + 8 * r, _to_ordered(_u32(sc[2 * j + r])))
            txl.cuda.cta_sync()
            kk = tid
            mykey = txl.local_scalar("uint32", init=txl.uint32(0))
            with txl.if_(kk < MT * 16), txl.then_():
                txl.assign(mykey, _lds(keys_s, kk))
            j = kk - base
            vis = _all(kk >= base, j < count)
            rank = txl.local_scalar("int32", init=txl.int32(0))
            with txl.serial(0, count) as m:
                km = _lds(keys_s, base + m)
                beats = _any(km > mykey, _all(km == mykey, m > j))
                txl.assign(rank, rank + txl.Select(beats, txl.int32(1), txl.int32(0)))
            sel = _all(vis, rank < B)
            bal = _ballot(sel)
            with txl.if_(lane == 0), txl.then_():
                _sts(red, warp, _popc(bal))
            txl.cuda.cta_sync()
            pre = txl.local_scalar("uint32", init=txl.uint32(0))
            for q2 in range(3):
                with txl.if_(warp > q2), txl.then_():
                    txl.assign(pre, pre + _lds(red, q2))
            lt = txl.shift_left(txl.uint32(1), txl.cast(lane, "uint32")) - txl.uint32(1)
            slot = txl.cast(pre + _popc(txl.bitwise_and(bal, lt)), "int32")
            with txl.if_(sel), txl.then_():
                txl.ptx.st.global_.s32(ids.ptr_to([row, slot]), j)
                txl.ptx.st.global_.b32(scores.ptr_to([row, slot]), _from_ordered(mykey))
            nsel = txl.Select(count < B, count, txl.int32(B))
            with txl.serial(kk, B, step=128) as p:
                with txl.if_(p >= nsel), txl.then_():
                    txl.ptx.st.global_.s32(ids.ptr_to([row, p]), txl.int32(-1))
                    txl.ptx.st.global_.b32(scores.ptr_to([row, p]), txl.uint32(NEG_INF_BITS))
        _ik_end(tk_sel)

        with txl.if_(_all(tid == 0, count <= txl.int32(0))), txl.then_():
            for d in range(2):
                txl.cuda.mbarrier_wait(bars.ptr_to([d]), 0)

    kern.__annotations__ = {
        "q": txl.Tensor((NQ, H, D), "bfloat16"),
        "k": txl.Tensor((N, D), "bfloat16"),
        "w": txl.Tensor((NQ, H), "float32"),
        "cu_q": txl.Tensor((S + 1,), "int32"),
        "cu_k": txl.Tensor((S + 1,), "int32"),
        "offsets": txl.Tensor((S,), "int64"),
        "ids": txl.Tensor((NQ, B), "int32"),
        "scores": txl.Tensor((NQ, B), "float32"),
    }
    return txl.kernel()(kern)

def _make_global(N, B, S, R=8):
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

    def kern(q, k, w, cu_q, cu_k, offsets, ids, scores, scratch, tmin, tmin1, counter):
        qmap, kmap = _encode_maps(q, k, N, R * H)
        if CLU:
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=G, block=THREADS, cluster=NT),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
                backend_config=_BACKEND,
            )
        else:
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(grid=G, block=THREADS),
                kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
                backend_config=_BACKEND,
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

        tk_pro = _ik_begin("prologue", warp == 0)

        if SEL:
            with txl.if_(tid == 64), txl.then_():
                for w2 in range(NW):
                    txl.ptx["mbarrier.init.layout::v1.shared.b64"](pbar.ptr_to([w2]), txl.uint32(1))
                if SMAP:
                    txl.ptx.mbarrier.init.shared.b64(sbar.ptr_to([0]), txl.uint32(4))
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
        sc.issue_loads(kmap, qmap, kbase, grp, tid, meta_count=160, rel_count=NW)
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.cuda.cta_sync()
        if CLU:

            txl.ptx.barrier.cluster.arrive.relaxed()
        _ik_end(tk_pro)
        sc.alloc_tmem(warp, owner=1)

        with txl.if_(warp == 1), txl.then_():
            txl.ptx.mbarrier.arrive.shared__cta.b64(sc.bars.ptr_to([3]), txl.uint32(1))
        sc.issue_mma(tid)
        with txl.if_(tid == (-1 if CLU else 0)), txl.then_():

            ep = txl.local_scalar("uint32")
            txl.ptx.ld.relaxed.gpu.global_.u32(ep, counter.ptr_to([cta]))
            txl.ptx.st.relaxed.gpu.global_.u32(counter.ptr_to([cta]), ep + txl.uint32(1))
            _sts(resb, 15, ep)
        sc.load_w(w, grp, tid, 64)
        sc.store_w(tid, 64)
        with txl.if_(is_ri), txl.then_():
            ri.load(cu_q, cu_k, offsets)
            ri.store(tid - 128, rinfo, tid - 128)
        with txl.if_(_any(warp == 0, _all(warp >= 2, warp <= 4))), txl.then_():
            txl.ptx.mbarrier.arrive.shared__cta.b64(sc.bars.ptr_to([3]), txl.uint32(1))

        quad = warp % 4
        part = warp // 4
        key_g = kbase + quad * 32 + lane
        own = key_g >= tile * 128 if CLAMP else True
        sres = txl.alloc_local((RPW,), "float32")

        def emit(j, rl, res):
            txl.assign(sres[j], res)

        sc.epilogue([part * RPW + jj for jj in range(RPW)], part // 2 if HALVES == 2 else 0, emit,
                    meta=True, done_lane=lane)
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

                sv = txl.uint32(SENT)
                txl.ptx.st.global_.v4.b32(scratch.ptr_to([row + (1 - par) * NQ, cw]), sv, sv, sv, sv,
                                          pred=_i(_all(lane < 8, own4)))
                with txl.if_(count > B + 1), txl.then_():

                    cv = txl.local_scalar("float32")
                    txl.ptx.add.rn.f32(cv, res, txl.float32(0))
                    val = txl.Select(vis, _u32(cv), txl.uint32(NEG_INF_BITS))
                    src = txl.shift_left(txl.bitwise_and(lane, txl.int32(7)), txl.int32(2))
                    g = [_shfl_idx(val, src + j) for j in range(4)]
                    lo4 = txl.bitwise_and(base, txl.int32(-4))
                    hi4 = txl.bitwise_and(base + count + 3, txl.int32(-4))
                    pk = txl.local_scalar("uint128")
                    txl.ptx.mov.b128(pk, g[0], g[1], g[2], g[3])
                    txl.ptx.st.relaxed.gpu.global_.b128(scratch.ptr_to([row + par * NQ, cw]), pk,
                                                        pred=_i(_all(lane < 8, own4, c0 >= lo4, c0 < hi4)))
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

        tk_rel = _ik_begin("release", lane == 0)
        sc.dealloc_after(warp, owner=1)
        _ik_end(tk_rel)
        if SEL and SMAP:

            rl_s = tile % R
            with txl.if_(_all(tile < R * SPR, part == rl_s // RPW)), txl.then_():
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
                    txl.ptx.st.shared.f32(smm.ptr_to([quad]), smn_w)
                    txl.ptx.st.shared.f32(smm.ptr_to([4 + quad]), smx_w)
                    _sts(smc, quad, nvis)
                    txl.ptx.mbarrier.arrive.shared__cta.b64(sbar.ptr_to([0]), txl.uint32(1))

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

        pph = txl.local_scalar("uint32", init=txl.uint32(0))

        PW = (NV + 3) // 4

        def select_row(row, sj):
            base = _lds_i32(rinfo, row)
            count = _lds_i32(rinfo, 16 + row)
            with txl.if_(count > B + 1), txl.then_():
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
                    rep_ = txl.local_scalar("uint32", init=txl.uint32(1))
                    rdy = txl.local_scalar("uint32")
                    with txl.if_(lane == 0), txl.then_():
                        for h in range(HALVES):
                            txl.cuda.mbarrier_wait(sc.bars.ptr_to([1 + h]), 0)
                    with txl.while_(rep_ != txl.uint32(0)):
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(pbar.ptr_to([warp]),
                                                                         txl.cast(nel * 4, "uint32"))
                            txl.ptx[_POLL_COPY](sc.qs.ptr_to([2 * warp * CH]), scratch.ptr_to([srow, wlo]),
                                                txl.cast(nel * 4, "uint32"), pbar.ptr_to([warp]))
                        txl.cuda.mbarrier_wait(pbar.ptr_to([warp]), pph)
                        txl.ptx["mbarrier.test_wait.parity.phase_type::primary.shared.b64"](
                            rdy, rep_, pbar.ptr_to([warp]), pph)
                        txl.assign(pph, txl.bitwise_xor(pph, txl.uint32(1)))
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
                    txl.cuda.mbarrier_wait(sbar.ptr_to([0]), 0)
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

_CACHE = {}

class _DevPtr:
    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (int(ptr), False), "version": 3}

def _domain_bytes(nbytes, device):

    try:
        from cuda.bindings import driver as drv
        d = device.index if device.index is not None else torch.cuda.current_device()
        err, nd = drv.cuDeviceGetAttribute(drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT, d)
        if err != drv.CUresult.CUDA_SUCCESS or nd < 2:
            raise RuntimeError("no locality domains")
        bufs = []
        for dom in range(2):
            prop = drv.CUmemAllocationProp()
            prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
            prop.location.localized.deviceId = d
            prop.location.localized.localityDomainId = dom
            err, gran = drv.cuMemGetAllocationGranularity(
                prop, drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
            assert err == drv.CUresult.CUDA_SUCCESS, err
            size = (nbytes + gran - 1) // gran * gran
            err, handle = drv.cuMemCreate(size, prop, 0)
            assert err == drv.CUresult.CUDA_SUCCESS, err
            err, ptr = drv.cuMemAddressReserve(size, 0, 0, 0)
            assert err == drv.CUresult.CUDA_SUCCESS, err
            (err,) = drv.cuMemMap(ptr, size, 0, handle, 0)
            assert err == drv.CUresult.CUDA_SUCCESS, err
            acc = drv.CUmemAccessDesc()
            acc.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            acc.location.id = d
            acc.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            (err,) = drv.cuMemSetAccess(ptr, size, [acc], 1)
            assert err == drv.CUresult.CUDA_SUCCESS, err
            bufs.append(torch.as_tensor(_DevPtr(ptr, nbytes), device=device))
        return bufs
    except Exception:
        b = torch.empty((nbytes,), dtype=torch.uint8, device=device)
        return [b, b]

def _d1_layout(N, B):

    if N > B + 1:
        return None
    for tpc in (1, 2):
        m = N - 1
        if m % (tpc * 128) == 0 and 2 <= m // (tpc * 128) <= 16:
            return tpc, m // (tpc * 128)
    return None

def _d1_score(accv, wv2):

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
    txl.ptx.mov.b64(s0[0], txl.float32(0), txl.float32(0))
    txl.ptx.mov.b64(s1[0], txl.float32(0), txl.float32(0))
    for hh in range(0, 32, 4):
        for p, sacc in ((hh, s0), (hh + 2, s1)):

            txl.ptx.max.f32(alo, accv[p], txl.float32(0))
            txl.ptx.max.f32(ahi, accv[p + 1], txl.float32(0))
            txl.ptx.mov.b64(rp, alo, ahi)
            txl.ptx.mov.b64(wp, wv2[p], wv2[p + 1])
            txl.ptx.fma.rn.f32x2(sacc[0], rp, wp, sacc[0])
    txl.ptx.add.rn.f32x2(tot, s0[0], s1[0])
    txl.ptx.mov.b64(tlo, thi, tot)
    txl.ptx.add.rn.f32(res, tlo, thi)
    return res

def _make_d1(N, B, S, TPC, CL):

    R = 2
    NCOL = R * H
    NG = NQ // R
    G = NG * CL
    NWT = 4 * TPC * R
    THREADS = 32 * NWT
    KT = TPC * 128
    MK = CL * KT
    assert MK + 1 == N
    NW4 = CL * TPC * 4
    NC = (NW4 + 31) // 32
    NPADI = (B + MK - 1) // MK
    TCOL = TPC * NCOL
    TMEM_COLS = 1 << (TCOL + NCOL - 1).bit_length()
    B_TMA, B_MMA, B_META, B_REL, B_TQ = 0, 2, 4, 5, 6
    Q_BYTES = NCOL * 128 * 2
    T_BYTES = 8 * 128 * 2

    def kern(q, k, w, cu_q, cu_k, offsets, ids, scores):
        qmap = txl.stack_alloca("tensormap", 1)
        kmap = txl.stack_alloca("tensormap", 1)
        tmap = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(kmap, "bfloat16", 3, k.data, 64, N, 2, 256, 128, 64, KT, 1, 1, 1, 1, 0, 3, 2, 0)
        txl.cu_tensor_map_encode_tiled(tmap, "bfloat16", 3, k.data, 64, N, 2, 256, 128, 64, 8, 1, 1, 1, 1, 0, 3, 2, 0)
        txl.cu_tensor_map_encode_tiled(qmap, "bfloat16", 3, q.data, 64, NQ * H, 2, 256, 128, 64, NCOL, 1, 1, 1, 1, 0, 3, 2, 0)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=G, block=THREADS, cluster=CL),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=_BACKEND,
        )
        cta = txl.cta_id()
        rank = cta % CL
        grp = cta // CL
        tid = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        smem = txl.smem_pool()
        ks = smem.alloc((KT * 128,), "bfloat16", align=1024)
        qs = smem.alloc((NCOL * 128,), "bfloat16", align=1024)
        kt = smem.alloc((128 * 128,), "bfloat16", align=1024)
        bars = smem.alloc((8,), "uint64", align=8)
        tslot = smem.alloc((4,), "uint32", align=16)
        wsm = smem.alloc((R * 32,), "float32", align=16)
        rinfo = smem.alloc((32,), "int32", align=16)
        dw = smem.alloc((R * NW4 * 2,), "uint32", align=16)
        dbar = smem.alloc((R,), "uint64", align=8)
        ri = _RowInfo(S)
        is_tail = rank == CL - 1

        with txl.if_(tid == 32), txl.then_():
            for b in (B_TMA, B_TMA + 1, B_TQ) + tuple(range(B_MMA, B_MMA + TPC)):
                txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([b]), txl.uint32(1))
            txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([B_META]), txl.uint32(96))
            txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([B_REL]), txl.uint32(NWT))
            for j in range(R):
                txl.ptx.mbarrier.init.shared.b64(dbar.ptr_to([j]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                bars.ptr_to([B_TQ]), txl.Select(is_tail, txl.uint32(Q_BYTES + T_BYTES), txl.uint32(Q_BYTES)))
            for d in range(2):
                txl.ptx[_TMA_3D](qs.ptr_to([d * NCOL * 64]), txl.address_of(qmap), txl.int32(0),
                                 txl.cast(grp * NCOL, "int32"), txl.int32(d), bars.ptr_to([B_TQ]))
            with txl.if_(is_tail), txl.then_():
                for d in range(2):
                    txl.ptx[_TMA_3D](kt.ptr_to([d * 128 * 64 + 120 * 64]), txl.address_of(tmap), txl.int32(0),
                                     txl.int32(N - 8), txl.int32(d), bars.ptr_to([B_TQ]))
            for d in range(2):
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([B_TMA + d]), txl.uint32(KT * 128))
                txl.ptx[_TMA_3D](ks.ptr_to([d * KT * 64]), txl.address_of(kmap), txl.int32(0),
                                 txl.cast(rank * KT, "int32"), txl.int32(d), bars.ptr_to([B_TMA + d]))
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.cuda.cta_sync()

        txl.ptx.barrier.cluster.arrive.relaxed()

        with txl.if_(warp == 1), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(txl.address_of(tslot[0]),
                                                                            txl.uint32(TMEM_COLS))
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
            txl.ptx.tcgen05.fence__before_thread_sync()
            txl.cuda.warp_sync()
            txl.ptx.mbarrier.arrive.shared__cta.b64(bars.ptr_to([B_META]), txl.uint32(1))
        with txl.if_(tid == 32), txl.then_():
            tbase = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tbase, tslot.ptr_to([0]))
            desc_a = txl.SmemDescriptor()
            desc_a.init(ks.ptr_to([0]), ldo=KT * 8, sdo=64, swizzle=3)
            desc_b = txl.SmemDescriptor()
            desc_b.init(qs.ptr_to([0]), ldo=NCOL * 8, sdo=64, swizzle=3)
            desc_t = txl.SmemDescriptor()
            desc_t.init(kt.ptr_to([0]), ldo=128 * 8, sdo=64, swizzle=3)
            idesc = txl.alloc_local((1,), "uint32")
            txl.cuda.tcgen05.encode_instr_descriptor(
                txl.address_of(idesc[0]), d_dtype="float32", a_dtype="bfloat16",
                b_dtype="bfloat16", M=128, N=NCOL, K=16, trans_a=False, trans_b=False,
                n_cta_groups=1,
            )
            txl.cuda.mbarrier_wait(bars.ptr_to([B_TQ]), 0)
            txl.ptx.tcgen05.fence__after_thread_sync()
            with txl.if_(is_tail), txl.then_():
                for ki in range(8):
                    da = desc_t.desc + txl.cast(ki // 4 * 128 * 8 + 2 * (ki % 4), "uint64")
                    db = desc_b.desc + txl.cast(ki // 4 * NCOL * 8 + 2 * (ki % 4), "uint64")
                    txl.ptx[_MMA](
                        tbase + txl.uint32(TCOL), da, db, idesc[0], txl.uint32(0),
                        txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.ptx.pred(1 if ki else 0),
                    )
            for d in range(2):
                txl.cuda.mbarrier_wait(bars.ptr_to([B_TMA + d]), 0)
                txl.ptx.tcgen05.fence__after_thread_sync()
                for tp in range(TPC):
                    for ki in range(4 * d, 4 * d + 4):
                        da = desc_a.desc + txl.cast(ki // 4 * KT * 8 + tp * 128 * 8 + 2 * (ki % 4), "uint64")
                        db = desc_b.desc + txl.cast(ki // 4 * NCOL * 8 + 2 * (ki % 4), "uint64")
                        txl.ptx[_MMA](
                            tbase + txl.uint32(tp * NCOL), da, db, idesc[0], txl.uint32(0),
                            txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.ptx.pred(1 if ki else 0),
                        )
                    if d == 1:

                        txl.ptx[_COMMIT](bars.ptr_to([B_MMA + tp]))

        with txl.if_(warp == 2), txl.then_():
            wv = txl.alloc_local((4,), "float32", align=16)
            with txl.if_(lane < R * 8), txl.then_():
                txl.ptx.ld.global_.v4.f32(wv[0], wv[1], wv[2], wv[3], w.ptr_to([grp * R + lane // 8, (lane % 8) * 4]))
                txl.ptx["st.shared.v4.f32"](wsm.ptr_to([lane * 4]), wv[0], wv[1], wv[2], wv[3])
            txl.ptx.mbarrier.arrive.shared__cta.b64(bars.ptr_to([B_META]), txl.uint32(1))
        with txl.if_(warp == 4), txl.then_():
            with txl.if_(lane < NQ), txl.then_():
                ri.load(cu_q, cu_k, offsets)
                ri.store(lane, rinfo, lane)
            txl.ptx.mbarrier.arrive.shared__cta.b64(bars.ptr_to([B_META]), txl.uint32(1))

        quad = warp % 4
        tp = (warp // 4) % TPC
        rl = warp // (4 * TPC)
        row = grp * R + rl

        tw = _all(is_tail, quad == 3, tp == 0)
        txl.cuda.mbarrier_wait(bars.ptr_to([B_MMA + tp]), 0)
        txl.cuda.mbarrier_wait(bars.ptr_to([B_META]), 0)
        txl.ptx.tcgen05.fence__after_thread_sync()
        tb_ = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(tb_, tslot.ptr_to([0]))
        accv = txl.alloc_local((32,), "float32")
        acct = txl.alloc_local((32,), "float32")
        txl.ptx[_TLD32](*[accv[h] for h in range(32)], tb_ + txl.cast(tp * NCOL + rl * 32, "uint32"))
        with txl.if_(tw), txl.then_():
            txl.ptx[_TLD32](*[acct[h] for h in range(32)], tb_ + txl.cast(TCOL + rl * 32, "uint32"))
        txl.ptx.tcgen05.wait__ld.sync.aligned()
        txl.ptx.tcgen05.fence__before_thread_sync()
        txl.cuda.warp_sync()
        with txl.if_(lane == 0), txl.then_():
            txl.ptx.mbarrier.arrive.shared__cta.b64(bars.ptr_to([B_REL]), txl.uint32(1))
        wv2 = txl.alloc_local((32,), "float32", align=16)
        for h4 in range(8):
            txl.ptx["ld.shared.v4.f32"](wv2[4 * h4], wv2[4 * h4 + 1], wv2[4 * h4 + 2], wv2[4 * h4 + 3],
                                        wsm.ptr_to([rl * 32 + 4 * h4]))
        res = _d1_score(accv, wv2)
        tsc = txl.local_scalar("float32", init=txl.float32(0))
        with txl.if_(tw), txl.then_():
            txl.assign(tsc, _d1_score(acct, wv2))

        base = _lds_i32(rinfo, row)
        count = _lds_i32(rinfo, 16 + row)
        key_g = rank * KT + tp * 128 + quad * 32 + lane
        x = key_g - base
        vis = _all(x >= 0, x < count)
        xt = (N - 1) - base
        tvis = _all(tw, lane == 31, xt >= 0, xt < count)
        with txl.if_(count <= B), txl.then_():
            with txl.if_(vis), txl.then_():
                txl.ptx.st.global_.s32(ids.ptr_to([row, x]), x)
                txl.ptx.st.global_.f32(scores.ptr_to([row, x]), res)
            with txl.if_(tvis), txl.then_():
                txl.ptx.st.global_.s32(ids.ptr_to([row, xt]), xt)
                txl.ptx.st.global_.f32(scores.ptr_to([row, xt]), tsc)
            for i in range(NPADI):
                p_ = key_g + i * MK
                with txl.if_(_all(p_ >= count, p_ < B)), txl.then_():
                    txl.ptx.st.global_.s32(ids.ptr_to([row, p_]), txl.int32(-1))
                    txl.ptx.st.global_.b32(scores.ptr_to([row, p_]), txl.uint32(NEG_INF_BITS))
        with txl.if_(count != B + 1), txl.then_():

            with txl.if_(warp == 1), txl.then_():
                txl.cuda.mbarrier_wait(bars.ptr_to([B_REL]), 0)
                txl.ptx.tcgen05.fence__after_thread_sync()
                tb2 = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(tb2, tslot.ptr_to([0]))
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tb2, txl.uint32(TMEM_COLS))
        with txl.if_(count == B + 1), txl.then_():
            inf = _f32(txl.uint32(POS_INF_BITS))
            mv = txl.local_scalar("float32", init=txl.Select(vis, res, inf))
            mx = txl.local_scalar("uint32", init=txl.Select(vis, txl.cast(x, "uint32"), txl.uint32(0xFFFF)))

            take = txl.local_scalar("int32", init=_i(_all(tvis, _any(
                tsc < mv, _all(tsc == mv, txl.cast(xt, "uint32") < mx)))))
            txl.assign(mv, txl.Select(take != 0, tsc, mv))
            txl.assign(mx, txl.Select(take != 0, txl.cast(xt, "uint32"), mx))
            fm = _redux_f32("min", mv)
            xm = _redux("min", txl.Select(mv == fm, mx, txl.uint32(0xFFFF)))
            with txl.if_(_all(quad == 0, tp == 0, lane == 0)), txl.then_():
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(dbar.ptr_to([rl]), txl.uint32(NW4 * 8))
            txl.ptx.barrier.cluster.wait()
            with txl.if_(lane < CL), txl.then_():
                pa = txl.local_scalar("uint32")
                pb = txl.local_scalar("uint32")
                widx = (rank * TPC + tp) * 4 + quad
                txl.ptx.mapa.shared__cluster.u32(
                    pa, txl.cuda.cvta_generic_to_shared(dw.ptr_to([(rl * NW4 + widx) * 2])), txl.cast(lane, "uint32"))
                txl.ptx.mapa.shared__cluster.u32(
                    pb, txl.cuda.cvta_generic_to_shared(dbar.ptr_to([rl])), txl.cast(lane, "uint32"))
                txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v2.b32(pa, xm, _u32(fm), pb)

            with txl.if_(warp == 1), txl.then_():
                txl.cuda.mbarrier_wait(bars.ptr_to([B_REL]), 0)
                txl.ptx.tcgen05.fence__after_thread_sync()
                tb2 = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(tb2, tslot.ptr_to([0]))
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(tb2, txl.uint32(TMEM_COLS))

            txl.cuda.mbarrier_wait(dbar.ptr_to([rl]), 0)
            lmin = txl.local_scalar("float32", init=inf)
            los = []
            his = []
            for c in range(NC):
                lo_ = txl.local_scalar("uint32")
                hi_ = txl.local_scalar("uint32")

                txl.ptx["ld.shared.v2.b32"](lo_, hi_, dw.ptr_to([(rl * NW4 + txl.min(lane + 32 * c, txl.int32(NW4 - 1))) * 2]))
                los.append(lo_)
                his.append(hi_)
                txl.assign(lmin, txl.min(lmin, _f32(hi_)))
            gf = _redux_f32("min", lmin)
            lx = txl.local_scalar("uint32", init=txl.uint32(0xFFFF))
            for c in range(NC):
                txl.assign(lx, txl.min(lx, txl.Select(_f32(his[c]) == gf, los[c], txl.uint32(0xFFFF))))
            d = txl.cast(_redux("min", lx), "int32")
            with txl.if_(_all(vis, x != d)), txl.then_():
                slot = x - _i(x > d)
                txl.ptx.st.global_.s32(ids.ptr_to([row, slot]), x)
                txl.ptx.st.global_.f32(scores.ptr_to([row, slot]), res)
            with txl.if_(_all(tvis, xt != d)), txl.then_():
                slot_t = xt - _i(xt > d)
                txl.ptx.st.global_.s32(ids.ptr_to([row, slot_t]), xt)
                txl.ptx.st.global_.f32(scores.ptr_to([row, slot_t]), tsc)

    kern.__annotations__ = {
        "q": txl.Tensor((NQ, H, D), "bfloat16"),
        "k": txl.Tensor((N, D), "bfloat16"),
        "w": txl.Tensor((NQ, H), "float32"),
        "cu_q": txl.Tensor((S + 1,), "int32"),
        "cu_k": txl.Tensor((S + 1,), "int32"),
        "offsets": txl.Tensor((S,), "int64"),
        "ids": txl.Tensor((NQ, B), "int32"),
        "scores": txl.Tensor((NQ, B), "float32"),
    }
    return txl.kernel()(kern)

def _row_base_count_sel(ri, row):

    base = txl.local_scalar("int32", init=txl.int32(0))
    count = txl.local_scalar("int32", init=txl.int32(0))
    for s in range(ri.S):
        inseg = _all(row >= ri.qv[s], row < ri.qv[s + 1])
        c = ri.ov[s] + txl.cast(row - ri.qv[s], "int64") + txl.int64(1)
        c = txl.Select(c < txl.int64(0), txl.int64(0), c)
        seg_len = txl.cast(ri.kv[s + 1] - ri.kv[s], "int64")
        c = txl.Select(c > seg_len, seg_len, c)
        cc = txl.local_scalar("int32", init=txl.cast(c, "int32"))
        txl.assign(base, txl.Select(inseg, ri.kv[s], base))
        txl.assign(count, txl.Select(inseg, cc, count))
    return base, count

def _make_d1h(N, B, S, CL):

    R = 2
    NCOL = R * H
    NG = NQ // R
    G = NG * CL
    NWM = 4 * R
    THREADS = 32 * (NWM + R)
    KT = 128
    MK = CL * KT
    assert MK + 1 == N
    NW4 = CL * 4 + 1
    NC = (NW4 + 31) // 32
    NPADI = (B + MK - 1) // MK
    B_TMA, B_TQ, B_T = 0, 2, 3
    Q_BYTES = NCOL * 128 * 2
    TR = 8
    T_BYTES = TR * 128 * 2

    def kern(q, k, w, cu_q, cu_k, offsets, ids, scores):
        qmap = txl.stack_alloca("tensormap", 1)
        kmap = txl.stack_alloca("tensormap", 1)
        tmap = txl.stack_alloca("tensormap", 1)
        txl.cu_tensor_map_encode_tiled(kmap, "bfloat16", 3, k.data, 64, N, 2, 256, 128, 64, KT, 1, 1, 1, 1, 0, 3, 2, 0)
        txl.cu_tensor_map_encode_tiled(tmap, "bfloat16", 3, k.data, 64, N, 2, 256, 128, 64, TR, 2, 1, 1, 1, 0, 3, 2, 0)
        txl.cu_tensor_map_encode_tiled(qmap, "bfloat16", 3, q.data, 64, NQ * H, 2, 256, 128, 64, NCOL, 2, 1, 1, 1, 0, 3, 2, 0)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=G, block=THREADS, cluster=CL),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=_BACKEND,
        )
        cta = txl.cta_id()
        rank = cta % CL
        grp = cta // CL
        tid = txl.thread_id()
        warp = txl.warp_id()
        lane = txl.lane_id()
        g = txl.shift_right(lane, txl.int32(2))
        t = txl.bitwise_and(lane, txl.int32(3))
        sw = txl.bitwise_and(lane, txl.int32(7))
        smem = txl.smem_pool()
        ks = smem.alloc((KT * 128,), "bfloat16", align=1024)
        qs = smem.alloc((NCOL * 128,), "bfloat16", align=1024)
        kt = smem.alloc((TR * 128,), "bfloat16", align=1024)
        bars = smem.alloc((4,), "uint64", align=8)
        dw = smem.alloc((R * NW4 * 2,), "uint32", align=16)
        dbar = smem.alloc((R,), "uint64", align=8)
        is_tail = rank == CL - 1
        mainw = warp < NWM
        quad = warp % 4
        rl = txl.Select(mainw, warp // 4, warp - NWM)
        row = grp * R + rl

        with txl.if_(tid == 32), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([B_TQ]), txl.uint32(1))
            for j in range(R):
                txl.ptx.mbarrier.init.shared.b64(dbar.ptr_to([j]), txl.uint32(1))
            for b in (B_TMA, B_TMA + 1):
                txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([b]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([B_TQ]), txl.uint32(Q_BYTES))

            txl.ptx[_TMA_3D](qs.ptr_to([0]), txl.address_of(qmap), txl.int32(0),
                             txl.cast(grp * NCOL, "int32"), txl.int32(0), bars.ptr_to([B_TQ]))
            for d in range(2):
                txl.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([B_TMA + d]), txl.uint32(KT * 128))
                txl.ptx[_TMA_3D](ks.ptr_to([d * KT * 64]), txl.address_of(kmap), txl.int32(0),
                                 txl.cast(rank * KT, "int32"), txl.int32(d), bars.ptr_to([B_TMA + d]))
        with txl.if_(_all(tid == NWM * 32, is_tail)), txl.then_():
            txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([B_T]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(bars.ptr_to([B_T]), txl.uint32(T_BYTES))
            txl.ptx[_TMA_3D](kt.ptr_to([0]), txl.address_of(tmap), txl.int32(0),
                             txl.int32(N - TR), txl.int32(0), bars.ptr_to([B_T]))
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.cuda.cta_sync()

        txl.ptx.barrier.cluster.arrive.relaxed()

        with txl.if_(_any(mainw, is_tail)), txl.then_():

            wv = [txl.local_scalar("float32") for _ in range(8)]
            for nt in range(4):
                txl.ptx.ld.global_.v2.f32(wv[2 * nt], wv[2 * nt + 1], w.ptr_to([row, 8 * nt + 2 * t]))
            ri = _RowInfo(S)
            ri.load(cu_q, cu_k, offsets)
            res = txl.local_scalar("float32")
            kloc = txl.local_scalar("int32")
            base = txl.local_scalar("int32")
            count = txl.local_scalar("int32")

            def meta():

                b_, c_ = _row_base_count_sel(ri, row)
                txl.assign(base, b_)
                txl.assign(count, c_)
            bf = [[txl.local_scalar("uint32") for _ in range(2)] for _ in range(4)]

            def load_b(d, s4):
                for np_ in range(2):

                    br = rl * 32 + 16 * np_ + 8 * txl.shift_right(lane, txl.int32(4)) + sw
                    bc = 2 * s4 + txl.bitwise_and(txl.shift_right(lane, txl.int32(3)), txl.int32(1))
                    _LDM4(bf[2 * np_][0], bf[2 * np_][1], bf[2 * np_ + 1][0], bf[2 * np_ + 1][1],
                          qs.ptr_to([d * NCOL * 64 + br * 64 + txl.bitwise_xor(bc, sw) * 8]))

            def partial(accs, r):

                p = txl.local_scalar("float32", init=txl.float32(0))
                for nt in range(4):
                    for e in range(2):
                        a2 = txl.local_scalar("float32")
                        txl.ptx.max.f32(a2, accs[nt][2 * r + e], txl.float32(0))
                        txl.ptx.fma.rn.f32(p, wv[2 * nt + e], a2, p)
                return p

            txl.cuda.mbarrier_wait(bars.ptr_to([B_TQ]), 0)
            with txl.if_(mainw):
                with txl.then_():

                    acc = [[[txl.local_scalar("float32", init=txl.float32(0)) for _ in range(4)] for _ in range(4)]
                           for _ in range(2)]
                    af = [[txl.local_scalar("uint32") for _ in range(4)] for _ in range(2)]
                    for d in range(2):
                        txl.cuda.mbarrier_wait(bars.ptr_to([B_TMA + d]), 0)
                        for s4 in range(4):
                            for j in range(2):

                                ar = (2 * quad + j) * 16 + txl.bitwise_and(lane, txl.int32(15))
                                ac = 2 * s4 + txl.shift_right(lane, txl.int32(4))
                                _LDM4(*af[j], ks.ptr_to([d * KT * 64 + ar * 64 + txl.bitwise_xor(ac, sw) * 8]))
                            load_b(d, s4)
                            for j in range(2):
                                for nt in range(4):
                                    _HMMA(*acc[j][nt], *af[j], *bf[nt], *acc[j][nt])
                        if d == 0:
                            meta()
                    pp = [[partial(acc[j], r) for r in range(2)] for j in range(2)]

                    odd = txl.bitwise_and(t, txl.int32(1)) != txl.int32(0)
                    hi = t >= txl.int32(2)
                    s_ = []
                    for j in range(2):
                        snd = txl.local_scalar("float32", init=txl.Select(odd, pp[j][0], pp[j][1]))
                        kp = txl.local_scalar("float32", init=txl.Select(odd, pp[j][1], pp[j][0]))
                        sj = txl.local_scalar("float32")
                        txl.ptx.add.rn.f32(sj, kp, _f32(_shfl_bfly(_u32(snd), 1)))
                        s_.append(sj)
                    snd2 = txl.local_scalar("float32", init=txl.Select(hi, s_[0], s_[1]))
                    kp2 = txl.local_scalar("float32", init=txl.Select(hi, s_[1], s_[0]))
                    txl.ptx.add.rn.f32(res, kp2, _f32(_shfl_bfly(_u32(snd2), 2)))
                    txl.assign(kloc, rank * KT + quad * 32 + 8 * t + g)
                with txl.else_():

                    tacc = [[txl.local_scalar("float32", init=txl.float32(0)) for _ in range(4)] for _ in range(2)]
                    ta = [[txl.local_scalar("uint32") for _ in range(4)] for _ in range(2)]
                    tb = [txl.local_scalar("uint32") for _ in range(4)]
                    txl.cuda.mbarrier_wait(bars.ptr_to([B_T]), 0)
                    for d in range(2):
                        for s4 in range(4):
                            for mt in range(2):

                                ar = rl * 32 + 16 * mt + txl.bitwise_and(lane, txl.int32(15))
                                ac = 2 * s4 + txl.shift_right(lane, txl.int32(4))
                                _LDM4(*ta[mt], qs.ptr_to([d * NCOL * 64 + ar * 64 + txl.bitwise_xor(ac, sw) * 8]))

                            bc = 2 * s4 + txl.bitwise_and(txl.shift_right(lane, txl.int32(3)), txl.int32(1))
                            _LDM4(*tb, kt.ptr_to([d * TR * 64 + sw * 64 + txl.bitwise_xor(bc, sw) * 8]))
                            for mt in range(2):
                                _HMMA(*tacc[mt], *ta[mt], tb[0], tb[1], *tacc[mt])
                    meta()

                    srcs = [tacc[0][1], tacc[0][3], tacc[1][1], tacc[1][3]]
                    tv = [[None, None, None, None] for _ in range(4)]
                    for nt in range(4):
                        for e in range(2):
                            v = txl.local_scalar("float32")
                            txl.assign(v, _f32(_shfl_idx(_u32(srcs[nt]), 4 * (2 * t + e) + 3)))
                            tv[nt][2 + e] = v
                    pt = partial(tv, 1)
                    p2 = txl.local_scalar("float32")
                    txl.ptx.add.rn.f32(p2, pt, _f32(_shfl_bfly(_u32(pt), 1)))
                    txl.ptx.add.rn.f32(res, p2, _f32(_shfl_bfly(_u32(p2), 2)))
                    txl.assign(kloc, txl.Select(lane == 31, txl.int32(N - 1), txl.int32(-1)))

            x = kloc - base
            vis = _all(kloc >= 0, x >= 0, x < count)
            with txl.if_(count <= B), txl.then_():
                with txl.if_(vis), txl.then_():
                    txl.ptx.st.global_.s32(ids.ptr_to([row, x]), x)
                    txl.ptx.st.global_.f32(scores.ptr_to([row, x]), res)
                with txl.if_(mainw), txl.then_():
                    for i in range(NPADI):
                        p_ = kloc + i * MK
                        with txl.if_(_all(p_ >= count, p_ < B)), txl.then_():
                            txl.ptx.st.global_.s32(ids.ptr_to([row, p_]), txl.int32(-1))
                            txl.ptx.st.global_.b32(scores.ptr_to([row, p_]), txl.uint32(NEG_INF_BITS))
            with txl.if_(count == B + 1), txl.then_():
                inf = _f32(txl.uint32(POS_INF_BITS))
                mv = txl.Select(vis, res, inf)
                fm = _redux_f32("min", mv)
                xm = _redux("min", txl.Select(_all(vis, res == fm), txl.cast(x, "uint32"), txl.uint32(0xFFFF)))
                with txl.if_(_all(mainw, quad == 0, lane == 0)), txl.then_():
                    txl.ptx.mbarrier.arrive.expect_tx.shared.b64(dbar.ptr_to([rl]), txl.uint32(NW4 * 8))
                txl.ptx.barrier.cluster.wait()
                with txl.if_(lane < CL), txl.then_():
                    pa = txl.local_scalar("uint32")
                    pb = txl.local_scalar("uint32")
                    widx = txl.Select(mainw, rank * 4 + quad, txl.int32(NW4 - 1))
                    txl.ptx.mapa.shared__cluster.u32(
                        pa, txl.cuda.cvta_generic_to_shared(dw.ptr_to([(rl * NW4 + widx) * 2])), txl.cast(lane, "uint32"))
                    txl.ptx.mapa.shared__cluster.u32(
                        pb, txl.cuda.cvta_generic_to_shared(dbar.ptr_to([rl])), txl.cast(lane, "uint32"))
                    txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v2.b32(pa, xm, _u32(fm), pb)

                txl.cuda.mbarrier_wait(dbar.ptr_to([rl]), 0)
                lmin = txl.local_scalar("float32", init=inf)
                los = []
                his = []
                for c in range(NC):
                    lo_ = txl.local_scalar("uint32")
                    hi_ = txl.local_scalar("uint32")

                    txl.ptx["ld.shared.v2.b32"](lo_, hi_, dw.ptr_to([(rl * NW4 + txl.min(lane + 32 * c, txl.int32(NW4 - 1))) * 2]))
                    los.append(lo_)
                    his.append(hi_)
                    txl.assign(lmin, txl.min(lmin, _f32(hi_)))
                gf = _redux_f32("min", lmin)
                lx = txl.local_scalar("uint32", init=txl.uint32(0xFFFF))
                for c in range(NC):
                    txl.assign(lx, txl.min(lx, txl.Select(_f32(his[c]) == gf, los[c], txl.uint32(0xFFFF))))
                d = txl.cast(_redux("min", lx), "int32")
                with txl.if_(_all(vis, x != d)), txl.then_():
                    slot = x - _i(x > d)
                    txl.ptx.st.global_.s32(ids.ptr_to([row, slot]), x)
                    txl.ptx.st.global_.f32(scores.ptr_to([row, slot]), res)

    kern.__annotations__ = {
        "q": txl.Tensor((NQ, H, D), "bfloat16"),
        "k": txl.Tensor((N, D), "bfloat16"),
        "w": txl.Tensor((NQ, H), "float32"),
        "cu_q": txl.Tensor((S + 1,), "int32"),
        "cu_k": txl.Tensor((S + 1,), "int32"),
        "offsets": txl.Tensor((S,), "int64"),
        "ids": txl.Tensor((NQ, B), "int32"),
        "scores": txl.Tensor((NQ, B), "float32"),
    }
    return txl.kernel()(kern)

def _rows_per_cta(N, B):

    NT = (N + 127) // 128
    if N <= B + 1 and NT <= 16:
        return 2
    if N <= B + 1 and NT <= 24:
        return 4
    if N <= B + 1 and NT * 8 <= 200:
        return 2
    return 4 if NT * 4 <= 200 else 8

def _get(N, B, S):
    key = (N, B, S)
    if key not in _CACHE:
        if N <= 128:
            kk = _make_local_tma(N, B, S)
            _CACHE[key] = ("local", compile_kernel(kk.func, backend_config=_BACKEND), 0)
        elif _d1_layout(N, B) is not None:
            tpc, cl = _d1_layout(N, B)

            kk = _make_d1h(N, B, S, cl) if tpc == 1 else _make_d1(N, B, S, tpc, cl)
            _CACHE[key] = ("local", compile_kernel(kk.func, backend_config=_BACKEND), 0)
        else:
            kk, G = _make_global(N, B, S, _rows_per_cta(N, B))
            _CACHE[key] = ("global", compile_kernel(kk.func, backend_config=_BACKEND), G)
    return _CACHE[key]

def setup(data, budget):
    q, k, w = data["q"], data["k"], data["w"]
    cu_q, cu_k, offsets = data["cu_q"], data["cu_k"], data["offsets"]
    ids, scores = data["ids"], data["scores"]
    N = k.shape[0]
    B = int(budget)
    S = offsets.shape[0]
    assert q.shape == (NQ, H, D) and w.shape == (NQ, H) and ids.shape == (NQ, B)
    path, ex, G = _get(N, B, S)
    if path == "local":

        def call():
            ex(q, k, w, cu_q, cu_k, offsets, ids, scores)

        return call

    assert G <= torch.cuda.get_device_properties(q.device).multi_processor_count
    NT = (N + 127) // 128
    scratch = torch.full((2 * NQ, NT * 128), -(2**31), dtype=torch.int32, device=q.device)

    tb = NQ * NT * 4 * 8
    reps = []
    for buf in _domain_bytes(tb, q.device):
        tm_ = buf[:tb].view(torch.int64).view(NQ, NT * 4)
        tm_.fill_(-1)
        reps.append(tm_)
    tmin, tmin1 = reps
    counter = torch.zeros((G,), dtype=torch.int32, device=q.device)

    def call():
        ex(q, k, w, cu_q, cu_k, offsets, ids, scores, scratch, tmin, tmin1, counter)

    return call


CONFIGS = [{"label": "full_suite"}]


def run_test(*, compare_baseline=False, **kwargs):
    """Run all correctness gates. Set compare_baseline=True to also time the baseline."""
    from tirx_kernels.dsa_indexer._dsa_indexer import benchmark
    from tirx_kernels.dsa_indexer import rubin_dsa_indexer as candidate

    rows = benchmark.run_suite(
        compare_baseline=compare_baseline,
        candidate_fn=benchmark.tirx_run,
        candidate_prepare_fn=lambda *args: benchmark.tirx_prepare(candidate, *args),
    )
    if not rows or not all(row["passed"] for row in rows):
        raise AssertionError("Workload correctness check failed")
    return rows
