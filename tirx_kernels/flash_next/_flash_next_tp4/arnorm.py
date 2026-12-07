# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

BF16 = torch.bfloat16
SENT16 = -32768
SENT16_C = tl.constexpr(-32768)
MAXIT = 1 << 25
import os as _os

EARLY = int(_os.environ.get("EXACT_V29_EARLY", "2"))

POLL_FLAT = _os.environ.get("EXACT_V61_POLL_FLAT", "0") == "1"

@triton.jit
def _fadd(a, b):
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True,
                                     pack=1)

@triton.jit
def _fmul(a, b):
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True,
                                     pack=1)

@triton.jit
def _fdiv(a, b):
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True,
                                     pack=1)

@triton.jit
def _is_sent(v):
    return v.to(tl.int16, bitcast=True) == SENT16_C

@triton.jit
def _l2_prefetch_t0(ptr, nbytes):

    return tl.inline_asm_elementwise(
        "{\n\t.reg .pred p;\n\t.reg .u32 t;\n\tmov.u32 t, %tid.x;\n\tsetp.eq.u32 p, t, 0;\n\t"
        "@p cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;\n\t}",
        "=r,l,r",
        [ptr, nbytes],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )

@triton.jit
def _ffma(a, b, c):
    return tl.inline_asm_elementwise("fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [a, b, c], dtype=tl.float32,
                                     is_pure=True, pack=1)

@triton.jit
def _ld_k(perm_ptr, expw_ptr, base, k: tl.constexpr, TOPK: tl.constexpr):
    if k < TOPK:
        idx = tl.load(perm_ptr + base + k)
        s = tl.load(expw_ptr + base + k).to(tl.float32)
    else:
        idx = tl.full([], -1, tl.int32)
        s = tl.full([], 0.0, tl.float32)
    return idx, s

@triton.jit
def _pick(k: tl.constexpr, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15):
    if k == 0:
        r = x0
    elif k == 1:
        r = x1
    elif k == 2:
        r = x2
    elif k == 3:
        r = x3
    elif k == 4:
        r = x4
    elif k == 5:
        r = x5
    elif k == 6:
        r = x6
    elif k == 7:
        r = x7
    elif k == 8:
        r = x8
    elif k == 9:
        r = x9
    elif k == 10:
        r = x10
    elif k == 11:
        r = x11
    elif k == 12:
        r = x12
    elif k == 13:
        r = x13
    elif k == 14:
        r = x14
    else:
        r = x15
    return r

@triton.jit
def _acc_k(a, fc2_ptr, stride_fc2, c, mc, idx, s, k: tl.constexpr, TOPK: tl.constexpr, FMA: tl.constexpr,
           BLOCK_C: tl.constexpr):
    if k < TOPK:
        ok = idx != -1
        v = tl.load(fc2_ptr + idx.to(tl.int64) * stride_fc2 + c, mask=mc & ok, other=0.0).to(tl.float32)
        sb = tl.broadcast_to(s, [BLOCK_C])
        if FMA:
            na = _ffma(sb, v, a)
        else:
            na = _fadd(a, _fmul(sb, v))
        a = tl.where(ok, na, a)
    return a

def fin_ksplit(topk):
    ks = 1
    while ks * 4 < topk:
        ks *= 2
    return ks

def fin_supported(T, H, topk, fc2, expw, perm):

    return (4 < topk <= 16 and -(-H // 256) * T < 1184 and H % 8 == 0 and fc2.dim() == 2 and fc2.stride(1) == 1
            and fc2.shape[1] >= H and fc2.stride(0) % 8 == 0 and perm.dtype == torch.int32
            and perm.numel() == T * topk and expw.numel() == T * topk and expw.is_contiguous()
            and perm.is_contiguous())

@triton.jit(do_not_specialize=["clr_rows", "rank"])
def _ar_combine_norm_kernel(
    part_ptr, glog_ptr, y_ptr,
    p0, p1, p2, p3,
    loc_ptr,
    slot, clr_slot, clr_rows, cap, rank,
    res_ptr, inj_ptr, w_ptr, out_ptr, yn_ptr,
    stride_res, stride_inj, stride_out, stride_y,
    fc2_ptr, perm_ptr, expw_ptr, stride_fc2,
    HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr, EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, MOE: tl.constexpr, MAXIT_C: tl.constexpr,
    NORM: tl.constexpr,
    PUSHED: tl.constexpr = False,
    EARLY: tl.constexpr = 0,

    FIN: tl.constexpr = False,
    TOPK: tl.constexpr = 10, KSPLIT: tl.constexpr = 4,
    pf_ptr=None, pf_chunk=0, pf_total=0,
    PF: tl.constexpr = False,
    FLAT: tl.constexpr = False,
):
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)
    SL: tl.constexpr = HC_DIM // HC
    SLP: tl.constexpr = triton.next_power_of_2(SL)

    pid = tl.program_id(0)
    if PF:
        lo = pid.to(tl.int64) * pf_chunk
        nb = (tl.minimum(pf_total - lo, pf_chunk) * 2).to(tl.int32)
        if nb > 0:
            _l2_prefetch_t0(pf_ptr + lo + tl.zeros([1], tl.int64), nb + tl.zeros([1], tl.int32))
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    w_offs = offs_inner if W_SHARED else offs
    if NORM:
        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)

    if FIN:
        fbase = row * TOPK
        i0, s0 = _ld_k(perm_ptr, expw_ptr, fbase, 0, TOPK)
        i1, s1 = _ld_k(perm_ptr, expw_ptr, fbase, 1, TOPK)
        i2, s2 = _ld_k(perm_ptr, expw_ptr, fbase, 2, TOPK)
        i3, s3 = _ld_k(perm_ptr, expw_ptr, fbase, 3, TOPK)
        i4, s4 = _ld_k(perm_ptr, expw_ptr, fbase, 4, TOPK)
        i5, s5 = _ld_k(perm_ptr, expw_ptr, fbase, 5, TOPK)
        i6, s6 = _ld_k(perm_ptr, expw_ptr, fbase, 6, TOPK)
        i7, s7 = _ld_k(perm_ptr, expw_ptr, fbase, 7, TOPK)
        i8, s8 = _ld_k(perm_ptr, expw_ptr, fbase, 8, TOPK)
        i9, s9 = _ld_k(perm_ptr, expw_ptr, fbase, 9, TOPK)
        i10, s10 = _ld_k(perm_ptr, expw_ptr, fbase, 10, TOPK)
        i11, s11 = _ld_k(perm_ptr, expw_ptr, fbase, 11, TOPK)
        i12, s12 = _ld_k(perm_ptr, expw_ptr, fbase, 12, TOPK)
        i13, s13 = _ld_k(perm_ptr, expw_ptr, fbase, 13, TOPK)
        i14, s14 = _ld_k(perm_ptr, expw_ptr, fbase, 14, TOPK)
        i15, s15 = _ld_k(perm_ptr, expw_ptr, fbase, 15, TOPK)
    if EARLY == 0:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    elif EARLY == 1:
        tl.extra.cuda.gdc_launch_dependents()

    j = tl.arange(0, SLP)
    mj = j < SL
    col = stream * SL + j
    if PUSHED:
        pass
    elif MOE:
        g = tl.load(glog_ptr + row).to(tl.float32)
        ex = libdevice.exp(-g)
        sg = _fdiv(1.0, _fadd(1.0, ex))
        sig = sg.to(tl.bfloat16).to(tl.float32)
        so = tl.load(part_ptr + row * HC_DIM + col, mask=mj, other=0.0).to(tl.float32)
        if FIN:
            facc = tl.zeros([SLP], tl.float32)
            for gi in tl.static_range(KSPLIT):
                fa = tl.zeros([SLP], tl.float32)
                for jj in tl.static_range(4):
                    kk = gi + jj * KSPLIT
                    ik = _pick(kk, i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12, i13, i14, i15)
                    sk = _pick(kk, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15)
                    fa = _acc_k(fa, fc2_ptr, stride_fc2, col, mj, ik, sk, kk, TOPK, True, SLP)
                if gi == 0:
                    facc = fa
                else:
                    facc = _fadd(facc, fa)
            yv = facc.to(tl.bfloat16).to(tl.float32)
        else:
            yv = tl.load(y_ptr + row * HC_DIM + col, mask=mj, other=0.0).to(tl.float32)
        m = _fmul(sig, so).to(tl.bfloat16).to(tl.float32)
        v = _fadd(m, yv).to(tl.bfloat16).to(tl.float32)
    else:
        v = tl.load(part_ptr + row * HC_DIM + col, mask=mj, other=0.0).to(tl.float32)
    if not PUSHED:
        v = _fadd(v, 0.0).to(tl.bfloat16)
        dst = slot + rank * cap + row * HC_DIM + col
        tl.store(p0.to(tl.pointer_type(tl.bfloat16)) + dst, v, mask=mj)
        tl.store(p1.to(tl.pointer_type(tl.bfloat16)) + dst, v, mask=mj)
        tl.store(p2.to(tl.pointer_type(tl.bfloat16)) + dst, v, mask=mj)
        tl.store(p3.to(tl.pointer_type(tl.bfloat16)) + dst, v, mask=mj)

    if row < clr_rows:
        sent = tl.full([SLP], SENT16_C, tl.int16)
        cb = (loc_ptr + clr_slot + row * HC_DIM + col).to(tl.pointer_type(tl.int16))
        tl.store(cb, sent, mask=mj)
        tl.store(cb + cap, sent, mask=mj)
        tl.store(cb + 2 * cap, sent, mask=mj)
        tl.store(cb + 3 * cap, sent, mask=mj)

    if NORM:
        res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
        if inj_ptr is not None:
            inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)

    src = loc_ptr + slot + row * HC_DIM + offs_inner
    s0 = tl.load(src, mask_inner, other=0.0, volatile=True)
    s1 = tl.load(src + cap, mask_inner, other=0.0, volatile=True)
    s2 = tl.load(src + 2 * cap, mask_inner, other=0.0, volatile=True)
    s3 = tl.load(src + 3 * cap, mask_inner, other=0.0, volatile=True)
    miss = _is_sent(s0) | _is_sent(s1) | _is_sent(s2) | _is_sent(s3)
    if FLAT:
        nmiss = tl.max(miss.to(tl.int32))
    else:
        nmiss = tl.sum(tl.sum(miss.to(tl.int32), axis=1), axis=0)
    it = 0
    while (nmiss > 0) & (it < MAXIT_C):
        s0 = tl.load(src, mask_inner, other=0.0, volatile=True)
        s1 = tl.load(src + cap, mask_inner, other=0.0, volatile=True)
        s2 = tl.load(src + 2 * cap, mask_inner, other=0.0, volatile=True)
        s3 = tl.load(src + 3 * cap, mask_inner, other=0.0, volatile=True)
        miss = _is_sent(s0) | _is_sent(s1) | _is_sent(s2) | _is_sent(s3)
        if FLAT:
            nmiss = tl.max(miss.to(tl.int32))
        else:
            nmiss = tl.sum(tl.sum(miss.to(tl.int32), axis=1), axis=0)
        it += 1
    acc = _fadd(_fadd(_fadd(s0.to(tl.float32), s1.to(tl.float32)), s2.to(tl.float32)), s3.to(tl.float32))
    block = acc.to(tl.bfloat16)
    if EARLY != 0:
        tl.extra.cuda.gdc_wait()
        if EARLY == 2:
            tl.extra.cuda.gdc_launch_dependents()

    if NORM:

        if inj_ptr is not None:
            inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
            block = block.to(tl.float32) * tl.sum(tl.where(offs_hc == stream, inj, 0.0))
        out = (res.to(tl.float32) + block.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

        out = out.to(tl.float32)
        sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
        rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

        y = out * rrms
        y += y * w.to(tl.float32)
        tl.store(yn_ptr + row * stride_y + offs, y, mask_inner)

    else:
        mine = mask_inner & (offs_inner >= stream * SL) & (offs_inner < stream * SL + SL)
        tl.store(out_ptr + row * stride_out + offs_inner, block, mask=mine)

class ArNorm:

    NBUF = 3

    def __init__(self, rank, world, group, device, hidden, max_t):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        g = group if group is not None else dist.group.WORLD
        assert world == 4
        self.rank, self.world, self.hidden, self.max_t = rank, world, hidden, max_t
        self.cap = max_t * hidden
        self.buf = symm_mem.empty(self.NBUF * world * self.cap, dtype=BF16, device=device)
        self.buf.view(torch.int16).fill_(SENT16)
        hdl = symm_mem.rendezvous(self.buf, g.group_name)
        self.ptrs = [int(p) for p in hdl.buffer_ptrs]
        assert len(self.ptrs) == world and self.ptrs[rank] == self.buf.data_ptr()
        self.calls = 0
        self.prev_b = self.prev_rows = 0
        torch.cuda.synchronize(device)
        dist.barrier(group=g)

    def ok(self, T, hc, dim, res, w):
        return (0 < T <= self.max_t and dim == self.hidden and res.stride(1) == 1 and w.is_contiguous()
                and w.numel() in (dim, hc * dim) and dim % hc == 0)

    def _clear(self, b, rows):
        self.buf.view(torch.int16).view(self.NBUF, self.world, self.cap)[b, :, : rows * self.hidden].fill_(SENT16)

    def _next(self, T):

        b = self.calls % self.NBUF
        prev = (b + self.NBUF - 1) % self.NBUF
        clr_rows = self.prev_rows if self.calls else 0
        if clr_rows > T:
            self._clear(prev, clr_rows)
            clr_rows = 0
        self.calls += 1
        self.prev_b, self.prev_rows = b, T
        n = self.world * self.cap
        return b * n, prev * n, clr_rows

    def end_step(self):

        if self.calls:
            self._clear(self.prev_b, self.prev_rows)
        self.calls = self.prev_b = self.prev_rows = 0

    def run(self, res, inj, w, eps, hc, part, glog=None, y=None, pushed=None, fin=None, pf=None):

        N, DIM = res.shape
        hc_dim = DIM // hc
        moe = glog is not None
        out = res.new_empty(res.shape)
        yn = res.new_empty(res.shape)
        slot, clr_slot, clr_rows = pushed if pushed is not None else self._next(N)
        if pushed is not None:
            part = res
        early = EARLY if pushed is not None else 0
        _ar_combine_norm_kernel[(N * hc,)](
            part, glog if moe else part, y if (moe and y is not None) else part,
            self.ptrs[0], self.ptrs[1], self.ptrs[2], self.ptrs[3],
            self.buf, slot, clr_slot, clr_rows, self.cap, self.rank,
            res, inj, w, out, yn,
            res.stride(0), inj.stride(0) if inj is not None else 0, out.stride(0), yn.stride(0),
            *_fin_args(fin, part),
            HC_DIM=hc_dim, HC=hc, W_SHARED=w.numel() == hc_dim, EPS=eps, BLOCK_SIZE=512, MOE=moe,
            MAXIT_C=MAXIT, NORM=True, PUSHED=pushed is not None, EARLY=early, **_fin_kw(fin), launch_pdl=True,
            num_warps=4, FLAT=POLL_FLAT, **_pf_kw(pf, N * hc, part))
        return out, yn

    def run_plain(self, part, glog=None, y=None, hc=4, pushed=None, T=None, fin=None):

        T = part.shape[0] if pushed is None else T
        moe = glog is not None
        out = torch.empty(T, self.hidden, dtype=BF16, device=self.buf.device)
        slot, clr_slot, clr_rows = pushed if pushed is not None else self._next(T)
        if pushed is not None:
            part = out
        _ar_combine_norm_kernel[(T * hc,)](
            part, glog if moe else part, y if (moe and y is not None) else part,
            self.ptrs[0], self.ptrs[1], self.ptrs[2], self.ptrs[3],
            self.buf, slot, clr_slot, clr_rows, self.cap, self.rank,
            out, None, out, out, out,
            0, 0, out.stride(0), 0,
            *_fin_args(fin, part),
            HC_DIM=self.hidden, HC=hc, W_SHARED=True, EPS=0.0, BLOCK_SIZE=512, MOE=moe,
            MAXIT_C=MAXIT, NORM=False, PUSHED=pushed is not None, **_fin_kw(fin), launch_pdl=True, num_warps=4,
            FLAT=POLL_FLAT)
        return out

def _fin_args(fin, dummy):

    if fin is None:
        return dummy, dummy, dummy, 0
    fc2, expw, perm, _ = fin
    return fc2, perm, expw, fc2.stride(0)

def _fin_kw(fin):
    if fin is None:
        return dict(FIN=False)
    return dict(FIN=True, TOPK=fin[3], KSPLIT=fin_ksplit(fin[3]))

def pf_ok(pf):
    return (pf is not None and pf.is_cuda and pf.dtype == BF16 and pf.is_contiguous() and pf.data_ptr() % 16 == 0
            and pf.numel() % 8 == 0 and pf.numel() > 0)

def _pf_kw(pf, grid, dummy):

    if not pf_ok(pf):
        return dict(pf_ptr=dummy, pf_chunk=0, pf_total=0, PF=False)
    total = pf.numel()
    chunk = -(-total // grid)
    chunk = -(-chunk // 8) * 8
    return dict(pf_ptr=pf, pf_chunk=chunk, pf_total=total, PF=True)
