# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import torch
import triton
import triton.language as tl

BF16 = torch.bfloat16

@triton.jit
def _l2_prefetch(ptrs, nbytes):

    return tl.inline_asm_elementwise(
        "cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;",
        "=r,l,r",
        [ptrs, nbytes],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )

@triton.jit
def _gemv_seqk_kernel(w_ptr, x_ptr, o_ptr, N, T, stride_x, stride_o,
                      K: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
                      STAGES: tl.constexpr, PREFETCH: tl.constexpr, launch_pdl: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BM + tl.arange(0, BM)
    rt = tl.arange(0, BT)
    rk = tl.arange(0, BK)
    mask_n = rn < N
    if PREFETCH:
        _l2_prefetch(w_ptr + tl.where(mask_n, rn, 0).to(tl.int64) * K, tl.full([BM], K * 2, tl.int32))
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    acc = tl.zeros((BM, BT), dtype=tl.float32)
    w_rows = w_ptr + rn.to(tl.int64)[:, None] * K
    x_cols = x_ptr + rt.to(tl.int64)[None, :] * stride_x
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        wt = tl.load(w_rows + (k0 + rk)[None, :], mask=mask_n[:, None], other=0.0)
        xt = tl.load(x_cols + (k0 + rk)[:, None], mask=rt[None, :] < T, other=0.0)
        acc = tl.dot(wt, xt, acc)
    tl.store(o_ptr + rt.to(tl.int64)[None, :] * stride_o + rn[:, None], acc.to(tl.bfloat16),
             mask=mask_n[:, None] & (rt[None, :] < T))

_CFG = {}
LAUNCH_PDL = True
PREFETCH = False

def _matrix_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (x.dim() == 2 and w.dim() == 2 and x.dtype == BF16 and w.dtype == BF16 and x.shape[0] <= 16
            and x.shape[1] == w.shape[1] and x.stride(1) == 1 and w.is_contiguous() and w.shape[1] % 64 == 0
            and x.is_cuda)

def supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    # The specialized sequential- and split-K projections reproduce the BF16
    # accumulation order of cuBLAS 13.1.1 for the selected shapes.
    from .runtime import cublas131

    return _matrix_supported(x, w) and cublas131.version(x.device) == 130101


def gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    T, K = x.shape
    N = w.shape[0]
    bk = 128 if K % 128 == 0 else 64
    stages = 6 if K >= 2048 else 4
    bm = 64 if K <= 512 else 16
    out = torch.empty(T, N, dtype=BF16, device=x.device)
    _gemv_seqk_kernel[(triton.cdiv(N, bm),)](w, x, out, N, T, x.stride(0), out.stride(0), K=K, BM=bm, BT=16, BK=bk,
                                             STAGES=stages, PREFETCH=PREFETCH, launch_pdl=LAUNCH_PDL, num_warps=2)
    return out

@triton.jit(do_not_specialize=["rank"])
def _gemv_push_kernel(w_ptr, x_ptr, p0, p1, p2, p3, slot, cap, rank, N, T, stride_x,
                      K: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
                      STAGES: tl.constexpr, PREFETCH: tl.constexpr, launch_pdl: tl.constexpr):

    pid = tl.program_id(0)
    rn = pid * BM + tl.arange(0, BM)
    rt = tl.arange(0, BT)
    rk = tl.arange(0, BK)
    mask_n = rn < N
    if PREFETCH:
        _l2_prefetch(w_ptr + tl.where(mask_n, rn, 0).to(tl.int64) * K, tl.full([BM], K * 2, tl.int32))
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    acc = tl.zeros((BM, BT), dtype=tl.float32)
    w_rows = w_ptr + rn.to(tl.int64)[:, None] * K
    x_cols = x_ptr + rt.to(tl.int64)[None, :] * stride_x
    for k0 in tl.range(0, K, BK, num_stages=STAGES):
        wt = tl.load(w_rows + (k0 + rk)[None, :], mask=mask_n[:, None], other=0.0)
        xt = tl.load(x_cols + (k0 + rk)[:, None], mask=rt[None, :] < T, other=0.0)
        acc = tl.dot(wt, xt, acc)
    v = _fadd_rn(acc.to(tl.bfloat16).to(tl.float32), 0.0).to(tl.bfloat16)
    off = slot + rank * cap + rt.to(tl.int64)[None, :] * N + rn[:, None]
    m = mask_n[:, None] & (rt[None, :] < T)
    tl.store(p0.to(tl.pointer_type(tl.bfloat16)) + off, v, mask=m)
    tl.store(p1.to(tl.pointer_type(tl.bfloat16)) + off, v, mask=m)
    tl.store(p2.to(tl.pointer_type(tl.bfloat16)) + off, v, mask=m)
    tl.store(p3.to(tl.pointer_type(tl.bfloat16)) + off, v, mask=m)

def gemv_push(x: torch.Tensor, w: torch.Tensor, ptrs, slot: int, cap: int, rank: int) -> None:

    T, K = x.shape
    N = w.shape[0]
    bk = 128 if K % 128 == 0 else 64
    stages = 6 if K >= 2048 else 4
    bm = 64 if K <= 512 else 16
    _gemv_push_kernel[(triton.cdiv(N, bm),)](w, x, ptrs[0], ptrs[1], ptrs[2], ptrs[3], slot, cap, rank, N, T,
                                             x.stride(0), K=K, BM=bm, BT=16, BK=bk, STAGES=stages,
                                             PREFETCH=PREFETCH, launch_pdl=LAUNCH_PDL, num_warps=2)

@triton.jit
def _fadd_rn(a, b):
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True,
                                     pack=1)

@triton.jit
def _router_split2_kernel(w_ptr, x_ptr, o_ptr, N, T, stride_x, stride_o,
                          K: tl.constexpr, KH: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
                          STAGES: tl.constexpr, PREFETCH: tl.constexpr, launch_pdl: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BM + tl.arange(0, BM)
    rt = tl.arange(0, BT)
    rk = tl.arange(0, BK)
    mask_n = rn < N
    if PREFETCH:
        _l2_prefetch(w_ptr + tl.where(mask_n, rn, 0).to(tl.int64) * K, tl.full([BM], K * 2, tl.int32))
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    acc0 = tl.zeros((BM, BT), dtype=tl.float32)
    acc1 = tl.zeros((BM, BT), dtype=tl.float32)
    w_rows = w_ptr + rn.to(tl.int64)[:, None] * K
    x_cols = x_ptr + rt.to(tl.int64)[None, :] * stride_x
    tmask = rt[None, :] < T
    for k0 in tl.range(0, KH, BK, num_stages=STAGES):
        w0 = tl.load(w_rows + (k0 + rk)[None, :], mask=mask_n[:, None], other=0.0)
        x0 = tl.load(x_cols + (k0 + rk)[:, None], mask=tmask, other=0.0)
        w1 = tl.load(w_rows + (KH + k0 + rk)[None, :], mask=mask_n[:, None], other=0.0)
        x1 = tl.load(x_cols + (KH + k0 + rk)[:, None], mask=tmask, other=0.0)
        acc0 = tl.dot(w0, x0, acc0)
        acc1 = tl.dot(w1, x1, acc1)
    r = _fadd_rn(_fadd_rn(tl.zeros((BM, BT), dtype=tl.float32), acc0), acc1)
    tl.store(o_ptr + rt.to(tl.int64)[None, :] * stride_o + rn[:, None], r.to(tl.bfloat16),
             mask=mask_n[:, None] & tmask)

@triton.jit
def _gdn_in_kernel(w_ptr, x_ptr, mixed_ptr, z_ptr, ba_ptr, T, stride_x,
                   NC: tl.constexpr, NQ: tl.constexpr, NBA: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
                   BT: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr, PREFETCH: tl.constexpr,
                   launch_pdl: tl.constexpr):

    pid = tl.program_id(0)
    rn = pid * BM + tl.arange(0, BM)
    rt = tl.arange(0, BT)
    rk = tl.arange(0, BK)
    mask_n = rn < NQ + NBA
    if PREFETCH:
        _l2_prefetch(w_ptr + tl.where(mask_n, rn, 0).to(tl.int64) * K, tl.full([BM], K * 2, tl.int32))
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    w_rows = w_ptr + rn.to(tl.int64)[:, None] * K
    x_cols = x_ptr + rt.to(tl.int64)[None, :] * stride_x
    tmask = rt[None, :] < T
    if pid * BM < NQ:
        acc = tl.zeros((BM, BT), dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            wt = tl.load(w_rows + (k0 + rk)[None, :])
            xt = tl.load(x_cols + (k0 + rk)[:, None], mask=tmask, other=0.0)
            acc = tl.dot(wt, xt, acc)
        if pid * BM < NC:
            tl.store(mixed_ptr + rt.to(tl.int64)[None, :] * NC + rn[:, None], acc.to(tl.bfloat16), mask=tmask)
        else:
            tl.store(z_ptr + rt.to(tl.int64)[None, :] * (NQ - NC) + (rn - NC)[:, None], acc.to(tl.bfloat16),
                     mask=tmask)
    else:
        r = tl.zeros((BM, BT), dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            wt = tl.load(w_rows + (k0 + rk)[None, :], mask=mask_n[:, None], other=0.0)
            xt = tl.load(x_cols + (k0 + rk)[:, None], mask=tmask, other=0.0)
            r = _fadd_rn(r, tl.dot(wt, xt))
        tl.store(ba_ptr + rt.to(tl.int64)[None, :] * NBA + (rn - NQ)[:, None], r.to(tl.bfloat16),
                 mask=mask_n[:, None] & tmask)

@triton.jit
def _router_split2_bd_kernel(w_ptr, x_ptr, o_ptr, N, T, stride_x, stride_o,
                             K: tl.constexpr, KH: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
                             STAGES: tl.constexpr, PREFETCH: tl.constexpr, launch_pdl: tl.constexpr):

    pid = tl.program_id(0)
    r2 = tl.arange(0, 2 * BM)
    c2 = tl.arange(0, 2 * BT)
    rk = tl.arange(0, BK)
    rn2 = pid * BM + (r2 % BM)
    mask_r = rn2 < N
    t2 = c2 % BT
    tmask2 = t2 < T
    if PREFETCH:
        rn = pid * BM + tl.arange(0, BM)
        _l2_prefetch(w_ptr + tl.where(rn < N, rn, 0).to(tl.int64) * K, tl.full([BM], K * 2, tl.int32))
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    acc = tl.zeros((2 * BM, 2 * BT), dtype=tl.float32)
    w_rows = w_ptr + rn2.to(tl.int64)[:, None] * K + ((r2 // BM) * KH)[:, None]
    x_cols = x_ptr + t2.to(tl.int64)[None, :] * stride_x + ((c2 // BT) * KH)[None, :]
    for k0 in tl.range(0, KH, BK, num_stages=STAGES):
        wt = tl.load(w_rows + (k0 + rk)[None, :], mask=mask_r[:, None], other=0.0)
        xt = tl.load(x_cols + (k0 + rk)[:, None], mask=tmask2[None, :], other=0.0)
        acc = tl.dot(wt, xt, acc)
    a4 = tl.permute(tl.reshape(acc, (2, BM, 2, BT)), (1, 3, 0, 2))
    ac0, ac1 = tl.split(a4)
    p0, _x01 = tl.split(ac0)
    _x10, p1 = tl.split(ac1)
    r = _fadd_rn(_fadd_rn(tl.zeros((BM, BT), dtype=tl.float32), p0), p1)
    rn = pid * BM + tl.arange(0, BM)
    rt = tl.arange(0, BT)
    tl.store(o_ptr + rt.to(tl.int64)[None, :] * stride_o + rn[:, None], r.to(tl.bfloat16),
             mask=(rn < N)[:, None] & (rt[None, :] < T))

@triton.jit
def _router_split2_b3_kernel(w_ptr, x_ptr, o_ptr, N, T, stride_x, stride_o,
                             K: tl.constexpr, KH: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
                             STAGES: tl.constexpr, PREFETCH: tl.constexpr, launch_pdl: tl.constexpr):

    pid = tl.program_id(0)
    rh = tl.arange(0, 2)
    rn = pid * BM + tl.arange(0, BM)
    rt = tl.arange(0, BT)
    rk = tl.arange(0, BK)
    mask_n = rn < N
    if PREFETCH:
        _l2_prefetch(w_ptr + tl.where(mask_n, rn, 0).to(tl.int64) * K, tl.full([BM], K * 2, tl.int32))
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    acc = tl.zeros((2, BM, BT), dtype=tl.float32)
    w_rows = w_ptr + rn.to(tl.int64)[None, :, None] * K + (rh * KH)[:, None, None]
    x_cols = x_ptr + rt.to(tl.int64)[None, None, :] * stride_x + (rh * KH)[:, None, None]
    wmask = mask_n[None, :, None]
    xmask = (rt < T)[None, None, :]
    for k0 in tl.range(0, KH, BK, num_stages=STAGES):
        wt = tl.load(w_rows + (k0 + rk)[None, None, :], mask=wmask, other=0.0)
        xt = tl.load(x_cols + (k0 + rk)[None, :, None], mask=xmask, other=0.0)
        acc = tl.dot(wt, xt, acc)
    p0, p1 = tl.split(tl.permute(acc, (1, 2, 0)))
    r = _fadd_rn(_fadd_rn(tl.zeros((BM, BT), dtype=tl.float32), p0), p1)
    tl.store(o_ptr + rt.to(tl.int64)[None, :] * stride_o + rn[:, None], r.to(tl.bfloat16),
             mask=mask_n[:, None] & (rt[None, :] < T))

ROUTER_T = (1, 2, 3, 4, 5, 6, 7, 8, 16)
BA_T = tuple(range(2, 17))
ROUTER_KH = 1280
BA_SPLIT = 128

def router_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (_matrix_supported(x, w) and x.shape[0] in ROUTER_T and tuple(w.shape) == (512, 2 * ROUTER_KH))

ROUTER_BD = False
ROUTER_BD_WARPS = 4
ROUTER_BD_MAX_T = 16

ROUTER_B3 = False
ROUTER_B3_WARPS = 4
ROUTER_B3_BK = 128
ROUTER_B3_STAGES = 4

def router(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:

    if not supported(x, w):
        from .runtime import cublas131

        return cublas131.linear(x, w)
    T, K = x.shape
    N = w.shape[0]
    out = torch.empty(T, N, dtype=BF16, device=x.device)
    if ROUTER_B3:
        _router_split2_b3_kernel[(triton.cdiv(N, 16),)](w, x, out, N, T, x.stride(0), out.stride(0), K=K, KH=K // 2,
                                                        BM=16, BT=16, BK=ROUTER_B3_BK, STAGES=ROUTER_B3_STAGES,
                                                        PREFETCH=PREFETCH, launch_pdl=LAUNCH_PDL,
                                                        num_warps=ROUTER_B3_WARPS)
        return out
    if ROUTER_BD and T <= ROUTER_BD_MAX_T:
        _router_split2_bd_kernel[(triton.cdiv(N, 16),)](w, x, out, N, T, x.stride(0), out.stride(0), K=K, KH=K // 2,
                                                        BM=16, BT=16, BK=128, STAGES=4, PREFETCH=PREFETCH,
                                                        launch_pdl=LAUNCH_PDL, num_warps=ROUTER_BD_WARPS)
        return out
    _router_split2_kernel[(triton.cdiv(N, 16),)](w, x, out, N, T, x.stride(0), out.stride(0), K=K, KH=K // 2, BM=16,
                                                 BT=16, BK=128, STAGES=4, PREFETCH=PREFETCH, launch_pdl=LAUNCH_PDL,
                                                 num_warps=2)
    return out

def gdn_in_supported(x: torch.Tensor, w: torch.Tensor, nc: int, nq: int) -> bool:
    return (supported(x, w) and x.shape[0] in BA_T and w.shape[1] == 20 * BA_SPLIT and nc % 16 == 0
            and nq % 16 == 0 and w.shape[0] - nq == 24)

def gdn_in(x: torch.Tensor, w: torch.Tensor, nc: int, nq: int):

    T, K = x.shape
    nba = w.shape[0] - nq
    mixed = torch.empty(T, nc, dtype=BF16, device=x.device)
    z = torch.empty(T, nq - nc, dtype=BF16, device=x.device)
    ba = torch.empty(T, nba, dtype=BF16, device=x.device)
    _gdn_in_kernel[(triton.cdiv(nq + nba, 16),)](w, x, mixed, z, ba, T, x.stride(0), NC=nc, NQ=nq, NBA=nba, K=K,
                                                 BM=16, BT=16, BK=BA_SPLIT, STAGES=6, PREFETCH=PREFETCH,
                                                 launch_pdl=LAUNCH_PDL, num_warps=2)
    return mixed, z, ba

@triton.jit
def _ple_rows_kernel(tok_ptr, ctx_ptr, mult_ptr, size_ptr, off_ptr, table_ptr, out_ptr, ids_ptr, Q, start, nrows,
                     CTX: tl.constexpr, HPN: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
                     BD: tl.constexpr, EOS: tl.constexpr, IDS_OUT: tl.constexpr, launch_pdl: tl.constexpr):
    row = tl.program_id(0)
    b = row // Q
    q = row % Q
    h = tl.arange(0, HEADS)
    order = h // HPN + 2
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    tok = tl.load(tok_ptr + row).to(tl.int64)
    mixed = tl.zeros([HEADS], dtype=tl.int64) + tok * tl.load(mult_ptr).to(tl.int64)
    crossed = tok != tok
    for shift in tl.static_range(1, CTX + 1):
        j = CTX - shift + q
        in_ctx = j < CTX
        c_ctx = tl.load(ctx_ptr + b * CTX + tl.where(in_ctx, j, 0)).to(tl.int64)
        c_tok = tl.load(tok_ptr + b * Q + tl.where(in_ctx, 0, j - CTX)).to(tl.int64)
        cand = tl.where(in_ctx, c_ctx, c_tok)
        cand = tl.where(crossed, EOS, cand)
        crossed = crossed | (cand == EOS)
        term = cand * tl.load(mult_ptr + shift).to(tl.int64)
        mixed = mixed ^ tl.where(order > shift, term, 0)
    sizes = tl.load(size_ptr + h).to(tl.int64)
    rem = mixed % sizes
    rem = tl.where(rem < 0, rem + sizes, rem)
    ids = rem + tl.load(off_ptr + h).to(tl.int64)
    if IDS_OUT:
        tl.store(ids_ptr + row * HEADS + h, ids)
    local = ids - start
    ok = (local >= 0) & (local < nrows)
    idx = tl.minimum(tl.maximum(local, 0), tl.maximum(nrows - 1, 0))
    d = tl.arange(0, BD)
    dm = d[None, :] < DIM
    vals = tl.load(table_ptr + idx[:, None] * DIM + d[None, :], mask=dm, other=0.0)
    okf = tl.where(ok, 1.0, 0.0)
    outv = (vals.to(tl.float32) * okf[:, None]).to(tl.bfloat16)
    tl.store(out_ptr + row.to(tl.int64) * (HEADS * DIM) + h[:, None] * DIM + d[None, :], outv, mask=dm)

def ple_rows(tokens, context, mult, sizes, offsets, table, start, nrows, ctx_len, heads_per_ngram, eos, ids_out=None):

    T = tokens.shape[0]
    B = context.shape[0]
    heads = ctx_len * heads_per_ngram
    dim = table.shape[1]
    out = torch.empty(T, heads * dim, dtype=table.dtype, device=tokens.device)
    _ple_rows_kernel[(T,)](tokens, context, mult, sizes, offsets, table, out, out if ids_out is None else ids_out,
                           T // B, start, nrows, CTX=ctx_len, HPN=heads_per_ngram, HEADS=heads, DIM=dim,
                           BD=triton.next_power_of_2(dim), EOS=eos, IDS_OUT=ids_out is not None,
                           launch_pdl=LAUNCH_PDL, num_warps=4)
    return out

def ple_rows_supported(tokens, context, table, heads) -> bool:
    return (tokens.dim() == 1 and context.dim() == 2 and tokens.is_contiguous() and context.is_contiguous()
            and table.dim() == 2 and table.is_contiguous() and table.dtype == BF16 and heads & (heads - 1) == 0
            and tokens.shape[0] % context.shape[0] == 0 and tokens.is_cuda)

@triton.jit
def _embed_hc_kernel(tok_ptr, table_ptr, out_ptr, H: tl.constexpr, HC: tl.constexpr, BH: tl.constexpr,
                     launch_pdl: tl.constexpr):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    tok = tl.load(tok_ptr + t).to(tl.int64)
    offs = hb * BH + tl.arange(0, BH)
    m = offs < H
    v = tl.load(table_ptr + tok * H + offs, mask=m)
    base = out_ptr + t.to(tl.int64) * (HC * H)
    for r in tl.static_range(HC):
        tl.store(base + r * H + offs, v, mask=m)

def embed_hc(tokens, table, hc):

    T = tokens.shape[0]
    H = table.shape[1]
    out = torch.empty(T, hc * H, dtype=table.dtype, device=table.device)
    BH = 1024
    _embed_hc_kernel[(T, triton.cdiv(H, BH))](tokens, table, out, H=H, HC=hc, BH=BH, launch_pdl=LAUNCH_PDL,
                                              num_warps=4)
    return out

def embed_hc_supported(tokens, table) -> bool:
    return (tokens.dim() == 1 and tokens.is_contiguous() and tokens.dtype in (torch.int32, torch.int64)
            and table.dim() == 2 and table.is_contiguous() and tokens.is_cuda and table.is_cuda)

@triton.jit
def _step_idx_kernel(pos_ptr, tok_ptr, ctx_ptr, bt0, bt1, bt2, bt3, rs0, rs1, rs2, rs3, nacc_ptr, li_ptr,
                     o64_ptr, o32_ptr,
                     B: tl.constexpr, Q: tl.constexpr, NL: tl.constexpr, CTXN: tl.constexpr,
                     P_SLOT: tl.constexpr, SB64: tl.constexpr, P_LI: tl.constexpr, P_TOK: tl.constexpr,
                     P_CTX: tl.constexpr, SB32: tl.constexpr, P_NACC: tl.constexpr, P_QSL: tl.constexpr,
                     P_SSM: tl.constexpr, SSM_STRIDE: tl.constexpr, HAS_NACC: tl.constexpr, HAS_LI: tl.constexpr,
                     SPEC: tl.constexpr, BLK: tl.constexpr):
    T: tl.constexpr = B * Q
    i = tl.arange(0, BLK)
    mt = i < T
    mb = i < B

    tl.store(o64_ptr + i, tl.load(pos_ptr + i, mask=mt, other=0).to(tl.int64), mask=mt)
    s0 = tl.load(bt0 + i * rs0, mask=mb, other=0)
    s1 = tl.load(bt1 + i * rs1, mask=mb, other=0)
    s2 = tl.load(bt2 + i * rs2, mask=mb, other=0)
    s3 = tl.load(bt3 + i * rs3, mask=mb, other=0)
    tl.store(o64_ptr + P_SLOT + i, s0.to(tl.int64), mask=mb)
    tl.store(o64_ptr + P_SLOT + SB64 + i, s1.to(tl.int64), mask=mb)
    tl.store(o64_ptr + P_SLOT + 2 * SB64 + i, s2.to(tl.int64), mask=mb)
    tl.store(o64_ptr + P_SLOT + 3 * SB64 + i, s3.to(tl.int64), mask=mb)
    ml = i < NL
    if HAS_LI:
        li = tl.load(li_ptr + i, mask=ml, other=0).to(tl.int64)
    else:
        li = i.to(tl.int64)
    tl.store(o64_ptr + P_LI + i, li, mask=ml)
    tl.store(o64_ptr + P_TOK + i, tl.load(tok_ptr + i, mask=mt, other=0).to(tl.int64), mask=mt)
    mc = i < CTXN
    tl.store(o64_ptr + P_CTX + i, tl.load(ctx_ptr + i, mask=mc, other=0).to(tl.int64), mask=mc)

    tl.store(o32_ptr + i, s0.to(tl.int32), mask=mb)
    tl.store(o32_ptr + SB32 + i, s1.to(tl.int32), mask=mb)
    tl.store(o32_ptr + 2 * SB32 + i, s2.to(tl.int32), mask=mb)
    tl.store(o32_ptr + 3 * SB32 + i, s3.to(tl.int32), mask=mb)
    if HAS_NACC:
        nacc = tl.load(nacc_ptr + i, mask=mb, other=0).to(tl.int64).to(tl.int32)
    else:
        nacc = tl.full([BLK], 1, tl.int32)
    tl.store(o32_ptr + P_NACC + i, nacc, mask=mb)
    tl.store(o32_ptr + P_QSL + i, (i * Q).to(tl.int32), mask=i < B + 1)
    if SPEC:
        mq = i < T
        b = i // Q
        q = i % Q
        tl.store(o32_ptr + P_SSM + i, tl.load(bt0 + b * rs0 + q, mask=mq, other=0).to(tl.int32), mask=mq)
        tl.store(o32_ptr + P_SSM + SSM_STRIDE + i, tl.load(bt1 + b * rs1 + q, mask=mq, other=0).to(tl.int32), mask=mq)
        tl.store(o32_ptr + P_SSM + 2 * SSM_STRIDE + i, tl.load(bt2 + b * rs2 + q, mask=mq, other=0).to(tl.int32),
                 mask=mq)

def _al(n, k):
    return -(-n // k) * k

def step_indices_supported(tokens, positions, bts, nacc, logits_indices, context, B, Q) -> bool:
    ints = (torch.int32, torch.int64)
    ok = (tokens.dim() == 1 and tokens.numel() == B * Q and tokens.is_contiguous() and tokens.dtype in ints
          and positions.dim() == 1 and positions.numel() == B * Q and positions.is_contiguous()
          and positions.dtype in ints and context.is_contiguous() and context.dtype in ints and len(bts) >= 4
          and B * Q <= 1024 and context.numel() <= 1024)
    for bt in bts[:4]:
        ok = ok and bt.dim() == 2 and bt.shape[0] == B and bt.shape[1] >= Q and bt.dtype in ints
        ok = ok and (bt.stride(1) == 1 or bt.shape[1] == 1)
    if nacc is not None:
        ok = ok and nacc.dim() == 1 and nacc.numel() == B and nacc.is_contiguous() and nacc.dtype in ints
    if logits_indices is not None:
        ok = ok and logits_indices.dim() == 1 and logits_indices.is_contiguous() and logits_indices.dtype in ints
        ok = ok and logits_indices.numel() <= 1024
    return ok

def step_indices(tokens, positions, bts, nacc, logits_indices, context, B, Q, spec):

    dev = tokens.device
    T = B * Q
    NL = T if logits_indices is None else logits_indices.numel()
    CTXN = context.numel()
    o = _al(T, 2)
    p_slot = o
    sb64 = _al(B, 2)
    o += 4 * sb64
    p_li = o
    o += _al(NL, 2)
    p_tok = o
    o += _al(T, 2)
    p_ctx = o
    o += _al(CTXN, 2)
    o64 = torch.empty(o, dtype=torch.int64, device=dev)
    sb32 = _al(B, 4)
    p_nacc = 4 * sb32
    p_qsl = p_nacc + sb32
    p_ssm = p_qsl + _al(B + 1, 4)
    ssm_stride = _al(T, 4)
    o32 = torch.empty(p_ssm + (3 * ssm_stride if spec else 0), dtype=torch.int32, device=dev)
    blk = triton.next_power_of_2(max(T, B + 1, NL, CTXN, 16))
    _step_idx_kernel[(1,)](positions, tokens, context, bts[0], bts[1], bts[2], bts[3],
                           bts[0].stride(0), bts[1].stride(0), bts[2].stride(0), bts[3].stride(0),
                           o32 if nacc is None else nacc, o64 if logits_indices is None else logits_indices,
                           o64, o32, B=B, Q=Q, NL=NL, CTXN=CTXN, P_SLOT=p_slot, SB64=sb64, P_LI=p_li, P_TOK=p_tok,
                           P_CTX=p_ctx, SB32=sb32, P_NACC=p_nacc, P_QSL=p_qsl, P_SSM=p_ssm, SSM_STRIDE=ssm_stride,
                           HAS_NACC=nacc is not None, HAS_LI=logits_indices is not None, SPEC=bool(spec), BLK=blk,
                           num_warps=1)
    d = {"positions": o64[:T],
         "mamba_slot0": [o64[p_slot + g * sb64: p_slot + g * sb64 + B] for g in range(4)],
         "logits_indices": o64[p_li:p_li + NL],
         "tokens": o64[p_tok:p_tok + T],
         "ngram_context": o64[p_ctx:p_ctx + CTXN].view(context.shape),
         "conv_idx32": [o32[g * sb32: g * sb32 + B] for g in range(3)],
         "ple_slot32": o32[3 * sb32: 3 * sb32 + B],
         "nacc32": o32[p_nacc:p_nacc + B],
         "qsl32": o32[p_qsl:p_qsl + B + 1]}
    if spec:
        d["ssm_idx32"] = [o32[p_ssm + g * ssm_stride: p_ssm + g * ssm_stride + T].view(B, Q) for g in range(3)]
    else:
        d["ssm_read32"] = d["conv_idx32"]
    return d
