# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import torch
import triton
import triton.language as tl

BF16 = torch.bfloat16
LAUNCH_PDL = True
TILE = 8
import os as _os

FC1_RB = 16
FC1_BK = int(_os.environ.get("EXACT_V38_FC1_BK", "256"))
FC1_STAGES = int(_os.environ.get("EXACT_V38_FC1_STAGES", "3"))
FC1_WARPS = int(_os.environ.get("EXACT_V38_FC1_WARPS", "4"))
FC1_LATE = _os.environ.get("EXACT_V38_FC1_LATE", "1") == "1"
FC1_STAGES_1W = int(_os.environ.get("EXACT_V43_FC1_STAGES_1W", "5"))

FC1_RB_MW = int(_os.environ.get("EXACT_V47_FC1_RB_MW", "32"))
FC1_WARPS_MW = int(_os.environ.get("EXACT_V47_FC1_WARPS_MW", str(FC1_WARPS)))

FC1_BK_MW = int(_os.environ.get("EXACT_V49_FC1_BK_MW", "128"))
FC1_STAGES_MW = int(_os.environ.get("EXACT_V49_FC1_STAGES_MW", "6"))
FC1_BK_1W = int(_os.environ.get("EXACT_V49_FC1_BK_1W", str(FC1_BK)))
_NUM_SMS = {}

def _num_sms(dev) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _NUM_SMS:
        _NUM_SMS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _NUM_SMS[i]
FC2_BM = int(_os.environ.get("EXACT_V39_FC2_BM", "64"))
FC2_BK = 32
FC2_STAGES = int(_os.environ.get("EXACT_V39_FC2_STAGES", "5"))
FC2_WARPS = int(_os.environ.get("EXACT_V39_FC2_WARPS", "2"))
FC2_PDL = _os.environ.get("EXACT_V38_FC2_PDL", "1") == "1"
FC2_PRE = _os.environ.get("EXACT_V44_FC2_PRE", "1") == "1"

@triton.jit
def _l2_prefetch(ptrs, nbytes):
    return tl.inline_asm_elementwise("cp.async.bulk.prefetch.L2.global [$1], $2;\n\tmov.u32 $0, 0;", "=r,l,r",
                                     [ptrs, nbytes], dtype=tl.int32, is_pure=False, pack=1)

@triton.jit
def _swiglu_trt(g, u):

    return tl.inline_asm_elementwise(
        """{
        .reg .f32 t, e, d, r, s, v;
        mul.rn.f32 t, $1, 0f3FB8AA3B;
        neg.f32 t, t;
        ex2.approx.ftz.f32 e, t;
        add.rn.f32 d, e, 0f3F800000;
        rcp.approx.ftz.f32 r, d;
        mul.rn.f32 s, $1, r;
        add.rn.f32 v, $2, 0f00000000;
        mul.rn.f32 v, v, s;
        cvt.rn.satfinite.bf16.f32 $0, v;
        }""",
        "=h,f,f",
        [g, u],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )

@triton.jit
def _fc1_kernel(w_ptr, x_ptr, h_ptr, p2t_ptr, cta2e_ptr, nnec_ptr, stride_x,
                I: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr,
                BK: tl.constexpr, STAGES: tl.constexpr, launch_pdl: tl.constexpr):
    c = tl.program_id(0)
    j = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    nnec = tl.load(nnec_ptr)
    if c < nnec:
        e = tl.load(cta2e_ptr + c).to(tl.int64)
        rh = tl.arange(0, 2)
        rm = tl.arange(0, BM)
        rt = tl.arange(0, BT)
        rk = tl.arange(0, BK)
        p = c * TILE + rt
        tok = tl.load(p2t_ptr + p, mask=rt < TILE, other=-1)
        tval = tok >= 0
        tok64 = tl.where(tval, tok, 0).to(tl.int64)

        rows = (rh * I)[:, None] + (j * BM + rm)[None, :]
        w_rows = w_ptr + e * (2 * I * K) + rows.to(tl.int64)[:, :, None] * K
        x_cols = x_ptr + tok64[None, None, :] * stride_x + (rh * 0)[:, None, None]
        xmask = tval[None, None, :]
        acc = tl.zeros((2, BM, BT), dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            wt = tl.load(w_rows + (k0 + rk)[None, None, :])
            xt = tl.load(x_cols + (k0 + rk)[None, :, None], mask=xmask, other=0.0)
            acc = tl.dot(wt, xt, acc)
        g, u = tl.split(tl.permute(acc, (1, 2, 0)))
        hv = _swiglu_trt(g, u)
        tl.store(h_ptr + p.to(tl.int64)[None, :] * I + (j * BM + rm)[:, None], hv, mask=tval[None, :])

@triton.jit
def _fc1s_kernel(w_ptr, x_ptr, h_ptr, p2t_ptr, cta2e_ptr, nnec_ptr, stride_x,
                 I: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr, BT: tl.constexpr,
                 BK: tl.constexpr, STAGES: tl.constexpr, launch_pdl: tl.constexpr, RB: tl.constexpr = 16,
                 LATE: tl.constexpr = False):

    c = tl.program_id(0)
    j = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        if not LATE:
            tl.extra.cuda.gdc_launch_dependents()
    nnec = tl.load(nnec_ptr)
    if c < nnec:
        e = tl.load(cta2e_ptr + c).to(tl.int64)
        r2 = tl.arange(0, 2 * RB)
        rt = tl.arange(0, BT)
        rk = tl.arange(0, BK)
        p = c * TILE + rt
        tok = tl.load(p2t_ptr + p, mask=rt < TILE, other=-1)
        tval = tok >= 0
        tok64 = tl.where(tval, tok, 0).to(tl.int64)
        rows = (r2 // RB) * I + j * RB + (r2 % RB)
        w_rows = w_ptr + e * (2 * I * K) + rows.to(tl.int64)[:, None] * K
        x_cols = x_ptr + tok64[None, :] * stride_x
        acc = tl.zeros((2 * RB, BT), dtype=tl.float32)
        for k0 in tl.range(0, K, BK, num_stages=STAGES):
            wt = tl.load(w_rows + (k0 + rk)[None, :])
            xt = tl.load(x_cols + (k0 + rk)[:, None], mask=tval[None, :], other=0.0)
            acc = tl.dot(wt, xt, acc)
        g, u = tl.split(tl.permute(tl.reshape(acc, (2, RB, BT)), (1, 2, 0)))
        hv = _swiglu_trt(g, u)
        rm = tl.arange(0, RB)
        tl.store(h_ptr + p.to(tl.int64)[None, :] * I + (j * RB + rm)[:, None], hv, mask=tval[None, :])
    if launch_pdl:
        if LATE:
            tl.extra.cuda.gdc_launch_dependents()

@triton.jit
def _fc2p_kernel(w_ptr, h_ptr, o_ptr, p2t_ptr, cta2e_ptr, nnec_ptr,
                 N: tl.constexpr, I: tl.constexpr, TILE: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr,
                 BK: tl.constexpr, STAGES: tl.constexpr, launch_pdl: tl.constexpr):

    c = tl.program_id(0)
    r = tl.program_id(1)
    nn0 = tl.load(nnec_ptr, cache_modifier=".cg")
    if c < nn0:
        e0 = tl.load(cta2e_ptr + c, cache_modifier=".cg").to(tl.int64)
        _l2_prefetch(w_ptr + e0 * (N * I) + (r * BM).to(tl.int64) * I + tl.arange(0, 1).to(tl.int64),
                     tl.full([1], BM * I * 2, tl.int32))
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    nnec = tl.load(nnec_ptr)
    if c < nnec:
        e = tl.load(cta2e_ptr + c).to(tl.int64)
        rm = r * BM + tl.arange(0, BM)
        rt = tl.arange(0, BT)
        rk = tl.arange(0, BK)
        p = c * TILE + rt
        tok = tl.load(p2t_ptr + p, mask=rt < TILE, other=-1)
        tval = tok >= 0
        w_rows = w_ptr + e * (N * I) + rm.to(tl.int64)[:, None] * I
        h_cols = h_ptr + p.to(tl.int64)[None, :] * I
        acc = tl.zeros((BM, BT), dtype=tl.float32)
        for k0 in tl.range(0, I, BK, num_stages=STAGES):
            wt = tl.load(w_rows + (k0 + rk)[None, :])
            ht = tl.load(h_cols + (k0 + rk)[:, None], mask=tval[None, :], other=0.0)
            acc = tl.dot(wt, ht, acc)
        tl.store(o_ptr + p.to(tl.int64)[None, :] * N + rm[:, None], acc.to(tl.bfloat16), mask=tval[None, :])

@triton.jit
def _fc2q_kernel(w_ptr, h_ptr, o_ptr, p2t_ptr, cta2e_ptr, nnec_ptr,
                 N: tl.constexpr, I: tl.constexpr, TILE: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr,
                 BK: tl.constexpr, STAGES: tl.constexpr, launch_pdl: tl.constexpr):

    c = tl.program_id(0)
    r = tl.program_id(1)
    nn0 = tl.load(nnec_ptr, cache_modifier=".cg")
    rm = r * BM + tl.arange(0, BM)
    rt = tl.arange(0, BT)
    rk = tl.arange(0, BK)
    p = c * TILE + rt
    if c < nn0:
        e0 = tl.load(cta2e_ptr + c, cache_modifier=".cg").to(tl.int64)
        _l2_prefetch(w_ptr + e0 * (N * I) + (r * BM).to(tl.int64) * I + tl.arange(0, 1).to(tl.int64),
                     tl.full([1], BM * I * 2, tl.int32))
        tok = tl.load(p2t_ptr + p, mask=rt < TILE, other=-1, cache_modifier=".cg")
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        tval = tok >= 0
        w_rows = w_ptr + e0 * (N * I) + rm.to(tl.int64)[:, None] * I
        h_cols = h_ptr + p.to(tl.int64)[None, :] * I
        acc = tl.zeros((BM, BT), dtype=tl.float32)
        for k0 in tl.range(0, I, BK, num_stages=STAGES):
            wt = tl.load(w_rows + (k0 + rk)[None, :])
            ht = tl.load(h_cols + (k0 + rk)[:, None], mask=tval[None, :], other=0.0)
            acc = tl.dot(wt, ht, acc)
        tl.store(o_ptr + p.to(tl.int64)[None, :] * N + rm[:, None], acc.to(tl.bfloat16), mask=tval[None, :])
    else:
        if launch_pdl:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()

@triton.jit
def _fc2_kernel(w_ptr, h_ptr, o_ptr, p2t_ptr, cta2e_ptr, nnec_ptr,
                N: tl.constexpr, I: tl.constexpr, TILE: tl.constexpr, BM: tl.constexpr, BT: tl.constexpr,
                BK: tl.constexpr, STAGES: tl.constexpr, launch_pdl: tl.constexpr):
    c = tl.program_id(0)
    r = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    nnec = tl.load(nnec_ptr)
    if c < nnec:
        e = tl.load(cta2e_ptr + c).to(tl.int64)
        rm = r * BM + tl.arange(0, BM)
        rt = tl.arange(0, BT)
        rk = tl.arange(0, BK)
        p = c * TILE + rt
        tok = tl.load(p2t_ptr + p, mask=rt < TILE, other=-1)
        tval = tok >= 0
        w_rows = w_ptr + e * (N * I) + rm.to(tl.int64)[:, None] * I
        h_cols = h_ptr + p.to(tl.int64)[None, :] * I
        acc = tl.zeros((BM, BT), dtype=tl.float32)
        for k0 in tl.range(0, I, BK, num_stages=STAGES):
            wt = tl.load(w_rows + (k0 + rk)[None, :])
            ht = tl.load(h_cols + (k0 + rk)[:, None], mask=tval[None, :], other=0.0)
            acc = tl.dot(wt, ht, acc)
        tl.store(o_ptr + p.to(tl.int64)[None, :] * N + rm[:, None], acc.to(tl.bfloat16), mask=tval[None, :])

def max_ctas(T: int, topk: int, E: int, tile: int = TILE) -> int:

    rem = T * topk
    filled = min(E, rem)
    rem -= filled
    return filled + (rem // tile if rem > 0 else 0)

def supported(x, w13, w2, topk) -> bool:
    if not (x.dim() == 2 and x.dtype == BF16 and x.stride(1) == 1 and x.is_cuda and w13.dim() == 3
            and w2.dim() == 3 and w13.dtype == BF16 and w2.dtype == BF16 and w13.is_contiguous()
            and w2.is_contiguous()):
        return False
    E, I2, K = w13.shape
    I = I2 // 2
    return (x.shape[1] == K and tuple(w2.shape) == (E, K, I) and K % FC1_BK == 0 and I % 16 == 0
            and I % FC2_BK == 0 and I % FC1_RB == 0 and I % FC1_RB_MW == 0 and K % FC2_BM == 0 and K % FC1_BK == 0 and K % FC1_BK_MW == 0 and K % FC1_BK_1W == 0 and 1 <= x.shape[0] <= 16 and 4 < topk <= 16)

class RoutingBuffers:

    def __init__(self, T, topk, E, device):
        mc = max_ctas(T, topk, E)
        i32 = lambda *s: torch.empty(s, dtype=torch.int32, device=device)
        self.topk_packed = i32(T, topk)
        self.weights = torch.empty(T, topk, dtype=BF16, device=device)
        self.hist = i32(max(2 * E, 512))
        self.total_padded = i32(1)
        self.e2p = i32(T, topk)
        self.p2t = i32(mc * TILE)
        self.cta2e = i32(mc)
        self.mnlim = i32(mc)
        self.nnec = i32(1)
        self.max_ctas = mc

_ROUTING = None

def _routing_op():
    global _ROUTING
    if _ROUTING is None:
        from flashinfer.fused_moe.trtllm_gen_routing import get_trtllm_gen_routing_module

        _ROUTING = get_trtllm_gen_routing_module().trtllm_gen_routing
    return _ROUTING

ROUTE_OWN = _os.environ.get("EXACT_V50_ROUTE", "1") == "1"
ROUTE_WARPS = int(_os.environ.get("EXACT_V50_ROUTE_WARPS", "8"))

ROUTE_MAX_T = int(_os.environ.get("EXACT_V51_ROUTE_MAX_T", "4"))

@triton.jit
def _sub_ftz(a, b):
    return tl.inline_asm_elementwise("sub.ftz.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True,
                                     pack=1)

@triton.jit
def _add_ftz(a, b):
    return tl.inline_asm_elementwise("add.ftz.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True,
                                     pack=1)

@triton.jit
def _fast_exp_ftz(x):

    return tl.inline_asm_elementwise("{ .reg .f32 t; mul.ftz.f32 t, $1, 0f3FB8AA3B; ex2.approx.ftz.f32 $0, t; }",
                                     "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def _div_full_ftz(a, b):

    return tl.inline_asm_elementwise("div.full.ftz.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32,
                                     is_pure=True, pack=1)

@triton.jit
def _bfly(v, B: tl.constexpr, N: tl.constexpr):

    lo, hi = tl.split(tl.permute(tl.reshape(v, (B, 2, N // 2)), (0, 2, 1)))
    return _add_ftz(lo, hi)

@triton.jit
def _route_kernel(lg_ptr, w_ptr, e2p_ptr, p2t_ptr, cta2e_ptr, nnec_ptr, T,
                  E: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, TILE: tl.constexpr, launch_pdl: tl.constexpr):

    KP: tl.constexpr = 16
    PP: tl.constexpr = BT * KP
    MINK: tl.constexpr = -2147483648
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rt = tl.arange(0, BT)
    re = tl.arange(0, E)
    kk = tl.arange(0, KP)
    tmask = rt < T
    x = tl.load(lg_ptr + rt[:, None] * E + re[None, :], mask=tmask[:, None], other=0.0)
    bits = x.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    tw = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    key = ((tw - 32768) << 16) | (65535 - re[None, :])
    key = tl.where(tmask[:, None], key, MINK)
    sel = tl.full((BT, KP), MINK, tl.int32)
    for k in tl.static_range(K):
        m = tl.max(key, axis=1)
        sel = tl.where(kk[None, :] == k, m[:, None], sel)
        key = tl.where(key == m[:, None], MINK, key)
    idx = 65535 - (sel & 0xFFFF)
    tw2 = (sel >> 16) + 32768
    sb = tl.where((tw2 & 0x8000) != 0, tw2 ^ 0x8000, tw2 ^ 0xFFFF)
    s = sb.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    valid_k = kk[None, :] < K
    s0 = tl.max(tl.where(valid_k, s, float("-inf")), axis=1)
    e = tl.where(valid_k, _fast_exp_ftz(_sub_ftz(s, tl.broadcast_to(s0[:, None], (BT, KP)))), 0.0)
    a = _bfly(e, BT, 16)
    b = _bfly(a, BT, 8)
    c = _bfly(b, BT, 4)
    c0, c1 = tl.split(c)
    ssum = _add_ftz(c0, c1)
    w = _div_full_ftz(e, tl.broadcast_to(ssum[:, None], (BT, KP))).to(tl.bfloat16)
    vmask = tmask[:, None] & valid_k
    tl.store(w_ptr + rt[:, None] * K + kk[None, :], w, mask=vmask)

    f2 = rt[:, None] * KP + kk[None, :]
    exv = tl.reshape(tl.where(vmask, idx, E + f2), (PP,))
    vv = tl.reshape(vmask.to(tl.int32), (PP,)) != 0
    fv = tl.arange(0, PP)
    eq = exv[:, None] == exv[None, :]
    rank = tl.sum((eq & (fv[None, :] < fv[:, None])).to(tl.int32), axis=1)
    cnt = tl.sum(eq.to(tl.int32), axis=1)
    first = tl.min(tl.where(eq, fv[None, :], PP), axis=1)
    ntile = tl.where(vv & (rank == 0), (cnt + TILE - 1) // TILE, 0)
    gstart = tl.sum(tl.where(fv[None, :] < first[:, None], ntile[None, :], 0), axis=1)
    nn = tl.sum(ntile, axis=0)
    slot = (gstart + rank // TILE) * TILE + rank % TILE
    tok = fv // KP
    tl.store(e2p_ptr + tok * K + fv % KP, slot, mask=vv)
    tl.store(p2t_ptr + slot, tok, mask=vv)
    tl.store(cta2e_ptr + gstart + rank // TILE, exv, mask=vv & (rank % TILE == 0))
    rh = tl.arange(0, TILE)
    hole = slot[:, None] + 1 + rh[None, :]
    last = vv & (rank == cnt - 1)
    tl.store(p2t_ptr + hole, -1, mask=last[:, None] & (hole < ((slot // TILE + 1) * TILE)[:, None]))
    tl.store(nnec_ptr, nn)

ROUTE3 = _os.environ.get("EXACT_V54_ROUTE3", "1") == "1"
ROUTE3_MIN_T = int(_os.environ.get("EXACT_V54_ROUTE3_MIN_T", "5"))
ROUTE3_WARPS = int(_os.environ.get("EXACT_V54_ROUTE3_WARPS", "8"))
ROUTE3_LW = 256

ROUTE3_GATHER = _os.environ.get("EXACT_V56_ROUTE3_GATHER", "0") == "1"

ROUTE3_PACK = _os.environ.get("EXACT_V57_ROUTE3_PACK", "1") == "1"

@triton.jit
def _route3_kernel(lg_ptr, w_ptr, e2p_ptr, p2t_ptr, cta2e_ptr, nnec_ptr, T, NP2T,
                   E: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr, LW: tl.constexpr, BPF: tl.constexpr,
                   GATHER: tl.constexpr, launch_pdl: tl.constexpr, PACK: tl.constexpr = 1):

    KP: tl.constexpr = 16
    NJ: tl.constexpr = E // LW
    MINK: tl.constexpr = -2147483648
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    jj = tl.arange(0, NJ)
    rt = tl.arange(0, TILE)
    ll = tl.arange(0, LW)
    kk = tl.arange(0, KP)
    ex3 = jj[:, None, None] * LW + ll[None, None, :]
    t3 = rt[None, :, None]
    tm3 = t3 < T
    x = tl.load(lg_ptr + t3 * E + ex3, mask=tm3, other=0.0)
    pf = tl.arange(0, BPF)
    tl.store(p2t_ptr + pf, tl.full((BPF,), -1, tl.int32), mask=pf < NP2T)
    bits = x.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    tw = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    key = ((tw - 32768) << 16) | (65535 - ex3)
    key = tl.where(tm3, key, MINK)
    sel = tl.full((TILE, KP), MINK, tl.int32)
    for k in tl.static_range(K):
        m = tl.expand_dims(tl.max(tl.max(key, axis=0), axis=1), 1)
        sel = tl.where(kk[None, :] == k, m, sel)
        key = tl.where(key == tl.expand_dims(m, 0), MINK + k, key)
    tmask = rt < T
    idx = 65535 - (sel & 0xFFFF)
    tw2 = (sel >> 16) + 32768
    sb = tl.where((tw2 & 0x8000) != 0, tw2 ^ 0x8000, tw2 ^ 0xFFFF)
    s = sb.to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    valid_k = kk[None, :] < K
    s0 = tl.max(tl.where(valid_k, s, float("-inf")), axis=1)
    e = tl.where(valid_k, _fast_exp_ftz(_sub_ftz(s, tl.broadcast_to(s0[:, None], (TILE, KP)))), 0.0)
    a = _bfly(e, TILE, 16)
    b = _bfly(a, TILE, 8)
    c = _bfly(b, TILE, 4)
    c0, c1 = tl.split(c)
    ssum = _add_ftz(c0, c1)
    w = _div_full_ftz(e, tl.broadcast_to(ssum[:, None], (TILE, KP))).to(tl.bfloat16)
    vmask = tmask[:, None] & valid_k
    tl.store(w_ptr + rt[:, None] * K + kk[None, :], w, mask=vmask)

    picked = (key < MINK + KP) & tm3
    if PACK:

        VW: tl.constexpr = LW // 32
        p4 = tl.reshape(picked, (NJ, TILE, 32, VW))
        jj4 = tl.arange(0, NJ)[:, None, None, None]
        vv4 = tl.arange(0, VW)[None, None, None, :]
        sh4 = ((jj4 * VW + vv4) * 4).to(tl.int64)
        one = tl.full((1, 1, 1, 1), 1, tl.int64)
        lanepk = tl.sum(tl.sum(tl.where(p4, one << sh4, 0), axis=3), axis=0)
        cntpk = tl.sum(lanepk, axis=0)
        rankpk = tl.cumsum(lanepk, axis=0) - lanepk
        cnt4 = ((tl.expand_dims(tl.expand_dims(tl.expand_dims(cntpk, 0), 0), 3) >> sh4) & 15).to(tl.int32)
        has4 = (cnt4 > 0).to(tl.int32)
        hv = tl.sum(has4, axis=3)
        nh = tl.sum(hv, axis=0)
        lanepre = tl.cumsum(nh, axis=1) - nh
        jpre = tl.cumsum(hv, axis=0) - hv
        gs4 = lanepre[None, :, :, None] + jpre[:, :, :, None] + (tl.cumsum(has4, axis=3) - has4)
        rank4 = ((rankpk[None, :, :, None] >> sh4) & 15).to(tl.int32)
        slotm = tl.reshape(gs4 * TILE + rank4, (NJ, TILE, LW))
        nn = tl.sum(tl.sum(nh, axis=1), axis=0)
    else:
        pk = picked.to(tl.int32)
        cnt = tl.sum(pk, axis=1)
        rank = tl.cumsum(pk, axis=1) - pk
        has = (cnt > 0).to(tl.int32)
        rowtot = tl.sum(has, axis=1)
        gs = tl.cumsum(has, axis=1) - has + (tl.cumsum(rowtot, axis=0) - rowtot)[:, None]
        slotm = gs[:, None, :] * TILE + rank
        nn = tl.sum(rowtot, axis=0)
    if GATHER:
        slotm2 = tl.reshape(tl.permute(slotm, (1, 0, 2)), (TILE, E))
        slot = tl.gather(slotm2, tl.where(vmask, idx, 0), 1)
    else:
        slot = tl.zeros((TILE, KP), tl.int32)
        for k in tl.static_range(K):
            sk = tl.expand_dims(tl.max(tl.max(tl.where(key == MINK + k, slotm, -1), axis=0), axis=1), 1)
            slot = tl.where(kk[None, :] == k, sk, slot)
    tl.store(e2p_ptr + rt[:, None] * K + kk[None, :], slot, mask=vmask)
    first = vmask & (slot % TILE == 0)
    tl.store(cta2e_ptr + slot // TILE, idx, mask=first)
    tl.debug_barrier()
    tl.store(p2t_ptr + slot, tl.broadcast_to(rt[:, None], (TILE, KP)), mask=vmask)
    tl.store(nnec_ptr, nn)

def route3_supported(logits, topk, rb, method) -> bool:
    T, E = logits.shape
    return (ROUTE3 and method == 4 and logits.dtype == BF16 and logits.is_contiguous()
            and max(1, ROUTE3_MIN_T) <= T <= TILE <= 15 and E >= ROUTE3_LW and (E & (E - 1)) == 0
            and E // ROUTE3_LW * (ROUTE3_LW // 32) <= 16
            and 1 <= topk <= 16 and rb.max_ctas >= T * topk)

def route_supported(logits, topk, rb, method) -> bool:
    T, E = logits.shape
    return (ROUTE_OWN and method == 4 and logits.dtype == BF16 and logits.is_contiguous() and 1 <= T <= ROUTE_MAX_T
            and E >= 16 and (E & (E - 1)) == 0 and E <= 1024 and 1 <= topk <= 16 and rb.max_ctas >= T * topk)

def routing(logits: torch.Tensor, topk: int, rb: RoutingBuffers, method: int = 4) -> None:

    T, E = logits.shape
    if route3_supported(logits, topk, rb, method):
        np2t = rb.p2t.numel()
        _route3_kernel[(1,)](logits, rb.weights, rb.e2p, rb.p2t, rb.cta2e, rb.nnec, T, np2t, E=E, K=topk,
                             TILE=TILE, LW=ROUTE3_LW, BPF=triton.next_power_of_2(np2t), GATHER=ROUTE3_GATHER,
                             launch_pdl=LAUNCH_PDL, num_warps=ROUTE3_WARPS, PACK=ROUTE3_PACK)
        return
    if route_supported(logits, topk, rb, method):
        BT = 1 << max(0, (T - 1).bit_length())
        _route_kernel[(1,)](logits, rb.weights, rb.e2p, rb.p2t, rb.cta2e, rb.nnec, T, E=E, K=topk, BT=BT, TILE=TILE,
                            launch_pdl=LAUNCH_PDL, num_warps=ROUTE_WARPS)
        return
    _routing_op()(logits, None, rb.topk_packed, rb.weights, rb.hist, rb.total_padded, rb.e2p, rb.p2t, rb.cta2e,
                  rb.mnlim, rb.nnec, topk, 0, 0, 0, 0, E, 1.0, TILE, method, True, LAUNCH_PDL)

def experts(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, rb: RoutingBuffers) -> torch.Tensor:

    T, K = x.shape
    E, I2, _ = w13.shape
    I = I2 // 2
    mc = rb.max_ctas
    h = torch.empty(mc * TILE, I, dtype=BF16, device=x.device)
    out = torch.empty(mc * TILE, K, dtype=BF16, device=x.device)

    one_wave = mc * (I // FC1_RB) <= _num_sms(x.device)
    rb_ = FC1_RB if one_wave else FC1_RB_MW
    stages = FC1_STAGES_1W if one_wave else FC1_STAGES_MW
    warps = FC1_WARPS if one_wave else FC1_WARPS_MW
    bk = FC1_BK_1W if one_wave else FC1_BK_MW
    _fc1s_kernel[(mc, I // rb_)](w13, x, h, rb.p2t, rb.cta2e, rb.nnec, x.stride(0), I=I, K=K, TILE=TILE, BT=16,
                                 BK=bk, STAGES=stages, launch_pdl=LAUNCH_PDL, num_warps=warps, RB=rb_,
                                 LATE=FC1_LATE)
    if FC2_PDL and FC2_PRE:
        _fc2q_kernel[(mc, K // FC2_BM)](w2, h, out, rb.p2t, rb.cta2e, rb.nnec, N=K, I=I, TILE=TILE, BM=FC2_BM,
                                        BT=16, BK=FC2_BK, STAGES=FC2_STAGES, launch_pdl=LAUNCH_PDL,
                                        num_warps=FC2_WARPS)
    elif FC2_PDL:
        _fc2p_kernel[(mc, K // FC2_BM)](w2, h, out, rb.p2t, rb.cta2e, rb.nnec, N=K, I=I, TILE=TILE, BM=FC2_BM,
                                        BT=16, BK=FC2_BK, STAGES=FC2_STAGES, launch_pdl=LAUNCH_PDL,
                                        num_warps=FC2_WARPS)
    else:
        _fc2_kernel[(mc, K // FC2_BM)](w2, h, out, rb.p2t, rb.cta2e, rb.nnec, N=K, I=I, TILE=TILE, BM=FC2_BM,
                                       BT=16, BK=FC2_BK, STAGES=FC2_STAGES, launch_pdl=False, num_warps=FC2_WARPS)
    return out

def routed_nofin(x, logits, w13, w2, topk):

    T = x.shape[0]
    rb = RoutingBuffers(T, topk, w13.shape[0], x.device)
    routing(logits, topk, rb)
    fc2 = experts(x, w13, w2, rb)
    return fc2, rb.weights.view(-1), rb.e2p.view(-1)
