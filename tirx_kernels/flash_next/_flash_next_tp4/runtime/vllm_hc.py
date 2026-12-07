# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Flash-Next vllm hc."""
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
if "CUTE_DSL_ARCH" not in os.environ:

    try:
        from importlib.metadata import version as _version

        if tuple(int(p) for p in _version("nvidia-cutlass-dsl").split(".")[:2]) < (4, 8):
            os.environ["CUTE_DSL_ARCH"] = "sm_100f"
    except Exception:
        pass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_LAUNCH_PDL = False

_PDL_EARLY = False
_W_EARLY = False
_PREFETCH_MAX_M = 1

@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
    pdl_early: tl.constexpr,
) -> None:
    GROUP_DIM: tl.constexpr = DIM // NUM_GROUPS
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)

    pid = tl.program_id(0)
    group_id = pid % NUM_GROUPS
    row = (pid // NUM_GROUPS).to(tl.int64)

    offs_g = tl.arange(0, BLOCK_SIZE)
    offsets = group_id * GROUP_DIM + offs_g
    mask = offs_g < GROUP_DIM

    w_offs = offs_g if W_SHARED else offsets

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        if pdl_early:
            tl.extra.cuda.gdc_launch_dependents()

    x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_offs, mask, other=0.0)

    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)

    y = x * rrms
    y += y * w.to(tl.float32)

    if launch_pdl:
        if not pdl_early:
            tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offsets, y, mask)

def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    N, DIM = x.shape
    assert x.stride(1) == 1, "grouped Gemma RMSNorm requires unit inner stride"
    assert weight.is_contiguous(), "grouped Gemma RMSNorm weight must be contiguous"
    assert DIM % num_groups == 0
    group_dim = DIM // num_groups
    assert weight.numel() in (group_dim, DIM)

    y = x.new_empty(x.shape)
    _grouped_gemma_rmsnorm_kernel[(N * num_groups,)](
        x,
        weight,
        y,
        x.stride(0),
        y.stride(0),
        DIM,
        num_groups,
        W_SHARED=weight.numel() == group_dim,
        EPS=eps,
        launch_pdl=_LAUNCH_PDL,
        pdl_early=_PDL_EARLY,
    )
    return y

@triton.jit
def _hc_silu_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    launch_pdl: tl.constexpr,
    pdl_early: tl.constexpr,
) -> None:
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(DIM)

    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        if pdl_early:
            tl.extra.cuda.gdc_launch_dependents()

    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)

    if launch_pdl:
        if not pdl_early:
            tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs, y, mask)

def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    num_tokens, DIM = x.shape
    assert x.stride(1) == 1

    output = x.new_empty(x.shape)
    _hc_silu_kernel[(num_tokens,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        DIM=DIM,
        HC=hc_count,
        launch_pdl=_LAUNCH_PDL,
        pdl_early=_PDL_EARLY,
    )
    return output

@triton.jit
def _hc_gate_mix_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
    pdl_early: tl.constexpr,
) -> None:
    HC_DIM: tl.constexpr = DIM // HC

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)
    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_inner < HC_DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        if pdl_early:
            tl.extra.cuda.gdc_launch_dependents()

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        offsets = stream * HC_DIM + offs_inner
        g = tl.load(g_ptr + row * stride_g + offsets, mask, other=0.0)
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0)
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC

    if launch_pdl:
        if not pdl_early:
            tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)

def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    N, DIM = gate.shape
    assert x.shape == gate.shape
    assert DIM % hc_count == 0
    assert x.stride(1) == 1
    assert gate.stride(1) == 1

    HC_DIM = DIM // hc_count
    out = x.new_empty(N, HC_DIM)
    BLOCK_SIZE = 512
    _hc_gate_mix_kernel[(N, triton.cdiv(HC_DIM, BLOCK_SIZE))](
        x,
        gate,
        out,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        DIM,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=_LAUNCH_PDL,
        pdl_early=_PDL_EARLY,
    )
    return out

@triton.jit
def _hc_combine_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    out_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
    pdl_early: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)

    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
    mask = mask_hc[:, None] & mask_inner[None, :]

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        if pdl_early:
            tl.extra.cuda.gdc_launch_dependents()

    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)

    if inj_ptr is not None:
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        block = block.to(tl.float32)[None, :] * inj[:, None]
    out = res.to(tl.float32) + block.to(tl.float32)

    if launch_pdl:
        if not pdl_early:
            tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask)

def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    if injection_logits is not None:
        assert injection_logits.shape == (N, hc_count)
        assert injection_logits.stride(1) == 1

    stride_injection = injection_logits.stride(0) if injection_logits is not None else 0

    out = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_kernel[(N, triton.cdiv(hc_dim, BLOCK_SIZE))](
        block_output,
        residual,
        injection_logits,
        out,
        block_output.stride(0),
        residual.stride(0),
        stride_injection,
        out.stride(0),
        hc_dim,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=_LAUNCH_PDL,
        pdl_early=_PDL_EARLY,
    )
    return out

@triton.jit
def _hc_combine_norm_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    W_EARLY: tl.constexpr,
    launch_pdl: tl.constexpr,
    pdl_early: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner

    w_offs = offs_inner if W_SHARED else offs
    if W_EARLY:

        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        if pdl_early:
            tl.extra.cuda.gdc_launch_dependents()

    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(
        block_ptr + row * stride_block + offs_inner,
        mask_inner,
        other=0.0,
    )
    if inj_ptr is not None:
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        block = block.to(tl.float32) * tl.sum(tl.where(offs_hc == stream, inj, 0.0))

    out = (res.to(tl.float32) + block.to(tl.float32)).to(out_ptr.dtype.element_ty)
    if inj_ptr is None:
        if not W_EARLY:
            w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    if launch_pdl:
        if not pdl_early:
            tl.extra.cuda.gdc_launch_dependents()

    if inj_ptr is not None:

        if not W_EARLY:
            w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)

def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    if injection_logits is not None:
        assert injection_logits.shape == (N, hc_count)
        assert injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous()
    assert norm_weight.numel() in (hc_dim, DIM)

    stride_injection = injection_logits.stride(0) if injection_logits is not None else 0

    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_norm_kernel[(N * hc_count,)](
        block_output,
        residual,
        injection_logits,
        norm_weight,
        out,
        y,
        block_output.stride(0),
        residual.stride(0),
        stride_injection,
        out.stride(0),
        y.stride(0),
        hc_dim,
        hc_count,
        W_SHARED=norm_weight.numel() == hc_dim,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        W_EARLY=_W_EARLY,
        launch_pdl=_LAUNCH_PDL,
        pdl_early=_PDL_EARLY,
    )
    return out, y

MAX_FUSED_M = 48
_SM100F_TUNED_SPLITK = {
    **{m: (6, 5, 8) for m in range(5, 17)},
    **{m: (6, 5, 16) for m in range(17, 33)},
    **{m: (6, 4, 16) for m in range(33, MAX_FUSED_M + 1)},
}

def _make_fake_tensor(dtype, shape, divisibility=1, leading_dim=-1):

    import cutlass.cute as cute

    if leading_dim is not None and leading_dim < 0:
        leading_dim = len(shape) + leading_dim
    stride = tuple(cute.sym_int64(divisibility=divisibility) if i != leading_dim else 1 for i in range(len(shape)))
    assumed_align = max(divisibility * dtype.width // 8, 1)
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=assumed_align)

class HcDownSiluGemm:

    def __init__(self, rank: int, hc: int, k: int, *, prefetch_pdl_weights: bool = False,
                 pdl_early: bool = False) -> None:
        self.rank, self.hc, self.k = rank, hc, k
        self._prefetch_pdl_weights = prefetch_pdl_weights
        self._pdl_early = pdl_early
        self._compiled = {}

    def dispatch(self, m: int):
        if m <= 4 or self.k < 2048:
            return ("fma", m, self.k, 128)
        return ("mma", *_SM100F_TUNED_SPLITK[m])

    def compile(self, key) -> None:
        if key in self._compiled:
            return
        import cutlass.cute as cute
        from cutlass import BFloat16

        N = cute.sym_int()
        if key[0] == "mma":
            from .vllm_cute_hc_mma import HcDownSiluMma
            _, split_k, num_stages, tile_n = key
            M, K = cute.sym_int(), cute.sym_int()
            gemm = HcDownSiluMma(tile_n=tile_n, num_stages=num_stages, split_k=split_k, rank=self.rank, hc=self.hc,
                                 pdl_early=self._pdl_early)
            extra, options = (), "--enable-tvm-ffi"
        else:
            from .vllm_cute_hc_fma import HcDownSiluFma
            _, M, K, tb = key
            gemm = HcDownSiluFma(k=K, threadblock_size=tb, prefetch_pdl_weights=self._prefetch_pdl_weights,
                                 rank=self.rank, hc=self.hc, pdl_early=self._pdl_early)
            extra, options = (M, K, 1), "--enable-tvm-ffi --ptxas-options -maxrregcount=64"
        a = _make_fake_tensor(BFloat16, (M, K), divisibility=8)
        b = _make_fake_tensor(BFloat16, (N, K), divisibility=8)
        c = _make_fake_tensor(BFloat16, (M, N), divisibility=1)
        self._compiled[key] = cute.compile(gemm, a, b, c, *extra,
                                           cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                                           options=options)

    def __call__(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        M, N = hidden_states.shape[0], weight.shape[0]
        n_compute = self.rank + self.hc
        w_gemm = weight[:n_compute]
        key = self.dispatch(M)
        self.compile(key)
        output = torch.empty(M, N, dtype=torch.bfloat16, device=hidden_states.device)
        out_gemm = output[:, :n_compute]
        if key[0] == "mma":
            self._compiled[key](hidden_states, w_gemm, out_gemm)
        else:
            self._compiled[key](hidden_states, w_gemm, out_gemm, n_compute)
        return output

_KERNELS = {}

def hc_down_silu(x: torch.Tensor, weight: torch.Tensor, rank: int, hc: int):

    prefetch = x.shape[0] <= _PREFETCH_MAX_M
    key = (rank, hc, weight.shape[1], prefetch, _PDL_EARLY)
    if key not in _KERNELS:
        _KERNELS[key] = HcDownSiluGemm(rank, hc, weight.shape[1], prefetch_pdl_weights=prefetch, pdl_early=_PDL_EARLY)
    out = _KERNELS[key](x, weight)
    return out[:, :rank], out[:, rank: rank + hc]

def _pad16(w_down: torch.Tensor, rank: int, hc: int) -> torch.Tensor:
    pad = (-(rank + hc)) % 16
    if w_down.shape[0] == rank + hc + pad:
        return w_down
    return torch.cat([w_down[: rank + hc], w_down.new_zeros(pad, w_down.shape[1])])

def down_and_inject(xn, w_down, w_padded, rank, hc, use_combine=True, linear=F.linear):

    if not use_combine:
        return hc_silu(linear(xn, w_down), hc), None
    if w_padded is None:
        w_padded = w_down
    if xn.shape[1] % 8 == 0 and w_down.dtype == torch.bfloat16 and 1 <= xn.shape[0] <= MAX_FUSED_M:
        return hc_down_silu(xn, w_padded, rank, hc)

    d = linear(xn, _pad16(w_padded, rank, hc))
    return hc_silu(d[:, :rank].contiguous(), hc), d[:, rank: rank + hc]

def up_gate_mix(lowrank, xn, w_up, hc, linear=F.linear):

    gate = linear(lowrank, w_up)
    return hc_gate_mix(xn, gate, hc)

def mix(hidden, norm_w, w_down, w_padded, w_up, rank, hc, eps, use_combine=True, linear=F.linear):
    xn = grouped_gemma_rmsnorm(hidden, norm_w, eps, hc)
    lowrank, inj = down_and_inject(xn, w_down, w_padded, rank, hc, use_combine, linear)
    return hidden, up_gate_mix(lowrank, xn, w_up, hc, linear), inj

def combine_and_mix(hidden, block, inj, norm_w, w_down, w_padded, w_up, rank, hc, eps, use_combine=True,
                    linear=F.linear):
    hidden, xn = hc_combine_norm(hidden, block, inj, norm_w, eps, hc)
    lowrank, new_inj = down_and_inject(xn, w_down, w_padded, rank, hc, use_combine, linear)
    return hidden, up_gate_mix(lowrank, xn, w_up, hc, linear), new_inj
