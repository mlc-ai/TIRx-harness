# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Flash-Next vllm gdn mtp."""

import ctypes

import torch

NSPLIT, BV, MAXT = 4, 32, 9
_MOD = {}

def _check(res):
    from cuda.bindings import driver as cu

    err = res[0] if isinstance(res, tuple) else res
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    return res[1] if isinstance(res, tuple) and len(res) > 1 else None

def _module(device: torch.device):
    key = device.index
    if key in _MOD:
        return _MOD[key]
    from cuda.bindings import driver as cu

    from ..build import binaries

    path = binaries() / "vllm_gdn_mtp.sm_107a.cubin"
    torch.cuda.init()
    _check(cu.cuInit(0))
    with torch.cuda.device(device):
        torch.cuda.current_stream(device)
        ctx = _check(cu.cuDevicePrimaryCtxRetain(_check(cu.cuDeviceGet(device.index))))
        _check(cu.cuCtxSetCurrent(ctx))
        mod = _check(cu.cuModuleLoadData(path.read_bytes()))
        fns = {name: _check(cu.cuModuleGetFunction(mod, name.encode())) for name in ("gdn_mtp_update", "gdn_mtp_norm")}
    _MOD[key] = (mod, fns)
    return _MOD[key]

_P, _I64, _I32, _F32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_float

def _launch(fn, grid, block, args, types, device):
    from cuda.bindings import driver as cu

    stream = cu.CUstream(torch.cuda.current_stream(device).cuda_stream)
    _check(cu.cuLaunchKernel(fn, *grid, *block, 0, stream, (tuple(args), tuple(types)), 0))

def fused_gdn_decode_post_conv_mtp(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens,
                                   state, output_gate, norm_weight, out, scale, norm_eps,
                                   output_gate_activation="sigmoid", sumsq=None):
    dev = mixed_qkv.device
    T, HV, V = out.shape
    K = state.shape[-1]
    H = (mixed_qkv.shape[-1] - HV * V) // (2 * K)
    N = cu_seqlens.numel() - 1
    assert K == 128 and V == 128 and HV % H == 0 and mixed_qkv.shape[-1] == 2 * H * K + HV * V
    assert mixed_qkv.dtype == torch.bfloat16 and mixed_qkv.stride(1) == 1
    assert a.dtype == b.dtype == torch.bfloat16 and a.stride(1) == 1 and b.stride(1) == 1
    assert state.dtype == torch.float32 and state.stride(3) == 1 and state.stride(2) == K and state.stride(1) == V * K
    assert state_indices.dtype == torch.int32 and state_indices.stride(1) == 1
    assert cu_seqlens.dtype == torch.int32 and num_accepted_tokens.dtype == torch.int32
    assert out.is_contiguous() and out.dtype == torch.bfloat16
    assert output_gate.dtype == torch.bfloat16 and output_gate.stride(2) == 1 and output_gate.stride(1) == V
    assert norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
    assert output_gate_activation in ("sigmoid", "silu")
    A_log = A_log.float().contiguous()
    dt_bias = dt_bias.float().contiguous()
    cu_seqlens = cu_seqlens.contiguous()
    num_accepted_tokens = num_accepted_tokens.contiguous()
    if sumsq is None:
        sumsq = torch.empty(T, HV, NSPLIT, dtype=torch.float32, device=dev)
    _, fns = _module(dev)
    _launch(fns["gdn_mtp_update"], (N, HV, NSPLIT), (256, 1, 1), [
        mixed_qkv.data_ptr(), mixed_qkv.stride(0), a.data_ptr(), a.stride(0), b.data_ptr(), b.stride(0),
        A_log.data_ptr(), dt_bias.data_ptr(), state_indices.data_ptr(), state_indices.stride(0),
        state_indices.shape[1], cu_seqlens.data_ptr(), num_accepted_tokens.data_ptr(), state.data_ptr(),
        state.stride(0), out.data_ptr(), sumsq.data_ptr(), H, HV, float(scale)],
        [_P, _I64, _P, _I64, _P, _I64, _P, _P, _P, _I64, _I32, _P, _P, _P, _I64, _P, _P, _I32, _I32, _F32], dev)
    total = T * HV * V
    _launch(fns["gdn_mtp_norm"], ((total + 255) // 256, 1, 1), (256, 1, 1), [
        out.data_ptr(), sumsq.data_ptr(), output_gate.data_ptr(), output_gate.stride(0), norm_weight.data_ptr(),
        T, HV, float(norm_eps), 1 if output_gate_activation == "sigmoid" else 0],
        [_P, _P, _P, _I64, _P, _I32, _I32, _F32, _I32], dev)
    return out
