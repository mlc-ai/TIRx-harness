# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Flash-Next cublas131."""

import ctypes
import os
import threading

import torch

_OP_N, _OP_T = 0, 1
_CUDA_R_16BF = 14
_COMPUTE_32F = 68
_GEMM_DEFAULT_TENSOR_OP = 99
_DEFAULT_MATH = 0
_LOCK = threading.Lock()
_LIB = None
_HANDLES = {}

def _load():
    global _LIB
    if _LIB is not None:
        return _LIB
    dll = ctypes.CDLL("libcublas.so.13")
    def fn(name, *argtypes):
        f = getattr(dll, name)
        f.restype = ctypes.c_int
        f.argtypes = list(argtypes)
        return f

    vp, i, sz = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    lib = dict(
        create=fn("cublasCreate_v2", ctypes.POINTER(vp)),
        set_stream=fn("cublasSetStream_v2", vp, vp),
        set_workspace=fn("cublasSetWorkspace_v2", vp, vp, sz),
        set_math=fn("cublasSetMathMode", vp, i),
        version=fn("cublasGetVersion_v2", vp, ctypes.POINTER(i)),
        gemm_ex=fn("cublasGemmEx", vp, i, i, i, i, i, vp, vp, i, i, vp, i, i, vp, vp, i, i, i, i),
    )
    _LIB = lib
    return lib

def _handle(device: torch.device):
    key = device.index
    st = _HANDLES.get(key)
    if st is None:
        with _LOCK:
            st = _HANDLES.get(key)
            if st is None:
                lib = _load()
                with torch.cuda.device(device):
                    h = ctypes.c_void_p()
                    rc = lib["create"](ctypes.byref(h))
                    if rc:
                        raise RuntimeError(f"cublasCreate (13.1) failed: {rc}")

                    ws_bytes = int(os.environ.get("FLASH_NEXT_CUBLAS131_WS", str(4096 * 8 * 1024)))
                    ws = torch.empty(max(ws_bytes, 1), dtype=torch.uint8, device=device)
                    ver = ctypes.c_int()
                    lib["version"](h, ctypes.byref(ver))
                    st = dict(h=h, ws=ws, ws_bytes=ws_bytes, version=ver.value, stream=None)
                    _HANDLES[key] = st
    return st

def version(device=None) -> int:
    return _handle(torch.device(device or torch.device("cuda", torch.cuda.current_device())))["version"]

def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:

    assert x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.dim() == 2 and w.dim() == 2
    m, k = x.shape
    n = w.shape[0]
    assert w.shape[1] == k and w.stride(1) == 1 and w.stride(0) == k
    if x.stride(1) != 1 or (m > 1 and x.stride(0) < k):
        x = x.contiguous()
    out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    if m == 0 or n == 0:
        return out
    if k == 0:
        return out.zero_()
    lib = _load()
    st = _handle(x.device)
    h = st["h"]
    stream = torch.cuda.current_stream(x.device).cuda_stream
    if st["stream"] != stream:
        lib["set_stream"](h, ctypes.c_void_p(stream))
        lib["set_workspace"](h, ctypes.c_void_p(st["ws"].data_ptr()), ctypes.c_size_t(st["ws_bytes"]))
        st["stream"] = stream
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    ldb = x.stride(0) if m > 1 else k
    lib["set_math"](h, _DEFAULT_MATH)
    rc = lib["gemm_ex"](h, _OP_T, _OP_N, n, m, k, ctypes.byref(alpha), ctypes.c_void_p(w.data_ptr()), _CUDA_R_16BF,
                        k, ctypes.c_void_p(x.data_ptr()), _CUDA_R_16BF, ldb, ctypes.byref(beta),
                        ctypes.c_void_p(out.data_ptr()), _CUDA_R_16BF, n, _COMPUTE_32F, _GEMM_DEFAULT_TENSOR_OP)
    if rc:
        raise RuntimeError(f"cublasGemmEx (13.1) failed: {rc} (m={m} n={n} k={k} ldb={ldb})")
    return out
