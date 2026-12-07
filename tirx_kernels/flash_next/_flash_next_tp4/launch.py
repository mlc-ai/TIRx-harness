# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from __future__ import annotations

import ctypes
import hashlib
import json
import re
from .build import binaries

import torch

HERE = binaries()
_CTYPES = {"int64_t": ctypes.c_int64, "int": ctypes.c_int, "int32_t": ctypes.c_int, "float": ctypes.c_float}

def _check(res):
    from cuda.bindings import driver as cu

    err = res[0] if isinstance(res, tuple) else res
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    return res[1] if isinstance(res, tuple) and len(res) > 1 else None

def _params(signature: str, symbol: str):
    body = re.search(re.escape(symbol) + r"\(([^)]*)\)", signature).group(1)
    out = []
    for p in body.split(","):
        toks = p.replace("__restrict__", " ").split()
        name = toks[-1]
        if "*" in p:
            out.append((name[:-4] if name.endswith("_ptr") else name, ctypes.c_void_p))
        else:
            out.append((name, _CTYPES[" ".join(toks[:-1])]))
    return out

class Kernel:
    def __init__(self, name: str, device: torch.device, manifest: dict | None = None):
        from cuda.bindings import driver as cu

        manifest = manifest or json.loads((HERE / "kernels.json").read_text())
        m = manifest[name]
        blob = (HERE / f"{name}.cubin").read_bytes()
        if hashlib.sha256(blob).hexdigest() != m["cubin_sha256"]:
            raise RuntimeError(f"{name}.cubin does not match kernels.json")
        symbol = m["symbols"][0]
        self.params = _params(m["signature"], symbol)
        torch.cuda.init()
        _check(cu.cuInit(0))
        with torch.cuda.device(device):
            ctx = _check(cu.cuDevicePrimaryCtxRetain(_check(cu.cuDeviceGet(device.index))))
            _check(cu.cuCtxSetCurrent(ctx))
            self.module = _check(cu.cuModuleLoadData(blob))
            self.fn = _check(cu.cuModuleGetFunction(self.module, symbol.encode()))
        self.device = device
        self.name = name

    def __call__(self, grid: int, block: int, pdl: bool = False, **kw):
        from cuda.bindings import driver as cu

        args, types = [], []
        for pname, ty in self.params:
            v = kw.pop(pname)
            args.append(v.data_ptr() if torch.is_tensor(v) else int(v))
            types.append(ty)
        if kw:
            raise TypeError(f"{self.name}: unexpected arguments {sorted(kw)}")
        stream = cu.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        if not pdl:
            _check(cu.cuLaunchKernel(self.fn, grid, 1, 1, block, 1, 1, 0, stream, (tuple(args), tuple(types)), 0))
            return

        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = stream
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        _check(cu.cuLaunchKernelEx(cfg, self.fn, (tuple(args), tuple(types)), 0))
