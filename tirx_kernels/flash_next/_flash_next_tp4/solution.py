# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

from __future__ import annotations

from .build import binaries

import torch
import torch.distributed as dist

HERE = binaries()
from tirx_kernels.flash_next._flash_next_tp4.launch import Kernel
from tirx_kernels.flash_next._flash_next_tp4 import gemv as GV
from tirx_kernels.flash_next._flash_next_tp4 import arnorm as ARN
from tirx_kernels.flash_next._flash_next_tp4 import moe as MOE

GV.PREFETCH = True
GV.ROUTER_BD = True
GV.ROUTER_BD_MAX_T = 4

from .runtime import model as M
from .runtime import vllm_gdn as VG
from .runtime import vllm_qsa as VQ

BF16 = torch.bfloat16
AR_MAX_T = 64
GATE_FIRST_MIN_T = 5

import os as _os

START_MODE = _os.environ.get("EXACT_V25_START", "fork_event")
FUSE_AR = True
PUSH_GEMV = True
FIN_IN_AR = _os.environ.get("EXACT_V33_FIN", "1") == "1"
GV.ROUTER_B3 = _os.environ.get("EXACT_V34_B3", "1") == "1"
GV.ROUTER_BD_MAX_T = int(_os.environ.get("EXACT_V34_BD_MAX_T", "4"))
MOE_OWN = _os.environ.get("EXACT_V37_MOE", "1") == "1"
MOE_OWN_MIN_T = int(_os.environ.get("EXACT_V37_MOE_MIN_T", "1"))
ROUTER_PF = _os.environ.get("EXACT_V58_RPF", "0") == "1"
GATE3 = _os.environ.get("EXACT_V59_GATE3", "1") == "1"
GATE3_MAX_T = int(_os.environ.get("EXACT_V59_GATE3_MAX_T", "4"))

SIDE_LATE_MIN_T = int(_os.environ.get("EXACT_V59_SIDE_LATE_MIN_T", "99"))

FMA_PF_TILES = int(_os.environ.get("EXACT_V61_FMA_PF", "10"))

def _patch_fma_prefetch(n):

    import importlib

    pkg = getattr(M.VH, "__package__", None)
    mod = importlib.import_module(f"{pkg}.vllm_cute_hc_fma" if pkg else "vllm_cute_hc_fma")
    cls = mod.HcDownSiluFma
    orig = getattr(cls, "_v61_orig_init", cls.__init__)

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.main_prefetch_tiles = min(self.main_tiles, n)

    cls._v61_orig_init = orig
    cls.__init__ = init

if FMA_PF_TILES != 8:
    _patch_fma_prefetch(FMA_PF_TILES)

def _lin(x, w):

    if GV.supported(x, w):
        return GV.gemv(x, w)
    return M.linear(x, w)

AG_MAX_T = 16

from .runtime import cublas131 as C131

def _install_gdn_mtp_pdl():
    import hashlib as _hl
    import json as _js

    VGM = M.VGM
    cubin = HERE / "gdn_mtp_pdl.sm_107a.cubin"
    meta = HERE / "gdn_mtp_pdl.json"
    if not (cubin.exists() and meta.exists()):
        return False
    blob = cubin.read_bytes()
    if _hl.sha256(blob).hexdigest() != _js.loads(meta.read_text())["cubin_sha256"]:
        raise RuntimeError("gdn_mtp_pdl.sm_107a.cubin does not match gdn_mtp_pdl.json")
    mods = {}

    def _module(device):
        key = device.index
        if key in mods:
            return mods[key]
        from cuda.bindings import driver as cu

        torch.cuda.init()
        VGM._check(cu.cuInit(0))
        with torch.cuda.device(device):
            torch.cuda.current_stream(device)
            ctx = VGM._check(cu.cuDevicePrimaryCtxRetain(VGM._check(cu.cuDeviceGet(device.index))))
            VGM._check(cu.cuCtxSetCurrent(ctx))
            mod = VGM._check(cu.cuModuleLoadData(blob))
            fns = {n: VGM._check(cu.cuModuleGetFunction(mod, n.encode())) for n in ("gdn_mtp_update", "gdn_mtp_norm")}
        mods[key] = (mod, fns)
        return mods[key]

    def _launch(fn, grid, block, args, types, device):
        from cuda.bindings import driver as cu

        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream(device).cuda_stream)
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        VGM._check(cu.cuLaunchKernelEx(cfg, fn, (tuple(args), tuple(types)), 0))

    VGM._module = _module
    VGM._launch = _launch
    return True

_GDN_MTP_PDL = _install_gdn_mtp_pdl()

GDN_FUSED = _os.environ.get("EXACT_V62_GDN_FUSED", "1") == "1"

def _install_gdn_mtp_fused():
    import ctypes
    import hashlib as _hl
    import json as _js

    VGM = M.VGM
    cubin = HERE / "gdn_mtp_fused.sm_107a.cubin"
    meta = HERE / "gdn_mtp_fused.json"
    if not (GDN_FUSED and cubin.exists() and meta.exists()):
        return False
    blob = cubin.read_bytes()
    if _hl.sha256(blob).hexdigest() != _js.loads(meta.read_text())["cubin_sha256"]:
        raise RuntimeError("gdn_mtp_fused.sm_107a.cubin does not match gdn_mtp_fused.json")
    fns = {}
    orig = VGM.fused_gdn_decode_post_conv_mtp
    P, I64, I32, F32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_float

    def _fn(device):
        if device.index not in fns:
            from cuda.bindings import driver as cu

            torch.cuda.init()
            VGM._check(cu.cuInit(0))
            with torch.cuda.device(device):
                torch.cuda.current_stream(device)
                ctx = VGM._check(cu.cuDevicePrimaryCtxRetain(VGM._check(cu.cuDeviceGet(device.index))))
                VGM._check(cu.cuCtxSetCurrent(ctx))
                mod = VGM._check(cu.cuModuleLoadData(blob))
                fns[device.index] = (mod, VGM._check(cu.cuModuleGetFunction(mod, b"gdn_mtp_fused")))
        return fns[device.index][1]

    def fused_op(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens, state, output_gate,
                 norm_weight, out, scale, norm_eps, output_gate_activation="sigmoid", sumsq=None):

        from cuda.bindings import driver as cu

        dev = mixed_qkv.device
        T, HV, V = out.shape
        K = state.shape[-1]
        H = (mixed_qkv.shape[-1] - HV * V) // (2 * K)
        N = cu_seqlens.numel() - 1
        if not (K == 128 and V == 128 and HV % H == 0 and mixed_qkv.shape[-1] == 2 * H * K + HV * V
                and mixed_qkv.dtype == BF16 and mixed_qkv.stride(1) == 1 and a.dtype == b.dtype == BF16
                and a.stride(1) == 1 and b.stride(1) == 1 and state.dtype == torch.float32 and state.stride(3) == 1
                and state.stride(2) == K and state.stride(1) == V * K and state_indices.dtype == torch.int32
                and state_indices.stride(1) == 1 and cu_seqlens.dtype == torch.int32
                and num_accepted_tokens.dtype == torch.int32 and out.is_contiguous() and out.dtype == BF16
                and output_gate.dtype == BF16 and output_gate.stride(2) == 1 and output_gate.stride(1) == V
                and norm_weight.dtype == BF16 and norm_weight.is_contiguous()
                and output_gate_activation in ("sigmoid", "silu")):
            return orig(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens, state,
                        output_gate, norm_weight, out, scale, norm_eps, output_gate_activation, sumsq)
        A_log = A_log.float().contiguous()
        dt_bias = dt_bias.float().contiguous()
        cu_seqlens = cu_seqlens.contiguous()
        num_accepted_tokens = num_accepted_tokens.contiguous()
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = N, HV, VGM.NSPLIT
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 256, 1, 1
        cfg.sharedMemBytes = 0
        cfg.hStream = cu.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        args = [mixed_qkv.data_ptr(), mixed_qkv.stride(0), a.data_ptr(), a.stride(0), b.data_ptr(), b.stride(0),
                A_log.data_ptr(), dt_bias.data_ptr(), state_indices.data_ptr(), state_indices.stride(0),
                state_indices.shape[1], cu_seqlens.data_ptr(), num_accepted_tokens.data_ptr(), state.data_ptr(),
                state.stride(0), out.data_ptr(), H, HV, float(scale), output_gate.data_ptr(), output_gate.stride(0),
                norm_weight.data_ptr(), float(norm_eps), 1 if output_gate_activation == "sigmoid" else 0]
        types = [P, I64, P, I64, P, I64, P, P, P, I64, I32, P, P, P, I64, P, I32, I32, F32, P, I64, P, F32, I32]
        VGM._check(cu.cuLaunchKernelEx(cfg, _fn(dev), (tuple(args), tuple(types)), 0))
        return out

    VGM.fused_gdn_decode_post_conv_mtp = fused_op
    return True

_GDN_MTP_FUSED = _install_gdn_mtp_fused()

VG._LAUNCH_PDL_DECODE = True
VQ._LAUNCH_PDL = True

FLA_PW = _os.environ.get("EXACT_V65_FLA_PW", "1") == "1"
if FLA_PW:
    from tirx_kernels.flash_next._flash_next_tp4 import gdn_decode_pw as _GDPW

    VG.fused_recurrent_gated_delta_rule_packed_decode = _GDPW.fused_recurrent_gated_delta_rule_packed_decode

CONV_PW = _os.environ.get("EXACT_V66_CONV_PW", "1") == "1"
if CONV_PW:
    from tirx_kernels.flash_next._flash_next_tp4 import conv_pw as _CPW

    VG.causal_conv1d_update = _CPW.causal_conv1d_update

HC_STAGES = int(_os.environ.get("EXACT_V67_HC_STAGES", "7"))
if HC_STAGES > 0:
    for _m in range(5, 17):
        _sk, _st, _tn = M.VH._SM100F_TUNED_SPLITK[_m]
        M.VH._SM100F_TUNED_SPLITK[_m] = (_sk, HC_STAGES, _tn)

HC_BPF = _os.environ.get("EXACT_V67_HC_BPF", "1") == "1"
if HC_BPF:
    import importlib as _il

    from tirx_kernels.flash_next._flash_next_tp4 import hc_mma_pw as _HCPW

    _pkg = getattr(M.VH, "__package__", None)
    _mma_mod = _il.import_module(f"{_pkg}.vllm_cute_hc_mma" if _pkg else "vllm_cute_hc_mma")
    _mma_mod.HcDownSiluMma = _HCPW.HcDownSiluMma

LN_PW = _os.environ.get("EXACT_V69_LN_PW", "1") == "1"
if LN_PW:
    from tirx_kernels.flash_next._flash_next_tp4 import ln_pw as _LNPW

QSA_PW = _os.environ.get("EXACT_V70_QSA_PW", "1") == "1"
if QSA_PW:
    from tirx_kernels.flash_next._flash_next_tp4 import qsa_prep_pw as _QPPW

M.VH._LAUNCH_PDL = True
M.VP._LAUNCH_PDL = True
VG._LAUNCH_PDL = True

M.VH._PDL_EARLY = True
M.VH._W_EARLY = True
M.VH._PREFETCH_MAX_M = 4

VG._CONV_EARLY = True

class SideGemm:

    def __init__(self, device, stream):
        import ctypes
        import os

        self.lib = C131._load()
        self.h = ctypes.c_void_p()
        with torch.cuda.device(device):
            rc = self.lib["create"](ctypes.byref(self.h))
        if rc:
            raise RuntimeError(f"cublasCreate (13.1) failed: {rc}")
        ws_bytes = int(os.environ.get("FLASH_NEXT_CUBLAS131_WS", str(4096 * 8 * 1024)))
        assert ws_bytes == C131._handle(device)["ws_bytes"]
        self.ws = torch.empty(max(ws_bytes, 1), dtype=torch.uint8, device=device)
        self.lib["set_stream"](self.h, ctypes.c_void_p(stream.cuda_stream))
        self.lib["set_workspace"](self.h, ctypes.c_void_p(self.ws.data_ptr()), ctypes.c_size_t(ws_bytes))
        self.stream = stream

    def into(self, x, w, out):
        import ctypes

        assert x.dtype == BF16 and w.dtype == BF16 and x.dim() == 2 and w.dim() == 2 and w.is_contiguous()
        assert torch.cuda.current_stream(x.device).cuda_stream == self.stream.cuda_stream
        m, k = x.shape
        n = w.shape[0]
        if x.stride(1) != 1 or (m > 1 and x.stride(0) < k):
            x = x.contiguous()
        assert out.shape == (m, n) and out.is_contiguous() and out.dtype == BF16
        alpha, beta = ctypes.c_float(1.0), ctypes.c_float(0.0)
        ldb = x.stride(0) if m > 1 else k
        self.lib["set_math"](self.h, C131._DEFAULT_MATH)
        rc = self.lib["gemm_ex"](self.h, C131._OP_T, C131._OP_N, n, m, k, ctypes.byref(alpha),
                                 ctypes.c_void_p(w.data_ptr()), C131._CUDA_R_16BF, k, ctypes.c_void_p(x.data_ptr()),
                                 C131._CUDA_R_16BF, ldb, ctypes.byref(beta), ctypes.c_void_p(out.data_ptr()),
                                 C131._CUDA_R_16BF, n, C131._COMPUTE_32F, C131._GEMM_DEFAULT_TENSOR_OP)
        if rc:
            raise RuntimeError(f"cublasGemmEx (13.1) failed: {rc}")
        return out

class LamportTP(M.TP):

    def __init__(self, rank, world, group, device, hidden, max_t=AR_MAX_T):
        super().__init__(rank, world, group)
        import torch.distributed._symmetric_memory as symm_mem

        g = group if group is not None else dist.group.WORLD
        assert world == 4 and hidden == 2560
        self.hidden, self.max_t, self.cap = hidden, max_t, max_t * hidden
        self.buf = symm_mem.empty(2 * world * self.cap, dtype=torch.float32, device=device)
        self.buf.fill_(-0.0)
        hdl = symm_mem.rendezvous(self.buf, g.group_name)
        ptrs = [int(p) for p in hdl.buffer_ptrs]
        assert len(ptrs) == world and ptrs[rank] == self.buf.data_ptr()
        self.peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        dist.barrier(group=g)
        self.k_sum = Kernel("ar_sum_bf16", device)
        self.k_moe = Kernel("ar_moe_bf16", device)
        self.parity = 0
        self._pad_in = torch.zeros(1, hidden, dtype=BF16, device=device)

    def _ok(self, x):
        return (self.world == 4 and x.dtype == BF16 and x.dim() == 2 and x.shape[1] == self.hidden
                and 0 < x.shape[0] <= self.max_t and x.is_contiguous())

    def _next_slot(self):
        slot = self.parity * self.world * self.cap
        self.parity ^= 1
        return slot

    def _launch(self, kern, T, **kw):
        out = torch.empty(T, self.hidden, dtype=BF16, device=self.peers.device)
        kern(T * (self.hidden // 512), 128, pdl=True, out=out, peers=self.peers, cap=self.cap, rank=self.rank,
             slot=self._next_slot(), **kw)
        return out

    def all_reduce_bf16_partials(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if self._ok(x):
            return self._launch(self.k_sum, x.shape[0], part=x)
        return super().all_reduce_bf16_partials(x)

    def init_all_gather(self, vl, max_t=AG_MAX_T):

        import torch.distributed._symmetric_memory as symm_mem

        g = self.group if self.group is not None else dist.group.WORLD
        dev = self.peers.device
        self.vl, self.ag_max_t, self.gcap = vl, max_t, max_t * vl
        self.gbuf = symm_mem.empty(2 * self.world * self.gcap, dtype=torch.int32, device=dev)
        self.gbuf.zero_()
        gh = symm_mem.rendezvous(self.gbuf, g.group_name)
        gptrs = [int(p) for p in gh.buffer_ptrs]
        assert len(gptrs) == self.world and gptrs[self.rank] == self.gbuf.data_ptr()
        self.gpeers = torch.tensor(gptrs, dtype=torch.int64, device=dev)
        self.gparity = 0
        self.k_ag = Kernel("ag_logits_f32", dev)
        torch.cuda.synchronize(dev)
        dist.barrier(group=g)

    def all_gather_f32(self, local: torch.Tensor) -> torch.Tensor:

        ok = (getattr(self, "k_ag", None) is not None and self.world == 4 and local.dtype == BF16
              and local.dim() == 2 and local.shape[1] == self.vl and 0 < local.shape[0] <= self.ag_max_t
              and self.vl % 4 == 0)
        if not ok:
            return self.all_gather_last(local).float()
        local = local.contiguous()
        T = local.shape[0]
        out = torch.empty(T, self.world * self.vl, dtype=torch.float32, device=local.device)
        slot = self.gparity * self.world * self.gcap
        self.gparity ^= 1
        n4 = T * self.vl // 4
        self.k_ag(-(-n4 // 128), 128, pdl=True, out=out, part=local, peers=self.gpeers, cap=self.gcap,
                  rank=self.rank, slot=slot, vl=self.vl, n4=n4)
        return out

    def all_reduce_moe(self, sout, glog, y):

        T = sout.shape[0]
        if (self._ok(sout) and self._ok(y) and y.shape[0] == T and glog.dtype == BF16 and glog.numel() == T
                and glog.is_contiguous()):
            return self._launch(self.k_moe, T, sout=sout, glog=glog, y=y)
        return self.all_reduce_bf16_partials(torch.sigmoid(glog) * sout + y)

    def even_out(self):

        if self.parity:
            self._launch(self.k_sum, 1, part=self._pad_in)

def _routed_moe_nofin(x, router_logits, g1, g2, ip, num_experts, top_k):

    fi = M.VM.flashinfer073()
    from flashinfer.fused_moe.core import ActivationType

    out = fi.fused_moe.trtllm_bf16_moe(
        routing_logits=router_logits, routing_bias=None, hidden_states=x, gemm1_weights=g1, gemm2_weights=g2,
        num_experts=num_experts, top_k=top_k, n_group=None, topk_group=None, intermediate_size=ip,
        local_expert_offset=0, local_num_experts=num_experts, routed_scaling_factor=None, routing_method_type=4,
        activation_type=ActivationType.Swiglu.value, tune_max_num_tokens=8192, do_finalize=False)
    return out[0], out[1], out[2]

class PendingAR:

    __slots__ = ("part", "glog", "y", "slots", "T", "fin")

    def __init__(self, part, glog=None, y=None, slots=None, T=None, fin=None):
        self.part, self.glog, self.y = part, glog, y
        self.fin = fin
        self.slots, self.T = slots, T

class DeferTP(LamportTP):

    defer = False
    arn = None

    def all_reduce_bf16_partials(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if self.defer and self.arn is not None and self._ok(x) and x.shape[0] <= self.arn.max_t:
            return PendingAR(x)
        return super().all_reduce_bf16_partials(x)

    def all_reduce_moe(self, sout, glog, y):
        T = sout.shape[0]
        if (self.defer and self.arn is not None and self._ok(sout) and self._ok(y) and y.shape[0] == T
                and T <= self.arn.max_t and glog.dtype == BF16 and glog.numel() == T and glog.is_contiguous()):
            return PendingAR(sout, glog.view(T), y)
        return super().all_reduce_moe(sout, glog, y)

    def materialize(self, b):
        if isinstance(b, PendingAR):
            return self.arn.run_plain(b.part, b.glog, b.y, pushed=b.slots, T=b.T, fin=b.fin)
        return b

class ExactV4Rank(M.FlashNextRank):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.k_silu = Kernel("silu_mul_bf16", self.device)
        self.side = torch.cuda.Stream(self.device)
        self.side_gemm = SideGemm(self.device, self.side) if M._GEMM == "cublas131" else None
        self.pro = torch.cuda.Stream(self.device)
        self.pro_gemm = SideGemm(self.device, self.pro) if M._GEMM == "cublas131" else None
        self.side3 = torch.cuda.Stream(self.device)
        self.side3_gemm = SideGemm(self.device, self.side3) if (M._GEMM == "cublas131" and GATE3) else None

    def _hc_combine_and_mix(self, key, x, block, inj, use_combine=True):
        if isinstance(block, PendingAR):
            cfg, W = self.cfg, self.W
            arn = self.tp.arn
            wn = W[key + ".norm"]
            if (arn.ok(x.shape[0], cfg.hc, x.shape[1] // cfg.hc, x, wn) and x.shape[1] == cfg.hc * cfg.hidden
                    and (inj is None or (inj.shape == (x.shape[0], cfg.hc) and inj.stride(1) == 1))):

                x, xn = arn.run(x, inj, wn, cfg.eps, cfg.hc, block.part, block.glog, block.y, pushed=block.slots,
                                fin=block.fin, pf=self._next_pf(key))
                lowrank, new_inj = self._hc_down(key, xn, use_combine)
                return x, M.VH.up_gate_mix(lowrank, xn, W[key + ".up"], cfg.hc, M.linear), new_inj
            block = self.tp.materialize(block)
        return super()._hc_combine_and_mix(key, x, block, inj, use_combine)

    def _next_pf(self, key):

        if not ROUTER_PF or not key.endswith(".mhc"):
            return None
        w = self.W.get(key[: -len(".mhc")] + ".router")
        return w if ARN.pf_ok(w) and GV.ROUTER_B3 else None

    def _lin_ar(self, x, w):

        tp = self.tp
        arn = getattr(tp, "arn", None)
        if (PUSH_GEMV and arn is not None and getattr(tp, "defer", False) and GV.supported(x, w)
                and w.shape[0] == arn.hidden and 0 < x.shape[0] <= arn.max_t):
            T = x.shape[0]
            slots = arn._next(T)
            GV.gemv_push(x, w, arn.ptrs, slots[0], arn.cap, arn.rank)
            return PendingAR(None, slots=slots, T=T)
        return tp.all_reduce_bf16_partials(_lin(x, w))

    def _hc_down(self, key, xn, use_combine=True):
        cfg, W = self.cfg, self.W
        wp = None
        if use_combine:
            c = self.__dict__.setdefault("_hc_pad", {})
            wp = c.get(key)
            if wp is None:
                wp = c[key] = M.VH._pad16(W[key + ".down"], cfg.hc_lowrank, cfg.hc).contiguous()
        return M.VH.down_and_inject(xn, W[key + ".down"], wp, cfg.hc_lowrank, cfg.hc, use_combine, M.linear)

    def _moe(self, i, x):
        cfg, W = self.cfg, self.W
        if not (M._MOE_IMPL == "vllm" and cfg.norm_topk and M._MOE_COMBINE == "vllm"
                and isinstance(self.tp, LamportTP) and self.side_gemm is not None and x.shape[0] <= AR_MAX_T):
            return super()._moe(i, x)
        T = x.shape[0]
        w13, w2, wg = W[f"L{i}.sw13"], W[f"L{i}.sw2"], W[f"L{i}.sgate"]
        si = w13.shape[0] // 2
        sout = torch.empty(T, w2.shape[0], dtype=BF16, device=x.device)
        glog = torch.empty(T, 1, dtype=BF16, device=x.device)
        main = torch.cuda.current_stream(x.device)
        logits = None
        if T >= SIDE_LATE_MIN_T and GV.router_supported(x, W[f"L{i}.router"]):
            logits = GV.router(x, W[f"L{i}.router"])
        self.side.wait_stream(main)
        gate_first = T >= GATE_FIRST_MIN_T
        gate3 = GATE3 and T <= GATE3_MAX_T and self.side3_gemm is not None
        with torch.cuda.stream(self.side):
            if gate_first and not gate3:
                self.side_gemm.into(x, wg, glog)
            sh = self.side_gemm.into(x, w13, torch.empty(T, 2 * si, dtype=BF16, device=x.device))
            sact = torch.empty(T, si, dtype=BF16, device=x.device)
            n = T * si
            self.k_silu(-(-n // 128), 128, pdl=True, out=sact, sh=sh, si=si, ld=sh.stride(0), n=n)
            self.side_gemm.into(sact, w2, sout)
            if not gate_first and not gate3:
                self.side_gemm.into(x, wg, glog)
        if gate3:
            self.side3.wait_stream(main)
            with torch.cuda.stream(self.side3):
                self.side3_gemm.into(x, wg, glog)
        fin = self._moe_fi_nofin(i, x, sout, glog, logits)
        if fin is not None:
            main.wait_stream(self.side)
            if gate3:
                main.wait_stream(self.side3)
            return PendingAR(sout, glog.view(T), None, fin=fin)
        y = self._moe_fi(i, x, logits)
        main.wait_stream(self.side)
        if gate3:
            main.wait_stream(self.side3)
        return self.tp.all_reduce_moe(sout, glog, y.to(BF16))

    def _moe_fi_nofin(self, i, x, sout, glog, logits=None):
        cfg, W, tp = self.cfg, self.W, self.tp
        arn = getattr(tp, "arn", None)
        wr = W[f"L{i}.router"]
        T, H = sout.shape
        if not (FIN_IN_AR and arn is not None and getattr(tp, "defer", False) and GV.router_supported(x, wr)
                and 0 < T <= arn.max_t and H == arn.hidden and tp._ok(sout) and glog.dtype == BF16
                and glog.numel() == T and glog.is_contiguous() and 4 < cfg.topk <= 16 and -(-H // 256) * T < 1184
                and H % 8 == 0):
            return None
        w13, w2 = W[f"L{i}.w13"], W[f"L{i}.w2"]
        xc = x.contiguous()
        if MOE_OWN and T >= MOE_OWN_MIN_T and w13.shape[0] == cfg.experts and MOE.supported(xc, w13, w2, cfg.topk):
            M.VM.flashinfer073()
            logits = GV.router(x, wr) if logits is None else logits
            fc2, expw, perm = MOE.routed_nofin(xc, logits, w13, w2, cfg.topk)
        else:
            fi = self.__dict__.setdefault("_fi_moe", {})
            if i not in fi:
                fi[i] = M.VM.prepare_weights(w13, w2)
            g1, g2, ip = fi[i]
            logits = GV.router(x, wr) if logits is None else logits
            fc2, expw, perm = _routed_moe_nofin(xc, logits, g1, g2, ip, cfg.experts, cfg.topk)
        if not ARN.fin_supported(T, H, cfg.topk, fc2, expw, perm):
            raise RuntimeError(f"hv2 item 38: unexpected unfinalized MoE outputs {tuple(fc2.shape)} "
                               f"{fc2.stride()} {expw.dtype} {tuple(expw.shape)} {perm.dtype} {tuple(perm.shape)}")
        return fc2, expw, perm, cfg.topk

    def _moe_fi(self, i, x, logits=None):
        cfg, W = self.cfg, self.W
        wr = W[f"L{i}.router"]
        if not GV.router_supported(x, wr):
            return super()._moe_fi(i, x)
        fi = self.__dict__.setdefault("_fi_moe", {})
        if i not in fi:
            fi[i] = M.VM.prepare_weights(W[f"L{i}.w13"], W[f"L{i}.w2"])
        g1, g2, ip = fi[i]
        logits = GV.router(x, wr) if logits is None else logits
        return M.VM.routed_moe(x.contiguous(), logits, g1, g2, ip, cfg.experts, cfg.topk)

    def _qsa_packed(self, st, T, budget, ratio, device):
        packed = st.get("qsa_packed")
        if packed is None:
            k = budget // ratio
            cols = st["qsa_cols"]
            vis = st["visible32"].clamp(max=cols)
            col = torch.arange(k, dtype=torch.int32, device=device)
            blocks = torch.where(col[None, :] < vis[:, None], col[None, :], -1).to(torch.int32).contiguous()
            packed = torch.empty(T, budget + ratio, dtype=torch.int32, device=device)
            VQ.expand_qsa_block_indices(blocks, st["logical_pos"], st["visible32"], ratio, budget, packed)
            st["qsa_packed"] = packed
        return packed

    def _qsa_vllm(self, i, x, st):
        if not st.get("qsa_dense"):
            return super()._qsa_vllm(i, x, st)
        cfg, W = self.cfg, self.W
        B, Q = st["B"], st["Q"]
        T = B * Q
        nh, hd = self.local_heads, cfg.head_dim
        ih, idim, ratio, budget = cfg.idx_heads, cfg.idx_dim, cfg.idx_ratio, cfg.idx_budget
        proj = _lin(x, W[f"L{i}.in_proj"])
        o = nh * 2 * hd + 2 * hd
        qkv = proj[:, :o]
        iq = proj[:, o : o + ih * idim]
        raw = proj[:, o + ih * idim : o + (ih + 1) * idim]
        kv_view = st["views"][(i, "kv")]
        cmp4 = st["views"][(i, "cmp")]
        ring = st["views"][(i, "raw")][:, :, 0]
        cs = self.__dict__.get("_cos_sin")
        if cs is None:
            cs = self._cos_sin = torch.cat([self.rope.cos, self.rope.sin], -1).contiguous()
        q_idx = torch.empty(T, ih, idim, dtype=BF16, device=x.device)
        q, gate = (_QPPW.qsa_prepare if QSA_PW else VQ.qsa_prepare)(
            iq, raw, st["pos3"] if cfg.mrope_section else st["logical_pos"], cs, W[f"L{i}.iq_norm"], W[f"L{i}.ik_norm"],
            cfg.eps, q_idx, ring, st["raw_slots"], st["raw_table32"], st["qsl32"], st["logical_pos"], cmp4[:, :, 0],
            st["cmp_slots"], st["k_work"], compress_ratio=ratio, mrope_section=cfg.mrope_section or None,
            rope_pos_offset=idim, main_qkv=qkv, main_q_norm_weight=W[f"L{i}.q_norm"],
            main_k_norm_weight=W[f"L{i}.k_norm"], main_eps=cfg.eps, main_kv_cache=kv_view.transpose(1, 2),
            main_slot_mapping=st["kv_slots"], main_k_scale=1.0, main_v_scale=1.0)
        if "qsa_cols" not in st:
            st["qsa_cols"] = st["attn_table32"].shape[1] * cmp4.shape[1]
        packed = self._qsa_packed(st, T, budget, ratio, x.device)
        zb = st.get("qsa_attn_zero")
        if zb is not None and zb.shape[1:] == (T, nh, hd):
            attn = zb[self._attn_ordinal(i)]
        else:
            attn = torch.zeros(T, nh, hd, dtype=BF16, device=x.device)
        key_cache, value_cache = kv_view.transpose(1, 2).split(hd, dim=-1)
        VQ.qsa_sparse_paged_attention(q, key_cache, value_cache, packed, st["attn_table32"], st["tok2req32"], False,
                                      attn, output_gate=gate)
        return self._lin_ar(attn.view(T, nh * hd), W[f"L{i}.o_proj"])

    def _gdn(self, i, x, st):
        cfg, W = self.cfg, self.W
        B, Q = st["B"], st["Q"]
        T = B * Q
        decode = Q == 1 and not st["spec"]
        if not (M._GDN_DECODE == "vllm" and M._GEMM == "cublas131" and st["has_initial"] is None
                and self.side_gemm is not None and T <= AR_MAX_T and (decode or (st["spec"] and M._GDN_MTP == "vllm" and Q <= M.VGM.MAXT))):
            return super()._gdn(i, x, st)
        kh, vh = self.local_k_heads, self.local_v_heads
        kd, vd = cfg.lin_k_dim, cfg.lin_v_dim
        conv_dim = 2 * kh * kd + vh * vd
        w_in = W[f"L{i}.in_proj"]
        nq = conv_dim + vh * vd
        main = torch.cuda.current_stream(x.device)
        fused = GV.gdn_in_supported(x, w_in, conv_dim, nq)
        if fused:
            mixed, z, ba = GV.gdn_in(x, w_in, conv_dim, nq)
        else:
            ba = torch.empty(T, w_in.shape[0] - nq, dtype=BF16, device=x.device)
            self.side.wait_stream(main)
            with torch.cuda.stream(self.side):
                self.side_gemm.into(x, w_in[nq:], ba)
            qkvz = _lin(x, w_in[:nq])
            mixed = qkvz[:, :conv_dim]
            z = qkvz[:, conv_dim:nq]
            if decode:
                zc = torch.empty(T, vh * vd, dtype=BF16, device=x.device)
                self.side.wait_stream(main)
                with torch.cuda.stream(self.side):
                    zc.copy_(z)
                z = zc
            else:
                main.wait_stream(self.side)
        b = ba[:, :vh]
        a = ba[:, vh:]
        g = M.gdn_group(i)
        conv_view = st["views"][(i, "conv")]
        conv_out = torch.empty(T, conv_dim, dtype=BF16, device=x.device)
        wconv = self._wconv(i)
        idx = st["conv_idx32"][g]
        if decode:
            VG.causal_conv1d_update(mixed, conv_view.transpose(-1, -2), wconv, "silu", conv_state_indices=idx,
                                    out=conv_out)
        else:
            VG.causal_conv1d_update(mixed, conv_view.transpose(-1, -2), wconv, "silu", conv_state_indices=idx,
                                    num_accepted_tokens=st["nacc32"], query_start_loc=st["qsl32"], max_query_len=Q,
                                    out=conv_out)
        ssm_view = st["views"][(i, "ssm")]
        if decode:
            if not fused:
                main.wait_stream(self.side)
            core = torch.empty(B, 1, vh, vd, dtype=BF16, device=x.device)
            VG.fused_recurrent_gated_delta_rule_packed_decode(
                conv_out, a, b, self._alog(i), W[f"L{i}.dt_bias"].contiguous(), kd**-0.5, ssm_view, core,
                st["ssm_read32"][g], use_qk_l2norm_in_kernel=True)
            return self._gdn_out(i, core.view(T, vh, vd), z, T, vh, vd, vllm_norm="pw")
        y = torch.empty(T, vh, vd, dtype=BF16, device=x.device)
        M.VGM.fused_gdn_decode_post_conv_mtp(
            conv_out, a, b, self._alog(i), self._dtb32(i), st["ssm_idx32"][g], st["qsl32"], st["nacc32"],
            ssm_view, z.view(T, vh, vd), W[f"L{i}.gnorm"], y, kd**-0.5, cfg.eps, "sigmoid")
        return self._lin_ar(y.view(T, vh * vd), W[f"L{i}.out_proj"])

    def _gdn_out(self, i, core, z, T, vh, vd, vllm_norm=False):

        if not vllm_norm:
            return super()._gdn_out(i, core, z, T, vh, vd, vllm_norm)
        cfg, W = self.cfg, self.W
        zr, xr, wn = z.reshape(T * vh, vd), core.reshape(T * vh, vd), W[f"L{i}.gnorm"]
        pw = LN_PW and vllm_norm == "pw" and zr.stride(-1) == 1 and xr.stride(-1) == 1 and wn.is_contiguous()
        norm = _LNPW.rms_norm_gated if pw else VG.rms_norm_gated
        y = norm(xr, zr, wn, cfg.eps, activation="sigmoid")
        return self._lin_ar(y.view(T, vh * vd), W[f"L{i}.out_proj"])

    def _ple_rows_fused(self, st):

        cfg, W = self.cfg, self.W
        tp2 = self.__dict__.get("tp_pro")
        tok, ctx = st["tokens"], st["ngram_context"]
        heads = cfg.ngram_ctx * cfg.heads_per_ngram
        if tp2 is None or not GV.ple_rows_supported(tok, ctx, W["ple.table"], heads):
            return None
        rows = GV.ple_rows(tok, ctx, W["ple.multipliers"], W["ple.head_sizes"], W["ple.head_offsets"],
                           W["ple.table"], self.ple_start, self.ple_rows, cfg.ngram_ctx, cfg.heads_per_ngram, cfg.eos)
        if not tp2._ok(rows):
            return None
        emb = tp2.all_reduce_bf16_partials(rows)
        tp2.even_out()
        return emb

    def _ple_kv(self, st):

        cfg, W = self.cfg, self.W
        T = st["B"] * st["Q"]
        emb = self._ple_rows_fused(st) if "ngram_ids" not in st else None
        if emb is not None:
            wk = W["ple.kv_proj"]
            out = torch.empty(T, wk.shape[0], dtype=BF16, device=emb.device)
            return self.pro_gemm.into(emb, wk, out)
        if "ngram_ids" not in st:
            st["ngram_ids"] = M.ngram_ids(st["tokens"], st["ngram_context"], st["Q"], W, cfg)
        ids = st["ngram_ids"]
        local = ids - self.ple_start
        ok = (local >= 0) & (local < self.ple_rows)
        rows = W["ple.table"][local.clamp(0, max(self.ple_rows - 1, 0))]
        rows = rows * ok[..., None].to(rows.dtype)
        emb = self.tp.all_reduce_exact(rows.reshape(T, -1).contiguous())
        wk = W["ple.kv_proj"]
        out = torch.empty(T, wk.shape[0], dtype=BF16, device=emb.device)
        return self.pro_gemm.into(emb, wk, out)

    def _attn_ordinal(self, i):
        m = self.__dict__.get("_attn_ord")
        if m is None:
            cfg = self.cfg
            m = self._attn_ord = {j: n for n, j in enumerate(j for j in range(cfg.num_layers) if cfg.is_attention(j))}
        return m[i]

    def _derive_qsa(self, st, prepared):

        cfg, views = self.cfg, st["views"]
        B, Q = st["B"], st["Q"]
        dev = st["tokens"].device
        pos = st["positions"]
        bts = [bt.long() for bt in M.block_tables_of(prepared)]
        a0 = M.first_attention_layer(cfg)
        ratio = cfg.idx_ratio
        p2 = pos.view(B, Q)
        bs = views[(a0, "kv")].shape[2]
        bt5 = bts[M.GROUP_ATTN]
        kv_block = bt5.gather(1, p2 // bs).flatten()
        kv_off = (p2 % bs).flatten()
        cap = views[(a0, "raw")].shape[1]
        per_block = views[(a0, "cmp")].shape[1]
        T = B * Q
        req = torch.arange(B, device=dev).repeat_interleave(Q)
        raw_pos = prepared["positions"]
        st["pos3"] = (raw_pos if raw_pos.dim() == 2 else pos[None, :].expand(3, T)).long()
        st["tok2req32"] = req.to(torch.int32)
        st["logical_pos"] = pos
        seq_len = p2[:, -1] + 1
        st["visible32"] = torch.minimum((pos + 1) // ratio, seq_len[req] // ratio).clamp_min(0).to(torch.int32)
        rawt = bts[M.GROUP_RAW]
        st["raw_table32"] = rawt.to(torch.int32)
        rblk = rawt[req, 0]
        rows = torch.arange(T, device=dev)
        keep = (rblk > 0) & (pos >= 0) & (rows + cap >= ((req + 1) * Q))
        st["raw_slots"] = torch.where(keep, rblk * cap + pos.remainder(cap), torch.full_like(pos, -1))
        cpos = pos // ratio
        cslot = bt5[req, (cpos // per_block).clamp_max(bt5.shape[1] - 1)] * per_block + cpos % per_block
        st["cmp_slots"] = torch.where((pos + 1).remainder(ratio) == 0, cslot, torch.full_like(pos, -1))
        nwork = seq_len // ratio - (seq_len - Q) // ratio
        nwork = nwork.clamp_min(1)
        kstart = torch.cat([nwork.new_zeros(1), nwork.cumsum(0)])
        work = torch.arange(int(B * (Q // ratio + 2)), device=dev)
        wreq = torch.searchsorted(kstart[1:], work, right=True)
        active = work < kstart[-1]
        st["k_work"] = torch.stack([torch.where(active, wreq, -1),
                                    torch.where(active, work - kstart[wreq.clamp_max(B - 1)], -1)],
                                   1).to(torch.int32).contiguous()
        st["kv_slots"] = kv_block * bs + kv_off
        st["attn_table32"] = bt5.to(torch.int32)
        if st.get("qsa_dense"):
            st["qsa_cols"] = st["attn_table32"].shape[1] * views[(a0, "cmp")].shape[1]
            self._qsa_packed(st, T, cfg.idx_budget, ratio, dev)

            n_attn = sum(1 for j in range(cfg.num_layers) if cfg.is_attention(j))
            st["qsa_attn_zero"] = torch.zeros(n_attn, T, self.local_heads, cfg.head_dim, dtype=BF16, device=dev)

    def forward(self, st):
        if not st.get("v4"):
            return super().forward(st)
        cfg, W = self.cfg, self.W
        main = torch.cuda.current_stream(self.device)
        lazy = st.pop("lazy_idx", None)
        ev_ple = torch.cuda.Event()
        ev_qsa = torch.cuda.Event()
        ev_idx = ev0 = None
        if lazy is not None and START_MODE == "idx_main":

            st.update(lazy())
            x = GV.embed_hc(st["tokens_raw"], W["embed"], cfg.hc)
            self.pro.wait_stream(main)
            with torch.cuda.stream(self.pro):
                if cfg.ple_layers:
                    st["ple_kv"] = self._ple_kv(st)
                ev_ple.record(self.pro)
            pro_pending, qsa_pending = False, True
        elif lazy is not None and START_MODE == "root_main":

            x = GV.embed_hc(st["tokens_raw"], W["embed"], cfg.hc)
            ev0 = torch.cuda.Event()
            ev0.record(main)
            pro_pending = qsa_pending = True
        elif lazy is not None:

            ev0 = torch.cuda.Event()
            ev0.record(main)
            x = GV.embed_hc(st["tokens_raw"], W["embed"], cfg.hc)
            pro_pending = qsa_pending = True
        else:
            self.pro.wait_stream(main)
            with torch.cuda.stream(self.pro):
                if cfg.ple_layers:
                    st["ple_kv"] = self._ple_kv(st)
                ev_ple.record(self.pro)
                self._derive_qsa(st, st["prepared"])
                ev_qsa.record(self.pro)
            x = W["embed"][st["tokens"]].repeat(1, cfg.hc)
            pro_pending = qsa_pending = False
        need_ple = need_qsa = True
        defer = lazy is not None and isinstance(self.tp, DeferTP) and self.tp.arn is not None
        self.tp.defer = defer

        block_out, inj = None, None
        for i in range(cfg.num_layers):
            if i in cfg.ple_layers:
                if need_ple:
                    main.wait_event(ev_ple)
                    need_ple = False
                if block_out is not None:
                    block_out = self.tp.materialize(block_out) if defer else block_out
                    x = M.VH.hc_combine(x, block_out, inj, cfg.hc)
                    block_out = inj = None
                x = self._ple(i, x, st)
            if block_out is not None:
                x, h, inj = self._hc_combine_and_mix(f"L{i}.ahc", x, block_out, inj)
            else:
                x, h, inj = self._hc_mix(f"L{i}.ahc", x)
            if pro_pending:
                self.pro.wait_event(ev0)
                with torch.cuda.stream(self.pro):
                    st.update(lazy())
                    ev_idx = torch.cuda.Event()
                    ev_idx.record(self.pro)
                    if cfg.ple_layers:
                        st["ple_kv"] = self._ple_kv(st)
                    ev_ple.record(self.pro)
                main.wait_event(ev_idx)
                pro_pending = False
            elif qsa_pending and (i >= 1 or cfg.is_attention(i)):

                with torch.cuda.stream(self.pro):
                    self._derive_qsa(st, st["prepared"])
                    ev_qsa.record(self.pro)
                qsa_pending = False
            if cfg.is_attention(i):
                if qsa_pending:
                    with torch.cuda.stream(self.pro):
                        self._derive_qsa(st, st["prepared"])
                        ev_qsa.record(self.pro)
                    qsa_pending = False
                if need_qsa:
                    main.wait_event(ev_qsa)
                    need_qsa = False
                a = self._qsa(i, h, st)
            else:
                a = self._gdn(i, h, st)
            x, h, inj = self._hc_combine_and_mix(f"L{i}.mhc", x, a, inj)
            block_out = self._moe(i, h)
        if pro_pending:
            self.pro.wait_event(ev0)
            with torch.cuda.stream(self.pro):
                st.update(lazy())
                if cfg.ple_layers:
                    st["ple_kv"] = self._ple_kv(st)
                ev_ple.record(self.pro)
        if qsa_pending:
            with torch.cuda.stream(self.pro):
                self._derive_qsa(st, st["prepared"])
                ev_qsa.record(self.pro)
        if need_ple:
            main.wait_event(ev_ple)
        if need_qsa:
            main.wait_event(ev_qsa)
        _, h, _ = self._hc_combine_and_mix("mixer", x, block_out, inj, use_combine=False)
        ev_end = None
        if defer:
            self.tp.defer = False
            ev_last = torch.cuda.Event()
            ev_last.record(main)
            self.pro.wait_event(ev_last)
            with torch.cuda.stream(self.pro):
                self.tp.arn.end_step()
                ev_end = torch.cuda.Event()
                ev_end.record(self.pro)
        h = h[st["logits_indices"]]
        local = M.linear(h, W["lm_head"])
        if isinstance(self.tp, LamportTP):
            out = self.tp.all_gather_f32(local)
        else:
            out = self.tp.all_gather_last(local).float()
        if ev_end is not None:
            main.wait_event(ev_end)
        return out

    def _ple(self, i, hidden, st):
        kv = st.get("ple_kv")
        if kv is None:
            return super()._ple(i, hidden, st)

        cfg, W = self.cfg, self.W
        Q = st["Q"]
        H, hc = cfg.hidden, cfg.hc
        gated, normed = M.VP.ple_gate(kv[:, : hc * H], kv[:, hc * H :], hidden.contiguous(), W["ple.norm_key"],
                                      W["ple.norm_query"], W["ple.norm_conv"], cfg.eps)
        conv_state = st["views"][(i, "ple")].transpose(-1, -2)
        slots = st.get("ple_slot32")
        if slots is None:
            slots = st["mamba_slot0"][M.GROUP_PLE].to(torch.int32)
        wconv = self.__dict__.get("_ple_wconv")
        if wconv is None or wconv.dtype != hidden.dtype:
            wconv = self._ple_wconv = W["ple.conv_w"].to(hidden.dtype)
        if Q == 1 and not st["spec"]:
            M.VP.ple_conv(normed, gated, conv_state, wconv, slots, hidden, mode="decode", dilation=cfg.ngram)
        else:
            M.VP.ple_conv(normed, gated, conv_state, wconv, slots, hidden, mode="spec", dilation=cfg.ngram,
                          query_start_loc=st["qsl32"], num_accepted_tokens=st["nacc32"], spec_query_len=Q)
        return gated

    def _wconv(self, i):
        c = self.__dict__.setdefault("_wconv_cache", {})
        if i not in c:
            c[i] = self.W[f"L{i}.conv_w"].to(BF16).contiguous()
        return c[i]

    def _dtb32(self, i):
        c = self.__dict__.setdefault("_dtb_cache", {})
        if i not in c:
            c[i] = self.W[f"L{i}.dt_bias"].float().contiguous()
        return c[i]

    def _alog(self, i):
        c = self.__dict__.setdefault("_alog_cache", {})
        if i not in c:
            c[i] = self.W[f"L{i}.A_log"].float().contiguous()
        return c[i]

class ExactV4Step(M.FlashNextStep):
    def __init__(self, model, prepared, cache, mode, has_initial=None):
        ctx_given = "ngram_context" in prepared
        super().__init__(model, prepared, cache, mode, has_initial)
        cfg = model.cfg

        self._src = prepared
        self._ctx_given = ctx_given
        if not ctx_given:
            self.prepared.pop("ngram_context", None)
        pos = self.prepared["positions"]
        pos = pos[0] if pos.dim() == 2 else pos
        max_pos = int(pos.max().item())
        self.qsa_dense = (max_pos + 1) // cfg.idx_ratio <= cfg.idx_budget // cfg.idx_ratio
        spec = mode in ("verify", "mtp") and self.Q > 1
        self.fast = (has_initial is None and isinstance(model.tp, LamportTP) and model.pro_gemm is not None
                     and M._HC_IMPL == M._GDN_DECODE == M._QSA_IMPL == M._PLE_IMPL == "vllm"
                     and self.B * self.Q <= AR_MAX_T and self.Q <= 4
                     and ((self.Q == 1 and not spec) or (spec and M._GDN_MTP == "vllm" and self.Q <= M.VGM.MAXT)))

    def _ngram_context(self):

        src = self._src
        if self._ctx_given:
            return src["ngram_context"]
        cfg, dev = self.model.cfg, self.model.device
        n = cfg.ngram_ctx
        rows = []
        for t in src["prefix_token_ids"]:
            if torch.is_tensor(t) and t.device == dev:
                t = t.reshape(-1)
                if t.numel() < n:
                    t = torch.cat([torch.full((n - t.numel(),), cfg.eos, dtype=t.dtype, device=dev), t])
                rows.append(t[t.numel() - n:])
            else:
                return self._host_ngram_context(src["prefix_token_ids"])
        return torch.stack([r.to(torch.int64) if r.dtype != torch.int64 else r for r in rows])

    def _host_ngram_context(self, ids):

        cfg, dev = self.model.cfg, self.model.device
        n = cfg.ngram_ctx
        buf = getattr(self, "_ctx_dev", None)
        if buf is None:
            buf = self._ctx_dev = torch.full((len(ids), n), cfg.eos, dtype=torch.int64, device=dev)
        if not torch.cuda.is_current_stream_capturing():
            vals = []
            for t in ids:
                v = [int(x) for x in torch.as_tensor(t).reshape(-1)[-n:].tolist()]
                vals.append(([cfg.eos] * n + v)[-n:])
            buf.copy_(torch.tensor(vals, dtype=torch.int64))
        return buf

    @torch.inference_mode()
    def __call__(self) -> torch.Tensor:
        self.prepared["ngram_context"] = self._ngram_context()
        if not self.fast:
            st = M.derive_inputs(self.model.cfg, self.prepared, self.views, self.mode, self.B, self.Q,
                                 self.has_initial)
            st["qsa_dense"] = self.qsa_dense
            st["conv_idx32"] = [s.to(torch.int32) for s in st["mamba_slot0"][:3]]
            st["ssm_read32"] = [s.to(torch.int32) for s in st["ssm_read"]]
            return self.model.forward(st)

        p, B, Q = self.prepared, self.B, self.Q
        dev = p["tokens"].device
        bts = M.block_tables_of(p)
        spec = self.mode in ("verify", "mtp") and Q > 1
        st = {"B": B, "Q": Q, "views": self.views, "has_initial": None, "spec": spec, "v4": True, "prepared": p,
              "qsa_dense": self.qsa_dense}
        pos_in = p["positions"]
        pos_in = pos_in[0] if pos_in.dim() == 2 else pos_in
        nacc_in = p.get("prior_num_accepted")
        li_in = p.get("logits_indices")
        packed = (GV.embed_hc_supported(p["tokens"], self.model.W["embed"])
                  and GV.step_indices_supported(p["tokens"], pos_in, bts, nacc_in, li_in, p["ngram_context"], B, Q))
        if packed:
            st["tokens_raw"] = p["tokens"]

            def lazy_idx():
                return GV.step_indices(p["tokens"], pos_in, bts, nacc_in, li_in, p["ngram_context"], B, Q, spec)

            st["lazy_idx"] = lazy_idx
            return self.model.forward(st)
        st["tokens"] = p["tokens"].long()

        def lazy_idx():
            pos = p["positions"]
            pos = (pos[0] if pos.dim() == 2 else pos).long()
            nacc = p.get("prior_num_accepted")
            nacc = torch.ones(B, dtype=torch.long, device=dev) if nacc is None else nacc.long()
            d = {"positions": pos}
            d["mamba_slot0"] = [bt[:, 0].long() for bt in bts[:4]]
            d["conv_idx32"] = [bt[:, 0].to(torch.int32).contiguous() for bt in bts[:3]]
            d["nacc32"] = nacc.to(torch.int32)
            d["qsl32"] = torch.arange(0, (B + 1) * Q, Q, dtype=torch.int32, device=dev)
            if spec:
                d["ssm_idx32"] = [bt[:, :Q].to(torch.int32).contiguous() for bt in bts[:3]]
            else:
                d["ssm_read32"] = d["conv_idx32"]
            li = p.get("logits_indices")
            d["logits_indices"] = torch.arange(B * Q, device=dev) if li is None else li.long()
            d["ngram_context"] = p["ngram_context"].long()
            return d

        st.update(lazy_idx())
        return self.model.forward(st)

_MODELS = {}

def setup(data):
    cfg = data["config"]
    cfg = cfg if isinstance(cfg, M.FlashNextConfig) else M.FlashNextConfig(cfg.get("text_config", cfg))
    key = id(data["weights"])
    if key not in _MODELS:
        _MODELS.clear()
        rank, world = int(data["rank"]), int(data["world_size"])
        model = ExactV4Rank(cfg, data["weights"], rank, world, data["device"], group=data.get("group"))
        if world == 4:
            model.tp = DeferTP(rank, world, data.get("group"), model.device, cfg.hidden)
            if FUSE_AR and cfg.hidden % cfg.hc == 0:
                model.tp.arn = ARN.ArNorm(rank, world, data.get("group"), model.device, cfg.hidden, AR_MAX_T)
            model.tp.init_all_gather(int(model.W["lm_head"].shape[0]))
            if cfg.ple_layers and cfg.ngram_ctx * cfg.heads_per_ngram * model.W["ple.table"].shape[1] == cfg.hidden:
                model.tp_pro = LamportTP(rank, world, data.get("group"), model.device, cfg.hidden)
        _MODELS[key] = model
    model = _MODELS[key]
    mode = "verify" if data.get("mode", "decode") in ("mtp", "verify") else "decode"
    step = ExactV4Step(model, data["prepared"], data["cache"], mode)
    tp = model.tp

    def run():
        out = step()
        if isinstance(tp, LamportTP):
            tp.even_out()
        return out

    return run
