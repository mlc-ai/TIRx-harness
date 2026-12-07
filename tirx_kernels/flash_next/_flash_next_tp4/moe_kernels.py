# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import tirx_kernels.tirx_lite as txl

from tirx_kernels.flash_next._flash_next_tp4 import ar_kernel as AR

SILU_THREADS = 128
H = AR.H
WORLD = AR.WORLD
THREADS = AR.THREADS
SENT = AR.SENT
TIMEOUT = AR.TIMEOUT

EXPF_SRC = """
__device__ __forceinline__ float exact_expf(float x) { return expf(x); }
"""

def _expf(x):
    return txl.cuda.func_call("exact_expf", x, source_code=EXPF_SRC, return_type="float32")

def _f(op, a, b):
    out = txl.local_scalar("float32")
    txl.ptx[op](out, a, b)
    return out

def _bf16_round(x):

    bits = txl.local_scalar("uint16")
    txl.ptx["cvt.rn.bf16.f32"](bits, x)
    return AR._bits_to_f32(bits), bits

def make_silu_mul(*, backend_config=None):
    @txl.kernel(allowed_func_calls=("exact_expf",))
    def silu_mul_bf16(
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        sh: txl.Tensor((txl.int64(),), "bfloat16"),
        si: "int32",
        ld: "int32",
        n: "int32",
        num_ctas: "int32",
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=num_ctas, block=SILU_THREADS),
                         backend_config=backend_config)
        i = txl.local_scalar("int32", init=txl.cta_id() * SILU_THREADS + txl.thread_id())
        AR.pdl_prologue()
        with txl.if_(i < n), txl.then_():
            t = txl.local_scalar("int32", init=i // si)
            j = txl.local_scalar("int32", init=i % si)
            gb = txl.alloc_local((2,), "uint16")
            src = txl.local_scalar("int64", init=AR._i64(t) * AR._i64(ld) + AR._i64(j))
            txl.ptx.ld.global_.b16(gb[0], sh.ptr_to([src]))
            txl.ptx.ld.global_.b16(gb[1], sh.ptr_to([src + AR._i64(si)]))
            g = AR._bits_to_f32(gb[0])
            ng = txl.local_scalar("float32")
            txl.ptx["neg.f32"](ng, g)
            e = txl.local_scalar("float32", init=_expf(ng))
            d = _f("add.rn.f32", e, txl.float32(1.0))
            s = _f("div.rn.f32", g, d)
            sf, _ = _bf16_round(s)
            u = AR._bits_to_f32(gb[1])
            p = _f("mul.rn.f32", sf, u)
            ob = txl.local_scalar("uint16")
            txl.ptx["cvt.rn.bf16.f32"](ob, p)
            txl.ptx.st.global_.b16(out.ptr_to([AR._i64(i)]), ob)

    return silu_mul_bf16

def make_ar_moe(*, backend_config=None):
    @txl.kernel(allowed_func_calls=("exact_expf",))
    def ar_moe_bf16(
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        sout: txl.Tensor((txl.int64(),), "bfloat16"),
        glog: txl.Tensor((txl.int64(),), "bfloat16"),
        y: txl.Tensor((txl.int64(),), "bfloat16"),
        peers: txl.Tensor((txl.int64(),), "int64"),
        cap: "int64",
        rank: "int32",
        slot: "int64",
        num_ctas: "int32",
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=num_ctas, block=THREADS), backend_config=backend_config)
        cta = txl.cta_id()
        tid = txl.thread_id()
        t = txl.local_scalar("int32", init=cta // (H // (THREADS * 4)))
        d = txl.local_scalar("int32", init=(cta % (H // (THREADS * 4))) * (THREADS * 4) + tid * 4)
        e = txl.local_scalar("int64", init=AR._i64(t * H + d))
        AR.pdl_prologue()

        gbits = txl.alloc_local((1,), "uint16")
        txl.ptx.ld.global_.b16(gbits[0], glog.ptr_to([AR._i64(t)]))
        g = AR._bits_to_f32(gbits[0])
        ng = txl.local_scalar("float32")
        txl.ptx["neg.f32"](ng, g)
        ex = txl.local_scalar("float32", init=_expf(ng))
        den = _f("add.rn.f32", txl.float32(1.0), ex)
        sg = _f("div.rn.f32", txl.float32(1.0), den)
        sig, _ = _bf16_round(sg)
        sb = txl.alloc_local((4,), "uint16")
        yb = txl.alloc_local((4,), "uint16")
        txl.ptx.ld.global_.v4.b16(sb[0], sb[1], sb[2], sb[3], sout.ptr_to([e]))
        txl.ptx.ld.global_.v4.b16(yb[0], yb[1], yb[2], yb[3], y.ptr_to([e]))
        v = txl.alloc_local((4,), "float32")
        for k in range(4):
            m, _ = _bf16_round(_f("mul.rn.f32", sig, AR._bits_to_f32(sb[k])))
            a, _ = _bf16_round(_f("add.rn.f32", m, AR._bits_to_f32(yb[k])))
            txl.assign(v[k], a)
            txl.ptx["add.rn.f32"](v[k], v[k], txl.float32(0.0))
        AR.exchange_and_store(v, out, peers, cap, rank, slot, t, d, e, "ar_moe")

    return ar_moe_bf16
