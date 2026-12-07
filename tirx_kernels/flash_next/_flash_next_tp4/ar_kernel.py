# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import tirx_kernels.tirx_lite as txl

H = 2560
WORLD = 4
THREADS = 128
SENT = 0x80000000
TIMEOUT = 1 << 31

def _i64(v):
    return txl.cast(v, "int64")

def _u64(v):
    return txl.cast(v, "uint64")

def _bits_to_f32(bits):
    out = txl.local_scalar("float32")
    txl.ptx["cvt.f32.bf16"](out, bits)
    return out

def _add(a, b):
    out = txl.local_scalar("float32")
    txl.ptx["add.rn.f32"](out, a, b)
    return out

def _gptr(base_u64, byte_off):
    return txl.reinterpret(base_u64 + _u64(byte_off), ty="handle")

def pdl_prologue():

    txl.ptx.griddepcontrol.wait()
    txl.ptx.griddepcontrol.launch_dependents()

def make_ar_sum(*, backend_config=None):
    @txl.kernel()
    def ar_sum_bf16(
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        part: txl.Tensor((txl.int64(),), "bfloat16"),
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
        e = txl.local_scalar("int64", init=_i64(t * H + d))
        pdl_prologue()

        bits = txl.alloc_local((4,), "uint16")
        txl.ptx.ld.global_.v4.b16(bits[0], bits[1], bits[2], bits[3], part.ptr_to([e]))
        v = txl.alloc_local((4,), "float32")
        for k in range(4):
            txl.assign(v[k], _bits_to_f32(bits[k]))
            txl.ptx["add.rn.f32"](v[k], v[k], txl.float32(0.0))
        exchange_and_store(v, out, peers, cap, rank, slot, t, d, e, "ar_sum")

    return ar_sum_bf16

def exchange_and_store(v, out, peers, cap, rank, slot, t, d, e, tag):

    vb = txl.alloc_local((4,), "uint32")
    for k in range(4):
        txl.assign(vb[k], txl.reinterpret(v[k], ty="uint32"))

    mine = txl.local_scalar("int64", init=(slot + _i64(rank) * cap + e) * txl.int64(4))
    base = txl.alloc_local((1,), "uint64")
    for p in range(WORLD):
        txl.ptx.ld.global_.b64(base[0], peers.ptr_to([p]))
        txl.ptx["st.volatile.global.v4.b32"](_gptr(base[0], mine), vb[0], vb[1], vb[2], vb[3])

    lbase = txl.alloc_local((1,), "uint64")
    txl.ptx.ld.global_.b64(lbase[0], peers.ptr_to([rank]))
    w = txl.alloc_local((WORLD * 4,), "uint32")
    for q in range(WORLD):
        src_off = txl.local_scalar("int64", init=(slot + txl.int64(q) * cap + e) * txl.int64(4))
        txl.ptx["ld.volatile.global.v4.b32"](
            w[q * 4 + 0], w[q * 4 + 1], w[q * 4 + 2], w[q * 4 + 3], _gptr(lbase[0], src_off)
        )
        start = txl.local_scalar("uint64", init=txl.cuda.clock64())
        with txl.while_(
            txl.Or(
                txl.Or(w[q * 4 + 0] == txl.uint32(SENT), w[q * 4 + 1] == txl.uint32(SENT)),
                txl.Or(w[q * 4 + 2] == txl.uint32(SENT), w[q * 4 + 3] == txl.uint32(SENT)),
            )
        ):
            with txl.if_(txl.cuda.clock64() - start >= txl.uint64(TIMEOUT)), txl.then_():
                txl.cuda.printf(tag + " timeout: rank %d source %d token %d col %d\n", rank, txl.int32(q), t, d)
                txl.cuda.trap_when_assert_failed(False)
            txl.ptx["ld.volatile.global.v4.b32"](
                w[q * 4 + 0], w[q * 4 + 1], w[q * 4 + 2], w[q * 4 + 3], _gptr(lbase[0], src_off)
            )

    obits = txl.alloc_local((4,), "uint16")
    for k in range(4):
        s = txl.local_scalar("float32", init=txl.reinterpret(w[k], ty="float32"))
        for q in range(1, WORLD):
            txl.assign(s, _add(s, txl.reinterpret(w[q * 4 + k], ty="float32")))
        txl.ptx["cvt.rn.bf16.f32"](obits[k], s)
    txl.ptx.st.global_.v4.b16(out.ptr_to([e]), obits[0], obits[1], obits[2], obits[3])

    for q in range(WORLD):
        src_off = txl.local_scalar("int64", init=(slot + txl.int64(q) * cap + e) * txl.int64(4))
        txl.ptx["st.global.v4.b32"](
            _gptr(lbase[0], src_off), txl.uint32(SENT), txl.uint32(SENT), txl.uint32(SENT), txl.uint32(SENT)
        )
