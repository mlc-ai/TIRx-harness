# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

import tirx_kernels.tirx_lite as txl

from tirx_kernels.flash_next._flash_next_tp4 import ar_kernel as AR

WORLD = AR.WORLD
THREADS = 128
TIMEOUT = AR.TIMEOUT
XFLAG = 0x10000

def make_ag_f32(*, backend_config=None):
    @txl.kernel()
    def ag_logits_f32(
        out: txl.Tensor((txl.int64(),), "float32"),
        part: txl.Tensor((txl.int64(),), "bfloat16"),
        peers: txl.Tensor((txl.int64(),), "int64"),
        cap: "int64",
        rank: "int32",
        slot: "int64",
        vl: "int32",
        n4: "int32",
        num_ctas: "int32",
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=num_ctas, block=THREADS), backend_config=backend_config)
        i = txl.local_scalar("int32", init=txl.cta_id() * THREADS + txl.thread_id())
        AR.pdl_prologue()
        with txl.if_(i < n4), txl.then_():
            e = txl.local_scalar("int64", init=AR._i64(i) * txl.int64(4))
            t = txl.local_scalar("int64", init=e // AR._i64(vl))
            j = txl.local_scalar("int64", init=e - t * AR._i64(vl))
            bits = txl.alloc_local((4,), "uint16")
            txl.ptx.ld.global_.v4.b16(bits[0], bits[1], bits[2], bits[3], part.ptr_to([e]))
            vb = txl.alloc_local((4,), "uint32")
            for k in range(4):
                txl.assign(vb[k], txl.cast(bits[k], "uint32") | txl.uint32(XFLAG))
            mine = txl.local_scalar("int64", init=(slot + AR._i64(rank) * cap + e) * txl.int64(4))
            base = txl.alloc_local((1,), "uint64")
            for p in range(WORLD):
                txl.ptx.ld.global_.b64(base[0], peers.ptr_to([p]))
                txl.ptx["st.volatile.global.v4.b32"](AR._gptr(base[0], mine), vb[0], vb[1], vb[2], vb[3])
            lbase = txl.alloc_local((1,), "uint64")
            txl.ptx.ld.global_.b64(lbase[0], peers.ptr_to([rank]))
            w = txl.alloc_local((4,), "uint32")
            lo = txl.alloc_local((1,), "uint16")
            ob = txl.alloc_local((4,), "uint32")
            for q in range(WORLD):
                src_off = txl.local_scalar("int64", init=(slot + txl.int64(q) * cap + e) * txl.int64(4))
                txl.ptx["ld.volatile.global.v4.b32"](w[0], w[1], w[2], w[3], AR._gptr(lbase[0], src_off))
                start = txl.local_scalar("uint64", init=txl.cuda.clock64())
                with txl.while_(
                    txl.Or(txl.Or(w[0] == txl.uint32(0), w[1] == txl.uint32(0)),
                           txl.Or(w[2] == txl.uint32(0), w[3] == txl.uint32(0)))
                ):
                    with txl.if_(txl.cuda.clock64() - start >= txl.uint64(TIMEOUT)), txl.then_():
                        txl.cuda.printf("ag_logits timeout: rank %d source %d elem %d\n", rank, txl.int32(q),
                                        txl.cast(e, "int32"))
                        txl.cuda.trap_when_assert_failed(False)
                    txl.ptx["ld.volatile.global.v4.b32"](w[0], w[1], w[2], w[3], AR._gptr(lbase[0], src_off))
                for k in range(4):
                    txl.assign(lo[0], txl.cast(w[k], "uint16"))
                    txl.assign(ob[k], txl.reinterpret(AR._bits_to_f32(lo[0]), ty="uint32"))
                dst = txl.local_scalar("int64", init=t * AR._i64(vl) * txl.int64(WORLD) + txl.int64(q) * AR._i64(vl) + j)
                txl.ptx["st.global.v4.b32"](out.ptr_to([dst]), ob[0], ob[1], ob[2], ob[3])
                txl.ptx["st.global.v4.b32"](AR._gptr(lbase[0], src_off), txl.uint32(0), txl.uint32(0),
                                            txl.uint32(0), txl.uint32(0))

    return ag_logits_f32
