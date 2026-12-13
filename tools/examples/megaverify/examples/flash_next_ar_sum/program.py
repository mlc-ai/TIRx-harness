# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Flash-Next TP4 ``ar_sum_bf16`` port (records/flash_next_ar_sum/plan.md): the record exchange is a Lamport link."""

import tirx_kernels.tirx_lite as txl
from tirx_harness import megaverify as mk
from tirx_kernels.flash_next._flash_next_tp4.ar_kernel import (
    THREADS,
    WORLD,
    H,
    _add,
    _bits_to_f32,
    _gptr,
    _i64,
    pdl_prologue,
)

R, W = mk.permission.R, mk.permission.W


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
        launch = mk.link()
        lam = mk.link(mk.contracts.Lamport, scope="sys")
        item = cta * THREADS + tid

        v = txl.alloc_local((4,), "float32")
        with mk.task("send", item):
            mk.take(launch, item, owns=(R(part[e : e + 4]), R(peers[0:WORLD])))
            bits = txl.alloc_local((4,), "uint16")
            txl.ptx.ld.global_.v4.b16(bits[0], bits[1], bits[2], bits[3], part.ptr_to([e]))
            for k in range(4):
                txl.assign(v[k], _bits_to_f32(bits[k]))
                txl.ptx["add.rn.f32"](v[k], v[k], txl.float32(0.0))
            send(lam, v, peers, cap, rank, slot, e)
            mk.give(launch, item, owns=(R(part[e : e + 4]), R(peers[0:WORLD])))
        with mk.task("reduce", item):
            mk.take(launch, item, owns=(W(out[e : e + 4]), R(peers[0:WORLD])))
            exchange_and_store(lam, out, peers, cap, rank, slot, e)
            mk.give(launch, item, owns=(W(out[e : e + 4]), R(peers[0:WORLD])))

    return ar_sum_bf16


def send(lam, v, peers, cap, rank, slot, e):
    """The record of this rank's partials into every rank's buffer."""
    vb = [txl.reinterpret(v[k], ty="uint32") for k in range(4)]
    mine = txl.local_scalar("int64", init=(slot + _i64(rank) * cap + e) * txl.int64(4))
    base = txl.alloc_local((1,), "uint64")
    for p in range(WORLD):
        txl.ptx.ld.global_.b64(base[0], peers.ptr_to([p]))
        mk.give(lam, _i64(rank) * cap + e, at=(_gptr(base[0], mine), vb), owns=())


def exchange_and_store(lam, out, peers, cap, rank, slot, e):
    lbase = txl.alloc_local((1,), "uint64")
    txl.ptx.ld.global_.b64(lbase[0], peers.ptr_to([rank]))
    w = txl.alloc_local((WORLD * 4,), "uint32")
    for q in range(WORLD):
        src_off = txl.local_scalar("int64", init=(slot + txl.int64(q) * cap + e) * txl.int64(4))
        mk.take(lam, txl.int64(q) * cap + e, at=(_gptr(lbase[0], src_off), [w[q * 4 + k] for k in range(4)]), owns=())

    obits = txl.alloc_local((4,), "uint16")
    for k in range(4):
        s = txl.local_scalar("float32", init=txl.reinterpret(w[k], ty="float32"))
        for q in range(1, WORLD):
            txl.assign(s, _add(s, txl.reinterpret(w[q * 4 + k], ty="float32")))
        txl.ptx["cvt.rn.bf16.f32"](obits[k], s)
    txl.ptx.st.global_.v4.b16(out.ptr_to([e]), obits[0], obits[1], obits[2], obits[3])

    for q in range(WORLD):
        src_off = txl.local_scalar("int64", init=(slot + txl.int64(q) * cap + e) * txl.int64(4))
        mk.init(lam, at=_gptr(lbase[0], src_off))
