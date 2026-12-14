# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Flash-Next TP4 all-reduce sum frontiers: one rank (records/flash_next_ar_sum/plan.md, Scope).

Each frontier is the launch sequence ``fill, peers(give 0), ar(0), peers(give 1, take 0), ar(1), peers(give 0,
take 1), ar(0)``: ``fill`` is the host's -0.0 fill, ``peers`` the other three ranks' work on the same buffers.
"""

import functools

import numpy as np
import tirx_kernels.tirx_lite as txl
from tirx_harness import megaverify as mk
from tirx_kernels.flash_next._flash_next_tp4 import ar_kernel as original
from tirx_kernels.flash_next._flash_next_tp4.ar_kernel import THREADS, WORLD, H, _bits_to_f32, _gptr, _i64

from examples.example import Example, Fault

from . import program

R = mk.permission.R
_BLOCKS = H // (THREADS * 4)  # CTAs per token
_BACKEND = {"cuda": {"arch": "sm_100a"}}


def case(label, *, rank, tokens):
    return {"label": label, "rank": rank, "tokens": tokens}


_SMALL_CASES = (
    case("r0-t1", rank=0, tokens=1),
    case("r2-t1", rank=2, tokens=1),
    case("r2-t2", rank=2, tokens=2),
)
_LARGE_CASES = (case("r1-t8", rank=1, tokens=8),)
# The capacity (AR_MAX_T tokens): the largest call the solution makes.
_PRESSURE_CASES = (case("r1-t64", rank=1, tokens=64),)
# The grid grows with the tokens (five CTAs a token).
_COST_CASES = tuple(case(f"cost-r1-t{t}", rank=1, tokens=t) | {"series": "tokens", "size": t} for t in (4, 8, 16))
_ALL = tuple(c["label"] for c in _SMALL_CASES)


def _all(verdict="error"):
    return {label: verdict for label in _ALL}


_FAULTS = {
    "no_restore": Fault(
        "        mk.init(lam, at=_gptr(lbase[0], src_off))\n", "        pass  # validation fault: no restore\n", _all()
    ),
    "restore_before_take": Fault(
        "        mk.take(lam, txl.int64(q) * cap + e,",
        "        mk.init(lam, at=_gptr(lbase[0], src_off))  # validation fault: restore first\n"
        "        mk.take(lam, txl.int64(q) * cap + e,",
        _all(),
    ),
    "take_own_record": Fault(
        "        src_off = txl.local_scalar(\"int64\", init=(slot + txl.int64(q) * cap + e) * txl.int64(4))\n"
        "        mk.take(",
        "        src_off = txl.local_scalar(\"int64\", init=(slot + _i64(rank) * cap + e) * txl.int64(4))  # fault\n"
        "        mk.take(",
        _all(),
    ),
    "raw_give": Fault(
        "        mk.give(lam, _i64(rank) * cap + e, at=(_gptr(base[0], mine), vb), owns=())\n",
        # validation fault: the original's store
        "        txl.ptx[\"st.volatile.global.v4.b32\"](_gptr(base[0], mine), vb[0], vb[1], vb[2], vb[3])\n",
        _all(),
    ),
}


def _grid(tokens):
    return tokens * _BLOCKS


def _layout():
    cta, tid = txl.cta_id(), txl.thread_id()
    t = txl.local_scalar("int32", init=cta // _BLOCKS)
    d = txl.local_scalar("int32", init=(cta % _BLOCKS) * (THREADS * 4) + tid * 4)
    return cta * THREADS + tid, txl.local_scalar("int64", init=_i64(t * H + d))


@functools.cache
def _fill(tokens):
    """The host's -0.0 fill of every record the sequence uses: both slots, every source region, every buffer."""

    @txl.kernel()
    def fill(peers: txl.Tensor((WORLD,), "int64"), cap: "int64"):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=_grid(tokens), block=THREADS), backend_config=_BACKEND)
        item, e = _layout()
        lam = mk.link(mk.contracts.Lamport, scope="sys")
        launch = mk.link()
        base = txl.alloc_local((1,), "uint64")
        with mk.task("fill", item):
            mk.take(launch, item, owns=R(peers[0:WORLD]))
            for p in range(WORLD):
                txl.ptx.ld.global_.b64(base[0], peers.ptr_to([p]))
                for s in range(2):
                    for q in range(WORLD):
                        off = (txl.int64(s * WORLD) * cap + txl.int64(q) * cap + e) * txl.int64(4)
                        mk.init(lam, at=_gptr(base[0], off))
            mk.give(launch, item, owns=R(peers[0:WORLD]))

    return fill


@functools.cache
def _peers(tokens, give, take):
    """The other ranks: ``give``: their records of slot ``give_slot`` into this rank's buffer; ``take``: this rank's
    records of slot ``take_slot`` from their buffers, then the restore."""

    @txl.kernel()
    def peers_work(
        parts: txl.Tensor((txl.int64(),), "bfloat16"),
        peers: txl.Tensor((WORLD,), "int64"),
        cap: "int64",
        rank: "int32",
        give_slot: "int64",
        take_slot: "int64",
    ):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=_grid(tokens), block=THREADS), backend_config=_BACKEND)
        item, e = _layout()
        n = txl.int64(tokens * H)
        lam = mk.link(mk.contracts.Lamport, scope="sys")
        launch = mk.link()
        base = txl.alloc_local((1,), "uint64")
        bits = txl.alloc_local((4,), "uint16")
        v = txl.alloc_local((4,), "float32")
        w = txl.alloc_local((4,), "uint32")
        if give:
            with mk.task("peer_send", item):
                mk.take(launch, item, owns=(R(parts[0 : WORLD * tokens * H]), R(peers[0:WORLD])))
                txl.ptx.ld.global_.b64(base[0], peers.ptr_to([rank]))
                for q in range(WORLD):
                    with txl.if_(txl.int32(q) != rank), txl.then_():
                        txl.ptx.ld.global_.v4.b16(bits[0], bits[1], bits[2], bits[3], parts.ptr_to([q * n + e]))
                        for k in range(4):
                            txl.assign(v[k], _bits_to_f32(bits[k]))
                            txl.ptx["add.rn.f32"](v[k], v[k], txl.float32(0.0))
                        off = (give_slot + txl.int64(q) * cap + e) * txl.int64(4)
                        mk.give(lam, txl.int64(q) * cap + e, at=(_gptr(base[0], off),
                                [txl.reinterpret(v[k], ty="uint32") for k in range(4)]), owns=())
                mk.give(launch, item, owns=(R(parts[0 : WORLD * tokens * H]), R(peers[0:WORLD])))
        if take:
            with mk.task("peer_receive", item):
                mk.take(launch, item, owns=R(peers[0:WORLD]))
                for p in range(WORLD):
                    with txl.if_(txl.int32(p) != rank), txl.then_():
                        txl.ptx.ld.global_.b64(base[0], peers.ptr_to([p]))
                        off = (take_slot + _i64(rank) * cap + e) * txl.int64(4)
                        mk.take(lam, _i64(rank) * cap + e, at=(_gptr(base[0], off), w), owns=())
                        mk.init(lam, at=_gptr(base[0], off))
                mk.give(launch, item, owns=R(peers[0:WORLD]))

    return peers_work


# The slot of each ar launch, and of the peers' gives and takes before it.
_SLOTS = (0, 1, 0)


def _aligned(count, dtype, fill=0):
    dtype = np.dtype(dtype)
    storage = np.zeros(count * dtype.itemsize + 256, np.uint8)
    offset = (-storage.ctypes.data) % 256
    array = storage[offset : offset + count * dtype.itemsize].view(dtype)
    array[:] = fill
    return array


@functools.lru_cache(maxsize=8)
def _data(rank, tokens):
    n = tokens * H
    rng = np.random.default_rng(rank * 31 + tokens)
    parts = _aligned(WORLD * n, np.uint16)
    parts[:] = rng.integers(0x3F80, 0x4000, WORLD * n).astype(np.uint16)  # bf16 in [1, 2)
    buffers = [_aligned(2 * WORLD * n, np.float32, -0.0) for _ in range(WORLD)]
    peers = np.array([b.ctypes.data for b in buffers], np.int64)
    part = _aligned(n, np.uint16)
    part[:] = parts[rank * n : (rank + 1) * n]  # this rank's partial, its own allocation
    outs = [_aligned(n, np.uint16) for _ in _SLOTS]
    return {"parts": parts, "part": part, "buffers": buffers, "peers": peers, "outs": outs}


class FlashNextArSum(Example):
    original, program = original, program
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    cost = _COST_CASES
    faults = _FAULTS
    gpu_skip = {c["label"]: "four GPUs with symmetric memory (TP4); checked on the CPU only"
                for c in _SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES}

    def get_kernel(self, module, c):
        tokens = c["tokens"]
        ar = module.make_ar_sum(backend_config=self.backend)
        kernels = [_fill(tokens)]
        previous = None
        for slot in _SLOTS:
            kernels += [_peers(tokens, True, previous is not None), ar]
            previous = slot
        return [k.func for k in kernels]

    def checker_inputs(self, c):
        rank, tokens = c["rank"], c["tokens"]
        d = _data(rank, tokens)
        n, cap = tokens * H, np.int64(tokens * H)
        inputs = [{"peers": d["peers"], "cap": cap}]
        previous = None
        for i, slot in enumerate(_SLOTS):
            offset = np.int64(slot * WORLD * n)
            take = np.int64(-1 if previous is None else previous * WORLD * n)
            inputs.append({"parts": d["parts"], "peers": d["peers"], "cap": cap, "rank": np.int32(rank),
                           "give_slot": offset, "take_slot": take})
            inputs.append({"out": d["outs"][i], "part": d["part"], "peers": d["peers"],
                           "cap": cap, "rank": np.int32(rank), "slot": offset, "num_ctas": np.int32(_grid(tokens))})
            previous = slot
        return inputs

    def checker_options(self, c):
        d = _data(c["rank"], c["tokens"])
        return {"num_sm": 148, "allocations": {f"buffer{p}": b for p, b in enumerate(d["buffers"])}}


EXAMPLE = FlashNextArSum()
