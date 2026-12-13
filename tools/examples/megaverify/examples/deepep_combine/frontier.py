# This file is a TIRx port of code from DeepEP
# (https://github.com/deepseek-ai/DeepEP @ 01dc3aa), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DeepEP combine frontiers: one rank (records/deepep_combine/plan.md, Scope).

self-peer: the kernel pair at ``world_size = 1``; the peer tables hold the rank's own workspace and window.
external epilogue: the reduce epilogue alone at ``world_size = 8``, its window an initialized input.
The reduce epilogue's grid is the device SM count the build reads (``TIRX_PREPARE_NUM_SMS``): ``epi_sms``.
"""

from __future__ import annotations

import functools
import os
from contextlib import contextmanager

import numpy as np

from examples.example import Defect, Example, Fault

from . import program
from tirx_kernels.ported.deepep import combine as original
from tirx_kernels.ported.deepep.combine import (
    COMBINE_TOKEN_BYTES,
    HIDDEN_BYTES,
    NUM_TOPK,
    OUTPUT_TOKEN_BYTES,
    WS_PORT_SCRATCH,
)

_SMS_ENV = "TIRX_PREPARE_NUM_SMS"
_WS_BYTES = WS_PORT_SCRATCH + 16
_DESTINATIONS = (0, 1, 2, 3, 6)


def case(label, *, tokens, sms=1, epi_sms=1, received=None, external=False, **extra):
    """``tokens``: the window's token bound (``num_tokens``); ``received``: the rank's received tokens (``psum_rank``,
    default ``tokens``); ``external``: the epilogue alone at eight ranks."""
    return {"label": label, "world_size": 8 if external else 1, "num_tokens": tokens, "num_sms": sms,
            "epi_sms": epi_sms, "received": tokens if received is None else received, "external": external, **extra}


_SMALL_CASES = (
    # Two CTAs (a cluster of two), two tokens a warp in both kernels: the slot reuse (S1, S2, S5).
    case("self-sm2-t33", tokens=33, sms=2, epi_sms=2),
    # One CTA, 37 of 40 tokens received (S3), three tokens a warp (S1).
    case("self-sm1-t40-r37", tokens=40, received=37),
    # Three CTAs (no cluster), most warps without a token.
    case("self-sm3-t7", tokens=7, sms=3, epi_sms=3),
    # The epilogue at eight ranks: 0, 1, 2, 3 and 6 destination ranks by token (S4), three tokens a warp.
    case("external-t40", tokens=40, external=True),
)
# The benchmark's per-warp work: 4096 tokens on 64 CTAs is four tokens a warp in the combine kernel; 288 tokens on
# one CTA give every warp 18 tokens in both kernels (S6).
_LARGE_CASES = (case("self-sm1-t288", tokens=288),)
# The benchmark row at one rank, at the device's SM count for the epilogue.
_PRESSURE_CASES = (case("pressure-self-sm64-t4096", tokens=4096, sms=64, epi_sms=148),)
# The benchmark's grid (64 combine CTAs, the epilogue on 148) along the token count.
_COST_CASES = tuple(case(f"cost-self-sm64-t{t}", tokens=t, sms=64, epi_sms=148, series="tokens", size=t)
                    for t in (1024, 2048, 4096))
# The original's benchmark shape (t4096, 64 combine SMs) at one rank: the GPU cannot run eight.
_BENCH_CASES = (case("bench-self-sm64-t4096", tokens=4096, sms=64, epi_sms=148),)

_SELF = tuple(c["label"] for c in _SMALL_CASES + _LARGE_CASES if not c["external"])
_REUSE = ("self-sm2-t33", "self-sm1-t40-r37")
_EXTERNAL = ("external-t40",)


def _all(labels, verdict="error"):
    return {label: {"verdict": verdict} for label in labels}


_FAULTS = {
    # ---- the repair (the original's defect) ----
    "no_exit_join": Fault(
        "            # Port: every warp's window writes before thread 0's arrival (records/deepep_combine/plan.md, defect of the original).\n"
        "            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(NUM_THREADS))\n",
        "", _all(_SELF[:3])),
    # ---- the source's synchronization, one per link ----
    "loaded_wait_other_phase": Fault(
        "                    mk.take(loaded, i, at=at, owns=slot)\n",
        "                    mk.take(loaded, i, at=(at[0], at[1] ^ 1), owns=slot)  # validation fault\n",
        _all(_SELF[:3])),
    "slot_drain_leaves_one": Fault(
        "                            mk.take(stored, i - 1, at=(0,), owns=slot)\n",
        "                            mk.take(stored, i - 1, at=(1,), owns=slot)  # validation fault: wait_group 1\n",
        _all(_REUSE)),
    "no_exit_drain": Fault(
        "            txl.ptx.cp.async_.bulk.commit_group()\n            txl.ptx.cp.async_.bulk.wait_group(0)\n",
        "            txl.ptx.cp.async_.bulk.commit_group()\n", _all(_SELF[:3])),
    "output_drain_leaves_one": Fault(
        "                        mk.take(stored, token_idx - epi_stride, at=(0,), owns=previous)\n",
        "                        mk.take(stored, token_idx - epi_stride, at=(1,), owns=previous)  # validation fault\n",
        _all(_REUSE + _EXTERNAL)),
    "no_drain_warp_sync": Fault(
        "                                drain_previous_store()\n"
        "                                txl.cuda.warp_sync()\n",
        "                                drain_previous_store()\n",
        _all(_REUSE + _EXTERNAL), count=2),
    "no_reduce_proxy_fence": Fault(
        '                txl.ptx["fence.proxy.async.shared::cta"]()\n', "",
        _all(_SELF[:3] + _EXTERNAL)),
}


@contextmanager
def _sms(count):
    """The device SM count the build reads for the reduce epilogue's grid."""
    old = os.environ.get(_SMS_ENV)
    os.environ[_SMS_ENV] = str(count)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(_SMS_ENV, None)
        else:
            os.environ[_SMS_ENV] = old


def _zeros(nbytes, dtype=np.uint8):
    dtype = np.dtype(dtype)
    storage = np.zeros(nbytes * dtype.itemsize + 256, np.uint8)
    offset = (-storage.ctypes.data) % 256
    return storage[offset : offset + nbytes * dtype.itemsize].view(dtype)


def _bf16(rng, count):
    """bf16 values in [1, 2) as their bits."""
    return rng.integers(0x3F80, 0x4000, count).astype(np.uint16)


def _routing(c):
    """Token t's top-k indices (int64 as two int32 words, high word zero) and, self-peer, its master lane (the
    highest valid lane: every expert is on the one rank).

    self-peer: the valid lanes vary by token (S5), every expert on the one rank.
    external: 0, 1, 2, 3 or 6 destination ranks (S4); lane k goes to rank k % d (expert 32 * rank + k)."""
    n = c["num_tokens"]
    idx = np.full((n, 2 * NUM_TOPK), -1, np.int32)
    idx[:, 1::2] = 0
    master = np.zeros(n, np.int32)
    for t in range(n):
        if c["external"]:
            d = _DESTINATIONS[t % len(_DESTINATIONS)]
            lanes = list(range(NUM_TOPK)) if d else []
            for k in lanes:
                idx[t, 2 * k] = 32 * (k % d) + k
        else:
            lanes = [1, 4] if t % 7 == 3 else list(range(t % NUM_TOPK + 1))
            for k in lanes:
                idx[t, 2 * k] = 3 * k + t % 3
            master[t] = max(lanes)
    return idx.reshape(-1), master


@functools.lru_cache(maxsize=2)
def _cached(key):
    return _make(dict(key))


def _data(c):
    """The case's arrays (NumPy, aligned; one set per case, so the checker's allocations are its inputs' arrays)."""
    return _cached(tuple(sorted((k, v) for k, v in c.items() if k != "expected_verdicts")))


def _make(c):
    n, rng = c["num_tokens"], np.random.default_rng(c["num_tokens"])
    idx, master = _routing(c)
    window = _zeros(NUM_TOPK * n * COMBINE_TOKEN_BYTES)
    if c["external"]:
        window.view(np.uint16)[:] = _bf16(rng, window.size // 2)
        return {"window": window, "idx": idx}
    x = _zeros(n * HIDDEN_BYTES)
    x.view(np.uint16)[:] = _bf16(rng, x.size // 2)
    weights = _zeros(n * NUM_TOPK, np.float32)
    weights[:] = rng.random(n * NUM_TOPK, np.float32)
    meta = _zeros(n * 8, np.int32)
    meta.reshape(n, 8)[:, 0] = np.arange(n)
    meta.reshape(n, 8)[:, 1] = master  # source rank 0, top-k slot = the master lane
    return {"window": window, "idx": idx, "x": x, "weights": weights, "meta": meta,
            "psum": np.array([c["received"]], np.int32), "workspace": _zeros(_WS_BYTES)}


class DeepepCombine(Example):
    original, program = original, program
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    cost = _COST_CASES
    bench = _BENCH_CASES
    meta = frozenset(["epi_sms", "received", "external"])
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/deepep_combine/plan.md).
    defects = (
        Defect("exit grid arrival by thread 0 after only a warp join: other warps' window writes unordered",
               kind="sync", ptx="8.7.1", control="no_exit_join"),
    )

    def get_kernel(self, module, c):
        with _sms(c["epi_sms"]):
            if c["external"]:
                # A launch sequence of one, so that the window is an allocation the checker resolves.
                return [module._build_reduce_epilogue_kernel(
                    c["epi_sms"], c["num_tokens"], c["world_size"], backend_config=self.backend)]
            return module.get_kernel(**self.arguments(c), backend_config=self.backend)

    def checker_inputs(self, c):
        d = _data(c)
        n, received = c["num_tokens"], c["received"]
        window = d["window"]
        epilogue = {"combined_x": _zeros(n * OUTPUT_TOKEN_BYTES), "combined_topk_weights": _zeros(n * NUM_TOPK,
                                                                                                    np.float32),
                    "combined_topk_idx": d["idx"], "buffer_addr": np.int64(window.ctypes.data),
                    "num_combined_tokens": np.int32(received)}
        if c["external"]:
            return [epilogue]
        ws = d["workspace"]
        combine = {"x": d["x"], "topk_weights": d["weights"], "src_metadata": d["meta"], "psum_rank": d["psum"],
                   "peer_ws": np.array([ws.ctypes.data], np.int64),
                   "peer_buf": np.array([window.ctypes.data], np.int64),
                   "workspace_addr": np.int64(ws.ctypes.data), "buffer_addr": np.int64(window.ctypes.data),
                   "num_reduced_tokens": np.int32(n), "rank_idx": np.int32(0)}
        return [combine, epilogue]

    def checker_options(self, c):
        d = _data(c)
        targets = {"window": d["window"]} if c["external"] else {"workspace": d["workspace"], "window": d["window"]}
        return {"num_sm": max(c["num_sms"], c["epi_sms"]), "allocations": targets}




EXAMPLE = DeepepCombine()
