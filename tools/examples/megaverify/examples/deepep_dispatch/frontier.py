# This file is a TIRx port of code from DeepEP
# (https://github.com/deepseek-ai/DeepEP @ 01dc3aa), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DeepEP dispatch frontiers: one rank (records/deepep_dispatch/plan.md, Scope).

self-peer: the kernel pair at ``world_size = 1``; the peer tables hold the rank's own workspace and window.
external epilogue: the copy epilogue alone at ``world_size = 8`` (rank 2), its window an initialized input.
The copy epilogue's grid is the device SM count the build reads (``TIRX_PREPARE_NUM_SMS``): ``epi_sms``.
"""

from __future__ import annotations

import functools
import os
from contextlib import contextmanager

import numpy as np

from examples.example import Defect, Example, Fault

from . import program
from tirx_kernels.ported.deepep import dispatch as original
from tirx_kernels.ported.deepep.dispatch import HIDDEN_BYTES, NUM_EXPERTS, NUM_TOPK, TOKEN_BYTES_GMEM, WS_SENDER_COUNTER

_SMS_ENV = "TIRX_PREPARE_NUM_SMS"
_WS_BYTES = WS_SENDER_COUNTER + 32
_EXTERNAL_RANK = 2
# Received tokens by source rank in the external case.
_EXTERNAL_COUNTS = (5, 0, 7, 3, 9, 1, 8, 7)


def case(label, *, tokens, sms=1, epi_sms=1, alignment=1, dense=False, external=False, **extra):
    """``tokens``: the rank's tokens and the window's per-rank bound (``num_tokens``); ``dense``: every top-k entry
    valid (the benchmark's routing); ``external``: the epilogue alone at eight ranks."""
    return {"label": label, "world_size": 8 if external else 1, "num_tokens": tokens, "num_sms": sms,
            "expert_alignment": alignment, "epi_sms": epi_sms, "dense": dense, "external": external, **extra}


_SMALL_CASES = (
    # Two CTAs (a cluster of two): two or three tokens a dispatch warp; one epilogue CTA, two a warp (S1, S3).
    case("self-sm2-t33", tokens=33, sms=2),
    # One CTA: three tokens a warp in both kernels (S1, S3).
    case("self-sm1-t40", tokens=40),
    # Two clusters of two, expert alignment 128 (S2, S4); two epilogue CTAs, about four tokens a warp.
    case("self-sm4-t130-a128", tokens=130, sms=4, epi_sms=2, alignment=128),
    # Three CTAs, no cluster, most warps without a token (S2).
    case("self-sm3-t7", tokens=7, sms=3, epi_sms=3),
    # The epilogue at eight ranks, rank 2: tokens from seven source ranks, experts out of range (S5).
    case("external-t40", tokens=40, external=True),
)
# 300 tokens on one CTA: 20 a dispatch warp, up to 19 an epilogue warp (S6).
_LARGE_CASES = (case("self-sm1-t300", tokens=300),)
# The benchmark row at one rank: the dispatch grid of eight ranks (26 SMs), the epilogue on the device's 148.
_PRESSURE_CASES = (case("pressure-self-sm26-t4096", tokens=4096, sms=26, epi_sms=148, dense=True),)
_COST_CASES = tuple(case(f"cost-self-sm26-t{t}", tokens=t, sms=26, epi_sms=148, dense=True, series="tokens", size=t)
                    for t in (1024, 2048, 4096))
_BENCH_CASES = (case("bench-self-sm26-t4096", tokens=4096, sms=26, epi_sms=148, dense=True),)

_SELF = ("self-sm2-t33", "self-sm1-t40", "self-sm4-t130-a128", "self-sm3-t7", "self-sm1-t300")
# Frontiers where a warp handles several tokens: the slots are reused.
_DISPATCH_REUSE = ("self-sm2-t33", "self-sm1-t40", "self-sm4-t130-a128", "self-sm1-t300")
_EPILOGUE_REUSE = ("self-sm2-t33", "self-sm1-t40", "self-sm4-t130-a128", "self-sm1-t300", "external-t40")


def _all(labels, verdict="error"):
    return {label: {"verdict": verdict} for label in labels}


_FAULTS = {
    # ---- the repair (the original's defect) ----
    "no_meta_proxy_fence": Fault(
        "                    txl.ptx.fence.proxy.async_.shared__cta()\n"
        "                    # The TMA's read-only source stays with this task.\n",
        "                    # The TMA's read-only source stays with this task.\n",
        _all(_EPILOGUE_REUSE)),
    # ---- the source's synchronization, one per link and kernel ----
    "dispatch_loaded_other_phase": Fault(
        "mk.take(loaded, token_idx, at=at, owns=hidden)",
        "mk.take(loaded, token_idx, at=(at[0], at[1] ^ 1), owns=hidden)",
        _all(_SELF)),
    "dispatch_drain_leaves_one": Fault(
        'mk.take(stored, token_idx - token_stride, at=(0, "read"), owns=holding(2))',
        'mk.take(stored, token_idx - token_stride, at=(1, "read"), owns=holding(2))',
        _all(_DISPATCH_REUSE)),
    "dispatch_no_drain_warp_sync": Fault(
        "HIDDEN_BYTES, 0)]))\n                    txl.cuda.warp_sync()\n",
        "HIDDEN_BYTES, 0)]))\n",
        _all(_SELF)),
    "dispatch_no_metadata_proxy_fence": Fault(
        "                        txl.ptx.fence.proxy.async_.shared__cta()\n", "", _all(_SELF)),
    "epilogue_loaded_other_phase": Fault(
        "mk.take(loaded, i, at=at, owns=slot)",
        "mk.take(loaded, i, at=(at[0], at[1] ^ 1), owns=slot)",
        _all(_SELF + ("external-t40",))),
    "epilogue_drain_leaves_one": Fault(
        'mk.take(stored, i - epi_stride, at=(0, "read"), owns=source(lane == 0))',
        'mk.take(stored, i - epi_stride, at=(1, "read"), owns=source(lane == 0))',
        _all(_EPILOGUE_REUSE)),
    "epilogue_no_metadata_warp_sync": Fault(
        "                mk.give(handed, i, owns=meta(True))\n            txl.cuda.warp_sync()\n",
        "                mk.give(handed, i, owns=meta(True))\n",
        _all(_EPILOGUE_REUSE)),
}


@contextmanager
def _sms(count):
    """The device SM count the build reads for the copy epilogue's grid."""
    old = os.environ.get(_SMS_ENV)
    os.environ[_SMS_ENV] = str(count)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(_SMS_ENV, None)
        else:
            os.environ[_SMS_ENV] = old


def _zeros(count, dtype=np.uint8):
    dtype = np.dtype(dtype)
    storage = np.zeros(count * dtype.itemsize + 256, np.uint8)
    offset = (-storage.ctypes.data) % 256
    return storage[offset : offset + count * dtype.itemsize].view(dtype)


def _bf16(rng, count):
    """bf16 values in [1, 2) as their bits."""
    return rng.integers(0x3F80, 0x4000, count).astype(np.uint16)


def _routing(c, rng):
    """Token t's top-k experts (-1: masked).

    dense: six distinct random experts (the benchmark's routing).
    otherwise the valid lanes vary by token (S3): every eleventh token fully masked (no store), every seventh only
    lanes 1 and 4, the rest lanes 0..t % 6; experts 37 k + t % 37 (distinct)."""
    n = c["num_tokens"]
    idx = np.full((n, NUM_TOPK), -1, np.int64)
    for t in range(n):
        if c["dense"]:
            idx[t] = rng.choice(NUM_EXPERTS, NUM_TOPK, replace=False)
            continue
        if t % 11 == 5:
            continue
        lanes = [1, 4] if t % 7 == 3 else list(range(t % NUM_TOPK + 1))
        for k in lanes:
            idx[t, k] = 37 * k + t % 37
    return idx.reshape(-1)


@functools.lru_cache(maxsize=2)
def _cached(key):
    return _make(dict(key))


def _data(c):
    """The case's arrays (NumPy, aligned; one set per case, so the checker's allocations are its inputs' arrays)."""
    return _cached(tuple(sorted((k, v) for k, v in c.items() if k != "expected_verdicts")))


def _external_window(n, rng):
    """Eight source ranks' segments of rank 2's window: hidden bytes, top-k experts (each token has one on rank 2,
    distinct), weights and the source index."""
    window = _zeros(8 * n * TOKEN_BYTES_GMEM)
    window.view(np.uint16)[:] = _bf16(rng, window.size // 2)
    first = 32 * _EXTERNAL_RANK
    for src, count in enumerate(_EXTERNAL_COUNTS):
        for j in range(count):
            base = (src * n + j) * TOKEN_BYTES_GMEM + HIDDEN_BYTES
            experts = np.full(NUM_TOPK, -1, np.int32)
            for k in range(j % NUM_TOPK + 1):
                experts[k] = 40 * k + (j + src) % 40 if k else first + (j + src) % 32
            meta = window[base : base + 96].view(np.int32)
            meta[:NUM_TOPK] = experts
            meta[NUM_TOPK : 2 * NUM_TOPK] = rng.random(NUM_TOPK, np.float32).view(np.int32)
            meta[2 * NUM_TOPK] = src * n + j
    return window


def _make(c):
    n, rng = c["num_tokens"], np.random.default_rng(c["num_tokens"])
    if c["external"]:
        received = 8 * n
        return {"window": _external_window(n, rng), "psum_rank": np.cumsum(_EXTERNAL_COUNTS).astype(np.int32),
                "psum_expert": np.zeros(32, np.int32), "num_unaligned": np.zeros(32, np.int32),
                "recv_x": _zeros(received * HIDDEN_BYTES), "recv_topk_idx": _zeros(received * NUM_TOPK, np.int64),
                "recv_topk_weights": _zeros(received * NUM_TOPK, np.float32),
                "recv_src_metadata": _zeros(received * (2 + NUM_TOPK), np.int32)}
    x = _zeros(n * HIDDEN_BYTES)
    x.view(np.uint16)[:] = _bf16(rng, x.size // 2)
    topk_idx = _zeros(n * NUM_TOPK, np.int64)
    topk_idx[:] = _routing(c, rng)
    weights = _zeros(n * NUM_TOPK, np.float32)
    weights[:] = rng.random(n * NUM_TOPK, np.float32)
    return {"x": x, "topk_idx": topk_idx, "topk_weights": weights,
            "copied_topk_idx": _zeros(n * NUM_TOPK, np.int64), "psum_rank": _zeros(1, np.int32),
            "psum_expert": _zeros(NUM_EXPERTS + 1, np.int32), "num_unaligned": _zeros(NUM_EXPERTS, np.int32),
            "dst_slot_idx": _zeros(n * NUM_TOPK, np.int32), "workspace": _zeros(_WS_BYTES),
            "window": _zeros(n * TOKEN_BYTES_GMEM), "recv_x": _zeros(n * HIDDEN_BYTES),
            "recv_topk_idx": _zeros(n * NUM_TOPK, np.int64), "recv_topk_weights": _zeros(n * NUM_TOPK, np.float32),
            "recv_src_metadata": _zeros(n * (2 + NUM_TOPK), np.int32)}


_OUTPUTS = ("recv_x", "recv_topk_idx", "recv_topk_weights", "recv_src_metadata")
_DISPATCH_OUTPUTS = ("copied_topk_idx", "psum_rank", "psum_expert", "num_unaligned", "dst_slot_idx")


class DeepepDispatch(Example):
    original, program = original, program
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    cost = _COST_CASES
    bench = _BENCH_CASES
    meta = frozenset(["epi_sms", "dense", "external"])
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/deepep_dispatch/plan.md).
    defects = (
        Defect("copy epilogue: next token's TMA load overwrites the slot's metadata after generic ld.shared reads, "
               "without fence.proxy.async", kind="proxy", ptx="9.7.9.26.2", control="no_meta_proxy_fence"),
    )

    def get_kernel(self, module, c):
        with _sms(c["epi_sms"]):
            if c["external"]:
                # A launch sequence of one, so that the window is an allocation the checker resolves.
                return [module._build_epilogue_kernel(c["epi_sms"], c["num_tokens"], c["expert_alignment"],
                                                      c["world_size"], backend_config=self.backend)]
            return module.get_kernel(**self.arguments(c), backend_config=self.backend)

    def checker_inputs(self, c):
        d = _data(c)
        n = c["num_tokens"]
        window = d["window"]
        rank = _EXTERNAL_RANK if c["external"] else 0
        epilogue = {"buffer_addr": np.int64(window.ctypes.data), "psum_rank": d["psum_rank"],
                    "psum_expert": d["psum_expert"][-32:] if c["external"] else d["psum_expert"][1:],
                    **{k: d[k] for k in _OUTPUTS}, "num_unaligned": d["num_unaligned"],
                    "num_recv_tokens": np.int32(c["world_size"] * n), "rank_idx": np.int32(rank)}
        if c["external"]:
            return [epilogue]
        ws = d["workspace"]
        dispatch = {**{k: d[k] for k in ("x", "topk_idx", "topk_weights") + _DISPATCH_OUTPUTS},
                    "peer_ws_ptrs": np.array([ws.ctypes.data], np.int64),
                    "peer_buf_ptrs": np.array([window.ctypes.data], np.int64),
                    "workspace_addr": np.int64(ws.ctypes.data), "buffer_addr": np.int64(window.ctypes.data),
                    "num_tokens": np.int32(n), "rank_idx": np.int32(0)}
        return [dispatch, epilogue]

    def checker_options(self, c):
        d = _data(c)
        targets = {"window": d["window"]} if c["external"] else {"workspace": d["workspace"], "window": d["window"]}
        return {"num_sm": max(c["num_sms"], c["epi_sms"]), "allocations": targets}


EXAMPLE = DeepepDispatch()
