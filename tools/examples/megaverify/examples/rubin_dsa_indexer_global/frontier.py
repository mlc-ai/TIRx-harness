# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Rubin DSA indexer global-path frontiers (records/rubin_dsa_indexer_global/plan.md, Frontiers).

Each frontier is the launch sequence ``fill, epoch 0, epoch 1, epoch 2``: ``fill`` is the host's sentinel fill of
``scratch``; the three launches share ``scratch`` and ``counter``, so they alternate the parity.
"""

import functools

import numpy as np
import tirx_kernels.tirx_lite as txl
from tirx_harness import megaverify as mk
from tirx_kernels.dsa_indexer import rubin_dsa_indexer as original
from tirx_kernels.dsa_indexer.rubin_dsa_indexer import NQ, D, H

from examples.example import Defect, Example, Fault

from . import program

_LAUNCHES = 3


def case(label, *, length, budget, segments, mode):
    """``segments``: per segment (queries, keys, offset)."""
    return {"label": label, "length": length, "budget": budget, "segments": segments, "mode": mode}


_SMALL_CASES = (
    # No SMAP (NT = 2 < R = 4): each CTA selects two rows in turn. Segment 0's rows have count 0..5 <= B (written
    # by every tile), segment 1's (base 128) count > B + 1.
    case("n256-s2", length=256, budget=8, segments=((8, 128, -3), (8, 128, 100)), mode="signed"),
    # SMAP, SPR = 1: CTA (grp, tile) selects row grp * 4 + tile from its own tile's sample.
    case("n512", length=512, budget=64, segments=((16, 512, 496),), mode="signed"),
    case("n512-ties", length=512, budget=64, segments=((16, 512, 496),), mode="ties"),
)
# SPR = 2: two CTAs take each record and write disjoint slices.
_LARGE_CASES = (case("n1024", length=1024, budget=64, segments=((16, 1024, 1008),), mode="signed"),)
# The benchmark's global-path workload (8192-2048-signed): R = 8, two row halves, SPR = 4, 128 CTAs.
_PRESSURE_CASES = (case("bench-n8192", length=8192, budget=2048, segments=((16, 8192, 8064),), mode="signed"),)
_COST_CASES = tuple(
    case(f"cost-n{n}", length=n, budget=64, segments=((16, n, n - 16),), mode="signed") | {"series": "length",
                                                                                             "size": n}
    for n in (512, 768, 1024)
)
_ALL = tuple(c["label"] for c in _SMALL_CASES)


def _all(verdict="error"):
    return {label: verdict for label in _ALL}


_FAULTS = {
    # The gives and inits through a link without report=: the original's stores, no proxy fence.
    "no_proxy_fence": Fault(
        ('        lam = mk.link(mk.contracts.Lamport, scope="gpu", report=pbar)\n', "mk.init(lam,", "mk.give(lam,"),
        ('        lam = mk.link(mk.contracts.Lamport, scope="gpu", report=pbar)\n'
         '        writer = mk.link(mk.contracts.Lamport, scope="gpu")  # validation fault\n',
         "mk.init(writer,", "mk.give(writer,"),
        _all(),
    ),
    "reset_same_parity": Fault(
        "mk.init(lam, at=scratch.ptr_to([row + (1 - par) * NQ, cw]))",
        "mk.init(lam, at=scratch.ptr_to([row + par * NQ, cw]))  # validation fault",
        _all(),
    ),
    "no_reset": Fault(
        "                    mk.init(lam, at=scratch.ptr_to([row + (1 - par) * NQ, cw]))\n",
        "                    pass  # validation fault: no reset\n",
        _all(),
    ),
    "stale_epoch": Fault(
        "mk.take(lam, record_id(epoch, row),",
        "mk.take(lam, record_id(epoch - txl.uint32(1), row),  # validation fault\n                   ",
        _all(),
    ),
    "raw_give": Fault(
        "                        mk.give(lam, record_id(epoch, row), at=(scratch.ptr_to([row + par * NQ, cw]),\n"
        "                                                                 [_f32(g[j]) for j in range(4)]), owns=())\n",
        # validation fault: the original's store, outside the contract
        "                        pk = txl.local_scalar(\"uint128\")\n"
        "                        txl.ptx.mov.b128(pk, g[0], g[1], g[2], g[3])\n"
        "                        txl.ptx.st.relaxed.gpu.global_.b128(scratch.ptr_to([row + par * NQ, cw]), pk)\n",
        _all(),
    ),
    "no_reuse_fence": Fault(
        "                    txl.ptx.fence.proxy.async_.shared__cta()\n                    txl.cuda.cta_sync()\n",
        "                    txl.cuda.cta_sync()  # validation fault: the original's row end\n",
        {"n256-s2": "error"},
    ),
    "poll_before_mma": Fault(
        "        for h in range(HALVES):\n"
        "            mk.take(sc.scored, h, at=(h, 0), owns=sc.q_rows(h))\n",
        "        pass  # validation fault: no commit wait before the poll\n",
        _all(),
    ),
    "no_freed_wait": Fault(
        "            mk.take(self.freed, 0, at=(0, 0), owns=(self.columns(0, self.NCOL), W(self.tslot[0:1])))\n",
        "            mk.take(self.launcher, 0, owns=W(self.tslot[0:1]))  # validation fault: no freed wait\n",
        _all(),
    ),
}


@functools.cache
def _fill(length):
    """The host's sentinel fill of ``scratch``: an init of every record of both parities."""
    NP4 = (length + 127) // 128 * 128

    @txl.kernel()
    def fill(scratch: txl.Tensor((2 * NQ, NP4), "int32")):
        per_row = NP4 // 128  # CTAs of one warp per row, a record per thread
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=2 * NQ * per_row, block=32),
                         backend_config=original._BACKEND)
        cta, tid = txl.cta_id(), txl.thread_id()
        row, record = cta // per_row, (cta % per_row) * 32 + tid
        lam = mk.link(mk.contracts.Lamport, scope="gpu")
        launch = mk.link()
        with mk.task("fill", (row, record)):
            mk.take(launch, 0, owns=())
            mk.init(lam, at=scratch.ptr_to([row, record * 4]))

    return fill


def _bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint16)


@functools.lru_cache(maxsize=8)
def _data(length, budget, segments, mode):
    rng = np.random.default_rng(length * 7 + budget)
    q = rng.integers(-4, 5, (NQ, H, D)).astype(np.float32)
    k = rng.integers(-4, 5, (length, D)).astype(np.float32)
    w = rng.integers(-4, 5, (NQ, H)).astype(np.float32)
    if mode == "ties":
        k[1::2] = k[: len(k) // 2 * 2 : 2]
    cu_q = np.cumsum([0] + [s[0] for s in segments]).astype(np.int32)
    cu_k = np.cumsum([0] + [s[1] for s in segments]).astype(np.int32)
    assert cu_q[-1] == NQ and cu_k[-1] == length
    offsets = np.array([s[2] for s in segments], np.int64)
    NT = (length + 127) // 128
    G = NT * (NQ // original._rows_per_cta(length, budget))
    scratch = np.full((2 * NQ, NT * 128), -(2**31), np.int32)
    return {
        "q": _bf16(q), "k": _bf16(k), "w": w, "cu_q": cu_q, "cu_k": cu_k, "offsets": offsets,
        "ids": np.zeros((NQ, budget), np.int32), "scores": np.zeros((NQ, budget), np.float32),
        "scratch": scratch, "tmin": np.full((NQ, NT * 4), -1, np.int64), "tmin1": np.full((NQ, NT * 4), -1, np.int64),
        "counter": np.zeros((G,), np.int32),
    }


def _counts(c):
    """Each row's key count, as ``_RowInfo.store`` computes it."""
    counts = []
    for queries, keys, offset in c["segments"]:
        counts += [min(max(offset + r + 1, 0), keys) for r in range(queries)]
    return counts


class RubinDsaIndexerGlobal(Example):
    original, program = original, program
    backend = original._BACKEND
    meta = frozenset({"segments", "mode"})
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    cost = _COST_CASES
    faults = _FAULTS
    defects = (
        Defect("lamport_proxy_fence", "proxy", "9.7.10.28.2", control="no_proxy_fence"),
        Defect("row_reuse_proxy_fence", "proxy", "9.7.10.28.2", control="no_reuse_fence"),
    )
    gpu_skip = {c["label"]: "sm_107a (Rubin): no GPU; checked on the CPU only" for c in _SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES}

    def get_kernel(self, module, c):
        length, budget = c["length"], c["budget"]
        # No frontier row takes the drop-one path (plan.md, Scope).
        assert budget + 1 not in _counts(c), c["label"]
        kernel, _ = module._make_global(length, budget, len(c["segments"]), original._rows_per_cta(length, budget))
        return [_fill(length).func] + [kernel.func] * _LAUNCHES

    def checker_inputs(self, c):
        segments = tuple(map(tuple, c["segments"]))  # a worker receives the case as JSON, with lists
        d = _data(c["length"], c["budget"], segments, c["mode"])
        return [{"scratch": d["scratch"]}] + [d] * _LAUNCHES

    def checker_options(self, c):
        return {"num_sm": 148}


EXAMPLE = RubinDsaIndexerGlobal()
