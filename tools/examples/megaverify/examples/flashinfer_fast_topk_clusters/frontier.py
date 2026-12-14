# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's clustered exact top-k kernel."""

from __future__ import annotations

from pathlib import Path

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.topk import fast_topk_clusters as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run"}
_NP = {"float32": np.float32, "float16": np.float16, "bfloat16": ml_dtypes.bfloat16}


def case(label, dtype, batch, seq_len, k, mode="plain", pattern="unique", idx_dtype="int32"):
    return {**original._cfg(dtype, batch, seq_len, k, mode=mode, pattern=pattern, idx_dtype=idx_dtype),
            "label": label}


# Upstream on the original of single-CTA rows with four rounds: Racecheck reports the round-reset race of records/flashinfer_fast_topk_clusters/plan.md;
# Synccheck asks for review of shared reads of never-written bytes there (clean on the port, with the barrier).
_ORIGINAL_RACE = {"racecheck": "error", "synccheck": "review"}
_SMALL_CASES = (
    # One CTA a row (rows shorter than 8192): two 16-bit rounds.
    case("f16_plain_nc1", "float16", 2, 4096, 256),
    # Eight-CTA clusters: peer histograms through DSMEM, rank 0's output cursor.
    case("f32_plain_nc8", "float32", 1, 8192, 256),
    # Every element in the boundary bin: the candidate cache (6940) spills to the overflow ring.
    {**case("f32_all_equal_spill_nc1", "float32", 1, 8000, 256, pattern="all_equal"), "expected_verdicts": _ORIGINAL_RACE},
    # Ties across an eight-CTA cluster: the rank-0 tie rationing.
    case("f32_tie_heavy_nc8", "float32", 1, 8192, 256, pattern="tie_heavy"),
    # Eight-CTA clusters, rows of k (trivial: the cluster's CTAs split the copy), 4098 (a scalar tail) and 8196.
    case("bf16_page_table_rowvar_nc8", "bfloat16", 3, 8196, 256, mode="page_table", pattern="rowvar"),
    # Four-CTA clusters (33 rows).
    case("f32_ragged_nc4", "float32", 33, 8192, 256, mode="ragged"),
    {**case("f32_ragged_neg", "float32", 2, 4096, 256, mode="ragged", pattern="neg"), "expected_verdicts": _ORIGINAL_RACE},
    case("f32_plain_i64_trivial", "float32", 2, 256, 256, idx_dtype="int64"),
)
# The round barrier of records/flashinfer_fast_topk_clusters/plan.md exists only in single-CTA rows with more than two rounds (32-bit keys).
# The original's base shape: 16 rows of 16384, eight-CTA clusters (128 CTAs); and the benchmark's heaviest per-CTA
# work: 32768 elements a CTA in two-CTA clusters (the fewest rows that give two: 128).
_LARGE_CASES = (case("large_f32_b16_l16384_k256", "float32", 16, 16384, 256),
                case("large_f32_b128_l65536_k1024", "float32", 128, 65536, 1024))
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape: the heaviest rows (400 CTAs), the largest one-CTA grid (300 rows), 16-bit keys in
# four-CTA clusters.
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("f32_plain_b200_l65536_k1024", "bf16_rag_b300_l16384_k256", "bf16_plain_b64_l65536_k1024")
)


# One row in an eight-CTA cluster: the peer histograms and cursor grow with the row length.
def _cost(n):
    return {**case(f"cost_len{n}", "float32", 1, n, 256), "series": "length", "size": n}


_COST_CASES = tuple(_cost(n) for n in (16384, 32768, 65536))
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=("dtype", "mode", "idx_dtype", "pattern"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES), view=_config)


def _early_round_arrive():
    """Each round's cluster arrive moved from the round's end to right after its threshold: the next round may
    overwrite the ping-pong bank while another warp still reads its cached candidates."""
    src = Path(program.__file__).read_text()
    head = "        _threshold(hist, scal, tid, warp, lane, rank, phase, k_rem, True)\n"
    tail = "            txl.ptx.barrier.cluster.arrive()\n\n    def row_owns("
    old = src[src.index(head) : src.index(tail) + len(tail)]
    body = old[len(head) : old.index("        if nc > 1 and t < rounds - 1:\n")]
    new = (head + "        if nc > 1 and t < rounds - 1:\n            txl.ptx.barrier.cluster.arrive()\n"
           + body.rstrip("\n") + "\n\n    def row_owns(")
    return Fault(old, new, {"f32_tie_heavy_nc8": {"verdict": "error"}})


_FAULTS = {
    # A thread's own CTA buffers without their permissions.
    "no_shared": Fault(
        "        owns += tuple(Wr(buffer[:]) for buffer in shared)\n",
        "",
        {"f16_plain_nc1": {"verdict": "error"}}),
    # Single-CTA rows without the round barrier: thread 0 resets the bank counter others still read (the original).
    "no_round_barrier": Fault(
        """        elif t > 1:
            # Port: thread 0 resets the bank counter every thread read last round (records/flashinfer_fast_topk_clusters/plan.md).
            txl.cuda.cta_sync()
""",
        "",
        {"f32_all_equal_spill_nc1": {"verdict": "error"}}),
    # The overflow ring declared without its first word (every spill writes it).
    "short_ring": Fault(
        "Wr(ovf[cta * ovf_stride * 4 : (cta + 1) * ovf_stride * 4])",
        "Wr(ovf[cta * ovf_stride * 4 + 1 : (cta + 1) * ovf_stride * 4])",
        {"f32_all_equal_spill_nc1": {"verdict": "error"}}),
    # The peers add their counts into rank 0's cursor before rank 0 has read its own count: no cluster barrier.
    "no_cursor_barrier": Fault(
        """                    txl.ptx.barrier.cluster.arrive()
                    txl.ptx.barrier.cluster.wait()
                    with txl.if_(rank > 0), txl.then_():""",
        """                    with txl.if_(rank > 0), txl.then_():""",
        {"f32_plain_nc8": {"verdict": "error"}}),
    # The peers read the cursor's result into their own scalar without the closing cluster barrier: rank 0 may exit
    # (and its shared memory go away) while a peer's DSMEM atomic is still in flight.
    "no_exit_barrier": Fault(
        """                        txl.assign(out_start, txl.cast(R.ld_shared_u32(scal, FINAL), "int32"))
                    txl.ptx.barrier.cluster.arrive()
                    txl.ptx.barrier.cluster.wait()
""",
        """                        txl.assign(out_start, txl.cast(R.ld_shared_u32(scal, FINAL), "int32"))
""",
        {"f32_plain_nc8": {"verdict": "error"}}),
    # Bank reuse across rounds in a cluster (S1).
    "early_round_arrive": _early_round_arrive(),
    # A trivial row on an eight-CTA cluster: every CTA copies the whole row, not its share (S2).
    "trivial_cta_overlap": Fault(
        "                        tid + (cta % nc) * BLOCK_THREADS,\n",
        "                        tid,\n",
        {"bf16_page_table_rowvar_nc8": {"verdict": "error"}}),
    # Four-CTA clusters: the peers read a CTA's histogram bank before it is published (no cluster barrier).
    "no_publish_barrier": Fault(
        "            txl.ptx.barrier.cluster.arrive()\n            txl.ptx.barrier.cluster.wait()\n"
        "            with txl.if_(tid < RADIX), txl.then_():\n                with txl.unroll(nc - 1) as c:\n",
        "            with txl.if_(tid < RADIX), txl.then_():\n                with txl.unroll(nc - 1) as c:\n",
        {"f32_ragged_nc4": {"verdict": "error"}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferFastTopkClusters(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_fast_topk_clusters/plan.md).
    defects = (
        Defect('nc=1 round reset of bank counter races prior reads', kind='sync', ptx='8.7.1', control='no_round_barrier', upstream='racecheck'),
    )

    def checker_inputs(self, config):
        c = _config(config)
        b, n, k, mode, pattern = c["batch"], c["seq_len"], c["k"], c["mode"], c["pattern"]
        rng = np.random.default_rng(1234)
        if pattern in ("unique", "rowvar"):
            logits = rng.standard_normal((b, n), dtype=np.float32) * 4
        elif pattern == "tie_heavy":
            logits = rng.integers(0, 8, (b, n)).astype(np.float32)
        elif pattern == "all_equal":
            logits = np.full((b, n), 1.5, np.float32)
        else:
            logits = -(rng.random((b, n), dtype=np.float32) * 8 + 0.5)
        nc = original._tirx_clusters_for(b, n, backend_config=_OFFLINE_BACKEND)
        idx = np.int64 if c["idx_dtype"] == "int64" else np.int32
        inputs = {"logits": logits.astype(_NP[c["dtype"]]).reshape(-1), "indices": np.zeros(b * k, idx)}
        if mode == "plain":
            inputs["values"] = np.zeros(b * k, _NP[c["dtype"]])
        else:
            lens = np.full(b, n, np.int32)
            if pattern == "rowvar":
                lens[0::3] = min(k, n)
                lens[1::3] = max(1, n // 2)
            inputs["seq_lens"] = lens
            inputs["aux"] = (np.argsort(rng.random((b, n)), axis=1).astype(np.int32).reshape(-1) if mode == "page_table"
                             else (np.arange(b, dtype=np.int32) * n))
        inputs["overflow"] = np.zeros(b * 4 * (n // nc) * nc, np.int32)
        return inputs


EXAMPLE = FlashinferFastTopkClusters()
