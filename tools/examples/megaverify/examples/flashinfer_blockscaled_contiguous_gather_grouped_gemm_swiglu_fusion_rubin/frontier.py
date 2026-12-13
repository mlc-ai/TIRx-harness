# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
# may be used to endorse or promote products derived from this software without
# specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DAMAGES ARISING IN ANY WAY
# OUT OF THE USE OF THIS SOFTWARE.
#
# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ 012cfdb97f217e0d48bc9352c17a74068c9e495b)
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer SM107 gathered grouped FP4 GEMM frontiers: every work tile on one CTA (ring reuse, tails, empty
experts, the materialized gather), PDL, the benchmark's per-CTA work, the benchmark shapes."""

from __future__ import annotations

import os
from contextlib import contextmanager

import numpy as np

from examples.support import aligned_zeros

from examples.example import Defect, Example, Fault, covering, warned
from . import program
from tirx_kernels.ported.flashinfer.fused_moe import blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_107a"}}
_META = {
    "label",
    "series",
    "size",
    "expected_verdicts",
    "upstream_not_run",
}


def case(label, num_experts, seq_len, N, K, routing="balanced", *, use_pdl=False, sms=None):
    """The original's case (``_case``); ``sms``: the SM count its launch plan reads (``hardware_num_sms``):
    grid = min(work tiles, sms), the work tiles strided over it."""
    result = original._case(label, num_experts, seq_len, N, K, routing)
    result["use_pdl"] = use_pdl
    if sms is not None:
        result["sms"] = sms
    return result


@contextmanager
def _sms(count):
    """``hardware_num_sms`` returns ``count`` while a kernel is built (radix_topk_single_cta precedent)."""
    name = "TIRX_PREPARE_NUM_SMS"
    old = os.environ.get(name)
    if count is not None:
        os.environ[name] = str(count)
    try:
        yield
    finally:
        if count is not None:
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


# One CTA takes every work tile (sms 1): the eight A, B and scale stages, the four transformed-scale stages, the two
# accumulator and work-record stages and the nine output stages all turn (S1, S6).
_CHECKER_CASES = (
    # 8 experts of 129 rows (a 1-row tail tile each): 16 tiles of 2 K tiles, 32 stage fills, 16 output stores.
    case("one_cta_routing_tail_16_tiles", 8, 129, 128, 512, sms=1),
    # Experts 0 and 7 empty, 6 of 172 rows: 12 tiles of 2 K tiles (S2, S3).
    case("one_cta_empty_edges_12_tiles", 8, 129, 128, 512, "empty_edges", sms=1),
    # Nine experts of 8 tiles: the materialized gather addresses (S5), 72 tiles of one K tile.
    case("one_cta_materialized_gather_72_tiles", 9, 1024, 128, 256, sms=1),
    # The original's k_multistage configuration with PDL, on its own grid (6 CTAs).
    {**next(c for c in original.CONFIGS if c["label"] == "k_multistage"), "label": "k_multistage_pdl"},
)
# The benchmark's per-CTA work on one CTA: on 216 SMs a CTA takes up to 11 tiles of 28 K tiles (bench_g72_*,
# bench_g36_*, bench_g9_m910); the materialized gather's 72 tiles at 4 K tiles.
_LARGE_CASES = (
    case("large_one_cta_11_tiles_k7168", 11, 128, 128, 7168, sms=1),
    case("large_one_cta_materialized_72_tiles_k1024", 9, 1024, 128, 1024, sms=1),
)
# The benchmark at its real shape: 216 CTAs of 3 tiles (bench_g4_m512, 534 s unpinned: over the large limit) and
# the materialized gather on 210 CTAs of 11 tiles (bench_g9_m910). Upstream Racecheck and Synccheck exceed 240 GB
# each at bench_g4_m512 after 16 minutes (2026-11-16), so MK alone checks them.
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"],
     "upstream_not_run": "Racecheck and Synccheck exceed 240 GB of memory each at this shape"}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("bench_g4_m512_n4096_k7168", "bench_g9_m910_n4096_k7168")
) + tuple(
    # The checker performance standard (examples/perf_standard.py).
    {**config, "label": "pressure_" + config["label"],
     "upstream_not_run": "Racecheck and Synccheck exceed 240 GB of memory each at this shape"}
    for config in original.BENCH_CONFIGS
    if config["label"] == "bench_g4_m1024_n4096_k7168"
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(
        f"cost_k_k{K}",
        series="k_tiles",
        size=K // 256,
        num_experts=1,
        seq_len=16,
        N=128,
        K=K,
    )
    for K in (256, 1024, 2304)
) + tuple(
    _cost(
        f"cost_n_n{N}",
        series="n_tiles",
        size=N // 128,
        num_experts=1,
        seq_len=16,
        N=N,
        K=256,
    )
    for N in (128, 512, 2048)
)


_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META and key != "sms"}


# The original's CONFIGS that, with the frontiers, pressure and benchmark rows, take every value of every parameter
# and every pair of routing and PDL (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=("routing", "use_pdl"),
                     covered=_CHECKER_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_config)

_TAIL = "one_cta_routing_tail_16_tiles"
_EDGES = "one_cta_empty_edges_12_tiles"
_GATHER = "one_cta_materialized_gather_72_tiles"
_PDL = "k_multistage_pdl"


def _without(old, frontiers, new=""):
    return Fault(old, new, {f: "error" for f in frontiers})


def _take(link, owns, indent, stage="producer"):
    """The ``mk.take(link, ...)`` of a stage (its mbarrier wait), as program.py spells it."""
    pad = " " * indent
    return (f"{pad}mk.take(\n{pad}    {link},\n{pad}    {stage}.stage,\n"
            f"{pad}    at=({stage}.stage, {stage}.phase),\n{pad}    owns={owns},\n{pad})\n")


_FAULTS = {
    # ---- the repairs undone (records/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/plan.md, approved source repairs) ----
    # The final full bulk wait back to the source's read-only wait (output writes before exit).
    'restore_source_bulk_read_wait': Fault(
        '                                mk.take(stored, 0, at=(0,), owns=(*held, *windows))\n',
        '                                mk.take(stored, 0, at=(0, "read"), owns=(*held, *windows))\n',
        {_TAIL: {'verdict': 'error'}}),
    # The transformed-scale giver's fence after tcgen05.st, wait::st (S1 transformed-scale stages).
    'missing_scale_tmem_fence': warned(Fault(
        '                        txl.ptx.tcgen05.fence__before_thread_sync()\n',
        '                        pass  # fault: transformed-scale giver fence is absent\n',
        {_TAIL: {'verdict': 'error'}, _GATHER: {'verdict': 'error'}}), 'W-tcgen'),
    # The accumulator release: every lane's fence after its loads, and the wait::ld (S1 accumulator stages).
    'missing_accumulator_tmem_fence': warned(Fault(
        ('                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n'
         '                    txl.ptx.tcgen05.fence__before_thread_sync()\n'
         '                    # After the barrier, which follows the storer\'s read wait, each writer returns its row of the\n'),
        ('                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n'
         '                    pass  # fault: accumulator giver fence is absent\n'
         '                    # After the barrier, which follows the storer\'s read wait, each writer returns its row of the\n'),
        {_TAIL: {'verdict': 'error'}}), 'W-tcgen'),
    'no_accumulator_load_wait': _without(
        ('                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n'
         '                    txl.ptx.tcgen05.fence__before_thread_sync()\n'
         '                    # After the barrier, which follows the storer\'s read wait, each writer returns its row of the\n'),
        (_TAIL,),
        new=('                    txl.ptx.tcgen05.fence__before_thread_sync()\n'
             '                    # After the barrier, which follows the storer\'s read wait, each writer returns its row of the\n')),
    # ---- the original's synchronization, one per (situation, mechanism) ----
    # S1: each ring's reuse, one per writer: the cp.async gather (A), tcgen05.st (transformed scales), the MMA
    # (accumulator), the scheduler's stores (work records).
    'no_a_empty_wait': _without(_take("a_empty", "destination_pieces", 24), (_TAIL, _GATHER)),
    'no_sfa_t_empty_wait': _without(_take("sfa_t_empty", "transformed", 24), (_TAIL,)),
    'no_acc_empty_wait': _without(_take("acc_empty", "acc_piece(acc_producer.stage)", 20, "acc_producer"), (_TAIL,)),
    'no_tile_empty_wait': _without(
        _take("tile_empty", "W(info[state.stage * 5 : (state.stage + 1) * 5])", 20, "state")
        + "                    expert = txl.local_scalar(\"int32\")\n",
        (_TAIL, _EDGES), new="                    expert = txl.local_scalar(\"int32\")\n"),
    # Completion mechanisms: cp.async's noinc arrival (A), TMA completion (B), the MMA's commit (accumulator).
    'no_a_full_wait': _without(_take("a_full", "(a_piece(a_consumer.stage), *a_read)", 24, "a_consumer"),
                               (_TAIL, _GATHER)),
    'no_b_full_wait': _without(_take("b_full", "(*b_pieces(b_consumer.stage), *b_read)", 24, "b_consumer"), (_TAIL,)),
    'no_acc_full_wait': _without(_take("acc_full", "accumulator", 20, "acc_consumer"), (_TAIL,)),
    # The gathered rows (cp.async, generic proxy) before the MMA reads them (async proxy).
    'no_gather_proxy_fence': _without(
        '                        # cp.async (not bulk) writes through the generic proxy.\n'
        '                        txl.ptx.fence.proxy.async_.shared__cta()\n', (_TAIL, _GATHER)),
    # S1 output stages: the store's proxy fence, the 128-thread barrier before the elected store, the read wait
    # eight stores back.
    'no_store_proxy_fence': _without(
        '                    txl.ptx.fence.proxy.async_.shared__cta()\n'
        '                    txl.ptx.bar.sync(txl.cast(2, \"uint32\"), txl.uint32(128))\n', (_TAIL,),
        new='                    txl.ptx.bar.sync(txl.cast(2, \"uint32\"), txl.uint32(128))\n'),
    'no_staging_barrier': _without(
        '                    txl.ptx.fence.proxy.async_.shared__cta()\n'
        '                    txl.ptx.bar.sync(txl.cast(2, \"uint32\"), txl.uint32(128))\n', (_TAIL,),
        new='                    txl.ptx.fence.proxy.async_.shared__cta()\n'),
    'staging_ring_one_short': _without('at=(8, "read"),', (_TAIL,), new='at=(9, "read"),'),
    # S5 PDL: the dependent launch's wait before it reads the inputs.
    'no_pdl_wait': _without('            txl.ptx.griddepcontrol.wait()\n', (_PDL,), new='            pass\n'),
}


class FlashinferBlockscaledContiguousGatherGroupedGemmSwigluFusionRubin(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(["sms"])
    small = _CHECKER_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/plan.md).
    defects = (
        Defect('no before_thread_sync after transformed-scale tcgen05.st', kind='tcgen05', ptx='', control='missing_scale_tmem_fence'),
        Defect('no before_thread_sync after accumulator tcgen05.ld before handoff', kind='tcgen05', ptx='', control='missing_accumulator_tmem_fence'),
        Defect('no tcgen05.wait::ld before accumulator release', kind='async', ptx='9.7.17.6.4.5', control='no_accumulator_load_wait'),
    )

    def get_kernel(self, module, case):
        with _sms(case.get("sms")):
            return module.get_kernel(**self.arguments(case), backend_config=self.backend)

    def checker_inputs(self, config):
        c = _config(config)
        experts = int(c["num_experts"])
        seq_len = int(c["seq_len"])
        N = int(c["N"])
        K = int(c["K"])
        counts, permuted_m, tiles = program._problem(experts, seq_len, N, K, c["routing"])
        data = {
            "a": aligned_zeros(seq_len * K // 2, np.uint8),
            "b": aligned_zeros(experts * N * K // 2, np.uint8),
            "sfa": aligned_zeros(seq_len * K // 16, np.uint8),
            "sfb": aligned_zeros(experts * N * K // 16, np.uint8),
            "c": aligned_zeros(permuted_m * N // 4, np.uint8),
            "sfc": aligned_zeros(permuted_m * N // 32, np.uint8),
            "alpha": np.linspace(0.5, 1.0, experts, dtype=np.float32),
            "tile_idx_to_expert_idx": np.zeros(tiles, dtype=np.int32),
            "tile_idx_to_mn_limit": np.zeros(tiles, dtype=np.int32),
            "token_id_mapping": np.zeros(permuted_m, dtype=np.int32),
            "num_non_exiting_tiles": np.array([tiles], dtype=np.int32),
            "global_scale": np.array([0.9375], dtype=np.float32),
        }
        data["a"].fill(0x21)
        data["b"].fill(0x32)
        data["sfa"].fill(0x38)
        data["sfb"].fill(0x38)
        begin = 0
        token = 0
        for expert, count in enumerate(counts):
            padded = program._ceil_div(count, 128) * 128
            end = begin + padded
            data["tile_idx_to_expert_idx"][begin // 128 : end // 128] = expert
            data["tile_idx_to_mn_limit"][begin // 128 : end // 128] = begin + count
            for row in range(count):
                data["token_id_mapping"][begin + row] = (
                    seq_len - 1 - (token + row) % seq_len
                ) * 8 + (token + row) % 8
            begin = end
            token += count
        return data





EXAMPLE = FlashinferBlockscaledContiguousGatherGroupedGemmSwigluFusionRubin()
