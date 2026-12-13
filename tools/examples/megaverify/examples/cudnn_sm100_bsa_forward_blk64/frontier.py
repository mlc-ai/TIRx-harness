# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 blk64 block-sparse attention forward kernel (and its split combine)."""

from __future__ import annotations

import importlib
import math

import ml_dtypes
import numpy as np
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_forward_sm100_blk64 import kernel as combine_source
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_forward_sm100_blk64 import spec

from examples.example import warned, Defect, Example, Fault, covering
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_forward_sm100_blk64 import source_kernel as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run", "sms", "rescale", "kernel"}


def case(label, *, sms=None, rescale=False, kernel="forward", **overrides):
    """``sms``: the SMs the launch runs on (``None``: every CTA at once); fewer SMs than CLC work items make the
    running CTAs claim the others' items, so a CTA's rings, TMEM, alias region and output staging are reused.
    ``rescale``: each later-visited group of four sparse blocks scores far above the one before, so every
    iteration after the first rescales the output accumulators (the correction warps' TMEM load/store path).
    ``kernel``: the kernel MK checks, ``forward`` or ``combine`` (the GPU runs the case's whole pipeline)."""
    overrides = {"batch": 1, "num_q_heads": 1, **overrides}
    return {**spec._config(label, **overrides), "sms": sms, "rescale": rescale, "kernel": kernel}


# Upstream Racecheck asks for review where a warp stores to the TMEM columns it just loaded (the softmax's P over S,
# the correction's rescale: PTX's pipelined tcgen05.ld -> tcgen05.st pair), on the original and the marker-erased
# program alike; Synccheck is clean.
_REVIEW = {"expected_verdicts": {"racecheck": "review", "racecheck-port": "review"}}
# Upstream NumSim rejects the K/V TensorMaps when a head's last 64-key block reaches into the next head.
_OVERLAP = {"upstream_not_run": "NumSim rejects the K/V TensorMaps: with two heads of 255 (8191) keys a head's last "
                                "64-key block overlaps the next head (global stride below the 64-block span)"}

_SMALL_CASES = (
    # Two query blocks (the second partial) of two heads; 255 keys: the last sparse block has 63 (a partial mask);
    # four blocks are two K and two V loads through the three-stage ring.
    {**case("h2_sq65_skv255_kv4_mask", num_q_heads=2, seqlen_q=65, seqlen_kv=255, kv_blocks=4), **_OVERLAP},
    # Grouped query heads at ratio 3 (the reciprocal head map), no block sizes, items of 0, 1 and 4 blocks.
    {**case("gqa3_sq129_skv512_var_empty_nomask", num_q_heads=3, num_kv_heads=1, seqlen_q=129, seqlen_kv=512,
            kv_blocks=4, has_block_sizes=False, block_count_mode="variable_empty", block_count_pattern="0,1,4"),
     **_REVIEW},
    # Two splits (fp32 partial output, the combine kernel), ratio 2 (the shift head map), empty items.
    {**case("gqa2_sq65_skv512_var_empty_s2", num_q_heads=4, num_kv_heads=2, seqlen_q=65, seqlen_kv=512, kv_blocks=4,
            block_count_mode="variable_empty", block_count_pattern="0,1,4", kv_splits=2), **_REVIEW},
    # CLC on two SMs for five items of 4, 0, 1, 4 and 0 blocks: a CTA runs an empty item after one with work and
    # one with work after an empty one.
    {**case("clc_sq320_skv512_var_empty_sm2", seqlen_q=320, seqlen_kv=512, kv_blocks=4, use_clc=True,
            block_count_mode="variable_empty", block_count_pattern="4,0,1", sms=2), **_REVIEW},
    # CLC on two SMs for three items of 16 blocks (eight loads, the MMA's pair loop), no block sizes (the fixed
    # unsplit register split), scores growing group by group (every iteration rescales).
    {**case("clc_sq192_skv1024_kv16_nomask_rescale_sm2", seqlen_q=192, seqlen_kv=1024, kv_blocks=16,
            has_block_sizes=False, use_clc=True, rescale=True, sms=2), **_REVIEW},
    # CLC on two SMs over a 2 x 2 x 2 grid (query block, head, batch): two heads at ratio 2, a partial second query
    # block, items of 0, 1 and 4 blocks; the claimed items differ along x, y and z.
    {**case("clc_gqa2_b2_sq96_skv512_var_empty_sm2", num_q_heads=2, num_kv_heads=1, batch=2, seqlen_q=96,
            seqlen_kv=512, kv_blocks=4, use_clc=True, block_count_mode="variable_empty", block_count_pattern="0,1,4",
            sms=2), **_REVIEW},
    # CLC on one SM: every item on one CTA (16, 0, 1, 16, 0 blocks: 18 loads through the three-stage ring, Q, the
    # alias region, the output staging and the CLC response reused five times; empty items between full ones).
    {**case("clc_sq320_skv1024_kv16_var_empty_sm1", seqlen_q=320, seqlen_kv=1024, kv_blocks=16, use_clc=True,
            block_count_mode="variable_empty", block_count_pattern="16,0,1", sms=1), **_REVIEW},
    # The combine kernel: three splits on a partial tile of two heads (its threads read their out-of-range rows'
    # ring fragments, never loaded, and discard them: upstream asks for review), and nine splits through its
    # four-stage ring (upstream Racecheck stops with "analysis incomplete").
    {**case("combine_h2_sq17_s3", kernel="combine", num_q_heads=2, seqlen_q=17, seqlen_kv=256, kv_blocks=4,
            kv_splits=3),
     "expected_verdicts": {c: "review" for c in ("racecheck", "synccheck", "racecheck-port", "synccheck-port")}},
    {**case("combine_sq16_s9", kernel="combine", seqlen_q=16, seqlen_kv=1024, kv_blocks=16, kv_splits=9),
     "expected_verdicts": {"racecheck": "incomplete", "racecheck-port": "incomplete"}},
)
# The original's benchmark per-CTA work. CLC (one head, batch 1): p04's variable counts up to 32 blocks, 64 items on
# 16 SMs. Without CLC: the full grids of p01 (2 heads x 65 query blocks, 64 blocks an item, a 63-key tail) and p06
# (two splits of 256 blocks: 128 blocks a split item), and the largest combine (p09: 8 heads x 2048 queries, 8 splits).
_LARGE_CASES = (
    {**case("large_clc_sq4096_skv8192_maxkv32_var_sm16", seqlen_q=4096, seqlen_kv=8192, kv_blocks=32, use_clc=True,
            block_count_mode="variable", block_count_pattern="1,mid,max", sms=16), **_REVIEW},
    {**case("large_p01_h2_sq4097_skv8191_kv64", num_q_heads=2, seqlen_q=4097, seqlen_kv=8191, kv_blocks=64),
     **_OVERLAP},
    {**case("large_p06_h4_sq1024_skv32768_kv256_s2", num_q_heads=4, seqlen_q=1024, seqlen_kv=32768, kv_blocks=256,
            kv_splits=2), **_REVIEW},
    case("large_combine_h8_sq2048_s8", kernel="combine", num_q_heads=8, seqlen_q=2048, seqlen_kv=65536,
         kv_blocks=512, kv_splits=8, has_block_sizes=False),
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape: CLC p04 (512 items on 148 SMs), the largest static grid p02 (2048 CTAs of 32
# blocks) and p09's forward (eight splits, 2048 split items of 64 blocks).
_PRESSURE_CASES = (
    case("pressure_clc_p04_h8_sq4096_skv8192_maxkv32_var", num_q_heads=8, seqlen_q=4096, seqlen_kv=8192,
         kv_blocks=32, use_clc=True, block_count_mode="variable", block_count_pattern="1,mid,max", sms=148),
    {**case("pressure_p02_b2_h8_sq4096_skv8191_kv32", batch=2, num_q_heads=8, seqlen_q=4096, seqlen_kv=8191,
            kv_blocks=32), **_OVERLAP},
    case("pressure_p09_h8_sq2048_skv65536_kv512_s8", num_q_heads=8, seqlen_q=2048, seqlen_kv=65536, kv_blocks=512,
         kv_splits=8, has_block_sizes=False),
)
# Two series: CLC work items (16 blocks each), and sparse blocks per item (16 items without CLC).
_COST_CASES = tuple({**case(f"cost_items{n}", seqlen_q=64 * n, seqlen_kv=1024, kv_blocks=16, use_clc=True),
                     "series": "items", "size": n} for n in (8, 16, 32)) + tuple(
    {**case(f"cost_blocks{n}", seqlen_q=1024, seqlen_kv=32768, kv_blocks=n), "series": "blocks", "size": n}
    for n in (64, 128, 256))
_GPU_BENCH_CASES = tuple(spec.benchmark_configs())


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The source's correctness configurations that, with the frontiers and the benchmark rows, take every value of every
# parameter and every pair of values of the interacting ones (example.covering); the GPU runs each case's pipeline.
_GPU_ONLY = tuple({**config, "sms": None, "rescale": False, "kernel": "forward"} for config in covering(
    spec.correctness_configs(),
    pairs=("has_block_sizes", "block_count_mode", "kv_splits", "use_clc", "tensor_layout", "use_int64_kv_strides"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
    view=lambda case: {key: value for key, value in _config(case).items() if key != "seed"}))


def _bf16(values):
    return aligned_copy(np.asarray(values, np.float32).astype(ml_dtypes.bfloat16))


def _tensor_map(base, dtype, shape, strides, box):
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    return TensorMap(base=base, dtype=dtype, global_shape=shape, global_strides=strides, box_shape=box,
                     element_strides=(1,) * len(shape), swizzle="128B").numpy()


def _metadata(c):
    """``data.prepare_data``'s block metadata, on the CPU."""
    import torch

    from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_forward_sm100_blk64 import data

    q_blocks, physical = (c["seqlen_q"] + 63) // 64, (c["seqlen_kv"] + 63) // 64
    index = data._make_sparse_metadata(c, q_blocks=q_blocks, physical_blocks=physical, device="cpu")
    counts = data._counts_from_pattern(c, q_blocks, "cpu")
    splits = data._resolve_splits(c["kv_splits"])
    offsets = data._build_split_offsets(counts, splits) if splits > 1 else torch.zeros(1, dtype=torch.int32)
    sizes = np.full(physical, 64, np.int32)
    sizes[-1] = c["seqlen_kv"] - (physical - 1) * 64
    return index.numpy().astype(np.int32), counts.numpy().astype(np.int32), offsets.numpy().astype(np.int32), sizes


def _forward_inputs(config):
    """The forward's Q, K, V and block metadata (index, counts, split offsets, sizes) of a checker case; the GPU runs
    the same on a frontier."""
    c = _config(config)
    b, hq, hkv, sq, skv = (c[k] for k in ("batch", "num_q_heads", "num_kv_heads", "seqlen_q", "seqlen_kv"))
    rng = np.random.default_rng(c["seed"])
    physical = (skv + 63) // 64
    index, counts, offsets, sizes = _metadata(c)
    q = _bf16(rng.standard_normal(b * hq * sq * 128, dtype=np.float32))
    # The K/V TensorMaps cover whole 64-key blocks: the last head's last block may reach past its keys (zeros).
    tail = np.zeros((physical * 64 - skv) * 128, np.float32)
    k = _bf16(np.concatenate([rng.standard_normal(b * hkv * skv * 128, dtype=np.float32), tail]))
    v = _bf16(np.concatenate([rng.standard_normal(b * hkv * skv * 128, dtype=np.float32), tail]))
    if config["rescale"]:
        # Logical slot l reads block l; the kernel visits the groups of four from the last; block l's keys are
        # 1 + (maximum - 1 - l) // 4 and the queries 1, so each later group scores 128 higher.
        maximum = c["kv_blocks"]
        index[:] = np.arange(maximum, dtype=np.int32)
        q[:] = 1
        keys = k[: b * hkv * skv * 128].reshape(b, hkv, skv, 128)
        for block in range(maximum):
            keys[:, :, block * 64 : (block + 1) * 64, :] = 1 + (maximum - 1 - block) // 4
    return q, k, v, index, counts, offsets, sizes


_H2, _KV16, _CLC = "h2_sq65_skv255_kv4_mask", "clc_sq192_skv1024_kv16_nomask_rescale_sm2", "clc_sq320_skv512_var_empty_sm2"
_ERROR = {"verdict": "error"}

_FAULTS = {
    # ---- the original's code at each repair (records/cudnn_sm100_bsa_forward_blk64/plan.md, differences 2-4) ----
    # The softmax loads S right after spo_full, without tcgen05.fence::after_thread_sync.
    "no_score_fence": warned(Fault(
        """owns=score(stage, local_warp) + output(stage, local_warp, iteration != 0))
                            txl.ptx.tcgen05.fence__after_thread_sync()
""",
        """owns=score(stage, local_warp) + output(stage, local_warp, iteration != 0))
""",
        {_H2: _ERROR}), 'W-tcgen'),
    # The softmax arrives on spo_empty after storing the first P fragment, without tcgen05.fence::before_thread_sync.
    "no_p_fence": warned(Fault(
        """                                    txl.ptx.tcgen05.fence__before_thread_sync()
                                    mk.give(p_first_link, stage, at=(stage,), owns=p_head(stage, local_warp))""",
        """                                    mk.give(p_first_link, stage, at=(stage,), owns=p_head(stage, local_warp))""",
        {_H2: _ERROR}), 'W-tcgen'),
    # The softmax frees its S columns (plast_full: the next QK overwrites them) without waiting for its loads.
    "no_score_wait_ld": Fault(
        """                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            txl.cuda.warp_sync()""",
        """                            txl.ptx.tcgen05.fence__before_thread_sync()
                            txl.cuda.warp_sync()""",
        {_KV16: _ERROR}),
    # The correction rescales after the statistics barrier without tcgen05.fence::after_thread_sync.
    "no_rescale_after_fence": warned(Fault(
        """                                    txl.ptx.tcgen05.fence__after_thread_sync()
                                    _tmem_rescale(""",
        """                                    _tmem_rescale(""",
        {_KV16: _ERROR}), 'W-tcgen'),
    # The correction frees the rescaled accumulator (spo_empty) without tcgen05.fence::before_thread_sync.
    "no_rescale_before_fence": warned(Fault(
        """                                    _tmem_rescale(tmem_base + 256 + stage * 128, scale)
                                    txl.ptx.tcgen05.fence__before_thread_sync()
""",
        """                                    _tmem_rescale(tmem_base + 256 + stage * 128, scale)
""",
        {_KV16: _ERROR}), 'W-tcgen'),
    # The correction frees the accumulators at the item's end without waiting for its loads of them.
    "no_final_wait_ld": Fault(
        """                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(p_first_link, 0, at=(0,), owns=output(0, corr_warp))""",
        """                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(p_first_link, 0, at=(0,), owns=output(0, corr_warp))""",
        {_H2: _ERROR, _CLC: _ERROR}),
    # ... or without tcgen05.fence::before_thread_sync.
    "no_final_fence": warned(Fault(
        """                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(p_first_link, 0, at=(0,), owns=output(0, corr_warp))""",
        """                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        mk.give(p_first_link, 0, at=(0,), owns=output(0, corr_warp))""",
        {_H2: _ERROR, _CLC: _ERROR}), 'W-tcgen'),
    # ---- the links ----
    # The MMA reads a V group without waiting for kv_full.
    "no_kv_full_take": Fault(
        """                                mk.take(kv_full_link, kv_stage, at=(kv_stage, kv_phase), owns=whole_stage(kv_stage))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                issue_pv(""",
        """                                txl.ptx.tcgen05.fence__after_thread_sync()
                                issue_pv(""",
        {_KV16: _ERROR}),
    # The loader overwrites a stage without waiting for kv_empty.
    "no_kv_empty_take": Fault(
        """                mk.take(kv_empty_link, kv_stage, at=(kv_stage, kv_phase), owns=stage_rest(kv_stage, ordinal < 3))
""",
        "",
        {_H2: _ERROR, "clc_sq320_skv1024_kv16_var_empty_sm1": _ERROR}),
    # The correction warps combine the accumulators (and write exchange) without waiting for oacc_full.
    "no_oacc_full_take": Fault(
        """                            mk.take(oacc_full_link, stage, at=(stage, oacc_phase),
                                    owns=output(stage, corr_warp) + ((W(kv_smem[0:alias_end]),) if stage == 1 else ()))
""",
        "",
        {_H2: _ERROR}),
    # Every thread reads the CLC response without waiting for clc_full.
    "no_clc_full_take": Fault(
        """                mk.take(clc_full_link, 0, at=(0, clc_consumer_phase), owns=R(clc_response[:]))
""",
        "",
        {_CLC: _ERROR}),
    # Warp 15 issues the next try_cancel without waiting for clc_empty (every thread's read of the response).
    "no_clc_empty_take": Fault(
        """                        mk.take(clc_empty_link, 0, at=(0, clc_producer_phase), owns=W(clc_response[:]))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():""",
        """                        with txl.if_(txl.cuda.elect_sync()), txl.then_():""",
        {_CLC: _ERROR, "clc_sq320_skv1024_kv16_var_empty_sm1": _ERROR}),
    # The softmax loads S without waiting for the score commit (spo_full).
    "no_score_full_take": Fault(
        """                            mk.take(score_full_link, stage, at=(stage, score_phase),
                                    owns=score(stage, local_warp) + output(stage, local_warp, iteration != 0))
""",
        "",
        {_H2: _ERROR}),
    # The MMA issues a PV without waiting for the first P fragment and the rescaled accumulator (spo_empty).
    "no_p_first_take": Fault(
        """                                mk.take(p_first_link, stage, at=(stage, phase), owns=p_head(stage) + output(stage))
""",
        "",
        {_KV16: _ERROR}),
    # The MMA reads the rest of P without waiting for plast_full.
    "no_p_last_take": Fault(
        """                            mk.take(p_last_link, stage, at=(stage, phase), owns=score_rest(stage))
""",
        "",
        {_H2: _ERROR}),
    # The softmax rewrites its statistics cells without waiting for the correction warps' stats_empty.
    "no_stats_free_take": Fault(
        """                            mk.take(stats_free_link, stage, at=(stage, stats_phase), owns=stats_cells(stage, local_warp))
                            txl.assign(stats_phase, stats_phase ^ 1)
                            txl.assign(score_phase, score_phase ^ 1)""",
        """                            txl.assign(stats_phase, stats_phase ^ 1)
                            txl.assign(score_phase, score_phase ^ 1)""",
        {_KV16: _ERROR}),
    # ---- the alias region ----
    # The MMA's last releases of an item give the whole stage back to the loader: the correction warps then write
    # exchange / o_smem in stages the loader owns.
    "release_alias": Fault(
        "owns=stage_rest(kv_stage, ordinal >= 2 * n_iter - 3))",
        "owns=stage_rest(kv_stage, txl.bool(False)))",
        {_H2: _ERROR}),
    # ---- the declared global memory ----
    # The work item's output box declared one query short.
    "short_out": Fault(
        "owns=W((o_map, (0, 128), (t0, t1), (box_head, box_head + 1),",
        "owns=W((o_map, (0, 128), (t0, t1 - 1), (box_head, box_head + 1),",
        {_H2: _ERROR}),
    # ---- the forward's own synchronization ----
    # S1: the epilogue frees the output staging before its TMA store read it (bulk wait_group.read), on one CTA.
    "epi_no_wait_group": Fault(
        "                txl.ptx.cp.async_.bulk.wait_group.read(0)\n                mk.give(staged_free_link, 0, at=(0,), owns=())\n",
        "                mk.give(staged_free_link, 0, at=(0,), owns=())\n", {"clc_sq320_skv1024_kv16_var_empty_sm1": _ERROR}),
    # The correction warps' generic stores to the output staging reach the TMA store without fence.proxy.async.
    "no_o_smem_proxy_fence": Fault(
        "                        _exchange_reduce_store(exchange, o_smem, corr_warp, lane_corr, split_output)\n"
        "                    txl.ptx.fence.proxy.async_.shared__cta()\n",
        "                        _exchange_reduce_store(exchange, o_smem, corr_warp, lane_corr, split_output)\n",
        {_H2: _ERROR}),
    # The correction warp pairs read each other's exchange without the pair's mbarrier.
    "no_exchange_wait": Fault("\n                    pair_sync(1)\n", "\n", {_H2: _ERROR}),
    # S5 rescale: the correction warps read a group's rescale factor without the statistics' named barrier.
    "no_stats_barrier": Fault(
        "                                mk.take(stats_link, stage * 4 + corr_warp, at=(3 + stage * 4 + corr_warp,), "
        "owns=stats_cells(stage, corr_warp) + output(stage, corr_warp))\n"
        "                                scale = _ld_shared_f32(stats_smem, stage * 128 + tid128)\n",
        "                                scale = _ld_shared_f32(stats_smem, stage * 128 + tid128)\n", {_KV16: _ERROR}),
    # The MMA warp deallocates TMEM without the barrier after every warp's last TMEM access (bar.sync 2).
    "no_dealloc_barrier": Fault(
        "            txl.ptx[TMEM_RELINQUISH]()\n            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))\n",
        "            txl.ptx[TMEM_RELINQUISH]()\n", {_H2: _ERROR}),
    # ---- the combine kernel ----
    # S1: the four-stage ring over nine splits: a stage read before its cp.async group completed.
    "combine_no_ring_wait": Fault(
        "            txl.ptx.cp.async_.wait_group(3)\n            part0 = ",
        "            part0 = ", {"combine_sq16_s9": _ERROR}),
    # The stats threads write the normalized weights the other threads read after the second CTA barrier.
    "combine_no_weights_barrier": Fault(
        """        txl.ptx.bar.sync(txl.uint32(0))

        max0_bits = txl.local_scalar("uint32")""",
        """        max0_bits = txl.local_scalar("uint32")""",
        {"combine_h2_sq17_s3": _ERROR}),
    # A thread's output fragment declared one element short.
    "combine_short_out": Fault(
        "owns += (W(out[at : at + txl.if_then_else(flat_row < rows, 4, 0)]),)",
        "owns += (W(out[at : at + txl.if_then_else(flat_row < rows, 3, 0)]),)",
        {"combine_h2_sq17_s3": _ERROR}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class CudnnSm100BsaForwardBlk64(Example):
    original, program = original, program

    def gpu_entry(self, case):
        """The public module, whose run_test the GPU test runs."""
        return importlib.import_module("tirx_kernels.ported.cudnn.bsa.block_sparse_attention_forward_sm100_blk64")
    backend = _OFFLINE_BACKEND
    meta = frozenset(["sms", "rescale", "kernel"])
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_bsa_forward_blk64/plan.md). Upstream Racecheck only asks for
    # review at these sites; cuDNN Frontend's bf16 path has the same code.
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after TMEM handoff waits", kind="tcgen05", ptx="9.7.17.6.4",
               control="no_score_fence"),
        Defect("no tcgen05.fence::before_thread_sync before TMEM-handoff arrives", kind="tcgen05", ptx="9.7.17.6.4",
               control="no_p_fence"),
        Defect("no tcgen05.wait::ld before freeing loaded TMEM columns", kind="async", ptx="9.7.17.6.4.5",
               control="no_score_wait_ld"),
    )

    def get_kernel(self, module, case):
        """The kernel MK checks: the forward, or the combine (``original.py`` is the forward's source; the
        combine's original is the package's ``kernel.make_combine_kernel``)."""
        if case.get("kernel") == "combine":
            make = getattr(module, "make_combine_kernel", combine_source.make_combine_kernel)
        else:
            make = module.make_forward_kernel
        return make(**self.arguments(case), backend_config=self.backend).func

    def checker_inputs(self, config):
        c = _config(config)
        b, hq, hkv, sq, skv = (c[k] for k in ("batch", "num_q_heads", "num_kv_heads", "seqlen_q", "seqlen_kv"))
        splits = original._resolve_splits(c["kv_splits"])
        rng = np.random.default_rng(c["seed"])
        if config["kernel"] == "combine":
            lse = 2.0 * rng.standard_normal((b, splits, hq, sq), dtype=np.float32)
            split = np.arange(splits).reshape(1, -1, 1, 1)
            query = np.arange(sq).reshape(1, 1, 1, -1)
            head = np.arange(hq).reshape(1, 1, -1, 1)
            # Dead splits (-inf), and every split of some rows dead.
            dead = (((3 * split + 5 * head + query) % 7) == 0) | (query % 5 == 4)
            lse = np.where(dead, np.float32(-np.inf), lse).astype(np.float32)
            return {
                "out_partial": aligned_copy(rng.standard_normal(b * splits * hq * sq * 128, dtype=np.float32)),
                "lse_partial": aligned_copy(lse.reshape(-1)),
                "out": aligned_copy(np.zeros(b * hq * sq * 128, ml_dtypes.bfloat16)),
                "lse": np.zeros(b * hq * sq, np.float32),
            }
        physical = (skv + 63) // 64
        q, k, v, index, counts, offsets, sizes = _forward_inputs(config)
        out = aligned_copy(np.zeros(b * splits * hq * sq * 128, np.float32 if splits > 1 else ml_dtypes.bfloat16))
        osize = out.itemsize
        kv_strides = (128 * 2, 64 * 2, 64 * 128 * 2, skv * 128 * 2)
        scale = 1.0 / math.sqrt(128) if c["softmax_scale"] is None else float(c["softmax_scale"])
        return {
            "q_map": _tensor_map(q, "bfloat16", (128, sq, hq, b), (256, sq * 256, hq * sq * 256), (64, 64, 1, 1)),
            "k_map": _tensor_map(k, "bfloat16", (64, 64, 2, physical, b * hkv), kv_strides, (64, 64, 1, 1, 1)),
            "v_map": _tensor_map(v, "bfloat16", (64, 64, 2, physical, b * hkv), kv_strides, (64, 64, 2, 1, 1)),
            "o_map": _tensor_map(out, "float32" if splits > 1 else "bfloat16", (128, sq, splits * hq, b),
                                 (128 * osize, sq * 128 * osize, splits * hq * sq * 128 * osize),
                                 (32 if splits > 1 else 64, 64, 1, 1)),
            "lse": np.full(b * splits * hq * sq, 12345.25, np.float32),
            "block_index": index.reshape(-1),
            "block_sizes": sizes,
            "block_nums": counts.reshape(-1),
            "split_offsets": offsets.reshape(-1),
            "softmax_scale_log2": np.float32(scale * math.log2(math.e)),
        }

    def checker_options(self, config):
        return {} if config["sms"] is None else {"num_sm": config["sms"]}


EXAMPLE = CudnnSm100BsaForwardBlk64()
