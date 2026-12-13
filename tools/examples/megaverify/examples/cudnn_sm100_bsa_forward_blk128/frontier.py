# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 blk128 block-sparse attention forward kernel."""

from __future__ import annotations

import math

import ml_dtypes
import numpy as np

from examples.example import warned, Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.cudnn.bsa import block_sparse_attention_forward_sm100_blk128 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "sms", "rescale"}


def case(label, *, sms=None, rescale=False, **overrides):
    """``sms``: the SMs the launch runs on (``None``: every CTA at once, one work item each); fewer SMs make the
    running CTAs claim the others' work through CLC, so a CTA's rings, TMEM and output staging are reused.
    ``rescale``: each sparse block's scores exceed the previous block's by far, so every block after the first
    rescales the output accumulators (the correction warps' TMEM load/store path)."""
    return {**original._config(label, **overrides), "sms": sms, "rescale": rescale}


# Upstream Racecheck asks for review where a warp stores to the TMEM columns it just loaded (the softmax's P over S,
# the correction's rescale: PTX's pipelined tcgen05.ld -> tcgen05.st pair); on the original also where the MMA and
# the deallocation reuse columns the softmax loaded without tcgen05.wait::ld (the port waits).
_REVIEW = {"racecheck": "review", "racecheck-port": "review"}
# With d 64 and 96 it also reports the MMA warp's deallocation after its last MMAs, whose completion the correction
# warps observed (oacc_full) and pass on through bar.sync 2: it does not credit that relay. Same on the original.
_DEALLOC = {"racecheck": "error", "racecheck-port": "error"}

# d128: a K and a V stage per sparse block through the four-stage ring, so four blocks wrap it.
_SMALL_CASES = (
    {**case("d128_mha_sq257", num_q_heads=1, num_kv_heads=1, seqlen_q=257), "expected_verdicts": _REVIEW},
    {**case("d64_mqa_pack_var_empty", head_dim=64, num_q_heads=8, num_kv_heads=1, seqlen_q=40, seqlen_kv=512,
            block_count_mode="variable_empty", block_count_pattern="0,1,4"), "expected_verdicts": _DEALLOC},
    {**case("d96_fp16_gqa_pack_nomask_nolse", dtype="float16", head_dim=96, num_q_heads=2, num_kv_heads=1,
            seqlen_q=129, seqlen_kv=512, has_block_sizes=False, return_lse=False), "expected_verdicts": _DEALLOC},
    # Two SMs for three items: a CTA runs two, reusing every barrier phase, TMEM column and staging buffer; the
    # growing scores make every later block rescale the accumulators.
    {**case("d128_mha_sq257_clc_sm2_rescale", num_q_heads=1, num_kv_heads=1, seqlen_q=257,
            block_count_mode="variable", block_count_pattern="1,3,4", sms=2, rescale=True),
     "expected_verdicts": _REVIEW},
    # Two SMs over a 2 x 2 x 2 grid (query block, head, batch): the claimed items differ along x, y and z; items of
    # 0, 1 and 4 blocks.
    {**case("d128_mha_h2_b2_sq129_skv512_var_empty_clc_sm2", num_q_heads=2, num_kv_heads=2, batch=2, seqlen_q=129,
            seqlen_kv=512, block_count_mode="variable_empty", block_count_pattern="0,1,4", sms=2),
     "expected_verdicts": _REVIEW},
    # One SM: CLC hands every item to one CTA, the deepest reuse of each head dimension's ring (4, 6 and 11 stages:
    # 20, 24 and 32 stage fills), the Q buffer, the score and accumulator stages, the statistics, the output staging
    # and the CLC response. d 128 with items of 4, 0, 1 and 4 blocks: an empty item between full ones on one CTA.
    case("d128_mha_sq385_var_empty_clc_sm1", num_q_heads=1, num_kv_heads=1, seqlen_q=385, seqlen_kv=512,
         block_count_mode="variable_empty", block_count_pattern="4,0,1", sms=1),
    case("d96_mha_sq257_clc_sm1", head_dim=96, num_q_heads=1, num_kv_heads=1, seqlen_kv=512, sms=1),
    case("d64_mha_sq385_clc_sm1", head_dim=64, num_q_heads=1, num_kv_heads=1, seqlen_q=385, seqlen_kv=512, sms=1),
)
# The original's benchmark MQA shape (8 query heads on one KV head, packed; 8192 keys, 32 sparse blocks) at 512
# queries: 32 items on 16 SMs, two a CTA.
_LARGE_CASES = ({**case("large_d128_mqa_sq512_skv8192_kv32_sm16", num_q_heads=8, num_kv_heads=1, seqlen_q=512,
                       seqlen_kv=8192, kv_blocks=32, sms=16), "expected_verdicts": _REVIEW},)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape, one row per head dimension (256 items on the device's 148 SMs, 32 blocks an item).
_PRESSURE_CASES = tuple({**config, "label": "pressure_" + config["label"], "sms": 148, "rescale": False}
                        for config in original.BENCH_CONFIGS
                        if config["label"] in ("p00_bf16_d64_mha", "p03_bf16_d96_mha", "p06_bf16_d128_mha"))
_COST_CASES = tuple({**case(f"cost_items{n}", num_q_heads=1, num_kv_heads=1, seqlen_q=128 * n, seqlen_kv=1024),
                    "series": "items", "size": n} for n in (8, 16, 32))
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = tuple({**config, "sms": None, "rescale": False} for config in covering(
    original.CONFIGS,
    pairs=("dtype", "head_dim", "has_block_sizes", "block_count_mode", "pack_gqa", "return_lse", "tensor_layout",
           "use_int64_kv_strides"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
    view=lambda case: {key: value for key, value in _config(case).items() if key != "seed"}))


def _aligned(values):
    storage = np.zeros(values.nbytes + 1024, np.uint8)
    offset = -storage.ctypes.data % 1024
    out = storage[offset:offset + values.nbytes].view(values.dtype)
    out[:] = values.reshape(-1)
    return out


_ONE_SM, _CLC2, _RESCALE = ("d128_mha_sq385_var_empty_clc_sm1", "d128_mha_h2_b2_sq129_skv512_var_empty_clc_sm2",
                             "d128_mha_sq257_clc_sm2_rescale")


def _no_takes(link, frontiers):
    """Every take of ``link`` removed: its wait (and its permission) gone."""
    return Fault(f"mk.take({link}, ", f"(lambda *_, **__: None)({link}, ", {f: "error" for f in frontiers}, None)


_FAULTS = {
    # The softmax's score load right after spo_full, without tcgen05.fence::after_thread_sync.
    "no_score_fence": warned(Fault(
        """                                owns=s_cols(score_stage, local_warp) + carried)
                        txl.ptx.tcgen05.fence__after_thread_sync()
""",
        """                                owns=s_cols(score_stage, local_warp) + carried)
""",
        {"d128_mha_sq257": {"verdict": "error"}}), 'W-tcgen'),
    # The softmax frees the score columns (spo_empty) without waiting for its loads of them.
    "no_score_wait_ld": Fault(
        """                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(p_first_link, score_stage, at=(score_stage,),
""",
        """                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(p_first_link, score_stage, at=(score_stage,),
""",
        {"d64_mqa_pack_var_empty": {"verdict": "error"}}),
    # The work item's output box declared one token short.
    "short_out": Fault(
        "out_box = (o_map, (0, d), (t0, t1), (head, head + 1), (batch_idx, batch_idx + 1))",
        "out_box = (o_map, (0, d), (t0, t1 - 1), (head, head + 1), (batch_idx, batch_idx + 1))",
        {"d128_mha_sq257": {"verdict": "error"}}),
    # ---- the repairs (records/cudnn_sm100_bsa_forward_blk128/plan.md, changes 2 and 3), further sites ----
    # The softmax frees the score columns (spo_empty) without tcgen05.fence::before_thread_sync.
    "no_score_free_fence": warned(Fault(
        """                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(p_first_link, score_stage, at=(score_stage,),
""",
        """                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                mk.give(p_first_link, score_stage, at=(score_stage,),
""",
        {"d128_mha_sq257": {"verdict": "error"}}), 'W-tcgen'),
    # The correction warps load the accumulators after oacc_full without tcgen05.fence::after_thread_sync.
    "no_oacc_fence": warned(Fault(
        """                        mk.take(oacc_full_link, 1, at=(1, oacc_consumer_phase), owns=output(1, corr_warp))
                        txl.ptx.tcgen05.fence__after_thread_sync()
""",
        """                        mk.take(oacc_full_link, 1, at=(1, oacc_consumer_phase), owns=output(1, corr_warp))
""",
        {"d128_mha_sq257": {"verdict": "error"}}), 'W-tcgen'),
    # ---- the links ----
    # S1: the MMA reads a K/V stage without waiting for its TMA (kv_full), on the d 64 ring of 11 stages.
    "no_kv_full_take": _no_takes("kv_full_link", ("d64_mha_sq385_clc_sm1",)),
    # S1: the loader refills a K/V stage without waiting for the MMA's commit (kv_empty), the ring wrapping 5 times.
    "no_kv_empty_take": _no_takes("kv_empty_link", (_ONE_SM,)),
    # S4, S6: every thread reads the CLC response without waiting for try_cancel's completion (clc_full).
    "no_clc_full_take": Fault(
        "            mk.take(clc_full_link, 0, at=(0, clc_consumer_phase), owns=R(clc_response[:]))\n", "",
        {_CLC2: {"verdict": "error"}, _ONE_SM: {"verdict": "error"}}),
    # ---- the attention's own synchronization ----
    # S1: the epilogue frees the output staging before its TMA store read it (bulk wait_group.read).
    "epi_no_wait_group": Fault(
        "                txl.ptx.cp.async_.bulk.wait_group.read(0)\n"
        "                mk.give(staged_free_link, 0, at=(0,), owns=W(o_smem[:]))\n",
        "                mk.give(staged_free_link, 0, at=(0,), owns=W(o_smem[:]))\n", {_ONE_SM: {"verdict": "error"}}),
    # The correction warps' generic stores to the output staging reach the TMA store without fence.proxy.async.
    "no_o_smem_proxy_fence": Fault(
        "                        store_combined(final_scale0, final_scale1)\n"
        "                        txl.ptx.fence.proxy.async_.shared__cta()\n",
        "                        store_combined(final_scale0, final_scale1)\n", {"d128_mha_sq257": {"verdict": "error"}}),
    # S5 rescale: the correction warps read a block's rescale factor without the statistics' named barrier.
    "no_stats_barrier": Fault(
        "                                mk.take(stats_link, score_stage * 4 + corr_warp, at=(3 + score_stage * 4 + corr_warp,),\n"
        "                                        owns=stats_cells(score_stage, corr_warp) + output(score_stage, corr_warp))\n",
        "", {_RESCALE: {"verdict": "error"}}),
    # S2: an empty item zeroes the output staging without waiting for the previous item's TMA store (oepi_empty).
    "empty_item_no_staging_wait": Fault(
        "                        mk.take(staged_free_link, 0, at=(0, oepi_producer_phase), owns=W(o_smem[:]))\n"
        "                        store_zero()\n",
        "                        store_zero()\n", {_ONE_SM: {"verdict": "error"}}),
    # The MMA warp deallocates TMEM without the barrier after every warp's last TMEM access (bar.sync 2).
    "no_dealloc_barrier": Fault(
        "            txl.ptx[_TMEM_RELINQUISH]()\n            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(416))\n",
        "            txl.ptx[_TMEM_RELINQUISH]()\n", {"d128_mha_sq257": {"verdict": "error"}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class CudnnSm100BsaForwardBlk128(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(['rescale', 'sms'])
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_bsa_forward_blk128/plan.md).
    defects = (
        Defect('no tcgen05.fence::after_thread_sync after TMEM handoff waits', kind='tcgen05', ptx='9.7.17.6.4', control='no_score_fence'),
        Defect('no tcgen05.fence::before_thread_sync before TMEM-handoff arrives', kind='tcgen05', ptx='9.7.17.6.4', control='no_score_free_fence'),
        Defect('no tcgen05.wait::ld before freeing loaded TMEM columns', kind='async', ptx='9.7.17.6.4.5', control='no_score_wait_ld'),
    )

    def checker_inputs(self, config):
        """``original.prepare_data``'s tensors in NumPy: the same metadata, random operands."""
        c = _config(config)
        b, hq, hkv, sq, skv, d = (c[k] for k in ("batch", "num_q_heads", "num_kv_heads", "seqlen_q", "seqlen_kv",
                                                 "head_dim"))
        dtype = ml_dtypes.bfloat16 if c["dtype"] == "bfloat16" else np.float16
        rng = np.random.default_rng(c["seed"])
        operand = lambda h, s: _aligned(rng.standard_normal(b * h * s * d, dtype=np.float32).astype(dtype))
        heads, q_blocks = original._metadata_shape(c)
        maximum, physical = c["kv_blocks"], math.ceil(skv / 128)
        usable = physical if c["has_block_sizes"] else skv // 128
        stride = max(1, usable // maximum)
        index = np.empty((b * heads * q_blocks, maximum), np.int32)
        for linear in range(b * heads * q_blocks):
            values = (np.arange(maximum) * stride + linear * 7) % usable
            values[-1] = usable - 1
            index[linear] = values
        q, k, v = operand(hq, sq), operand(hkv, skv), operand(hkv, skv)
        if config["rescale"]:
            # The kernel visits an item's sparse entries from the last to the first: entry i is block i, whose keys
            # are (maximum - i), and all-one queries make each later block's scores larger by d per unit.
            assert maximum <= usable
            index[:] = np.arange(maximum)
            q[:] = 1
            keys = k.reshape(b, hkv, skv, d)
            for block in range(maximum):
                keys[:, :, block * 128 : (block + 1) * 128, :] = maximum - block
        if c["block_count_mode"] == "fixed":
            nums = np.full(b * heads * q_blocks, maximum, np.int32)
        else:
            named = {"max": maximum, "mid": max(1, maximum // 2)}
            choices = [named.get(item.strip()) or int(item) for item in c["block_count_pattern"].split(",")]
            nums = np.array([choices[i % len(choices)] for i in range(b * heads * q_blocks)], np.int32)
        sizes = np.full(physical, 128, np.int32)
        sizes[-1] = skv - (physical - 1) * 128
        scale = d ** -0.5 if c["softmax_scale"] is None else float(c["softmax_scale"])
        return {
            "q": q, "k": k, "v": v,
            "out": _aligned(np.zeros(b * hq * sq * d, dtype)),
            "lse": np.full(b * hq * sq, 12345.25, np.float32),
            "block_index": index.reshape(-1), "block_sizes": sizes, "block_nums": nums,
            "block_sparse_num": np.int32(maximum), "softmax_scale_log2": np.float32(scale * original._LOG2_E),
        }

    def checker_options(self, config):
        return {} if config["sms"] is None else {"num_sm": config["sms"]}


EXAMPLE = CudnnSm100BsaForwardBlk128()
