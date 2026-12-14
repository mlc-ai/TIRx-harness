# This file is a TIRx port of code from FlashMLA
# (https://github.com/deepseek-ai/FlashMLA @ 9241ae3e), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashMLA's sparse prefill head64 phase-1 kernel."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import warned, Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashmla import sparse_prefill_head64_phase1 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "skip_last_block"}


def case(label, *, s_q=2, s_kv=256, topk=256, d_qk=576, **flags):
    return {"label": label, "s_q": s_q, "s_kv": s_kv, "topk": topk, "d_qk": d_qk, "h_q": original.B_H, **flags}


# Upstream Racecheck asks for review of reads through the source's shared-memory aliases (the output staging over K
# stage zero) on both kernels; on the original it reports the K RoPE proxy crossing of records/flashmla_sparse_prefill_head64_phase1/plan.md change 1.
_ALIAS = {"racecheck": "review", "racecheck-port": "review"}
_ALIAS_ROPE = {**_ALIAS, "racecheck": "error"}
_SMALL_CASES = (
    # topk 512 is the benchmark's eight 64-key blocks a CTA: every three-stage ring wraps twice, the RoPE stage
    # and the P columns eight times (S1, S7).
    {**case("dqk576_rope_topk512", topk=512), "expected_verdicts": _ALIAS_ROPE},
    {**case("dqk512_sink_topk512", d_qk=512, topk=512, have_attn_sink=True), "expected_verdicts": _ALIAS},
    {**case("dqk576_topk_length_invalid", have_topk_length=True, inject_invalid_indices=True),
     "expected_verdicts": _ALIAS_ROPE},
    # The fourth block's rows are all invalid: its loaders skip the copies and complete the bytes with a relaxed
    # mbarrier.complete_tx; the skipped rows stay with the MMA warp, which read them last.
    {**case("dqk576_skip_last_block"), "skip_last_block": True, "expected_verdicts": _ALIAS_ROPE},
)
# The small frontiers take the benchmark's per-CTA work (one CTA a query, eight blocks): no large tier.
_LARGE_CASES = ()
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
_BENCH = {c["label"]: c for c in original.CONFIGS}
# Benchmark rows at their shape (4096 CTAs of eight blocks), one per D_QK (with and without the RoPE stage); the
# key count changes only index values.
_PRESSURE_CASES = (
    {**_BENCH["bench_dqk576_hq64_s4096_kv8192_topk512"], "label": "pressure_dqk576_hq64_s4096_kv8192_topk512",
     "expected_verdicts": _ALIAS_ROPE},
    {**_BENCH["bench_dqk512_hq64_s4096_kv8192_topk512"], "label": "pressure_dqk512_hq64_s4096_kv8192_topk512",
     "expected_verdicts": _ALIAS},
)
_COST_CASES = tuple({**case(f"cost_sq{n}", s_q=n, topk=256), "series": "queries", "size": n} for n in (4, 8, 16))
_GPU_BENCH_CASES = tuple(original.CONFIGS)
# Every configuration is a benchmark row: nothing is left for gpu_only.
_GPU_ONLY = covering(original.CONFIGS, pairs=("d_qk", "s_kv"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda c: {k: v for k, v in c.items() if k not in _META})


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


_FAULTS = {
    # A thread's max-logit cell declared empty.
    "no_max_logit": Fault(
        "W(max_logits[s_q_idx,idx_in_warpgroup:idx_in_warpgroup+1])",
        "W(max_logits[s_q_idx,idx_in_warpgroup:idx_in_warpgroup])",
        {"dqk512_sink_topk512": {"verdict": "error"}}),
    # The MMA warp reads the RoPE stage the loaders wrote with cp.async without fence.proxy.async.
    "no_rope_mma_fence": Fault(
        """                                # Port: the loaders' cp.async writes before the MMAs read the stage (records/flashmla_sparse_prefill_head64_phase1/plan.md).
                                txl.ptx.fence.proxy.async_.shared__cta()
""",
        "",
        {"dqk576_rope_topk512": {"verdict": "error"}}),
    # The output returns to the launch while its TMA stores may still be writing (the original).
    "no_output_wait": Fault(
        "                            txl.ptx.cp.async_.bulk.wait_group(0)\n",
        "",
        {"dqk512_sink_topk512": {"verdict": "error"}}),
    # Warp 0 deallocates Tensor Memory the other warps' last loads were not fenced before (the original).
    "no_dealloc_fence": warned(Fault(
        """                            # Port: every lane's last Tensor Memory loads before the deallocation (records/flashmla_sparse_prefill_head64_phase1/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
""",
        """                            pass
""",
        {"dqk512_sink_topk512": {"verdict": "error"}}), 'W-tcgen'),
    # The loaders give no part-0 handoff: the MMA warp takes stage halves no loader gave.
    "no_part0_give": Fault(
        """                        mk.give(kn_full[0],k,at=(cur_buf,cur_phase),owns=gathered_rows(cur_buf,0,wg1_warp_idx,keep=txl.Not(should_skip_tma)),completion="target")
""",
        "",
        {"dqk512_sink_topk512": {"verdict": "error"}}),
    # ---- the source's synchronization, one control per situation and mechanism ----
    # S1: the loaders refill a K stage without waiting for the PV that read it (tcgen05.commit).
    "no_k_stage_wait": Fault(
        """                        mk.take(pv_done,k-NUM_BUFS,at=(cur_buf,cur_phase^1),owns=loaded_rows(cur_buf,k,keep=k!=2))
""",
        "",
        {"dqk576_rope_topk512": {"verdict": "error"}}),
    # S1: the MMA reads a stage half without waiting for its gather (TMA completion).
    "no_kn_full_take": Fault(
        """                                mk.take(kn_full[kv_nope_part_idx],k,at=(cur_buf,cur_phase),owns=loaded_rows(cur_buf,k,parts=(kv_nope_part_idx,)))
""",
        "",
        {"dqk576_rope_topk512": {"verdict": "error"}}),
    # S1 skip: the MMA takes a whole stage half at a block whose rows some loaders skipped (nobody gave those).
    "skip_whole_half_take": Fault(
        "owns=loaded_rows(cur_buf,k,parts=(kv_nope_part_idx,)))",
        "owns=stage_half(cur_buf,kv_nope_part_idx))",
        {"dqk576_skip_last_block": {"verdict": "error"}}),
    # S1 skip: the MMA releases the rows the loaders will skip, then reads them again.
    "skip_rows_released": Fault(
        "loaded_rows(cur_buf_prev,k-1+NUM_BUFS)",
        "(k_stage(cur_buf_prev),)",
        {"dqk576_skip_last_block": {"verdict": "error"}}),
    # S1: the MMA reads the RoPE stage without waiting for the loaders' cp.async (cp.async.mbarrier.arrive).
    "no_kr_full_take": Fault(
        """                                mk.take(kr_full,k,at=(0,k&1),owns=W(k_rope[0:B_TOPK,0:Q_ROPE_DIM]))
""",
        "",
        {"dqk576_rope_topk512": {"verdict": "error"}}),
    # S1: warp 9 rewrites a mask stage without waiting for softmax's release (thread arrive).
    "no_valid_empty_take": Fault(
        """                        mk.take(valid_empty,k-NUM_BUFS,at=(cur_buf,cur_phase^1),owns=W(is_k_valid[cur_buf,lane_idx:lane_idx+1]))
""",
        "",
        {"dqk512_sink_topk512": {"verdict": "error"}}),
    # S1: a softmax thread publishes its row maximum on the 128-thread barrier before storing it (named barrier).
    "row_max_after_exchange": Fault(
        """                    txl.ptx.st.shared.f32(rowwise_max_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
                    txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
""",
        """                    txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
                    txl.ptx.st.shared.f32(rowwise_max_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
""",
        {"dqk512_sink_topk512": {"verdict": "error"}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashmlaSparsePrefillHead64Phase1(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(['skip_last_block'])
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashmla_sparse_prefill_head64_phase1/plan.md).
    defects = (
        Defect('no fence.proxy.async: cp.async RoPE writes before MMA read', kind='proxy', ptx='9.7.9.26.2', control='no_rope_mma_fence', upstream='racecheck'),
        Defect("TMEM dealloc without fencing other warps' last tcgen05.ld", kind='tcgen05', ptx='9.7.17', control='no_dealloc_fence'),
    )

    def checker_inputs(self, config):
        c = original._cfg(**_config(config))
        rng = np.random.default_rng(c.seed)
        bf16 = lambda shape: rng.standard_normal(shape, dtype=np.float32).astype(ml_dtypes.bfloat16)
        indices = rng.integers(0, c.s_kv, (c.s_q, c.h_kv, c.topk)).astype(np.int32)
        if config.get("skip_last_block"):
            indices[:, :, 3 * 64:4 * 64] = -1
        if c.inject_invalid_indices:
            indices[:, :, 0] = -1
            indices[:, :, 1] = c.s_kv
            indices[:, :, 2] = c.s_kv + 17
            indices[:, :, -1] = -7
        topk_length = (rng.integers(0, c.topk + 1, c.s_q).astype(np.int32) if c.have_topk_length
                       else np.zeros(c.s_q, np.int32))
        return {
            "q": bf16((c.s_q, c.h_q, c.d_qk)),
            "kv": bf16(c.s_kv * c.h_kv * c.d_qk),
            "indices": indices.reshape(-1),
            "attn_sink": rng.standard_normal(c.h_q, dtype=np.float32),
            "topk_length": topk_length,
            "out": np.zeros((c.s_q, c.h_q, c.d_v), ml_dtypes.bfloat16),
            "max_logits": np.zeros((c.s_q, c.h_q), np.float32),
            "lse": np.zeros((c.s_q, c.h_q), np.float32),
        }




EXAMPLE = FlashmlaSparsePrefillHead64Phase1()
