# This file is a TIRx port of code from FlashMLA
# (https://github.com/deepseek-ai/FlashMLA @ 9241ae3e), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashMLA's sparse prefill head128 phase-1 kernel."""

from __future__ import annotations

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, warned
from . import program
from tirx_kernels.ported.flashmla import sparse_prefill_head128_phase1 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "lengths", "pattern"}


def case(label, *, s_q=2, s_kv=8192, topk=640, d_qk=576, **flags):
    return {"label": label, "s_q": s_q, "s_kv": s_kv, "topk": topk, "d_qk": d_qk, "h_q": original.B_H, **flags}


# topk 640 is five 128-key blocks: block 2 reuses barrier stage 0 at phase 1, block 4 returns to phase 0, and every
# block reuses the single K, V, S, P and O buffers. The mode frontiers use three blocks.
_SMALL_CASES = (
    # local_hoist descriptors; block 2's keys are scaled so the row maximum rises by more than 6 (log2) at k > 0.
    case("dqk576_kv8192_sink_rescale", have_attn_sink=True, pattern="rescale"),
    case("dqk512_kv8192", topk=1408, d_qk=512),                         # recompute descriptors, no sink
    case("dqk512_kv32768", s_q=1, s_kv=32768, topk=1408, d_qk=512),     # hoist (D_QK 512)
    case("dqk576_kv65536", s_q=1, s_kv=65536, topk=384),                # hoist (D_QK 576)
    case("dqk512_kv65536", s_q=1, s_kv=65536, topk=1408, d_qk=512),     # encode
    # Per-query lengths 0, 1, 129, 640 (1 to 5 blocks; length 0: all masked, the zero-output path) and the
    # source's invalid indices (out-of-bounds gather rows).
    case("dqk576_topk_length_invalid", s_q=4, have_topk_length=True, inject_invalid_indices=True,
         lengths=(0, 1, 129, 640)),
    # Block 2: CTA 0's half all -1, CTA 1's half all s_kv: every K loader warp skips its gathers and credits the
    # bytes with a relaxed mbarrier.complete_tx; the skipped rows stay with the MMA warp, which read them last.
    case("dqk576_skip_block2", pattern="skip_block2"),
    # Strided KV rows and index rows (get_kernel arguments).
    case("dqk576_padded_strides", topk=512, stride_kv_s_kv=576 + 32, stride_indices_s_q=512 + 32),
)
# The benchmark's per-CTA work: top-k 2048 (16 blocks a pair), two queries, one per D_QK path.
_LARGE_CASES = (case("large_dqk576_kv8192_sq2_topk2048", topk=2048, have_attn_sink=True),
                case("large_dqk512_kv65536_sq2_topk2048", s_kv=65536, topk=2048, d_qk=512, have_attn_sink=True))
_BENCH = {c["label"]: c for c in original.CONFIGS}
# Benchmark rows at their shape (4096 pairs of 16 blocks), one per D_QK (local_hoist at 576, encode at 512).
_PRESSURE_CASES = tuple({**_BENCH[label], "label": label.replace("bench_", "pressure_")} for label in (
    "bench_regular_dqk576_hq128_s4096_kv8192_topk2048", "bench_regular_dqk512_hq128_s4096_kv65536_topk2048"))
_COST_CASES = (
    tuple({**case(f"cost_sq{n}", s_q=n, topk=2048, have_attn_sink=True), "series": "queries", "size": n}
          for n in (4, 8, 16))
    + tuple({**case(f"cost_topk{t}", s_q=4, topk=t, have_attn_sink=True), "series": "topk", "size": t}
            for t in (512, 1024, 2048))
)
_GPU_BENCH_CASES = tuple(original.CONFIGS)
# Every configuration is a benchmark row: nothing is left for gpu_only.
_GPU_ONLY = covering(original.CONFIGS, pairs=("d_qk", "s_kv"),
                     covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda c: {k: v for k, v in c.items() if k not in _META})


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


_FAULTS = {
    # Change 1 reverted: CTA 1's softmax arrives on CTA 0's barriers at CTA scope (the original).
    # Change 2: the output returns to the launch while its TMA stores may still be writing (the original).
    "no_output_wait": Fault(
        "                            txl.ptx.cp.async_.bulk.wait_group(0)\n",
        "",
        {"dqk512_kv8192": "error"}),
    # Change 3: the epilogue's last Tensor Memory loads are not fenced (the original).
    "no_dealloc_fence": warned(Fault(
        """                # Port: every lane's last Tensor Memory loads before the pair synchronization (records/flashmla_sparse_prefill_head128_phase1/plan.md change 3).
                txl.ptx.tcgen05.fence__before_thread_sync()
""",
        "",
        {"dqk512_kv8192": "error"}), 'W-tcgen'),
    # Change 4: no pair synchronization before the collective deallocation (the original).
    "no_pair_sync": Fault(
        """                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    peer_fin = txl.local_scalar("uint32")
                    txl.ptx.mapa.shared__cluster.u32(
                        peer_fin, txl.cuda.cvta_generic_to_shared(bar_tmem_fin.ptr_to([0])), txl.uint32(1) - cta_idx
                    )
                    txl.ptx["mbarrier.arrive.relaxed.cluster.shared::cluster.b64"](peer_fin)
                try_wait(bar_tmem_fin.ptr_to([0]), 0, scope="cluster", sem="relaxed")
""",
        "",
        {"dqk512_kv8192": "error"}),
    # One link each: a give dropped or narrowed.
    "no_k_part0_give": Fault(
        '                        mk.give(k_part0_ready_l, k, at=(k_stage,), owns=k_piece(0, wg1_warp_idx, active=txl.Not(should_skip_tma)),\n'
        '                                completion="target")\n',
        "",
        {"dqk512_kv8192": "error"}),
    "no_q_tail_give": Fault(
        "owns=(q_tail(group=True), q_front(group=True)) + tm(q_tmem_col, D_TQ // 2, group=True),",
        "owns=(q_front(group=True),) + tm(q_tmem_col, D_TQ // 2, group=True),",
        {"dqk512_kv8192": "error"}),
    # Change 5 reverted: the MMA warp reads the copied Q without waiting for the copies (the original); the copied
    # Q reaches its MMA task through the launch, as the same lane's own return.
    "no_copy_wait": Fault(
        """                            mk.give(prologue_utccp_l, 0, at=(0,),
                                    owns=(q_tail(group=True), q_front(group=True)) + tm(q_tmem_col, D_TQ // 2, group=True),
                                    completion="tcgen05")
                        with mk.task("mma", 0):
                            # Port (records/flashmla_sparse_prefill_head128_phase1/plan.md change 5): the copies complete before the MMAs read the copied Q.
                            mk.take(prologue_utccp_l, 0, at=(0, 0),
                                    owns=(q_front(group=True),) + tm(q_tmem_col, D_TQ // 2, group=True))
""",
        """                            mk.give(prologue_utccp_l, 0, at=(0,), owns=q_tail(group=True), completion="tcgen05")
                            mk.give(launcher, 2, owns=(q_front(group=True),) + tm(q_tmem_col, D_TQ // 2, group=True))
                        with mk.task("mma", 0):
                            mk.take(launcher, 2, owns=(q_front(group=True),) + tm(q_tmem_col, D_TQ // 2, group=True))
""",
        {"dqk512_kv8192": "error"}),
    "no_k_part0_return": Fault(
        'mk.give(qk_part_done_l, k, at=(qk_stage,), owns=k_loaded(0, k + 1), completion="tcgen05")',
        'mk.give(qk_part_done_l, k, at=(qk_stage,), owns=(), completion="tcgen05")',
        {"dqk512_kv8192": "error"}),
    # Skip: the MMA takes the whole part 0 at a block whose rows the loaders skipped (nobody gave those).
    "skip_whole_part_take": Fault(
        "mk.take(k_part0_ready_l, k, at=(qk_stage, qk_phase), owns=k_loaded(0, k))",
        "mk.take(k_part0_ready_l, k, at=(qk_stage, qk_phase), owns=k_part(0, group=True))",
        {"dqk576_skip_block2": "error"}),
    # Skip: the MMA releases the part 0 rows the loaders will skip, then reads them again.
    "skip_rows_released": Fault(
        "owns=k_loaded(0, k + 1), completion=",
        "owns=k_part(0, group=True), completion=",
        {"dqk576_skip_block2": "error"}),
    "last_v_part0_on_part_done": Fault(
        "owns=v_part(0, group=True, active=k < num_k_blocks),",
        "owns=v_part(0, group=True),",
        {"dqk512_kv8192": "error"}),
    "no_s_give": Fault(
        "mk.give(so_ready_l, k, at=(softmax_stage,), owns=s_fragment() + tm(o_tmem_col, 256, warp=warp_idx))",
        "mk.give(so_ready_l, k, at=(softmax_stage,), owns=tm(o_tmem_col, 256, warp=warp_idx))",
        {"dqk512_kv8192": "error"}),
    "no_valid_return": Fault(
        "mk.give(k_valid_free_l, k, at=(softmax_stage,), owns=valid_read(softmax_stage))",
        "mk.give(k_valid_free_l, k, at=(softmax_stage,), owns=())",
        {"dqk512_kv8192": "error"}),
    # The warpgroup reads the peer's row maximum before the barrier that publishes it.
    "no_row_max_publish": Fault(
        """                    txl.ptx.st.shared.f32(rowwise_max_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
                    txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
""",
        """                    txl.ptx.st.shared.f32(rowwise_max_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
""",
        {"dqk512_kv8192": "error"}),
    # The storing lanes read the staged output rows before the barrier that joins their writers.
    "no_output_row_give": Fault(
        """                    # The storing lanes of warps 0 and 1 take the step's staging block of their half.
                    txl.ptx.bar.sync(txl.cast(BAR_WG0_SYNC, "uint32"), txl.uint32(128))
""",
        """                    # The storing lanes of warps 0 and 1 take the step's staging block of their half.
""",
        {"dqk512_kv8192": "error"}),
    # A thread's max-logit cell declared empty.
    "no_max_logit": Fault(
        "scalars = (W(max_logits[s_q_idx, global_head:global_head + 1]),",
        "scalars = (W(max_logits[s_q_idx, global_head:global_head]),",
        {"dqk512_kv8192": "error"}),
    # The source's fence before so_ready (generic S stores before the MMAs read S): on the rescale frontier.
    "no_s_proxy_fence": Fault(
        """                    txl.ptx.fence.proxy.async_.shared__cta()
                    mk.give(so_ready_l""",
        """                    mk.give(so_ready_l""",
        {"dqk576_kv8192_sink_rescale": "error"}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashmlaSparsePrefillHead128Phase1(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(["lengths", "pattern"])
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashmla_sparse_prefill_head128_phase1/plan.md).
    defects = (
        Defect("CTA 1's CTA-scope arrive on CTA 0's so_ready: S stores and O rescale unordered before PV",
               kind="scope", ptx="8.7.1", control=None),
        Defect("CTA 1's CTA-scope arrive on CTA 0's p_free: P loads unordered before the next QK",
               kind="scope", ptx="8.7.1", control=None),
        Defect("cta_group::2 dealloc without synchronizing the peer CTA's Tensor Memory accesses",
               kind="lifetime", ptx="9.7.17.7.1", control="no_pair_sync"),
        Defect("TMEM dealloc without fencing other warps' last tcgen05.ld", kind="tcgen05", ptx="9.7.17",
               control="no_dealloc_fence"),
        Defect("tcgen05.cp of the Q tail not pipelined before the MMA A reads at another address, no wait",
               kind="async", ptx="9.7.18.6.2", control="no_copy_wait"),
    )

    def checker_inputs(self, config):
        c = original._cfg(**_config(config))
        rng = np.random.default_rng(c.seed)
        stride_kv = config.get("stride_kv_s_kv", c.d_qk * c.h_kv)
        stride_idx = config.get("stride_indices_s_q", c.topk * c.h_kv)
        bf16 = lambda shape: rng.standard_normal(shape, dtype=np.float32).astype(ml_dtypes.bfloat16)
        kv = bf16((c.s_kv, stride_kv))
        rows = rng.integers(0, c.s_kv, (c.s_q, stride_idx)).astype(np.int32)
        indices = rows[:, :c.topk]
        if config.get("pattern") == "rescale":
            # Block 2 reads rows 0..127, scaled by 8; the other blocks read rows from 128 on.
            indices[:] = rng.integers(128, c.s_kv, indices.shape)
            indices[:, 256:384] = np.arange(128)
            kv[:128] = (kv[:128].astype(np.float32) * 8).astype(ml_dtypes.bfloat16)
        if config.get("pattern") == "skip_block2":
            indices[:, 256:320] = -1
            indices[:, 320:384] = c.s_kv
        if c.inject_invalid_indices:
            indices[:, 0] = -1
            indices[:, 1] = c.s_kv
            indices[:, 2] = c.s_kv + 17
            indices[:, -1] = -7
        lengths = config.get("lengths")
        topk_length = (np.asarray(lengths, np.int32) if lengths is not None
                       else rng.integers(0, c.topk + 1, c.s_q).astype(np.int32) if c.have_topk_length
                       else np.zeros(c.s_q, np.int32))
        return {
            "q": bf16((c.s_q, c.h_q, c.d_qk)),
            "kv": kv.reshape(-1),
            "indices": rows.reshape(-1),
            "attn_sink": rng.standard_normal(c.h_q, dtype=np.float32),
            "topk_length": topk_length,
            "out": np.zeros((c.s_q, c.h_q, c.d_v), ml_dtypes.bfloat16),
            "max_logits": np.zeros((c.s_q, c.h_q), np.float32),
            "lse": np.zeros((c.s_q, c.h_q), np.float32),
        }




EXAMPLE = FlashmlaSparsePrefillHead128Phase1()
