# This file is a TIRx port of code from flash-attention
# (https://github.com/Dao-AILab/flash-attention @ 00756db9), Copyright (c) 2022,
# the respective contributors, as shown by licenses/AUTHORS.flash-attention.txt
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashAttention-4 forward."""

from __future__ import annotations

import contextlib

import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_copy

from . import program
from tirx_kernels.ported.flashattention import flash_attention4 as original


def case(label, *, batch_size=1, seq_len=256, num_qo_heads=1, num_kv_heads=1, head_dim=128, is_causal=False,
         ctas=None):
    """``ctas``: the CTA count the launch plan reads (``MAX_CTAS``, B200's 148) while the kernel is built; a
    non-causal launch runs min(ctas, tasks) CTAs, each looping over every ctas-th task."""
    return {"label": label, "batch_size": batch_size, "seq_len": seq_len, "num_qo_heads": num_qo_heads,
            "num_kv_heads": num_kv_heads, "head_dim": head_dim, "is_causal": is_causal,
            **({"ctas": ctas} if ctas is not None else {})}


@contextlib.contextmanager
def _max_ctas(module, count):
    """``module.MAX_CTAS`` (the sm_100a launch plan's CTA bound) is ``count`` while a kernel is built."""
    old = module.MAX_CTAS
    if count is not None:
        module.MAX_CTAS = count
    try:
        yield
    finally:
        module.MAX_CTAS = old


# Upstream Racecheck asks for review on both kernels: it cannot tell whether a tcgen05.ld completed through a true
# register dependency before the Tensor Memory's reuse.
_REVIEW = {"racecheck": "review", "racecheck-port": "review"}
# A CTA runs two or more tasks: on the original both upstream checkers report records/flash_attention4/plan.md's change 1 (setmaxnreg without
# a warpgroup barrier).
_PERSISTENT = {**_REVIEW, "racecheck": "error", "synccheck": "error"}

_BENCH = {c["label"]: c for c in original.CONFIGS}

# B200 (one CTA a task when causal, min(148, tasks) persistent CTAs otherwise). GQA 1 pairs one softmax and one
# correction warp on each statistics barrier; GQA 4 uses one barrier per warpgroup. Causal shapes up to 1024 tokens
# use three output stages and two K/V stages, longer ones two and three.
_SMALL = (
    # Three tasks on one CTA, six KV blocks each: every ring wraps within a task (K/V, scores, statistics) and
    # across tasks (Q, output staging, O) (S1, S6).
    {**case("s768_h1_ctas1", seq_len=768, ctas=1), "expected_verdicts": _PERSISTENT},
    # GQA 4 (one statistics barrier per warpgroup, four-head Q/O boxes), four tasks on one CTA.
    {**case("s256_h4kv1_ctas1", num_qo_heads=4, ctas=1), "expected_verdicts": _PERSISTENT},
    # Causal at two and three stages, GQA 4: four CTAs, two of them with one KV block (the MMA and correction
    # loops run zero times).
    {**case("s256_h4kv1_causal", num_qo_heads=4, is_causal=True), "expected_verdicts": _REVIEW},
    # Causal at three and two stages, 8.5 KV blocks: the last task's first Q tile is 64 rows, its second is past
    # the sequence (an empty box), its last KV box is 64 rows; up to nine blocks a task (18 loads on three stages).
    {**case("s1088_h1_causal", seq_len=1088, is_causal=True), "expected_verdicts": _REVIEW},
)
# The benchmark's per-CTA work: non-causal 8192 tokens, seven tasks of 64 KV blocks a CTA (1024 tasks on 148 CTAs);
# causal 8192 tokens, a CTA's one task up to 64 KV blocks.
_LARGE = (
    {**case("large_s8192_h1_ctas5", seq_len=8192, ctas=5), "expected_verdicts": _PERSISTENT},
    {**case("large_s8192_h1_causal", seq_len=8192, is_causal=True), "expected_verdicts": _REVIEW},
)
# Benchmark rows at their shape: the heaviest non-causal (1024 tasks on 148 CTAs), the largest causal grid (1024
# CTAs, two stages), the causal three-stage kernel.
_PRESSURE = tuple({**_BENCH[label], "label": f"pressure_{label}", "expected_verdicts": e} for label, e in (
    ("s8192_h32kv32", _PERSISTENT), ("s8192_h32kv4_causal", _REVIEW), ("s1024_h32kv4_causal", _REVIEW)))
_GPU_BENCH = tuple(original.CONFIGS)


def _qkv(c):
    """A frontier's Q, K, V (numpy, N(0, 1) with seed 0): their values decide the
    correction warpgroup's O rescale."""
    b, s, hq, hkv, d = c["batch_size"], c["seq_len"], c["num_qo_heads"], c["num_kv_heads"], c["head_dim"]
    rng = np.random.default_rng(0)
    q = rng.standard_normal((b, s, hq, d)).astype(np.float16)
    k = rng.standard_normal((b, s, hkv, d)).astype(np.float16)
    v = rng.standard_normal((b, s, hkv, d)).astype(np.float16)
    return q, k, v

# Every configuration is a benchmark row: nothing is left for gpu_only.
_GPU_ONLY = covering(original.CONFIGS, pairs=("seq_len", "num_kv_heads", "is_causal"),
                     covered=_SMALL + _LARGE + _PRESSURE + _GPU_BENCH)


class FlashAttention4(Example):
    original, program = original, program
    meta = frozenset(["ctas"])
    small = _SMALL
    large = _LARGE
    pressure = _PRESSURE
    gpu_only = _GPU_ONLY
    cost = tuple({**case(f"cost_s{n}", seq_len=n), "series": "keys", "size": n} for n in (512, 1024, 2048))
    bench = _GPU_BENCH
    faults = {
        # ---- the numerical contracts: a computation the separation check cannot see, reported in its Task ----
        "load_query_planes_shifted": Fault(
            "(batch_idx * NUM_QO_HEADS + kv_head_idx) * 2\n                                        + (k_part if USE_2CTA else 0),",
            "(batch_idx * NUM_QO_HEADS + kv_head_idx) * 2 + 1\n                                        + (k_part if USE_2CTA else 0),",
            {"s768_h1_ctas1": {"verdict": "numerical", "pattern": "^Task load_query "}}),
        "load_key_value_planes_shifted": Fault(
            "                                    (batch_idx * NUM_KV_HEADS + kv_head_idx) * 2\n                                    + (",
            "                                    (batch_idx * NUM_KV_HEADS + kv_head_idx) * 2 + 1\n                                    + (",
            {"s768_h1_ctas1": {"verdict": "numerical", "pattern": "^Task load_key_value "}}),
        "qk_accumulates": Fault(
            "                                ki != 0,\n", "                                True,\n",
            {"s768_h1_ctas1": {"verdict": "numerical", "pattern": "^Task attention_mma "}}),
        "softmax_always_rescales": Fault(
            "txl.if_(acc_scale_ >= -rescale_threshold)", "txl.if_(acc_scale_ >= txl.float32(0.0))",
            {"s768_h1_ctas1": {"verdict": "numerical", "pattern": "^Task softmax "}}),
        "correction_unnormalized": Fault(
            "mul_f32x2(o_row_f32, 2 * i, norm_scale)", "mul_f32x2(o_row_f32, 2 * i, txl.float32(1.0))",
            {"s768_h1_ctas1": {"verdict": "numerical", "pattern": "^Task correction "}}),
        "store_columns_from_32": Fault(
            "txl.address_of(O_tensor_map),\n                                txl.int32(0),",
            "txl.address_of(O_tensor_map),\n                                txl.int32(32),",
            {"s768_h1_ctas1": {"verdict": "numerical", "pattern": "^Task store_output "}}, count=2),
        # ---- change 2 (tcgen05.wait::ld before returning loaded Tensor Memory) ----
        # Softmax returns S to the MMA warp before its score loads complete: the next QK may overwrite them.
        "no_score_wait_ld": Fault(
            """                # overwrites the columns (records/flash_attention4/plan.md).
                txl.ptx.tcgen05.wait__ld.sync.aligned()
""",
            """                # overwrites the columns (records/flash_attention4/plan.md).
""",
            {"s768_h1_ctas1": "error"}),
        # The rescale returns O before its loads complete (the source).
        "no_rescale_wait_ld": Fault(
            """                            # Port: the O loads complete before the next PV overwrites the columns (records/flash_attention4/plan.md).
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
""",
            "",
            {"s1088_h1_causal": "error"}),
        # The correction epilogue returns O for the next task's PV before its loads complete (the source).
        "no_epilogue_wait_ld": Fault(
            """                    # Port: the O loads complete, and are ordered, before the next task's first PV (records/flash_attention4/plan.md).
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_first, i_q, at=(i_q,), owns=output(i_q, warp=warp_id))""",
            """                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_first, i_q, at=(i_q,), owns=output(i_q, warp=warp_id))""",
            {"s768_h1_ctas1": "error"}),
        # ---- change 3 (tcgen05.fence::before_thread_sync before a thread arrival handing Tensor Memory on) ----
        # Softmax publishes P's first part without the fence after its stores (stores read by the MMA).
        "no_p_fence": warned(Fault(
            """                # Port: the lanes' P stores before the MMA warp reads them (records/flash_attention4/plan.md).
                txl.ptx.tcgen05.fence__before_thread_sync()
""",
            "",
            {"s768_h1_ctas1": "error"}), 'W-tcgen'),
        # The correction epilogue returns O to the next task's PV without the fence after its loads (loads
        # overwritten by the MMA).
        "no_epilogue_fence": warned(Fault(
            """                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_first, i_q, at=(i_q,), owns=output(i_q, warp=warp_id))""",
            """                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    mk.give(p_first, i_q, at=(i_q,), owns=output(i_q, warp=warp_id))""",
            {"s768_h1_ctas1": "error"}), 'W-tcgen'),
        # The correction warpgroup returns O to the next PV without the fence after its rescale (each block).
        "no_rescale_return_fence": warned(Fault(
            """                    # Port: the lanes' O accesses before the next PV (records/flash_attention4/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
""",
            "",
            {"s1088_h1_causal": "error"}), 'W-tcgen'),
        # ---- change 4 (tcgen05.fence::after_thread_sync after a wait before tcgen05 accesses) ----
        # The correction warpgroup rescales O without the fence after the statistics barrier.
        "no_rescale_fence": warned(Fault(
            """                            # (records/flash_attention4/plan.md).
                            txl.ptx.tcgen05.fence__after_thread_sync()
""",
            """                            # (records/flash_attention4/plan.md).
""",
            {"s1088_h1_causal": "error"}), 'W-tcgen'),
        # Softmax loads S after the MMA's commit without the fence its take emits (the loop's waits).
        "no_score_fence": without_after_fence(
            _PROGRAM, "mk.take(score_full, wg_id, at=(wg_id, score_epoch.phase),", {"s768_h1_ctas1": "warning"}),
        # The correction epilogue loads O after the MMA's last commit without the fence its take emits (the task's
        # end).
        "no_output_fence": without_after_fence(
            _PROGRAM, "mk.take(output_full, i_q, at=(i_q, tmem_epoch.phase), owns=output(i_q, warp=warp_id))",
            {"s768_h1_ctas1": "warning"}),
        # ---- the source's synchronization, one control per situation and mechanism ----
        # S1: the load warp refills a K/V stage without waiting for the MMA's release (mbarrier wait).
        "no_kv_empty_take": Fault(
            """                    mk.take(kv_empty, kv_pipe.stage, at=(kv_pipe.stage, kv_pipe.phase),
                            owns=kv_stage(kv_pipe.stage))
""",
            "",
            {"s768_h1_ctas1": "error"}),
        # S1: the MMA reads a Q stage without waiting for its TMA load (TMA completion).
        "no_q_full_take": Fault(
            """                    mk.take(q_full, i_q, at=(i_q, q_epoch.phase), owns=q_stage(i_q))
""",
            "",
            {"s768_h1_ctas1": "error"}),
        # S1, S6: the MMA releases a Q stage for the next task by a thread arrival, before its reads of the stage
        # complete (tcgen05.commit).
        "q_release_by_thread": Fault(
            """                                    mk.give(q_empty, i_q, at=(i_q,), owns=q_stage(i_q), completion="tcgen05")""",
            """                                    mk.give(q_empty, i_q, at=(i_q,), owns=q_stage(i_q), completion="thread")""",
            {"s768_h1_ctas1": "error"}),
        # S1: softmax publishes P's first part before its stores complete (tcgen05.wait::st).
        "no_p_wait_st": Fault(
            """                txl.ptx.tcgen05.wait__st.sync.aligned()
                # Port: the lanes' P stores before the MMA warp reads them (records/flash_attention4/plan.md).
""",
            """                # Port: the lanes' P stores before the MMA warp reads them (records/flash_attention4/plan.md).
""",
            {"s768_h1_ctas1": "error"}),
        # S6: the store warp releases the first output staging to the next task before its bulk store has read it
        # (cp.async.bulk.wait_group.read).
        "no_store_wait_group": Fault(
            """                txl.ptx.cp.async_.bulk.wait_group(1)
""",
            "",
            {"s768_h1_ctas1": "error"}),
        # S3: the row sum after the last KV block, published to the correction warpgroup before it is stored
        # (named barrier).
        "stats_before_row_sum": Fault(
            """                with txl.if_(tid_in_wg < BLK_M), txl.then_():
                    txl.ptx.st.shared.f32(
                        sScale.ptr_to([ROW_SUM_BASE + tid_in_wg + wg_id * BLK_M]), row_sum[0]
                    )
                mk.give(stats, wg_id, at=(txl.cast(stats_name(wg_id), ty="uint32"),), owns=(stats_cell(wg_id),))
""",
            """                mk.give(stats, wg_id, at=(txl.cast(stats_name(wg_id), ty="uint32"),), owns=(stats_cell(wg_id),))
                with txl.if_(tid_in_wg < BLK_M), txl.then_():
                    txl.ptx.st.shared.f32(
                        sScale.ptr_to([ROW_SUM_BASE + tid_in_wg + wg_id * BLK_M]), row_sum[0]
                    )
""",
            {"s256_h4kv1_ctas1": "error"}),
        # S3: the O box a store writes declared one row short (the tail tile included).
        "short_o_box": Fault(
            """            last = txl.min(q_tile_start(i_q) + SEQ_Q_PER_TILE, SEQ_LEN_Q)
            if GQA_RATIO == 1:
                plane = (current["b"] * NUM_QO_HEADS + current["h"]) * 2""",
            """            last = txl.min(q_tile_start(i_q) + SEQ_Q_PER_TILE - 1, SEQ_LEN_Q)
            if GQA_RATIO == 1:
                plane = (current["b"] * NUM_QO_HEADS + current["h"]) * 2""",
            {"s1088_h1_causal": "error"}),
        # S5 (causal: the epilogue on softmax): softmax hands the staged output to the store warp's TMA without
        # the proxy fence after its generic stores.
        "no_softmax_epilogue_proxy_fence": Fault(
            """                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(stage_full, wg_id""",
            """                mk.give(stage_full, wg_id""",
            {"s1088_h1_causal": "error"}),
    }
    # The original's defects the checker found (the port repairs them; records/flash_attention4/plan.md).
    defects = (
        Defect('repeated setmaxnreg without warpgroup sync', kind='usage', ptx='9.7.20.5', upstream='racecheck,synccheck'),
        Defect('no tcgen05.wait::ld before softmax returns S', kind='async', ptx='9.7.17.6.4.5', control='no_score_wait_ld'),
        Defect('no tcgen05.wait::ld before the correction rescale returns O', kind='async', ptx='9.7.17.6.4.5', control='no_rescale_wait_ld'),
        Defect('no tcgen05.wait::ld before the epilogue returns O', kind='async', ptx='9.7.17.6.4.5', control='no_epilogue_wait_ld'),
        Defect('no fence::before_thread_sync before TMEM-handoff arrives', kind='tcgen05', ptx='9.7.17.6.3', control='no_p_fence'),
        Defect('no fence::after_thread_sync after waits before tcgen05 ops', kind='tcgen05', ptx='9.7.17.6.3', control='no_rescale_fence'),
    )

    def get_kernel(self, module, case):
        with _max_ctas(module, case.get("ctas")):
            return super().get_kernel(module, case)

    def checker_inputs(self, c):
        from tirx_harness.numsim.cases import TensorMap

        b, s, hq, hkv, d = c["batch_size"], c["seq_len"], c["num_qo_heads"], c["num_kv_heads"], c["head_dim"]
        gqa = hq // hkv
        rows = original.BLK_M // gqa
        q, k, v = (aligned_copy(t) for t in _qkv(c))
        o = aligned_copy(np.zeros((b, s, hq, d), np.float16))

        def tensor_map(base, shape, strides, box):
            return TensorMap(base=base, dtype="float16", global_shape=shape, global_strides=strides, box_shape=box,
                             element_strides=(1,) * len(shape), swizzle="128B", fill_mode="none").numpy()

        def q_map(t):
            if gqa == 1:
                return tensor_map(t, (d // 2, s, b * hq * 2), (hq * d * 2, d), (d // 2, rows, 2))
            return tensor_map(t, (d // 2, hq, s, b * 2), (d * 2, hq * d * 2, d), (d // 2, gqa, rows, 2))

        def kv_map(t):
            return tensor_map(t, (d // 2, s, b * hkv * 2), (hkv * d * 2, d), (d // 2, original.BLK_N, 2))

        return {"Q_tensor_map": q_map(q), "Q_tensor_map_1": q_map(q), "K_tensor_map": kv_map(k),
                "K_tensor_map_1": kv_map(k), "V_tensor_map": kv_map(v), "V_tensor_map_1": kv_map(v),
                "O_tensor_map": q_map(o)}


EXAMPLE = FlashAttention4()
