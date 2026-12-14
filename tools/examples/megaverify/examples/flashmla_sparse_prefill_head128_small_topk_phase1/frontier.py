# This file is a TIRx port of code from FlashMLA
# (https://github.com/deepseek-ai/FlashMLA @ 9241ae3e), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashMLA's sparse prefill head128 small-topk phase-1 kernel."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from . import program
from tirx_kernels.ported.flashmla import sparse_prefill_head128_small_topk_phase1 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "num_sm", "pattern", "lengths"}


def _load_original_no_pdl():
    """The pinned source with its launch-only PDL attribute off (original.py stays unchanged; records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md)."""
    source = Path(original.__file__).read_text()
    before, after = "programmatic_stream_serialization=True", "programmatic_stream_serialization=False"
    if source.count(before) != 1:
        raise RuntimeError(f"PDL specialization expected one {before!r}")
    source = source.replace(before, after)
    name = f"{__package__}.frontier_original_no_pdl"
    module = types.ModuleType(name)
    module.__file__ = str(original.__file__)
    module.__package__ = __package__
    sys.modules[name] = module
    exec(compile(source, str(original.__file__), "exec", dont_inherit=True), module.__dict__)  # noqa: S102
    return module


_ORIGINAL_NO_PDL = _load_original_no_pdl()


def case(label, *, s_q=1, s_kv=256, topk=64, num_sm=None, **flags):
    c = {"label": label, "s_q": s_q, "s_kv": s_kv, "topk": topk, "h_q": original.B_H, "enable_pdl": False, **flags}
    if num_sm is not None:
        c["num_sm"] = num_sm
    return c


# "pattern": "rescale" makes key rows 64-127 large (block 1 raises the maximum by about 8 in log2 units: the O
# rescale; later blocks do not); "invalid" writes the legacy port's invalid-index pattern.
_SMALL_CASES = (
    case("one_query_topk64", have_attn_sink=True),
    # Four queries of five blocks on one cluster (CLC): the four-stage K ring and the mask ring wrap five times,
    # every per-query barrier four times, the output of query j-1 written while j runs; O rescales (S1, S6).
    case("persistent_sq4_topk320_sms2", s_q=4, topk=320, have_attn_sink=True, pattern="rescale", num_sm=2),
    case("persistent_lengths_strides_sms2", s_q=4, s_kv=512, topk=512, have_attn_sink=True, have_topk_length=True,
         lengths=(0, 1, 129, 385), stride_kv_s_kv=544, stride_indices_s_q=544, num_sm=2),
    case("persistent_invalid_nosink_sms2", s_q=4, s_kv=512, topk=320, pattern="invalid", num_sm=2),
    case("invalid_flag_sms2", s_q=3, s_kv=512, topk=192, have_topk_length=True, inject_invalid_indices=True,
         num_sm=2),
    case("two_clusters_sq5_sms4", s_q=5, topk=128, have_attn_sink=True, num_sm=4),
)
# The benchmark's per-cluster work: 4096 queries of 20 blocks over 74 clusters is 55 queries a cluster; here one
# resident cluster takes them all through CLC.
_LARGE_CASES = (case("large_sq55_topk1280_sms2", s_q=55, s_kv=8192, topk=1280, have_attn_sink=True, num_sm=2),)
# A benchmark row at its shape on the real SM count (74 resident clusters, 4096 queries through CLC); the key count
# changes only index values.
_PRESSURE_CASES = tuple({**c, "label": c["label"].replace("bench_", "pressure_"), "enable_pdl": False, "num_sm": 148}
                        for c in original.CONFIGS if c["s_kv"] == 8192)
_COST_CASES = (
    tuple({**case(f"cost_sq{n}", s_q=n, s_kv=8192, topk=512, have_attn_sink=True, num_sm=2), "series": "queries",
           "size": n} for n in (4, 8, 16))
    + tuple({**case(f"cost_topk{k}", s_q=4, s_kv=8192, topk=k, have_attn_sink=True, num_sm=2), "series": "topk",
             "size": k} for k in (256, 640, 1280))
)
_GPU_BENCH_CASES = tuple({**c, "enable_pdl": True} for c in original.CONFIGS)
# Every configuration is a benchmark row: nothing is left for gpu_only.
_GPU_ONLY = covering(original.CONFIGS, pairs=("s_kv", "topk"),
                     covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda c: {k: v for k, v in c.items() if k not in _META and k != "enable_pdl"})


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


_FAULTS = {
    # CTA 1's P-free arrival at the source's CTA scope (the original); a second block waits for it.
    # CTA 1's S/O arrival at the source's CTA scope (the original).
    # CTA 1's O-free arrival at the source's CTA scope (the original).
    # The CLC response readers release and the issuer acquires at CTA scope (the original).
    # The O loads follow the q_released wait without tcgen05.fence::after_thread_sync (the original).
    "no_q_released_fence": without_after_fence(
        _PROGRAM, "mk.take(q_released_l, 0, at=(0, output_epoch), owns=tm(0, 256, warp=warp_idx))",
        {"one_query_topk64": "warning"}),
    # The O-free arrival without tcgen05.fence::before_thread_sync after the last O loads (the original).
    "no_t_out_empty_fence": warned(Fault(
        """                    txl.ptx["tcgen05.fence::before_thread_sync"]()
                    mk.give(t_out_empty_l""",
        """                    mk.give(t_out_empty_l""",
        {"persistent_sq4_topk320_sms2": {"verdict": "error"}}), 'W-tcgen'),
    # Warp 0 deallocates where the source does, before any synchronization with the peer CTA (the original).
    "dealloc_before_cluster_sync": Fault(
        """            # Port: the deallocation moves after the final cluster_sync (records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md).
""",
        """            with txl.if_(warp_idx == 0), txl.then_():
                txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](
                    txl.uint32(0), txl.uint32(512)
                )
""",
        {"one_query_topk64": {"verdict": "error"}}),
    # The output returns to the launch while the last store may still write it (the original has no wait).
    "no_final_store_wait": Fault(
        """                        txl.ptx["cp.async.bulk.wait_group"](0)
                        mk.give(launcher, 0, owns=stored_boxes)""",
        """                        mk.give(launcher, 0, owns=stored_boxes)""",
        {"one_query_topk64": {"verdict": "error"}}),
    # The Q copier republishes Q without waiting for both CTAs' acknowledgements of the previous copy.
    "no_tq_consumed_take": Fault(
        """                                with txl.if_(last_valid != 0), txl.then_():
                                    mk.take(tq_consumed_l, 0, at=(0, previous_epoch), owns=())
""",
        "",
        {"persistent_sq4_topk320_sms2": {"verdict": "error"}}),
    # One gather lane's rows are not published: the MMA reads a stage half no loader gave.
    "no_k_ready_give": Fault(
        """                            mk.give(k_ready_l, k_pipe.stage, at=(k_pipe.stage,), owns=kv_piece(k_pipe.stage, wg1_warp_idx),
                                    completion="target")
""",
        "",
        {"one_query_topk64": {"verdict": "error"}}),
    # The storer reads the staging rows before the barrier that joins their writers.
    "short_output_sync": Fault(
        """            storer = (warp_idx == 0) & (lane_idx == 0)
            txl.ptx.bar.sync(txl.cast(0, "uint32"), txl.uint32(128))
""",
        """            storer = (warp_idx == 0) & (lane_idx == 0)
""",
        {"one_query_topk64": {"verdict": "error"}}),
    # A thread's max-logit cell declared empty.
    "no_max_logit": Fault(
        "W(max_logits[wg3_s_q_idx, head_idx:head_idx + 1])",
        "W(max_logits[wg3_s_q_idx, head_idx:head_idx])",
        {"one_query_topk64": {"verdict": "error"}}),
    "q_consumed_no_rows": Fault(
        "mk.take(q_consumed_l, 0, at=(0, q_epoch), owns=output_rows())",
        "mk.take(q_consumed_l, 0, at=(0, q_epoch), owns=())",
        {"persistent_sq4_topk320_sms2": {"verdict": "error"}}),
    "k_empty_no_stage": Fault(
        "mk.give(k_empty_l, prev_buf, at=(prev_buf,), owns=kv_slot(prev_buf, group=True),",
        "mk.give(k_empty_l, prev_buf, at=(prev_buf,), owns=(),",
        {"persistent_sq4_topk320_sms2": {"verdict": "error"}}),
    "li_empty_no_cell": Fault(
        "mk.give(li_empty_l, 0, at=(0,), owns=scale_read)",
        "mk.give(li_empty_l, 0, at=(0,), owns=())",
        {"persistent_sq4_topk320_sms2": {"verdict": "error"}}),
    "valid_empty_no_word": Fault(
        """                        mk.give(valid_empty_l, index_pipe.stage, at=(index_pipe.stage,),
                                owns=valid_word(index_pipe.stage, local_warp_idx))""",
        """                        mk.give(valid_empty_l, index_pipe.stage, at=(index_pipe.stage,),
                                owns=())""",
        {"persistent_sq4_topk320_sms2": {"verdict": "error"}}),
    # The pair reads the peer's row maximum before the barrier that publishes it.
    "pair_exchange_no_slots": Fault(
        """                        txl.ptx.st.shared.f32(rowwise_max_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
                        txl.ptx.bar.sync(txl.cast(pair_bar, "uint32"), txl.uint32(64))
""",
        """                        txl.ptx.st.shared.f32(rowwise_max_buf.ptr_to([idx_in_warpgroup]), cur_pi_max)
""",
        {"one_query_topk64": {"verdict": "error"}}),
}


class FlashmlaSparsePrefillHead128SmallTopkPhase1(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset({"num_sm", "pattern", "lengths"})
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashmla_sparse_prefill_head128_small_topk_phase1/plan.md).
    defects = (
        Defect("CTA 1 arrives on CTA 0's p_empty at CTA scope", kind="scope", ptx="8.7.1",
               control=None),
        Defect("CTA 1 arrives on CTA 0's so_full at CTA scope", kind="scope", ptx="8.7.1",
               control=None),
        Defect("CTA 1 arrives on CTA 0's t_out_empty at CTA scope", kind="scope", ptx="8.7.1",
               control=None),
        Defect("CTA 1's CLC readers release clc_empty at CTA scope", kind="scope", ptx="8.7.1",
               control=None),
        Defect("no tcgen05.fence::after_thread_sync after the q_released wait", kind="tcgen05", ptx="9.7.17.6.4.2",
               control="no_q_released_fence"),
        Defect("no tcgen05.fence::before_thread_sync before the t_out_empty arrival", kind="tcgen05",
               ptx="9.7.17.6.4.4", control="no_t_out_empty_fence"),
        Defect("cta_group::2 TMEM deallocation without synchronizing with the peer CTA", kind="lifetime",
               ptx="9.7.17.7.1", control="dealloc_before_cluster_sync"),
    )

    def kernel(self, config):
        values = _config(config)
        enable_pdl = bool(values.pop("enable_pdl", True))
        migrated = self.program.get_kernel(**values, enable_pdl=enable_pdl, backend_config=self.backend)
        return migrated

    def get_kernel(self, module, case):
        values = _config(case)
        enable_pdl = bool(values.pop("enable_pdl", True))
        if hasattr(module, "make_kernel") and "enable_pdl" in module.get_kernel.__code__.co_varnames:
            return module.get_kernel(**values, enable_pdl=enable_pdl, backend_config=self.backend)
        return (module if enable_pdl else _ORIGINAL_NO_PDL).get_kernel(**values, backend_config=self.backend)

    def checker_options(self, config):
        return {"num_sm": config["num_sm"]} if "num_sm" in config else {}

    def checker_inputs(self, config):
        values = _config(config)
        values.pop("enable_pdl", None)
        c = original._cfg(**values)
        stride_kv = int(values.get("stride_kv_s_kv", c.d_qk))
        stride_idx = int(values.get("stride_indices_s_q", c.topk))
        rng = np.random.default_rng(c.seed)
        pattern = config.get("pattern")
        if pattern == "rescale":
            q = np.full((c.s_q, c.h_q, c.d_qk), 0.0625, np.float32).astype(ml_dtypes.bfloat16)
            kv = np.full((c.s_kv, stride_kv), 0.125, np.float32)
            kv[64:128, :] = 4.0
            kv = kv.astype(ml_dtypes.bfloat16)
        else:
            q = rng.standard_normal((c.s_q, c.h_q, c.d_qk), dtype=np.float32).astype(ml_dtypes.bfloat16)
            kv = rng.standard_normal((c.s_kv, stride_kv), dtype=np.float32).astype(ml_dtypes.bfloat16)
        indices = np.zeros((c.s_q, stride_idx), np.int32)
        if pattern == "rescale":
            indices[:, :c.topk] = np.arange(c.topk)[None, :] % c.s_kv
        else:
            indices[:, :c.topk] = rng.integers(0, c.s_kv, (c.s_q, c.topk))
        if pattern == "invalid":
            indices[0, :c.topk] = -7
            indices[1, 256:c.topk] = c.s_kv
            indices[2, 256:c.topk] = -7
            indices[3, 0] = -1
        if c.inject_invalid_indices:
            indices[:, 0] = -1
            indices[:, 1] = c.s_kv
            indices[:, 2] = c.s_kv + 17
            indices[:, c.topk - 1] = -7
        if config.get("lengths") is not None:
            topk_length = np.array(config["lengths"], np.int32)
        elif c.have_topk_length:
            topk_length = rng.integers(0, c.topk + 1, c.s_q).astype(np.int32)
        else:
            topk_length = np.zeros(c.s_q, np.int32)
        return {
            "q": q,
            "kv": kv.reshape(-1),
            "indices": indices.reshape(-1),
            "attn_sink": rng.standard_normal(c.h_q, dtype=np.float32),
            "topk_length": topk_length,
            "out": np.zeros((c.s_q, c.h_q, c.d_v), ml_dtypes.bfloat16),
            "max_logits": np.zeros((c.s_q, c.h_q), np.float32),
            "lse": np.zeros((c.s_q, c.h_q), np.float32),
        }




EXAMPLE = FlashmlaSparsePrefillHead128SmallTopkPhase1()
