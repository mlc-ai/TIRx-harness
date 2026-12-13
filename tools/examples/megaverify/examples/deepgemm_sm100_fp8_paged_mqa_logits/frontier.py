# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for DeepGEMM's SM100 FP8 paged MQA logits kernel."""

from __future__ import annotations

import numpy as np

from examples.example import META, Defect, Example, Fault, covering, warned
from examples.support import aligned_copy

from . import program
from tirx_kernels.ported.deepgemm import paged_mqa_logits_fp8 as original


def case(label, *, batch_size=1, next_n=1, max_num_pages=4, page_size=64, head_dim=32, num_heads=64, num_sms=1,
         logits_dtype="float32", varlen=False, indices_pair_stride=1, context_len=None, context_step=0):
    """Batch ``b`` has ``context_len - b * context_step`` keys (default: all pages full)."""
    return {"label": label, "batch_size": batch_size, "next_n": next_n, "max_num_pages": max_num_pages,
            "num_pages": max_num_pages, "page_size": page_size, "head_dim": head_dim, "num_heads": num_heads,
            "num_sms": num_sms, "logits_dtype": logits_dtype, "varlen": varlen,
            "indices_pair_stride": indices_pair_stride,
            "context_len": max_num_pages * page_size if context_len is None else context_len,
            "context_step": context_step}


def _schedule(lens, split_kv, num_sms):
    """DeepGEMM's ``get_paged_mqa_logits_metadata``: an equal share of 256-key splits per SM, as (atom, split)."""
    prefix = np.concatenate([[0], np.cumsum([(int(n) + split_kv - 1) // split_kv for n in lens])])
    share, extra = divmod(int(prefix[-1]), num_sms)
    rows = []
    for sm in range(num_sms + 1):
        start = sm * share + min(sm, extra)
        atom = int(np.searchsorted(prefix, start, side="right")) - 1
        rows.append((atom, start - int(prefix[atom])) if atom < len(lens) else (len(lens), 0))
    return np.array(rows, np.int32)


# A query atom is one or two tokens; each task is one 256-key split, one 128-key tile per math warpgroup, through each
# warpgroup's three-stage KV ring and one-stage accumulator; the Q ring has three stages (an atom). The schedule is
# DeepGEMM's metadata (``_schedule``): an equal share of splits per CTA, from the context lengths.
# Upstream Racecheck on the original: a math thread's KV scale read races the next TMA write of the stage (only lane
# 0's reads are released, records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md change 1), on every frontier with a KV stage reused (4 or more tasks on a CTA); the
# marker-erased program is clean.
_ORIGINAL_RACE = {"racecheck": "error"}
_BENCH = tuple(original.SGLANG_BENCH_CONFIGS)
_DEEP, _IDLE, _ODD, _VARLEN, _SPLIT = ("deep_b7_n2", "one_page_sm4", "next3_h32_d64_bf16", "varlen_pairs_d128",
                                       "sm2_split_query")
_SMALL = (
    # One CTA: 7 two-token atoms (Q ring), 2 splits each (14 tasks: KV ring and accumulator of each group), contexts
    # 512, 472, ..., 272 (the last split partial, its second tile past the context for 272).
    {**case(_DEEP, batch_size=7, next_n=2, max_num_pages=8, context_step=40), "expected_verdicts": _ORIGINAL_RACE},
    # One 40-key page: warpgroup 1's tile lies past the context; CTAs 1-3 have no task.
    case(_IDLE, num_sms=4, context_len=40),
    # Three tokens: two atoms a batch, the second one token (its Q box overhangs the last batch's tokens).
    {**case(_ODD, batch_size=2, next_n=3, num_heads=32, head_dim=64, logits_dtype="bfloat16"),
     "expected_verdicts": _ORIGINAL_RACE},
    # Varlen: batches paired by the indices (an atom of two batches), page size 32.
    case(_VARLEN, batch_size=4, varlen=True, indices_pair_stride=2, page_size=32, head_dim=128, max_num_pages=8,
         context_len=250, context_step=30),
    # Two CTAs over 9 splits: CTA 0 takes batch 0 and two splits of batch 1, CTA 1 the third split of batch 1 (its
    # start in the middle of a query) and batch 2.
    {**case(_SPLIT, batch_size=3, num_sms=2, max_num_pages=12, context_len=768), "expected_verdicts": _ORIGINAL_RACE},
)
# The benchmark's per-CTA work on one CTA: target verify at next_n 6, batch 16, 1280 pages has 3 atoms x 320 splits a
# batch, 104 splits a CTA on 148 SMs; here 3 atoms x 35 splits (64 heads, head dim 128).
_LARGE = ({**case("large_n6_ctx8960_sm1", next_n=6, max_num_pages=140, head_dim=128),
           "expected_verdicts": _ORIGINAL_RACE},)
# The benchmark at its real shape on 148 CTAs: the heaviest target-verify row and the heaviest decode row.
_PRESSURE = (
    {**case("pressure_b16_n6_mp1280_h64", batch_size=16, next_n=6, max_num_pages=1280, head_dim=128, num_sms=148),
     "expected_verdicts": _ORIGINAL_RACE},
    {**case("pressure_b16_n1_mp2048_h64", batch_size=16, max_num_pages=2048, head_dim=128, num_sms=148),
     "expected_verdicts": _ORIGINAL_RACE},
)


def _params(c):
    """A case's parameters as the original's configurations name them."""
    return {key: c.get(key) for key in ("batch_size", "next_n", "max_num_pages", "num_heads", "head_dim",
                                        "page_size", "logits_dtype", "varlen", "context_pattern")}


# The original's configurations that, with the frontiers, pressure and benchmark rows, take every value and every
# pair of the atom (next_n), the head count (MMA N) and the context pattern (the splits per atom).
_GPU_ONLY = covering(original.CONFIGS, pairs=("next_n", "num_heads", "context_pattern"),
                     covered=_SMALL + _LARGE + _PRESSURE + _BENCH, view=_params)


def _lens(config):
    """Batch ``b``'s context length (every token of the batch)."""
    return np.array([config["context_len"] - i * config["context_step"] for i in range(config["batch_size"])],
                    np.int32)


def _schedule_meta(config):
    """The checker's schedule: DeepGEMM's metadata over the atoms; varlen on one CTA, the whole atom
    stream."""
    spec = original._make_config(**{k: v for k, v in config.items() if k not in _NOT_ARGUMENTS})
    if spec.varlen:
        assert spec.num_sms == 1
        return np.array([(0, 0), (spec.batch_size, 0)], np.int32)
    atom = 2 if spec.next_n >= 2 else 1
    return _schedule(np.repeat(_lens(config), (spec.next_n + atom - 1) // atom), spec.split_kv, spec.num_sms)


_NOT_ARGUMENTS = META | {"context_len", "context_step"}


def _no_wait(link, frontiers, count=1):
    """The take of ``link`` removed (its arguments still evaluated)."""
    return Fault(f"mk.take({link}, ", f"(lambda *_, **__: None)({link}, ", {f: "error" for f in frontiers}, count)


_FAULTS = {
    # ---- change 1 (S1 KV ring): lane 0 releases the KV stage before the other lanes' scale reads are ordered
    # before it ----
    "no_kv_warp_sync": Fault(
        """                    # Port: the warp's scale reads are ordered before lane 0's arrive (records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md).
                    txl.cuda.warp_sync()
""",
        "",
        {_DEEP: "error"}),
    # ---- change 2 (S1 accumulator): lane 0 releases the accumulator before the other lanes' fences are ordered
    # before it ----
    "no_accumulator_warp_sync": Fault(
        """                        # Port: every lane's fence is ordered before lane 0's arrive (records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md).
                        txl.cuda.warp_sync()
""",
        "",
        {_DEEP: "error"}),
    # ---- change 3 (S1 KV and Q rings): the loaders overwrite scales / weights the math threads read through the
    # generic proxy, without fence.proxy.async ----
    "no_kv_proxy_fence": Fault(
        """                # Port: the math threads' generic scale reads before the TMA overwrite (records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md).
                txl.ptx.fence.proxy.async_.shared__cta()
""",
        "",
        {_DEEP: "error"}),
    "no_q_proxy_fence": Fault(
        """                if reuse:
                    # Port: the math threads' generic weight reads before the TMA overwrite (records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md).
                    txl.ptx.fence.proxy.async_.shared__cta()
""",
        "",
        {_DEEP: "error"}),
    # ---- S1: the Q ring's reuse wait (released when the next atom starts); the accumulator's commit, release fence,
    # loads and teardown ----
    "no_q_empty_wait": _no_wait("q_empty", (_DEEP,)),
    "no_accum_full_wait": _no_wait("accum_full", (_DEEP,)),
    # The math threads release the accumulator without tcgen05.fence::before_thread_sync after their loads.
    "no_accumulator_fence": warned(Fault(
        """                        txl.ptx.tcgen05.fence__before_thread_sync()
                        # Port: every lane's fence""",
        """                        # Port: every lane's fence""",
        {_DEEP: "error"}), 'W-tcgen'),
    "no_load_wait": Fault("txl.ptx.tcgen05.wait__ld.sync.aligned()\n", "pass\n", {_DEEP: "error"}),
    # The math warps' last TMEM loads before the dealloc.
    "no_dealloc_barrier": Fault("                txl.ptx.bar.sync(8, txl.uint32(num_math_threads))\n", "",
                                {_DEEP: "error"}),
    # A warp's logits columns declared one column short (the partial last split).
    "short_logits": Fault(
        '* txl.cast(logits_stride, "uint64") + 32])',
        '* txl.cast(logits_stride, "uint64") + 31])',
        {_DEEP: "error"}),
    # ---- S2: a CTA without a task loads no Q stage and returns none ----
    "idle_cta_returns_q": Fault(
        "weight_read(q_stage, has_q_stage != txl.uint32(0))", "weight_read(q_stage)", {_IDLE: "error"}),
    # ---- S6: a CTA's schedule ends in the middle of a query: Q returns with its last task there ----
    "split_end_keeps_q": Fault(
        'txl.And(state["cur_q"][0] == end_q_atom_idx, state["cur_kv"][0] == end_kv_idx))',
        "txl.bool(False))", {_SPLIT: "error"}),
    # ---- S3: the Q stage's TMA completion (the one-token atom's overhanging box) ----
    "no_q_full_wait": _no_wait("q_full", (_ODD,), count=2),
}


class FP8PagedMQALogits(Example):
    original, program = original, program
    meta = frozenset({"context_len", "context_step"})
    small = _SMALL
    large = _LARGE
    pressure = _PRESSURE
    gpu_only = _GPU_ONLY
    cost = tuple({**case(f"cost_ctx{n}", batch_size=2, max_num_pages=n // 64, head_dim=128, num_sms=2),
                  "series": "keys", "size": n} for n in (1024, 2048, 4096))
    bench = _BENCH
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md).
    defects = (
        Defect('lane-0 kv_empty arrive without __syncwarp after warp reads', kind='sync', ptx='8.7.1', control='no_kv_warp_sync'),
        Defect('lane-0 accum_empty arrive without __syncwarp after fences', kind='sync', ptx='8.7.1', control='no_accumulator_warp_sync'),
        Defect('no fence.proxy.async before KV-stage TMA overwrite', kind='proxy', ptx='9.7.9.26.2', control='no_kv_proxy_fence', upstream='racecheck'),
        Defect('no fence.proxy.async before Q-stage TMA overwrite', kind='proxy', ptx='9.7.9.26.2', control='no_q_proxy_fence'),
    )

    def checker_options(self, config):
        return {"num_sm": config["num_sms"]}

    def checker_inputs(self, config):
        from tirx_harness.numsim.cases import TensorMap

        spec = original._make_config(**self.arguments(config))
        b, n, heads, dim, page, pages = (spec.batch_size, spec.next_n, spec.num_heads, spec.head_dim, spec.page_size,
                                         spec.num_pages)
        atom = 2 if spec.varlen or n >= 2 else 1
        lens = _lens(config)
        rng = np.random.default_rng(spec.seed)
        q = aligned_copy(rng.integers(0, 120, (b * n * heads, dim)).astype(np.uint8))
        kv = aligned_copy(rng.integers(0, 120, (pages, page, dim)).astype(np.uint8))
        scales = aligned_copy(rng.uniform(0.5, 1.5, (pages, page)).astype(np.float32))
        weights = aligned_copy(rng.standard_normal((b * n, heads), dtype=np.float32))
        schedule = _schedule_meta(config)
        if spec.varlen:
            # Paired batches advance by two.
            indices = np.arange(b, dtype=np.int32) // spec.indices_pair_stride
        else:
            indices = np.zeros(b, np.int32)

        def tensor_map(base, shape, strides, box, dtype, swizzle=None):
            return TensorMap(base=base, dtype=dtype, global_shape=shape, global_strides=strides, box_shape=box,
                             element_strides=(1,) * len(shape), swizzle=swizzle, fill_mode="none").numpy()

        return {
            "batch_size": np.uint32(b),
            "logits_stride": np.uint32(spec.logits_stride),
            "block_table_stride": np.uint32(spec.max_num_pages),
            "context_lens_flat": np.repeat(lens, n).astype(np.int32),
            "logits_flat": np.zeros(b * n * spec.logits_stride, np.float32 if spec.logits_dtype == "float32" else np.uint16),
            "block_table_flat": np.tile(np.arange(spec.max_num_pages, dtype=np.int32), b),
            "indices": indices,
            "schedule_meta_flat": schedule.ravel(),
            "tensor_map_q": tensor_map(q, (dim, b * n * heads), (dim,), (dim, atom * heads), "uint8", f"{dim}B"),
            "tensor_map_kv": tensor_map(kv, (dim, page, pages), (dim, dim * page), (dim, page, 1), "uint8", f"{dim}B"),
            "tensor_map_kv_scales": tensor_map(scales, (page, pages), (page * 4,), (page, 1), "float32"),
            "tensor_map_weights": tensor_map(weights, (heads, b * n), (heads * 4,), (heads, atom), "float32"),
        }


EXAMPLE = FP8PagedMQALogits()
