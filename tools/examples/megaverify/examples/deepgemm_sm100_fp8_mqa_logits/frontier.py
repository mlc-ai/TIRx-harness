# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for DeepGEMM's SM100 FP8 MQA logits kernel."""

from __future__ import annotations


import numpy as np

from examples.support import aligned_copy

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from . import program
from tirx_kernels.ported.deepgemm import mqa_logits_fp8 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "rows"}


def case(label, *, seq_len=2, seq_len_kv=256, num_heads=64, head_dim=32, num_sms=1, logits_dtype="float32",
         compressed_logits=False, rows="full"):
    """``num_sms`` CTAs share the persistent query blocks (``block_q = 128 / num_heads`` queries each); ``rows`` is
    each query's key range (``_rows``)."""
    return {"label": label, "seq_len": seq_len, "seq_len_kv": seq_len_kv, "num_heads": num_heads,
            "head_dim": head_dim, "num_sms": num_sms, "logits_dtype": logits_dtype,
            "compressed_logits": compressed_logits, "rows": rows}


def _rows(config):
    """Each query's key range ``[start, end)``, the checker's: ``full`` every key; ``empty_even`` no
    key in the even query blocks; ``causal`` the original's schedule without context parallelism
    (``_generate_ks_ke``)."""
    seq_len, seq_len_kv = config["seq_len"], config["seq_len_kv"]
    start = np.zeros(seq_len, np.int32)
    rows = config["rows"]
    if rows == "full":
        end = np.full(seq_len, seq_len_kv, np.int32)
    elif rows == "empty_even":
        block = np.arange(seq_len) // (128 // config["num_heads"])
        end = np.where(block % 2 == 0, 0, seq_len_kv).astype(np.int32)
    else:
        end = (np.arange(seq_len) + (seq_len_kv - seq_len)).astype(np.int32)
    return start, end


# Rings: Q 3 stages (a query block), KV 5 stages (256 keys), TMEM 3 stages (each KV block fills two, one a math
# warpgroup). The schedule is static and persistent: CTA i takes query blocks i, i + num_sms, ...
_SMALL_CASES = (
    # One CTA: 7 query blocks, 14 KV blocks, 28 TMEM fills: every stage of every ring reused (2 x stages + 1).
    case("q14_kv512_deep", seq_len=14, seq_len_kv=512),
    # Query blocks 0 and 2 have no key (the MMA warp returns their Q stage), 1 and 3 one KV block; block 3 reuses
    # the Q stage of the empty block 0.
    case("q8_empty_even", seq_len=8, rows="empty_even"),
    # Partial last query block (7 = 3 x 2 + 1 queries; the Q and weight boxes overhang) and KV block (300 = 256 + 44
    # keys) on two CTAs.
    case("tail_q7_kv300_sm2", seq_len=7, seq_len_kv=300, num_sms=2),
    # 32 heads (4-query blocks), head dim 64, BF16 logits.
    case("h32_d64_bf16", seq_len=8, num_heads=32, head_dim=64, logits_dtype="bfloat16"),
    # The original's head dim 128; compressed logits.
    case("d128_compressed", head_dim=128, compressed_logits=True),
)
# The benchmark's per-CTA work on one CTA: 4096 queries on 148 SMs are 14 query blocks a CTA, up to 32 KV blocks each.
_LARGE_CASES = (case("large_q28_kv8192_d128_sm1", seq_len=28, seq_len_kv=8192, head_dim=128),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape: 2048 query blocks on 148 CTAs, the causal schedule (17-32 KV blocks a block).
_PRESSURE_CASES = (case("pressure_s4096_skv8192_f32_dense_nocp", seq_len=4096, seq_len_kv=8192, head_dim=128,
                        num_sms=148, rows="causal"),)
_COST_CASES = tuple({**case(f"cost_kv{n}", seq_len=8, seq_len_kv=n, head_dim=128, num_sms=2), "series": "keys",
                    "size": n} for n in (1024, 2048, 4096))
# The source has no benchmark list: its largest test shapes (4096 queries, 8192 keys) are the benchmark cases.
_GPU_BENCH_CASES = tuple(c for c in original.CONFIGS if (c["seq_len"], c["seq_len_kv"]) == (4096, 8192))


def _params(c):
    """A case's parameters as the original's configurations name them (``rows`` causal is ``disable_cp``)."""
    disable_cp = c["disable_cp"] if "disable_cp" in c else (True if c.get("rows") == "causal" else None)
    return {key: c[key] for key in ("seq_len", "seq_len_kv", "num_heads", "head_dim", "logits_dtype",
                                    "compressed_logits")} | {"disable_cp": disable_cp}


# The original's configurations that, with the frontiers, pressure and benchmark rows, take every value and every
# pair of the schedule's parameters (queries, keys, causal or CP schedule); the logits dtype and layout only change
# the stores.
_GPU_ONLY = covering(original.CONFIGS, pairs=("seq_len", "seq_len_kv", "disable_cp"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_params)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


_DEEP, _EMPTY, _TAIL = "q14_kv512_deep", "q8_empty_even", "tail_q7_kv300_sm2"


def _no_wait(link, frontiers, count=1):
    """The take of ``link`` removed (its arguments still evaluated)."""
    return Fault(f"mk.take({link}, ", f"(lambda *_, **__: None)({link}, ", {f: "error" for f in frontiers}, count)


def _no_fence(link, frontiers):
    """The take of tmem link ``link`` without its ``tcgen05.fence::after_thread_sync``."""
    return without_after_fence(_PROGRAM, f"mk.take({link}, ", {f: "warning" for f in frontiers})


_FAULTS = {
    # ---- the repair (TMEM hand-off fences): the release fence, the acquire fence on each side ----
    # The math threads release the accumulator without tcgen05.fence::before_thread_sync after their loads: the next
    # MMA into the stage is not ordered after them.
    "no_accumulator_fence": warned(Fault(
        """                            txl.ptx.tcgen05.fence__before_thread_sync()
""",
        "",
        {_DEEP: "error"}), 'W-tcgen'),
    "tmem_full_no_fence": _no_fence("tm_full", (_DEEP,)),
    "tmem_empty_no_fence": _no_fence("tm_empty", (_DEEP,)),
    # ---- S1: the Q ring's reuse wait; the KV ring's proxy fence; TMEM loads complete before the release ----
    "no_q_empty_wait": _no_wait("q_empty", (_DEEP,)),
    # The KV scales read by the generic proxy, released to the next TMA without fence.proxy.async.
    "no_scale_proxy_fence": Fault(
        """                            txl.ptx.fence.proxy.async_.shared__cta()
                            mk.give(kv_empty,""",
        """                            mk.give(kv_empty,""",
        {_DEEP: "error"}),
    "no_load_wait": Fault("txl.ptx.tcgen05.wait__ld.sync.aligned()\n", "pass\n", {_DEEP: "error"}, count=2),
    "no_tmem_full_wait": _no_wait("tm_full", (_DEEP,)),
    # The math warps' last TMEM loads before warp 0 deallocates.
    "no_dealloc_barrier": Fault("            txl.ptx.bar.sync(8, txl.uint32(num_math_threads))\n", "",
                                {_DEEP: "error"}),
    # ---- S2: a query block without keys returns its Q stage through the MMA warp ----
    "empty_q_not_returned": Fault(
        "owns=q_operand(q_state.stage, schedule_result[1] == txl.uint32(0)))",
        "owns=q_operand(q_state.stage, False))",
        {_EMPTY: "error"}),
    # ---- S3: the KV stage's TMA completion (an overhanging box); the query block's logits rows ----
    "no_kv_full_wait": _no_wait("kv_full", (_TAIL,), count=2),
    # The query block's logits rows declared one row short.
    "short_logits": Fault(
        "q_idx * block_q * logits_stride : (q_idx + 1) * block_q * logits_stride]",
        "q_idx * block_q * logits_stride : ((q_idx + 1) * block_q - 1) * logits_stride]",
        {_TAIL: "error"}),
}


class DeepgemmSm100Fp8MqaLogits(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(['rows'])
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/deepgemm_sm100_fp8_mqa_logits/plan.md).
    defects = (
        Defect('no tcgen05 fences on TMEM handoffs (tmem_full/tmem_empty)', kind='tcgen05', ptx='9.7.17.6.4', control='no_accumulator_fence'),
    )

    def checker_inputs(self, config):
        from tirx_harness.numsim.cases import TensorMap

        c = _config(config)
        spec = original._make_config(**c)
        seq_len, seq_len_kv, heads, dim = spec.seq_len, spec.seq_len_kv, spec.num_heads, spec.head_dim
        rng = np.random.default_rng(spec.seed)
        q = aligned_copy(rng.integers(0, 120, (seq_len * heads, dim)).astype(np.uint8))
        kv = aligned_copy(rng.integers(0, 120, (seq_len_kv, dim)).astype(np.uint8))
        weights = aligned_copy(rng.standard_normal((seq_len, heads), dtype=np.float32))
        scales = aligned_copy(rng.uniform(0.5, 1.5, seq_len_kv).astype(np.float32))
        stride = spec.logits_stride
        swizzle = f"{dim}B"
        start, end = _rows(config)

        def tensor_map(base, shape, strides, box, dtype, swizzle=None):
            return TensorMap(base=base, dtype=dtype, global_shape=shape, global_strides=strides, box_shape=box,
                             element_strides=(1,) * len(shape), swizzle=swizzle, fill_mode="none").numpy()

        return {
            "seq_len": np.uint32(seq_len),
            "seq_len_kv": np.uint32(seq_len_kv),
            "max_seqlen_k": np.uint32(spec.max_seqlen_k),
            "num_q_blocks": np.uint32(spec.aligned_seq_len // spec.block_q),
            "logits_stride": np.uint32(stride),
            "cu_seq_len_k_start": start,
            "cu_seq_len_k_end": end,
            "logits_flat": np.zeros(spec.aligned_seq_len * stride,
                                    np.float32 if spec.logits_dtype == "float32" else np.uint16),
            "kv_scales_map": tensor_map(scales, (seq_len_kv,), (), (spec.block_kv,), "float32"),
            "kv_map": tensor_map(kv, (dim, seq_len_kv), (dim,), (dim, spec.block_kv), "uint8", swizzle),
            "weights_map": tensor_map(weights, (heads, seq_len), (heads * 4,), (heads, spec.block_q), "float32"),
            "q_map": tensor_map(q, (dim, seq_len * heads), (dim,), (dim, spec.block_q * heads), "uint8", swizzle),
        }

    def checker_options(self, config):
        return {"num_sm": config["num_sms"]}


EXAMPLE = DeepgemmSm100Fp8MqaLogits()
