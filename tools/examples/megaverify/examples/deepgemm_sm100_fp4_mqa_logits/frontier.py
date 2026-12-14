# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for DeepGEMM's SM100 FP4 MQA logits kernel."""

from __future__ import annotations

import numpy as np

from examples.support import aligned_copy

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from . import program
from tirx_kernels.ported.deepgemm import mqa_logits_fp4 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "rows"}


def case(label, *, seq_len=2, seq_len_kv=256, num_heads=64, head_dim=128, num_sms=1, logits_dtype="float32",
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


# Rings: Q 3 stages (a query block of 128 / num_heads queries, its scales and weights), KV 10 stages (256 keys, their
# scales and the transposed scales), TMEM 3 stages (each KV block fills two, one a math warpgroup); the Q scales'
# TMEM columns are rewritten every query block. The schedule is static and persistent: CTA i takes query blocks i,
# i + num_sms, ...
_SMALL_CASES = (
    # One CTA: 7 query blocks, 21 KV blocks, 42 TMEM fills: every stage of every ring reused (2 x stages + 1).
    case("q14_kv768_deep", seq_len=14, seq_len_kv=768),
    # Query blocks 0 and 2 have no key (the MMA warp returns their Q stage and copies no Q scales), 1 and 3 one KV
    # block; block 3 reuses the Q stage of the empty block 0 and waits for block 1's last commit, as block 2 did.
    # Upstream racecheck on the original: block 0's unconditional Q-scale copy and block 1's overwrite the TMEM
    # columns with no completion between them (records/deepgemm_sm100_fp4_mqa_logits/plan.md change 2).
    {**case("q8_empty_even", seq_len=8, rows="empty_even"), "expected_verdicts": {"racecheck": "error"}},
    # Partial last query block (7 = 3 x 2 + 1 queries; the Q, scale and weight boxes overhang) and KV block
    # (300 = 256 + 44 keys) on two CTAs.
    case("tail_q7_kv300_sm2", seq_len=7, seq_len_kv=300, num_sms=2),
    # BF16 logits (32 heads do not trace: the TMEM loads take 32 columns, the original's as well).
    case("bf16", seq_len=8, logits_dtype="bfloat16"),
    # Compressed logits store a row after the next row's loads and release the accumulator after that store
    # (records/deepgemm_sm100_fp4_mqa_logits/plan.md change 3): 4 KV blocks, 8 TMEM fills.
    case("compressed_kv1024", seq_len_kv=1024, compressed_logits=True),
)
# The benchmark's per-CTA work on one CTA: 4096 queries on 148 SMs are 14 query blocks a CTA, up to 32 KV blocks each.
_LARGE_CASES = (case("large_q28_kv8192_sm1", seq_len=28, seq_len_kv=8192),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape: 2048 query blocks on 148 CTAs, the causal schedule (17-32 KV blocks a block), with
# dense and with compressed logits (the two release orders).
_PRESSURE_CASES = (
    case("pressure_s4096_skv8192_f32_dense_nocp", seq_len=4096, seq_len_kv=8192, num_sms=148, rows="causal"),
    case("pressure_s4096_skv8192_bf16_compressed_nocp", seq_len=4096, seq_len_kv=8192, num_sms=148,
         logits_dtype="bfloat16", compressed_logits=True, rows="causal"),
)
_COST_CASES = tuple({**case(f"cost_kv{n}", seq_len=8, seq_len_kv=n, num_sms=2), "series": "keys",
                    "size": n} for n in (1024, 2048, 4096))
# The source has no benchmark list: its largest test shapes (4096 queries, 8192 keys) are the benchmark cases.
_GPU_BENCH_CASES = tuple(c for c in original.CONFIGS if (c["seq_len"], c["seq_len_kv"]) == (4096, 8192))


def _params(c):
    """A case's parameters as the original's configurations name them (``rows`` causal is ``disable_cp``)."""
    disable_cp = c["disable_cp"] if "disable_cp" in c else (True if c.get("rows") == "causal" else None)
    return {key: c[key] for key in ("seq_len", "seq_len_kv", "num_heads", "head_dim", "logits_dtype",
                                    "compressed_logits")} | {"disable_cp": disable_cp}


# The original's configurations that, with the frontiers, pressure and benchmark rows, take every value and every
# pair of the schedule's parameters (queries, keys, causal or CP schedule) and the logits layout (the release order).
_GPU_ONLY = covering(original.CONFIGS, pairs=("seq_len", "seq_len_kv", "disable_cp", "compressed_logits"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_params)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


_DEEP, _EMPTY, _TAIL, _COMPRESSED = "q14_kv768_deep", "q8_empty_even", "tail_q7_kv300_sm2", "compressed_kv1024"


def _no_wait(anchor, frontiers, count=1):
    """The take ``mk.take(<anchor>`` removed (its arguments still evaluated)."""
    return Fault(f"mk.take({anchor}", f"(lambda *_, **__: None)({anchor}", {f: "error" for f in frontiers}, count)


def _no_fence(anchor, frontiers):
    """The take ``mk.take(<anchor>`` of a tmem link without its ``tcgen05.fence::after_thread_sync``."""
    return without_after_fence(_PROGRAM, f"mk.take({anchor}", {f: "warning" for f in frontiers})


_TRANSPOSE_RELEASE = """                        txl.cuda.warp_sync()
                        txl.ptx.fence.proxy.async_.shared__cta()
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(sf_transposed,"""


def _accepted(fault):
    """A control that is not a defect: clean on its frontiers."""
    import dataclasses

    return dataclasses.replace(fault, expect={f: {"verdict": "clean"} for f in fault.expect})

_FAULTS = {
    # ---- change 1 (TMEM hand-off fences): the release fence, the acquire fence on each side ----
    # The math threads release the accumulator without tcgen05.fence::before_thread_sync after their loads: the next
    # MMA into the stage is not ordered after them (dense and compressed release orders).
    "no_accumulator_fence": warned(Fault(
        "                                    txl.ptx.tcgen05.fence__before_thread_sync()\n", "",
        {_DEEP: "error", _COMPRESSED: "error"}), 'W-tcgen'),
    "tmem_full_no_fence": _no_fence("tm_full, tmem_state.stage", (_DEEP,)),
    "tmem_empty_no_fence": _no_fence("tm_empty, ", (_DEEP,)),
    # ---- change 2 (S2): the original's unconditional Q-scale copy: on a query block without KV blocks no commit
    # tracks it ----
    "unconditional_sfq_copy": Fault(
        "with txl.if_(txl.And(txl.cuda.elect_sync() != 0, num_kv_blocks > 0)), txl.then_():",
        "with txl.if_(txl.cuda.elect_sync()), txl.then_():",
        {_EMPTY: "error"}),
    # S2: a query block without keys returns its Q stage through the MMA warp.
    "empty_q_not_returned": Fault(
        "*q_operand(q_state.stage, num_kv_blocks == txl.uint32(0))))",
        "*q_operand(q_state.stage, False)))",
        {_EMPTY: "error"}),
    # ---- S1: the Q ring (thread arrives), the KV ring (commit), the transposed KV scales, the Q scales' TMEM
    # columns, the accumulator's loads ----
    "no_q_empty_wait": _no_wait("q_empty, ", (_DEEP,)),
    "no_kv_empty_wait": _no_wait("kv_empty, ", (_DEEP,)),
    # The transposed KV scales written by the generic proxy, read by tcgen05.cp without fence.proxy.async.
    "no_scale_proxy_fence": Fault(
        _TRANSPOSE_RELEASE,
        _TRANSPOSE_RELEASE.replace("                        txl.ptx.fence.proxy.async_.shared__cta()\n", ""),
        {_DEEP: "error"}),
    # The elected lane arrives on sf_ready without the other lanes' transposes ordered before it.
    "no_transpose_warp_sync": Fault(
        _TRANSPOSE_RELEASE, _TRANSPOSE_RELEASE.replace("                        txl.cuda.warp_sync()\n", ""),
        {_DEEP: "error"}),
    # The next query block's Q-scale copy overwrites the TMEM columns the previous block's MMAs still read.
    # Not a defect: the next block's Q-scale tcgen05.cp and the previous block's MMAs are issued by one lane, and
    # PTX 9.7.18.6.2 pipelines mma (A and metadata reads) -> cp (writes) (impl-contracts G4: scale factors are metadata).
    "no_sfq_tmem_wait": _accepted(Fault("mk.take(tm_full, previous_stage", "(lambda *_, **__: None)(tm_full, previous_stage",
                                        {_DEEP: "error"}, 1)),
    "no_load_wait": Fault("txl.ptx.tcgen05.wait__ld.sync.aligned()\n", "pass\n", {_DEEP: "error"}, count=2),
    # The math warps' last TMEM loads before warp 0 deallocates.
    "no_dealloc_barrier": Fault("            txl.ptx.bar.sync(8, txl.uint32(num_math_threads))\n", "",
                                {_DEEP: "error"}),
    # ---- S3: the KV stage's TMA completion (an overhanging box); the query block's logits rows ----
    "no_kv_full_wait": _no_wait("kv_full, ", (_TAIL,), count=2),
    # The query block's logits rows declared one row short.
    "short_logits": Fault(
        "q_idx * block_q * logits_stride : (q_idx + 1) * block_q * logits_stride]",
        "q_idx * block_q * logits_stride : ((q_idx + 1) * block_q - 1) * logits_stride]",
        {_TAIL: "error"}),
}


class DeepgemmSm100Fp4MqaLogits(Example):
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
    # The original's defects the checker found (the port repairs them; records/deepgemm_sm100_fp4_mqa_logits/plan.md).
    defects = (
        Defect('no tcgen05 fences on tmem_full/tmem_empty handoffs', kind='tcgen05', ptx='9.7.17.6.4', control='no_accumulator_fence'),
        Defect('untracked Q-scale tcgen05.cp for block with no KV blocks', kind='async', ptx='9.7.17.6.2', control='unconditional_sfq_copy', upstream='racecheck'),
    )

    def get_kernel(self, module, case):
        return module.get_kernel(**self.arguments(case), backend_config=self.backend)["main"]

    def checker_inputs(self, config):
        from tirx_harness.numsim.cases import TensorMap

        c = _config(config)
        spec = original._make_config(**c)
        seq_len, seq_len_kv, heads, packed = spec.seq_len, spec.seq_len_kv, spec.num_heads, spec.head_dim // 2
        rng = np.random.default_rng(spec.seed)
        q = aligned_copy(rng.integers(0, 256, (seq_len * heads, packed)).astype(np.uint8))
        kv = aligned_copy(rng.integers(0, 256, (seq_len_kv, packed)).astype(np.uint8))
        weights = aligned_copy(rng.standard_normal((seq_len, heads), dtype=np.float32))
        # Packed UE8M0 scale words (four block-32 exponents near 2^0).
        sf_q = aligned_copy(rng.integers(124, 130, (seq_len, heads, 4)).astype(np.uint8).view(np.uint32).reshape(seq_len, heads))
        sf_kv = aligned_copy(rng.integers(124, 130, (seq_len_kv, 4)).astype(np.uint8).view(np.uint32).reshape(seq_len_kv))
        stride = spec.logits_stride
        start, end = _rows(config)

        def tensor_map(base, shape, strides, box, dtype, swizzle=None):
            return TensorMap(base=base, dtype=dtype, global_shape=shape, global_strides=strides, box_shape=box,
                             element_strides=(1,) * len(shape), swizzle=swizzle, fill_mode="none").numpy()

        return {
            "seq_len": np.uint32(seq_len),
            "seq_len_kv": np.uint32(seq_len_kv),
            "max_seqlen_k": np.uint32(spec.max_seqlen_k),
            "logits_stride": np.uint32(stride),
            "cu_seq_len_k_start": start,
            "cu_seq_len_k_end": end,
            "logits_flat": np.zeros(spec.aligned_seq_len * stride,
                                    np.float32 if spec.logits_dtype == "float32" else np.uint16),
            "sf_kv_map": tensor_map(sf_kv, (seq_len_kv,), (), (spec.block_kv,), "uint32"),
            "kv_map": tensor_map(kv, (packed, seq_len_kv), (packed,), (packed, spec.block_kv), "uint8", "64B"),
            "weights_map": tensor_map(weights, (heads, seq_len), (heads * 4,), (heads, spec.block_q), "float32"),
            "sf_q_map": tensor_map(sf_q, (heads, seq_len), (heads * 4,), (heads, spec.block_q), "uint32"),
            "q_map": tensor_map(q, (packed, seq_len * heads), (packed,), (packed, spec.block_q * heads), "uint8", "64B"),
        }

    def checker_options(self, config):
        return {"num_sm": config["num_sms"]}


EXAMPLE = DeepgemmSm100Fp4MqaLogits()
