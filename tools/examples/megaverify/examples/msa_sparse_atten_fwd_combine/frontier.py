# This file is a TIRx port of code from MSA
# (https://github.com/MiniMax-AI/MSA @ 80434d7f), Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for MSA's sparse-attention forward combine kernel."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.msa import sparse_atten_fwd_combine as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run",
         "seqlens"}
_PARTIAL = {"float32": np.float32, "float16": np.float16, "bfloat16": ml_dtypes.bfloat16,
            "float8_e4m3": ml_dtypes.float8_e4m3fn}


def case(label, seqlens, *, head_kv=1, qhead_per_kv=2, topk=4, **flags):
    """``seqlens``: the batches' query counts (the checker inputs' own; the GPU cases use the original's
    CSR)."""
    config = original._case(label=label, batch=len(seqlens), seqlen_q=max(seqlens), head_kv=head_kv,
                            qhead_per_kv=qhead_per_kv, topk=topk, **flags)
    return {**config, "seqlens": tuple(seqlens)}


# A partial row tile's threads read the staged partial and permutation rows that were never loaded and discard them
# (their stores are guarded), as the original does: upstream Racecheck and Synccheck ask for review (a full tile is
# clean). Every frontier ends in a partial tile; MK checks the permissions.
_REVIEW = {checker: "review" for checker in ("racecheck", "synccheck", "racecheck-port", "synccheck-port")}

_SMALL_CASES = (
    case("fp32_two_batches", (40, 25)),
    case("fp16_temperature", (33,), partial_dtype="float16", temperature=True, topk=8),
    case("bf16_output_scale", (20, 9), partial_dtype="bfloat16", output_scale=True),
    case("fp8_seqused", (48, 30), partial_dtype="float8_e4m3", seqused=True),
    # topk 32: eight splits a stats thread.
    case("fp32_topk32", (17,), head_kv=2, qhead_per_kv=1, topk=32),
)
_CHECKER_CASES = tuple({**c, "expected_verdicts": _REVIEW} for c in _SMALL_CASES)
# A CTA's work is its tile's (not persistent), the small frontiers' at topk 8-32. Benchmark rows: the ring-attention
# row at a tenth of its length (4915 queries x 16 heads, topk 16; ends in a partial tile), the FP8 partials (4096
# CTAs) and the BF16 partials with temperature and output scale (2048 CTAs) at their shape. The ring row at its
# length needs 6.4 GB of FP32 partials.
_PRESSURE_CASES = (
    {**case("pressure_ring_tenth_qh16_t16", (4915,), qhead_per_kv=16, topk=16), "expected_verdicts": _REVIEW},
    case("pressure_fp8p_s16384_qh8_t8", (16384,), head_kv=2, qhead_per_kv=8, topk=8, partial_dtype="float8_e4m3"),
    case("pressure_scale_bf16p_temp_s16384_qh4_t16", (16384,), head_kv=2, qhead_per_kv=4, topk=16,
         partial_dtype="bfloat16", temperature=True, output_scale=True),
)


def _cost(n):
    return {**case(f"cost_q{n}", (n,), qhead_per_kv=4, topk=8), "series": "queries", "size": n}


_COST_CASES = tuple(_cost(n) for n in (256, 512, 1024))
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


_GPU_ONLY = covering(original.CONFIGS, pairs=("partial_dtype", "temperature", "seqused"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_config)
# The only configuration of the original that runs SPLITS_PT == 8 end to end on the original's CSR, so value coverage
# alone would miss it.
_GPU_ONLY += tuple(c for c in original.CONFIGS if c["label"] == "corr_topk32_s8192_qh4_t32" and c not in _GPU_ONLY)



_FAULTS = {
    # The accumulation loop reads a stage while its copies may still be in flight (each thread waits for its own
    # cp.async groups; 32 splits on two stages).
    "ring_wait_one_short": Fault(
        """                    txl.ptx.cp.async_.wait_group(STAGES - 1)
                    for m in range(NUM_ROWS):
                        _load_stage_vec(part, m, stage_compute, o_row0 + m * O_ROW_STEP)""",
        """                    txl.ptx.cp.async_.wait_group(STAGES)
                    for m in range(NUM_ROWS):
                        _load_stage_vec(part, m, stage_compute, o_row0 + m * O_ROW_STEP)""",
        {"fp32_topk32": {"verdict": "error"}}),
    # The partials read without griddepcontrol.wait, concurrently with the forward grid (PDL P1).
    "no_pdl_wait": Fault(
        "                txl.ptx.griddepcontrol.wait()\n",
        "                pass\n",
        {"fp32_two_batches": {"verdict": "error"}}),
    # The varlen bounds read before the wait without being declared launch-available (PDL P1).
    "undeclared_varlen": Fault(
        "        mk.launch_available(R(cu_seqlens[:]), *((R(seqused_q[:]),) if seqused else ()))\n",
        "",
        {"fp8_seqused": {"verdict": "error"}}),
    # 7a's scatter to sO_perm and 7b's reads by other threads, without the CTA barrier between them.
    "no_perm_barrier": Fault(
        '''                # The re-partition point: 7a wrote sO_perm on the O-partial map, 7b
                # reads it on the output map, so every thread reads other threads' words.
                txl.ptx.bar.sync(txl.uint32(0))
''',
        '''                # The re-partition point: 7a wrote sO_perm on the O-partial map, 7b
                # reads it on the output map, so every thread reads other threads' words.
''',
        {"fp32_two_batches": {"verdict": "error"}}),
    # The output columns declared one element short.
    "short_out": Fault(
        "owns += (W(o_out[at : at + txl.if_then_else(idx < max_idx, OUT_ELEMS, 0)]),)",
        "owns += (W(o_out[at : at + txl.if_then_else(idx < max_idx, OUT_ELEMS - 1, 0)]),)",
        {"bf16_output_scale": {"verdict": "error"}}),
}


class MsaSparseAttenFwdCombine(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(['seqlens'])
    small = _CHECKER_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def checker_inputs(self, config):
        c = config
        seqlens, topk = list(c["seqlens"]), c["topk"]
        head_kv, qpk = c["head_kv"], c["qhead_per_kv"]
        head_q, total_q = head_kv * qpk, sum(seqlens)
        rng = np.random.default_rng(1234)
        cu = np.zeros(len(seqlens) + 1, np.int32)
        cu[1:] = np.cumsum(seqlens)
        degrees = rng.integers(0, topk + 1, (total_q, head_kv)).astype(np.int32)
        live = np.arange(topk).reshape(-1, 1, 1) < np.repeat(degrees, qpk, axis=1)[None]
        shape = (topk, total_q, head_q)
        lse = 2.0 * rng.standard_normal(shape, dtype=np.float32)
        lse = np.where(rng.random(shape) < 0.02, np.float32(-np.inf), lse)
        lse = np.where(live, lse, np.float32(np.nan)).astype(np.float32)
        o = rng.standard_normal((*shape, original.HEAD_DIM), dtype=np.float32)
        o = np.where(live[..., None], o, np.float32(np.nan)).astype(_PARTIAL[c["partial_dtype"]])
        if c["partial_dtype"] == "float8_e4m3":
            o = o.view(np.uint8)
        lse_t = np.where(live, 1.5 * rng.standard_normal(shape, dtype=np.float32), np.float32(np.nan)).astype(np.float32)
        seqused = np.array([max(1, s - (37 * (i + 1)) % 64) for i, s in enumerate(seqlens)], np.int32)
        mul, s1, s2 = original.fast_divmod(head_q)
        return {
            "o_partial": o.reshape(-1),
            "lse_partial": lse.reshape(-1),
            "o_out": np.zeros(total_q * head_q * original.HEAD_DIM, ml_dtypes.bfloat16),
            "lse_out": np.zeros(total_q * head_q, np.float32),
            "lse_temperature_partial": lse_t.reshape(-1) if c["temperature"] else np.zeros(1, np.float32),
            "lse_temperature_out": np.zeros(total_q * head_q if c["temperature"] else 1, np.float32),
            "cu_seqlens": cu,
            "seqused_q": seqused if c["seqused"] else np.zeros(1, np.int32),
            "split_counts": degrees.reshape(-1),
            "output_scale_ptr": np.array([0.7315], np.float32) if c["output_scale"] else np.zeros(1, np.float32),
            "stride_op_split": np.int32(total_q * head_q * original.HEAD_DIM),
            "stride_op_q": np.int32(head_q * original.HEAD_DIM),
            "stride_op_h": np.int32(original.HEAD_DIM),
            "stride_lp_split": np.int32(total_q * head_q),
            "stride_lp_q": np.int32(head_q),
            "stride_o_q": np.int32(head_q * original.HEAD_DIM),
            "stride_o_h": np.int32(original.HEAD_DIM),
            "stride_l_q": np.int32(head_q),
            "stride_sc_q": np.int32(head_kv),
            "qhead_per_kv": np.int32(qpk),
            "total_q": np.int32(total_q),
            "head_q": np.int32(head_q),
            "num_batches": np.int32(len(seqlens)),
            "head_div_mul": np.uint32(mul).view(np.int32),
            "head_div_s1": np.int32(s1),
            "head_div_s2": np.int32(s2),
        }


EXAMPLE = MsaSparseAttenFwdCombine()
