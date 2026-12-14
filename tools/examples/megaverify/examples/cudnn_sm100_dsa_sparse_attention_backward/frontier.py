# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 DSA sparse attention backward (row statistics, main backward, dKV
conversion, sink gradient)."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import ml_dtypes
import numpy as np
from tirx_kernels.ported.cudnn.dsa._sparse_attention_backward import spec

from examples.example import warned, META, Defect, Example, Fault, covering
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.dsa._sparse_attention_backward import kernel as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_KERNELS = {"sum_odo": 0, "bwd": 1, "convert": 2, "sum_dsink": 3}
_NARROW = {"bfloat16": ml_dtypes.bfloat16, "float16": np.float16}


def case(label, *, kernel="bwd", lengths=None, **overrides):
    """``kernel``: the kernel MK checks (the GPU runs a ``bwd`` case's whole pipeline, any other kernel alone on its
    checker inputs). ``lengths``: the checker's top-k lengths (non-compact: the valid prefix, -1 after), cycled over
    the queries; by default from ``topk_mode``."""
    head_dim = overrides.get("head_dim", 512)
    config = {"head_dim": head_dim, "num_head": spec.SUPPORTED_GEOMETRIES[head_dim], "seqlen_q": 4,
              "seqlen_kv": 300, "max_topk": 192, "has_topk_length": True, "dtype": "bfloat16",
              "topk_mode": "random", "sink_mode": "normal", "seed": 1, **overrides}
    assert config["max_topk"] <= config["seqlen_kv"], label  # the top-k rows are distinct KV rows
    return {**spec._config(label=label, **config), "kernel": kernel,
            "lengths": None if lengths is None else tuple(lengths)}


# Upstream on the original: Racecheck reports the K gather over the previous tile's MMA reads ("no async->generic
# proxy bridge"); at d 576 Synccheck reports the reduce warps' dkv_empty arrival after a generation the MMA never
# waited (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md, change 4). On the marker-erased program Synccheck is clean and Racecheck stops with "analysis
# incomplete" at the vector atomics (atom.global.add.v4.f32: signal_write_not_recorded).
_UPSTREAM = {"racecheck": "error", "synccheck": "clean", "racecheck-port": "incomplete", "synccheck-port": "clean"}
_UPSTREAM_D576 = {**_UPSTREAM, "synccheck": "error"}

_SMALL_CASES = (
    # d 512, bf16, compact lengths: a ragged first tile (150 = 2 x 64 + 22: three tiles), an empty and a negative
    # length (the zeroed dQ rows), three full tiles. Every ring (K, S, dP, P, dS) and both dKV stages are reused.
    {**case("d512_bf16_len_q4_t192", lengths=(150, 0, 192, -3), topk_mode="mixed_zero"),
     "expected_verdicts": _UPSTREAM},
    # d 576 (32 heads), fp16, non-compact: -1 indices after a 130-row prefix (zero-filled rows in a full tile), and
    # a query with every index valid; three tiles of three dKV generations each rotate both dKV stages.
    {**case("d576_fp16_nolen_q2_t192", head_dim=576, dtype="float16", has_topk_length=False, seqlen_q=2,
         lengths=(130, 192), topk_mode="invalid_idx"), "expected_verdicts": _UPSTREAM_D576},
    # d 576, bf16, compact: a single ragged tile, two full tiles, an empty query (the zeroed dQ rows at 32 heads).
    {**case("d576_bf16_len_q3_t128", head_dim=576, seqlen_q=3, max_topk=128, lengths=(40, 128, 0),
         topk_mode="mixed_zero"), "expected_verdicts": _UPSTREAM_D576},
    # d 512, fp16, non-compact, every index valid (two full tiles).
    {**case("d512_fp16_nolen_q2_t128", dtype="float16", has_topk_length=False, seqlen_q=2, max_topk=128,
         topk_mode="full"), "expected_verdicts": _UPSTREAM},
    # The row statistics: a partial block of 41 (max_topk 512) or 40 (max_topk 1024) queries, both geometries,
    # +inf LSE rows.
    case("sum_odo_d512_bf16_q45", kernel="sum_odo", seqlen_q=45, seqlen_kv=512, max_topk=512),
    case("sum_odo_d576_fp16_q45_t1024", kernel="sum_odo", head_dim=576, dtype="float16", seqlen_q=45,
         seqlen_kv=1024, max_topk=1024),
    # The conversion: blocks of 4 rows (max_topk 2048) and of 32 (a partial one), with and without the d 576 tail.
    case("convert_d512_bf16_kv2050_t2048", kernel="convert", seqlen_kv=2050, max_topk=2048),
    case("convert_d576_fp16_kv70", kernel="convert", head_dim=576, dtype="float16", seqlen_kv=70, max_topk=64),
    # The sink gradient: a partial 256-query block, both head counts.
    case("sum_dsink_h64_q300", kernel="sum_dsink", seqlen_q=300),
    case("sum_dsink_h32_q257", kernel="sum_dsink", head_dim=576, seqlen_q=257),
)
# The original's benchmark per-CTA work (seqlen_kv = seqlen_q, full top-k lengths), with fewer queries: a query is a
# CTA, and 4096 or 8192 of them are beyond the checker's time limit (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md, Known gaps). The longest items (2048:
# 32 tiles a CTA) at both geometries.
_LARGE_CASES = (
    case("large_d512_bf16_sq48_skv4096_t2048", seqlen_q=48, seqlen_kv=4096, max_topk=2048, topk_mode="full"),
    case("large_d576_bf16_sq40_skv8192_t2048", head_dim=576, seqlen_q=40, seqlen_kv=8192, max_topk=2048,
         topk_mode="full"),
)
# The other kernels at the benchmark's full size (one block a CTA: no depth).
_PRESSURE_CASES = (
    case("pressure_sum_odo_d512_bf16_sq8192_t2048", kernel="sum_odo", seqlen_q=8192, seqlen_kv=8192, max_topk=2048),
    case("pressure_convert_d576_bf16_skv8192_t2048", kernel="convert", head_dim=576, seqlen_kv=8192, max_topk=2048),
    case("pressure_sum_dsink_h64_sq8192", kernel="sum_dsink", seqlen_q=8192, seqlen_kv=8192),
)
# Two series of the backward at the benchmark's d 512 shape (4096 keys, full lengths): tiles per CTA (top-k 512,
# 1024, 2048 at 16 queries) and CTAs (16, 32, 64 queries at top-k 2048).
_COST_CASES = tuple(
    {**case(f"cost_topk{n}", seqlen_q=16, seqlen_kv=4096, max_topk=n, topk_mode="full"), "series": "topk", "size": n}
    for n in (512, 1024, 2048)) + tuple(
    {**case(f"cost_queries{n}", seqlen_q=n, seqlen_kv=4096, max_topk=2048, topk_mode="full"), "series": "queries",
     "size": n}
    for n in (16, 32, 64))
_GPU_BENCH_CASES = tuple(spec.benchmark_configs())


def _params(config):
    """A case's parameters (the seed only picks the data)."""
    return {key: value for key, value in config.items() if key not in META | {"kernel", "lengths", "seed"}}


# The source's correctness configurations that, with the frontiers and the benchmark rows, take every value of every
# parameter and every pair of values of the interacting ones (example.covering); the GPU runs each case's pipeline.
_GPU_ONLY = tuple({**config, "kernel": "bwd", "lengths": None} for config in covering(
    spec.correctness_configs(),
    pairs=("head_dim", "dtype", "has_topk_length", "topk_mode", "sink_mode"),
    covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_params))


def _narrow(rng, n, dtype):
    return aligned_copy((rng.standard_normal(n, dtype=np.float32) * 0.5).astype(_NARROW[dtype]))


def _round8(value):
    return (value + 7) // 8 * 8


def _topk(rng, c, lengths):
    """(indices, lengths) of the checker: distinct KV rows per query; non-compact: -1 after the valid prefix."""
    sq, skv, kmax = c["seqlen_q"], c["seqlen_kv"], c["max_topk"]
    idxs = np.stack([rng.permutation(skv)[:kmax] for _ in range(sq)]).astype(np.int32)
    if lengths is None:
        mode = c["topk_mode"]
        if mode == "full":
            lengths = [kmax]
        elif mode == "all_empty":
            lengths = [0]
        else:
            lengths = list(rng.integers(1, kmax + 1, sq))
    count = np.array([lengths[q % len(lengths)] for q in range(sq)], np.int32)
    if not c["has_topk_length"]:
        idxs[np.arange(kmax)[None, :] >= count[:, None]] = -1
    return idxs, count


_ERROR = {"verdict": "error"}
_D512, _D576, _D576_NOLEN, _D512_NOLEN = ("d512_bf16_len_q4_t192", "d576_bf16_len_q3_t128", "d576_fp16_nolen_q2_t192",
                                         "d512_fp16_nolen_q2_t128")
_PROGRAM = Path(program.__file__).read_text()


def _repair(comment, *frontiers):
    """The instruction after the repair comment ``# Port: {comment}`` replaced by ``pass``."""
    lines = _PROGRAM.splitlines()
    at = [i for i, line in enumerate(lines) if line.strip() == f"# Port: {comment}"]
    assert len(at) == 1, comment
    old = lines[at[0]] + "\n" + lines[at[0] + 1] + "\n"
    indent = lines[at[0] + 1][: len(lines[at[0] + 1]) - len(lines[at[0] + 1].lstrip())]
    return Fault(old, lines[at[0]] + "\n" + indent + "pass\n", {f: _ERROR for f in frontiers or (_D512,)})


def _swap(old, new, *frontiers, count=1):
    return Fault(old, new, {f: _ERROR for f in frontiers or (_D512,)}, count=count)



def _accepted(fault):
    """A control that is not a defect: clean on its frontiers."""
    import dataclasses

    return dataclasses.replace(fault, expect={f: {"verdict": "clean"} for f in fault.expect})

_FAULTS = {
    # ---- the repairs: TMEM fences (PTX 9.3 9.7.17.6.4) ----
    "mma_no_fence_dkv_a": warned(_repair("the reduce warps loaded the previous generation's columns (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md)."), 'W-tcgen'),
    "mma_no_fence_dkv4": warned(_repair("the reduce warps loaded dKV0, which dKV4 overwrites (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).", _D576), 'W-tcgen'),
    "compute_no_fence_s": warned(_repair("S was written by the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md)."), 'W-tcgen'),
    "compute_no_fence_dp_empty": warned(_repair(
        "dP's loads are complete; dp_empty hands the columns back to the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md)."), 'W-tcgen'),
    "compute_no_fence_dq": warned(_repair("dQ was written by the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md)."), 'W-tcgen'),
    "compute_no_fence_dealloc": warned(_repair(
        "the last dQ loads (d 512) are complete; barriers reach the deallocating warp (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md)."), 'W-tcgen'),
    "reduce_no_fence_dkv01_bar": warned(_repair(
        "the dKV0/1 loads are complete; the barrier hands the columns back to the MMA (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md)."), 'W-tcgen'),
    # ---- the port's wait for the d 576 tail generation (M-gen) ----
    "no_dkv4_empty_wait": _repair("the stage's previous release, which barrier 7 already orders before (records/cudnn_sm100_dsa_sparse_attention_backward/plan.md).",
                                  _D576, _D576_NOLEN),
    # ---- the links ----
    "no_qdo_full_take": _swap("                mk.take(qdo_full_link, 0, at=(0, 0), owns=qdo_smem)\n", ""),
    "no_k_empty_take": _swap("        mk.take(k_empty_link, 0, at=(0, st.phase ^ 1), owns=k_smem)\n", "        pass\n"),
    "no_k_full_take": _swap("                    mk.take(k_full_link, 0, at=(0, st_k.phase), owns=k_smem)\n", ""),
    # The last tile's K release gives the staging too: the dQ commit has nothing to give the compute warps.
    "k_release_keeps_no_staging": _swap("owns=k_rest(idx == txl.int32(0)))", "owns=k_rest(txl.bool(False)))"),
    # ---- the declared global memory ----
    "short_q_box": _swap("R((desc_q, (0, head_dim), heads, (token, token + 1)))",
                         "R((desc_q, (0, head_dim - 8), heads, (token, token + 1)))"),
    "short_kv_sources": _swap("width = 8 if live is None else txl.if_then_else(live, 8, 0)",
                              "width = 7 if live is None else txl.if_then_else(live, 7, 0)", _D512, _D576_NOLEN),
    "short_dkv_targets": _swap("owns += (ADD(ws_dkv[at : at + width]),)",
                               "owns += (ADD(ws_dkv[at : at + width - 1]),)"),
    # ---- the backward's own synchronization without a link ----
    # The compute warps read the token's LSE without lse_full's take. The hardware still orders the reads (the
    # LSE copies' lanes arrive on p_sum after them: cp.async.mbarrier.arrive tracks every prior cp.async of the
    # thread, PTX 9.7.9.12), but the LSE bytes are the link's: the compute warps hold none (C1).
    "no_lse_full_take": _swap("                mk.take(lse_full_link, 0, at=(0, 0), owns=R(lse_cells))\n", ""),
    # The load warp's cp.async overwrites the LSE buffer without lse_empty's take (the init give's bytes).
    "no_lse_empty_take": _swap("    mk.take(lse_empty_link, 0, at=(0, 1), owns=W(lse_cells))\n", ""),
    # The compute warps restage dQ into the staging the previous round's TMA store still reads (bulk wait_group).
    "dq_no_wait_group": _swap(
        '                    with txl.if_(rwarp == txl.int32(0)), txl.then_():\n'
        '                        txl.ptx["cp.async.bulk.wait_group.read"](txl.int32(0))\n',
        "", _D512, _D576, count=2),
    "short_zero_rows": _swap("mk.take(launcher, 0, owns=W(dq[dq_rows[0] : dq_rows[1]]))",
                             "mk.take(launcher, 0, owns=W(dq[dq_rows[0] : dq_rows[1] - 1]))", _D512, _D576),
    "sum_odo_short_row": _swap("R(dout[base_o : base_o + head_dim_v])", "R(dout[base_o : base_o + head_dim_v - 1])",
                               "sum_odo_d512_bf16_q45"),
    "convert_short_row": _swap("W(dkv[row : row + head_dim])", "W(dkv[row : row + head_dim - 1])",
                               "convert_d576_fp16_kv70"),
    "sum_dsink_no_add": _swap("            mk.take(launcher, 2, owns=ADD(d_sink[head : head + 1]))\n", "",
                              "sum_dsink_h64_q300"),
}


class CudnnSm100DsaSparseAttentionBackward(Example):
    original, program = original, program

    def gpu_entry(self, case):
        """The public module, whose run_test the GPU test runs."""
        return importlib.import_module("tirx_kernels.ported.cudnn.dsa.sparse_attention_backward")
    backend = _OFFLINE_BACKEND
    meta = frozenset(["kernel", "lengths"])
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_dsa_sparse_attention_backward/plan.md, changes 2-3). cuDNN Frontend's
    # dsa_bwd_sm100.py has the same code.
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after TMEM handoff synchronization", kind="tcgen05",
               ptx="9.7.17.6.4", control="compute_no_fence_s"),
        Defect("no tcgen05.fence::before_thread_sync before TMEM handoff synchronization", kind="tcgen05",
               ptx="9.7.17.6.4", control="compute_no_fence_dp_empty"),
        Defect("TMEM deallocated before warps 5-7's last dQ loads are fenced", kind="lifetime", ptx="9.7.17.5",
               control="compute_no_fence_dealloc"),
    )

    def get_kernel(self, module, case):
        """The kernel MK checks: one of the pipeline's."""
        return module.get_kernel(**self.arguments(case), backend_config=self.backend)[_KERNELS[case["kernel"]]]

    def checker_inputs(self, config):
        c = self.arguments(config)
        d, h, sq, skv, dtype = (c[k] for k in ("head_dim", "num_head", "seqlen_q", "seqlen_kv", "dtype"))
        dv = spec.head_dim_v_for(d)
        rng = np.random.default_rng(c["seed"])
        plane = h * _round8(sq)
        kernel = config["kernel"]
        if kernel == "sum_odo":
            lse = rng.standard_normal(sq * h, dtype=np.float32)
            lse[::7] = np.inf
            return {"out": _narrow(rng, sq * h * dv, dtype), "dout": _narrow(rng, sq * h * dv, dtype), "lse": lse,
                    "attn_sink": rng.standard_normal(h, dtype=np.float32), "ws": np.zeros(2 * plane, np.float32),
                    "seqlen_q": np.int32(sq), "plane": np.int32(plane), "sum_odo_scale": np.float32(-1.0),
                    "lse_scale": np.float32(-math.log2(math.e))}
        if kernel == "convert":
            return {"ws_dkv": rng.standard_normal(_round8(skv) * _round8(d), dtype=np.float32),
                    "dkv": np.zeros(skv * d, _NARROW[dtype]), "seqlen_kv": np.int32(skv)}
        if kernel == "sum_dsink":
            ws = rng.standard_normal(2 * plane, dtype=np.float32)
            ws[plane:] = -np.abs(ws[plane:])
            return {"ws": ws, "attn_sink": rng.standard_normal(h, dtype=np.float32),
                    "d_sink": np.zeros(h, np.float32), "seqlen_q": np.int32(sq), "plane": np.int32(plane)}
        from tirx_harness.numsim.cases import TensorMap  # the backward's checker inputs only

        idxs, count = _topk(rng, c, config["lengths"])

        def tensor_map(base, dims):
            return TensorMap(base=base, dtype=dtype, global_shape=(dims, h, sq),
                             global_strides=(dims * 2, h * dims * 2), box_shape=(64, 64, 1),
                             element_strides=(1, 1, 1), swizzle="128B", fill_mode="none").numpy()

        q = _narrow(rng, sq * h * d, dtype)
        do = _narrow(rng, sq * h * dv, dtype)
        dq = aligned_copy(np.zeros(sq * h * d, _NARROW[dtype]))
        ws = np.concatenate((-np.abs(rng.standard_normal(plane, dtype=np.float32)),
                             -2.0 - np.abs(rng.standard_normal(plane, dtype=np.float32))))
        return {"desc_q": tensor_map(q, d), "desc_do": tensor_map(do, dv), "desc_dq": tensor_map(dq, d),
                "kv": _narrow(rng, skv * d, dtype), "dq": dq,
                "ws_dkv": np.zeros(_round8(skv) * _round8(d), np.float32), "topk_idxs": idxs.reshape(-1),
                "topk_length": count if c["has_topk_length"] else idxs.reshape(-1), "ws": ws,
                "seqlen_q": np.int32(sq), "seqlen_kv": np.int32(skv), "plane": np.int32(plane),
                "scale": np.float32(1.0 / math.sqrt(d))}





EXAMPLE = CudnnSm100DsaSparseAttentionBackward()
