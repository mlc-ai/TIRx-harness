# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 blk128 block-sparse attention backward (row statistics, main backward,
conversions)."""

from __future__ import annotations

import importlib
import math

import ml_dtypes
import numpy as np
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_backward_sm100_blk128 import spec

from examples.example import warned, META, Defect, Example, Fault, covering
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_backward_sm100_blk128 import kernel as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_KERNELS = {"prepare": 0, "backward": 1, "convert_dq": 2, "convert_dk": 3, "convert_dv": 4}


def case(label, *, kernel="backward", **overrides):
    """``kernel``: the kernel MK checks, ``prepare`` (row statistics), ``backward`` or ``convert_dq|dk|dv`` (the GPU
    runs the case's whole pipeline)."""
    return {**spec._config(label, **overrides), "kernel": kernel}


# Upstream on the original: Racecheck reports the dS store over the dQ MMA's async-proxy read ("no async->generic
# proxy bridge"), Synccheck nothing.
_DEFECTIVE = {"expected_verdicts": {"racecheck": "error", "synccheck": "clean"}}

_SMALL_CASES = (
    # Five query blocks (an 88-query tail) attend both KV blocks: each task has five edges, so the two Q stages,
    # the LSE stages and the dO, sum, S, dP/dS/dQ buffers are each reused; 255 keys mask the last key. Direct dK/dV
    # (one query group) through TMA stores.
    {**case("d128_sq600_skv255_kv2", seqlen_q=600, seqlen_kv=255, kv_blocks=2), **_DEFECTIVE},
    # head_dim 64, bshd, two heads, batch 2; variable counts with empty query blocks: tasks of 0 edges (the zero
    # dK/dV rows), 1 edge and more.
    case("b2_h2_d64_sq257_skv641_maxkv4_empty_bshd", batch=2, num_heads=2, seqlen_q=257, seqlen_kv=641,
         head_dim=64, kv_blocks=4, block_count_mode="variable_empty", block_count_pattern="0,1,max",
         tensor_layout="bshd"),
    # Two query groups (buckets of three blocks): dK/dV bulk reduce-adds from both groups into the accumulators, in
    # two 32-column stages per workgroup (head_dim 128); the first group's three edges reuse a Q stage.
    {**case("d128_sq600_skv255_kv2_bucket3", seqlen_q=600, seqlen_kv=255, kv_blocks=2, bucket_size_blocks=3),
     **_DEFECTIVE},
    # head_dim 64 with two query groups: the epilogues stage in both Q stages and past the dO buffer; the second
    # group's tasks have one edge (the second Q stage is never loaded). Batch 2.
    {**case("b2_d64_sq449_skv300_kv2_bucket3", batch=2, seqlen_q=449, seqlen_kv=300, head_dim=64, kv_blocks=2,
            bucket_size_blocks=3), **_DEFECTIVE},
    # The row statistics: a partial tile, -inf LSE rows, both head dimensions, bshd.
    case("prepare_b2_h2_d64_sq129_bshd", kernel="prepare", batch=2, num_heads=2, seqlen_q=129, head_dim=64,
         tensor_layout="bshd"),
    case("prepare_d128_sq65", kernel="prepare", seqlen_q=65),
    # The conversions: dQ (scaled), and dK and dV of a multi-group launch, partial tiles, bshd.
    case("convert_dq_d128_sq65", kernel="convert_dq", seqlen_q=65, seqlen_kv=255),
    case("convert_dk_b2_h2_d64_sq449_skv300_bshd", kernel="convert_dk", batch=2, num_heads=2, seqlen_q=449,
         seqlen_kv=300, head_dim=64, kv_blocks=2, bucket_size_blocks=3, tensor_layout="bshd"),
    case("convert_dv_d128_sq449_skv300", kernel="convert_dv", seqlen_q=449, seqlen_kv=300, kv_blocks=2,
         bucket_size_blocks=3),
)
# The benchmark's per-task depth at both head dimensions: p03 (d 64, variable counts) and p12 (d 128, 32 edges a task).
_LARGE_CASES = (
    case("large_p03_h8_d64_sq4097_skv8191_maxkv32_var", num_heads=8, head_dim=64, seqlen_q=4097, seqlen_kv=8191,
         kv_blocks=32, block_count_mode="variable", block_count_pattern="1,mid,max"),
    case("large_p12_h4_d128_sq8192_skv4096_kv16_bshd", num_heads=4, seqlen_q=8192, seqlen_kv=4096, kv_blocks=16,
         tensor_layout="bshd", softmax_scale=0.125),
)
# p08 at one of its four heads (two query groups, about 49 edges a task and group; recorded 368 s), and the row
# statistics and the dQ conversion at p10's 524288 queries (4096 CTAs).
_PRESSURE_CASES = (
    case("pressure_p08_h1_d128_sq49153_skv8191_maxkv32_var_g2", seqlen_q=49153, seqlen_kv=8191, kv_blocks=32,
         block_count_mode="variable", block_count_pattern="1,mid,max"),
    case("pressure_prepare_p10_d128_sq524288", kernel="prepare", seqlen_q=524288, seqlen_kv=8192),
    case("pressure_convert_dq_p10_d128_sq524288", kernel="convert_dq", seqlen_q=524288, seqlen_kv=8192),
)
# Two series at p12's keys (4096, 32 key blocks of which a query block attends 16): edges per task (2048 to 8192
# queries, one head: 8, 16 and 32 edges), and CTAs (1, 2 and 4 heads at 4096 queries).
_COST_CASES = tuple(
    {**case(f"cost_queries{n}", seqlen_q=n, seqlen_kv=4096, kv_blocks=16), "series": "queries", "size": n}
    for n in (2048, 4096, 8192)) + tuple(
    {**case(f"cost_heads{n}", num_heads=n, seqlen_q=4096, seqlen_kv=4096, kv_blocks=16), "series": "heads", "size": n}
    for n in (1, 2, 4))
_GPU_BENCH_CASES = tuple(spec.benchmark_configs())


def _params(config):
    """A case's parameters (the seed only picks the data)."""
    return {key: value for key, value in config.items() if key not in META | {"kernel", "seed"}}


# The source's correctness configurations that, with the frontiers and the benchmark rows, take every value of every
# parameter and every pair of values of the interacting ones (example.covering); the GPU runs each case's whole
# pipeline.
_GPU_ONLY = tuple({**config, "kernel": "backward"} for config in covering(
    spec.correctness_configs(),
    pairs=("head_dim", "tensor_layout", "block_count_mode", "use_int64_kv_strides", "preallocate_outputs"),
    covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_params))


def _layout(c):
    b, h, sq, skv, d = (c[k] for k in ("batch", "num_heads", "seqlen_q", "seqlen_kv", "head_dim"))
    q128, k128 = (sq + 127) // 128 * 128, (skv + 127) // 128 * 128
    n = b * h
    offsets = {"sum_odo": 0, "scaled_lse": n * q128, "dq_acc": 2 * n * q128}
    offsets["dk_acc"] = offsets["dq_acc"] + n * q128 * d
    offsets["dv_acc"] = offsets["dk_acc"] + n * k128 * d
    return q128, k128, offsets, offsets["dv_acc"] + n * k128 * d


def _csr(c):
    """The bucketed key-to-query CSR of ``cudnn.block_sparse_attention``, on the CPU: per (batch, head, query group,
    KV block) the query blocks of the group whose sparse blocks include the KV block (ascending)."""
    from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_backward_sm100_blk128 import data

    b, h = c["batch"], c["num_heads"]
    q_blocks, kv_blocks = spec.q_block_count(c), spec.kv_block_count(c)
    index, counts, _, _ = data._make_metadata(c, q_blocks=q_blocks, kv_blocks=kv_blocks, device="cpu")
    index, counts = index.numpy(), counts.numpy()
    bucket = spec.bucket_size_blocks(c)
    groups = spec.q_group_count(c)
    stride = max(q_blocks * int(c["kv_blocks"]), 1)
    offsets = np.zeros((b, h, groups, kv_blocks + 1), np.int32)
    indices = np.zeros((b, h, stride), np.int32)
    for bi in range(b):
        for hi in range(h):
            cursor = 0
            for g in range(groups):
                lists = [[] for _ in range(kv_blocks)]
                for qb in range(g * bucket, min(q_blocks, (g + 1) * bucket)):
                    for slot in range(int(counts[bi, hi, qb])):
                        lists[int(index[bi, hi, qb, slot])].append(qb)
                for t in range(kv_blocks):
                    offsets[bi, hi, g, t] = cursor
                    indices[bi, hi, cursor : cursor + len(lists[t])] = lists[t]
                    cursor += len(lists[t])
                offsets[bi, hi, g, kv_blocks] = cursor
    return offsets, indices


def _bf16(rng, n):
    return aligned_copy((0.125 * rng.standard_normal(n, dtype=np.float32)).astype(ml_dtypes.bfloat16))


def _tensor_map(base, c, seqlen, box_features):
    """``data._build_tensor_maps``' rank-4 map: (head_dim, seq, heads, batch) in the layout's strides."""
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    b, h, d = c["batch"], c["num_heads"], c["head_dim"]
    if c["tensor_layout"] == "bshd":
        strides = (h * d * 2, d * 2, seqlen * h * d * 2)
    else:
        strides = (d * 2, seqlen * d * 2, h * seqlen * d * 2)
    return TensorMap(base=base, dtype="bfloat16", global_shape=(d, seqlen, h, b), global_strides=strides,
                     box_shape=(box_features, 128, 1, 1), element_strides=(1, 1, 1, 1),
                     swizzle="128B" if box_features == 64 else "64B", fill_mode="none").numpy()


_ERROR = {"verdict": "error"}
_RING, _EMPTY, _GROUPS, _GROUPS64 = ("d128_sq600_skv255_kv2", "b2_h2_d64_sq257_skv641_maxkv4_empty_bshd",
                                     "d128_sq600_skv255_kv2_bucket3", "b2_d64_sq449_skv300_kv2_bucket3")
_AFTER = "txl.ptx.tcgen05.fence__after_thread_sync()"
_BEFORE = "txl.ptx.tcgen05.fence__before_thread_sync()"


def _drop(before, fence, indent, frontiers=(_RING,)):
    """The repair line ``fence`` (at ``indent``) right after ``before`` removed."""
    return Fault(f"{before}\n{' ' * indent}{fence}\n", f"{before}\n", {f: _ERROR for f in frontiers})


_FAULTS = {
    # ---- the repairs (records/cudnn_sm100_bsa_backward_blk128/plan.md, changes 2-4): one site per (situation, mechanism) of each change ----
    "mma_no_fence_last_dk": warned(_drop('                mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)',
                                         _AFTER, 16), 'W-tcgen'),
    "compute_no_fence_s": warned(_drop('                mk.take(s_full_link, s_cons.stage, at=(s_cons.stage, s_cons.phase), owns=s_cols)', _AFTER, 16), 'W-tcgen'),
    "compute_no_fence_before_p_bar": warned(_drop('                    txl.ptx["cvt.rn.bf16x2.f32"](packed_p[j], scores[2 * j + 1], scores[2 * j])\n                txl.ptx["tcgen05.wait::ld.sync.aligned"]()', _BEFORE, 16), 'W-tcgen'),
    "compute_no_fence_after_p_bar": warned(_drop('                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))', _AFTER, 16), 'W-tcgen'),
    "compute_no_fence_s_empty": warned(_drop('                        ),\n                    )\n                txl.ptx["tcgen05.wait::st.sync.aligned"]()', _BEFORE, 16), 'W-tcgen'),
    "compute_no_fence_dkdv": warned(_drop('                            owns=dkdv(is_dk))', _AFTER, 20), 'W-tcgen'),
    "compute_no_fence_dkdv_empty": warned(_drop('                            txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160))', _BEFORE, 20), 'W-tcgen'),
    # ---- the links ----
    # The loader overwrites a Q stage without waiting for q_empty (the MMA's commit after the stage's dK).
    "no_q_empty_take": Fault(
        """                mk.take(q_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=q_rest(q_prod.stage, edge < 2))
""", "", {_RING: _ERROR}),
    # The MMA reads an edge's Q without waiting for q_full.
    "no_q_full_take": Fault(
        """                    mk.take(q_full_link, q_cons.stage, at=(q_cons.stage, q_cons.phase),
                            owns=q_stage(q_cons.stage))
""", "", {_RING: _ERROR}),
    # The epilogue reads dV and dK and writes the alias regions without waiting for dkdv_full.
    "no_dkdv_full_take": Fault(
        """                    mk.take(dkdv_full_link, dkdv_cons.stage, at=(dkdv_cons.stage, dkdv_cons.phase),
                            owns=dkdv(is_dk))
""", "", {_RING: _ERROR}),
    # K does not travel with the first q_full: the MMA reads K the loader's TMA writes.
    "k_not_carried": Fault("smem(off_sk, txl.if_then_else(first, stage_bytes, 0))", "smem(off_sk, 0)",
                           {_RING: _ERROR}),
    # ---- the alias regions ----
    # The MMA's last Q releases give the whole stage: the tail takes the alias part the epilogue writes.
    "q_release_keeps_no_alias": Fault("owns=q_rest(q_release.stage, released + 2 >= count))",
                                      "owns=q_rest(q_release.stage, txl.bool(False)))", {_RING: _ERROR}),
    # ---- the declared global memory ----
    # Every box declared 8 columns short.
    "short_boxes": Fault("def box(tensor_map, row, rows, columns=(0, head_dim)):",
                         "def box(tensor_map, row, rows, columns=(0, head_dim - 8)):", {_RING: _ERROR}),
    # An edge's dQ accumulator rows declared one vector short.
    "short_dq_rows": Fault("ADD(workspace[dq_at : dq_at + 128 * head_dim])",
                           "ADD(workspace[dq_at : dq_at + 128 * head_dim - 4])", {_RING: _ERROR}),
    # A stage's dK/dV accumulator columns declared one vector short (two query groups add into them: S4).
    "short_dkdv_rows": Fault("owns=ADD(workspace[at : at + 4096]))", "owns=ADD(workspace[at : at + 4092]))",
                             {_GROUPS: _ERROR}),
    # A task without edges: its zeroed dK/dV rows declared one row short.
    "short_zero_rows": Fault("kv_first, kv_last = task * 128, txl.min(task * 128 + 128, seqlen_kv)",
                             "kv_first, kv_last = task * 128, txl.min(task * 128 + 127, seqlen_kv)", {_EMPTY: _ERROR}),
    # The row statistics: a tile's dQ accumulator rows one vector short; the conversion: the tile's rows one short.
    "prepare_short_dq": Fault("W(workspace[dq_tile : dq_tile + 128 * head_dim])",
                              "W(workspace[dq_tile : dq_tile + 128 * head_dim - 4])", {"prepare_d128_sq65": _ERROR}),
    "convert_short_rows": Fault("txl.min(seq_tile * 128 + 128, seq_len)", "txl.min(seq_tile * 128 + 127, seq_len)",
                                {"convert_dv_d128_sq449_skv300": _ERROR}),
    # The conversion reads its accumulator tile before its cp.async copies completed.
    "convert_no_cp_async_wait": Fault("            txl.ptx.cp.async_.wait_group(0)\n", "",
                                      {"convert_dv_d128_sq449_skv300": _ERROR}),
    # ---- the backward's own synchronization without a link ----
    # The compute warps read an edge's LSE stage before its bulk copy completed (the two-stage LSE ring: S1).
    "no_lse_full_wait": Fault("""                mk.take(lse_full_link, lse_cons.stage, at=(lse_cons.stage, lse_cons.phase),
                        owns=R(lse_cells(lse_cons.stage)))
""", "", {_RING: _ERROR}),
    # The loader's bulk copy overwrites an LSE stage before the compute warps release it (the split's link).
    "no_lse_empty_take": Fault("""                mk.take(lse_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=W(lse_cells(q_prod.stage)))
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    lse_bar""", """                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    lse_bar""", {_RING: _ERROR}),
    # The repair's fence: the bulk copy overwrites the LSE rows the compute warps read in the generic proxy.
    "no_lse_proxy_fence": Fault("""                    # Port: repair: the compute warps read the previous LSE rows in the generic proxy (records/cudnn_sm100_bsa_backward_blk128/plan.md).
                    txl.ptx.fence.proxy.async_.shared__cta()
""", "", {_RING: _ERROR}),
    # The reduce warps restage a dQ chunk into the sdQ stage the previous-but-one bulk reduce-add still reads.
    "sdq_no_wait_group": Fault("                        txl.ptx.cp.async_.bulk.wait_group.read(1)\n", "",
                               {_RING: _ERROR}),
    # The elected lane reduce-adds an sdQ stage before the other reduce warps stored their parts (named barrier 4).
    "reduce_no_store_barrier": Fault(
        "                    txl.ptx.fence.proxy.async_.shared__cta()\n"
        "                    txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))\n",
        "                    txl.ptx.fence.proxy.async_.shared__cta()\n", {_RING: _ERROR}),
    # The MMA warp deallocates TMEM without the barrier that follows the other warps' last TMEM loads.
    "no_dealloc_barrier": Fault(
        "            txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))\n"
        "            txl.ptx[TMEM_DEALLOC]",
        "            txl.ptx[TMEM_DEALLOC]", {_RING: _ERROR}),
}


class CudnnSm100BsaBackwardBlk128(Example):
    original, program = original, program

    def gpu_entry(self, case):
        """The public module, whose run_test the GPU test runs."""
        return importlib.import_module("tirx_kernels.ported.cudnn.bsa.block_sparse_attention_backward_sm100_blk128")
    gpu_known = dict.fromkeys(("b2_h2_d64_sq257_skv641_maxkv4_empty_bshd", "convert_dk_b2_h2_d64_sq449_skv300_bshd"),
                              "the original's run_test fails here too, by the same largest difference (atol 0.03)")
    backend = _OFFLINE_BACKEND
    meta = frozenset(["kernel"])
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_bsa_backward_blk128/plan.md, changes 2-4). cuDNN Frontend's blk128
    # backward (bsa_bwd_sm100.py) has the same code.
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after TMEM handoff synchronization", kind="tcgen05",
               ptx="9.7.17.6.4", control="compute_no_fence_s"),
        Defect("no tcgen05.fence::before_thread_sync before TMEM handoff synchronization", kind="tcgen05",
               ptx="9.7.17.6.4", control="compute_no_fence_s_empty"),
        Defect("LSE stage rewritten by a bulk copy after the compute warps' generic reads, without fence.proxy.async",
               kind="proxy", ptx="9.7.9.26.2", control="no_lse_proxy_fence"),
    )

    def get_kernel(self, module, case):
        """The kernel MK checks: one of the pipeline's."""
        return module.get_kernel(**self.arguments(case), backend_config=self.backend)[_KERNELS[case["kernel"]]]

    def checker_inputs(self, config):
        c = self.arguments(config)
        b, h, sq, skv, d = (c[k] for k in ("batch", "num_heads", "seqlen_q", "seqlen_kv", "head_dim"))
        q128, k128, at, size = _layout(c)
        rng = np.random.default_rng(c["seed"])
        scale = 1.0 / math.sqrt(d) if c["softmax_scale"] is None else float(c["softmax_scale"])
        kernel = config["kernel"]
        if kernel == "prepare":
            lse = rng.standard_normal(b * h * sq, dtype=np.float32)
            lse[::7] = -np.inf
            return {"o": _bf16(rng, b * h * sq * d), "do": _bf16(rng, b * h * sq * d), "lse": lse,
                    "workspace": np.zeros(size, np.float32)}
        if kernel.startswith("convert"):
            length = sq if kernel == "convert_dq" else skv
            return {"workspace": rng.standard_normal(size, dtype=np.float32),
                    "output": np.zeros(b * h * length * d, ml_dtypes.bfloat16),
                    "output_scale": np.float32(1.0 if kernel == "convert_dv" else scale)}
        offsets, indices = _csr(c)
        workspace = aligned_copy(np.zeros(size, np.float32))
        workspace[: 2 * b * h * q128] = rng.standard_normal(2 * b * h * q128, dtype=np.float32)
        maps = {}
        for name, rows in (("q", sq), ("k", skv), ("v", skv), ("do", sq)):
            maps[name + "_map"] = _tensor_map(_bf16(rng, b * h * rows * d), c, rows, 64)
        outputs = {}
        for name in ("dk", "dv"):
            outputs[name + "_output"] = aligned_copy(np.zeros(b * h * skv * d, ml_dtypes.bfloat16))
            if spec.q_group_count(c) == 1:  # the dK/dV TensorMaps are used only by the direct epilogue
                maps[name + "_map"] = _tensor_map(outputs[name + "_output"], c, skv, d // 2)
        return {**maps, **outputs, "bucketed_offsets": offsets.reshape(-1),
                "bucketed_indices": indices.reshape(-1), "workspace": workspace,
                "edge_stride": np.int64(indices.shape[-1]), "softmax_scale": np.float32(scale)}





EXAMPLE = CudnnSm100BsaBackwardBlk128()
