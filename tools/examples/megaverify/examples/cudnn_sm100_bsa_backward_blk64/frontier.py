# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 blk64 block-sparse attention backward (row statistics, main backward,
conversion)."""

from __future__ import annotations

import importlib
import math

import ml_dtypes
import numpy as np
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_backward_sm100_blk64 import spec

from examples.example import warned, META, Defect, Example, Fault, covering
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_backward_sm100_blk64 import kernel as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_KERNELS = {"prepare": 0, "backward": 1, "convert": 2}


def case(label, *, kernel="backward", **overrides):
    """``kernel``: the kernel MK checks, ``prepare`` (row statistics), ``backward`` or ``convert`` (the GPU runs the
    case's whole pipeline)."""
    return {**spec._config(label, **overrides), "kernel": kernel}


# Upstream on the original: Synccheck reports the reduce warps' dQ loads after the deallocation, Racecheck the P store
# over the dV MMA's async-proxy read.
_DEFECTIVE = {"expected_verdicts": {"racecheck": "error", "synccheck": "error"}}

_SMALL_CASES = (
    # Every query block attends every KV block: each task has ten edges (five pairs), so the two-stage Q ring, the
    # one-stage dO, LSE, sum, score, dP/dQ, P and dS rings and the two-stage dQ staging are each reused.
    {**case("h1_sq640_skv256_kv4", seqlen_q=640, seqlen_kv=256, kv_blocks=4), **_DEFECTIVE},
    # Nine query blocks (a 33-query tail): every task's last pair is odd, its second edge the out-of-range sentinel;
    # 255 keys: the last KV block masks one key and its dK/dV rows stop at 255. Two heads, batch 2, no block sizes.
    {**case("b2_h2_sq545_skv255_kv4_nomask", batch=2, num_heads=2, seqlen_q=545, seqlen_kv=255, kv_blocks=4,
            has_block_sizes=False), **_DEFECTIVE},
    # Variable counts with empty query blocks: tasks of 0 (no work), 1 and more edges.
    case("h2_sq257_skv512_maxkv4_empty", num_heads=2, seqlen_q=257, seqlen_kv=512, kv_blocks=4,
         block_count_mode="variable_empty", block_count_pattern="0,1,max"),
    # Buckets of three query blocks: three query groups add into the same dK/dV rows; per-batch block sizes.
    {**case("b2_h1_sq449_skv511_kv4_bucket3", batch=2, seqlen_q=449, seqlen_kv=511, kv_blocks=4,
            bucket_size_blocks=3), **_DEFECTIVE},
    # The row statistics and the conversion: partial 16-row and 8-row tiles, two heads, batch 2.
    case("prepare_b2_h2_sq65", kernel="prepare", batch=2, num_heads=2, seqlen_q=65, seqlen_kv=255),
    case("convert_b2_h2_sq65_skv255", kernel="convert", batch=2, num_heads=2, seqlen_q=65, seqlen_kv=255),
    case("convert_sq17_skv130", kernel="convert", seqlen_q=17, seqlen_kv=130),
)
# The benchmark's per-task depth: p01's full grid (2 heads x 128 KV blocks, a 63-key tail, 4097 queries: about 32
# edges a task). p09's backward (about 270 edges a task) exceeds the checker's time limit (records/cudnn_sm100_bsa_backward_blk64/plan.md, Known gaps).
_LARGE_CASES = (
    case("large_p01_h2_sq4097_skv8191_kv64", num_heads=2, seqlen_q=4097, seqlen_kv=8191, kv_blocks=64),
)
# The benchmark at its real shape: p02's grid (2048 CTAs of 16 edges), and the row statistics and the conversion at
# p09's 69633 queries (8706 and 17410 CTAs).
_PRESSURE_CASES = (
    case("pressure_p02_b2_h8_sq4096_skv8191_kv32", batch=2, num_heads=8, seqlen_q=4096, seqlen_kv=8191, kv_blocks=32),
    case("pressure_prepare_p09_h2_sq69633", kernel="prepare", num_heads=2, seqlen_q=69633, seqlen_kv=8191),
    case("pressure_convert_p09_h2_sq69633_skv8191", kernel="convert", num_heads=2, seqlen_q=69633, seqlen_kv=8191),
)
# Two series at p01's keys (8191, 128 key blocks of which a query attends 64): edges per task (1024 to 4096 queries,
# one head: about 8, 16 and 32 edges), and CTAs (1, 2 and 4 heads at 4097 queries).
_COST_CASES = tuple(
    {**case(f"cost_queries{n}", seqlen_q=n, seqlen_kv=8191, kv_blocks=64), "series": "queries", "size": n}
    for n in (1024, 2048, 4096)) + tuple(
    {**case(f"cost_heads{n}", num_heads=n, seqlen_q=4097, seqlen_kv=8191, kv_blocks=64), "series": "heads", "size": n}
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
    pairs=("tensor_layout", "has_block_sizes", "block_count_mode", "use_int64_kv_strides"),
    covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_params))


def _layout(c):
    b, h, sq, skv = (c[k] for k in ("batch", "num_heads", "seqlen_q", "seqlen_kv"))
    q8, k8 = (sq + 7) // 8 * 8, (skv + 7) // 8 * 8
    n = b * h
    offsets = {"sum_odo": 0, "scaled_lse": n * q8, "dq_acc": 2 * n * q8, "dk_acc": 2 * n * q8 + n * q8 * 128}
    offsets["dv_acc"] = offsets["dk_acc"] + n * k8 * 128
    return q8, k8, offsets, offsets["dv_acc"] + n * k8 * 128


def _bucket(c, q_blocks):
    explicit = c.get("bucket_size_blocks")
    if explicit is not None and int(explicit) > 0:
        return int(explicit)
    return 1024 if q_blocks >= 3000 else (1088 if q_blocks < 2048 else 1152)


def _csr(c):
    """``data.prepare_data``'s bucketed key-to-query CSR, on the CPU: per (batch, head, query group, KV block) the
    query blocks of the group whose sparse blocks include the KV block (ascending; the GPU builder's order varies)."""
    from tirx_kernels.ported.cudnn.bsa._block_sparse_attention_backward_sm100_blk64 import data

    b, h, sq, skv = (c[k] for k in ("batch", "num_heads", "seqlen_q", "seqlen_kv"))
    q_blocks, kv_blocks = (sq + 63) // 64, (skv + 63) // 64
    index, counts, _, _ = data._make_metadata(c, q_blocks=q_blocks, kv_blocks=kv_blocks, device="cpu")
    index, counts = index.numpy(), counts.numpy()
    bucket = _bucket(c, q_blocks)
    groups = (q_blocks + bucket - 1) // bucket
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
    sizes = np.full((b, kv_blocks), 64, np.int32)
    sizes[:, -1] = skv - (kv_blocks - 1) * 64
    if b > 1 and sq == 129 and skv == 511:
        sizes[1, -1] = max(1, int(sizes[1, -1]) - 16)
    return offsets, indices, sizes


def _bf16(rng, n):
    return aligned_copy((0.125 * rng.standard_normal(n, dtype=np.float32)).astype(ml_dtypes.bfloat16))


def _tensor_map(base, dtype, shape, strides, box):
    from tirx_harness.numsim.cases import TensorMap  # checker inputs only

    return TensorMap(base=base, dtype=dtype, global_shape=shape, global_strides=strides, box_shape=box,
                     element_strides=(1,) * len(shape), swizzle="128B", fill_mode="none").numpy()


_ERROR = {"verdict": "error"}
_RING, _ODD, _EMPTY, _BUCKET = ("h1_sq640_skv256_kv4", "b2_h2_sq545_skv255_kv4_nomask",
                                "h2_sq257_skv512_maxkv4_empty", "b2_h1_sq449_skv511_kv4_bucket3")
_AFTER = "txl.ptx.tcgen05.fence__after_thread_sync()"
_BEFORE = "txl.ptx.tcgen05.fence__before_thread_sync()"


def _drop_after(anchor, frontiers=(_RING,)):
    """The repair line ``fence`` right after ``anchor`` removed."""
    indent = " " * (len(anchor) - len(anchor.lstrip()))  # the first line's
    return Fault(f"{anchor}\n{indent}{_AFTER}\n", f"{anchor}\n", {f: _ERROR for f in frontiers})


def _drop_before(anchor, frontiers=(_RING,)):
    indent = " " * (len(anchor) - len(anchor.lstrip()))
    return Fault(f"\n{indent}{_BEFORE}\n{anchor}", f"\n{anchor}", {f: _ERROR for f in frontiers})


_FAULTS = {
    # ---- the original's code at each repair (records/cudnn_sm100_bsa_backward_blk64/plan.md): one site per (situation, mechanism) of each change ----
    # TMEM: the MMA's last dK after ds_full (after the loop), without tcgen05.fence::after_thread_sync.
    "mma_no_fence_last_dk": warned(_drop_after(
        "                mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)"), 'W-tcgen'),
    # TMEM: the compute warps' loads after their waits, without tcgen05.fence::after_thread_sync.
    "compute_no_fence_s": warned(_drop_after(
        "                    mk.take(p_empty_link, p_prod.stage, at=(p_prod.stage, p_prod.phase ^ 1), owns=p_smem)"), 'W-tcgen'),
    "compute_no_fence_dkdv": warned(Fault(
        "                            owns=dk_cols if is_dk else dv_cols)\n" + " " * 20 + _AFTER + "\n",
        "                            owns=dk_cols if is_dk else dv_cols)\n", {_RING: _ERROR}), 'W-tcgen'),
    # TMEM: the compute warps free S and dK/dV without tcgen05.fence::before_thread_sync.
    "compute_no_fence_s_empty": warned(_drop_before("                    mk.give(s_empty_link, s_cons.stage, at=(s_cons.stage,), owns=s_cols)"), 'W-tcgen'),
    "compute_no_fence_dkdv_empty": warned(_drop_before(
        "                    mk.give(dkdv_empty_link, dkdv_cons.stage, at=(dkdv_cons.stage,), owns=dk_cols if is_dk else dv_cols)"), 'W-tcgen'),
    # The deallocation after a barrier of the compute warps only (the original's): the reduction warps' last dQ
    # loads may still be in flight.
    "dealloc_compute_only": Fault("DEALLOC_JOIN = (BAR_DEALLOC[0], BAR_DEALLOC[1] + 128)", "DEALLOC_JOIN = BAR_DEALLOC",
                                  {_RING: _ERROR}),
    # ---- the links ----
    # The loader overwrites a Q stage without waiting for q_empty (the MMA's commit after the stage's last dK MMA).
    "no_q_empty_take": Fault(
        """                    mk.take(q_empty_link, q_prod.stage, at=(q_prod.stage, q_prod.phase ^ 1),
                            owns=q_stage_of(q_prod.stage))
""", "", {_RING: _ERROR}),
    # The MMA reads a pair's Q without waiting for q_full.
    "no_q_full_take": Fault(
        """                    mk.take(q_full_link, q_cons.stage, at=(q_cons.stage, q_cons.phase),
                            owns=q_stage_of(q_cons.stage))
""", "", {_RING: _ERROR}),
    # K does not travel with the first Q fill: the MMA reads K the loader's TMA writes.
    "k_not_carried": Fault("owns=(q_stage_owns,) + ((smem(OFF_SK, 16384),) if first else ()))",
                           "owns=(q_stage_owns,))", {_RING: _ERROR}),
    # ---- the declared global memory ----
    # A pair's Q box declared without its second half of the head dimension.
    "short_q_box": Fault("return (tensor_map, (0, 128), (txl.min(row, rows)",
                         "return (tensor_map, (0, 64), (txl.min(row, rows)", {_RING: _ERROR}),
    # A pair's dQ rows declared one row short.
    "short_dq_rows": Fault("(txl.min(q * 64, q8), txl.min(q * 64 + 64, q8))",
                           "(txl.min(q * 64, q8), txl.min(q * 64 + 63, q8))", {_RING: _ERROR}),
    # The task's dK and dV rows (atomic adds of three query groups' CTAs: S4) declared one row short.
    "short_dkdv_rows": Fault("kv_rows = (task * 64 * 128, txl.min(task * 64 + 64, seqlen_kv) * 128)",
                             "kv_rows = (task * 64 * 128, txl.min(task * 64 + 63, seqlen_kv) * 128)",
                             {_BUCKET: _ERROR}),
    # An odd last pair: the loader and the reduce warps read the second edge past the task's edges instead of
    # taking the sentinel (S3).
    "odd_pair_reads_past_edges": Fault(
        "with txl.if_(edge < count), txl.then_():\n                        txl.assign(\n                            q1,",
        "with txl.if_(txl.bool(True)), txl.then_():\n                        txl.assign(\n                            q1,",
        {_ODD: _ERROR}, 2),
    # A task without edges runs the pipeline (S2).
    "empty_task_works": Fault("work = (count > txl.int32(0)) & (task", "work = (count >= txl.int32(0)) & (task",
                              {_EMPTY: _ERROR}),
    # ---- the backward's own synchronization without a link ----
    # The compute warps read a pair's LSE before its cp.async copies arrived (cp.async.mbarrier.arrive.noinc).
    "no_lse_full_wait": Fault("                    mk.take(lse_full_link, lse_cons.stage, at=(lse_cons.stage, lse_cons.phase), "
                              "owns=R(lse_cells))\n", "",
                              {_RING: _ERROR}),
    # The load warp overwrites the LSE buffer before the compute warps read it (the split's link).
    "no_lse_empty_take": Fault("                    mk.take(lse_empty_link, lse_stage, at=(lse_stage, lse_prod.phase ^ 1), "
                               "owns=lse_buffer)\n", "", {_RING: _ERROR}),
    # The compute warps read the row sums before the load warp's cp.async completes (the split's link).
    "no_sum_full_take": Fault("                    mk.take(sum_full_link, sum_cons.stage, at=(sum_cons.stage, sum_cons.phase), "
                              "owns=R(sum_cells))\n", "", {_RING: _ERROR}),
    # The reduce warps restage a dQ chunk into the sdQ stage the previous-but-one TMA reduce-add still reads.
    "sdq_no_wait_group": Fault("                            txl.ptx.cp.async_.bulk.wait_group.read(1)\n",
                               "                            pass\n", {_RING: _ERROR}),
    # Warp 0's elected lane reduce-adds an sdQ stage before the other reduce warps stored their parts (bar.sync 5).
    "reduce_no_store_barrier": Fault(
        "                        txl.ptx.fence.proxy.async_.shared__cta()\n"
        "                        txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))\n",
        "                        txl.ptx.fence.proxy.async_.shared__cta()\n", {_RING: _ERROR}),
    # The row statistics: a tile's sums declared one row short.
    "prepare_short_sum": Fault("W(workspace[plane + first : plane + last])",
                               "W(workspace[plane + first : plane + last - 1])", {"prepare_b2_h2_sq65": _ERROR}),
    # The conversion: a tile's output rows declared one element short.
    "convert_short_rows": Fault("txl.min(seq_tile * 8 + 8, length)", "txl.min(seq_tile * 8 + 7, length)",
                                {"convert_b2_h2_sq65_skv255": _ERROR}),
}


class CudnnSm100BsaBackwardBlk64(Example):
    original, program = original, program

    def gpu_entry(self, case):
        """The public module, whose run_test the GPU test runs."""
        return importlib.import_module("tirx_kernels.ported.cudnn.bsa.block_sparse_attention_backward_sm100_blk64")
    backend = _OFFLINE_BACKEND
    meta = frozenset(["kernel"])
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_bsa_backward_blk64/plan.md, changes 2-4). cuDNN Frontend's
    # blk64 backward (bsa_bwd_sm100.py) has the same code.
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after TMEM handoff waits", kind="tcgen05", ptx="9.7.17.6.4",
               control="compute_no_fence_s"),
        Defect("no tcgen05.fence::before_thread_sync before TMEM-handoff arrives", kind="tcgen05", ptx="9.7.17.6.4",
               control="compute_no_fence_s_empty"),
        Defect("TMEM deallocated before the last dQ MMA and the reduce warps' loads of it complete", kind="lifetime",
               ptx="9.7.17.5", control="dealloc_compute_only", upstream="synccheck"),
    )

    def get_kernel(self, module, case):
        """The kernel MK checks: one of the pipeline's three."""
        return module.get_kernel(**self.arguments(case), backend_config=self.backend)[_KERNELS[case["kernel"]]]

    def checker_inputs(self, config):
        c = self.arguments(config)
        b, h, sq, skv = (c[k] for k in ("batch", "num_heads", "seqlen_q", "seqlen_kv"))
        q8, k8, at, size = _layout(c)
        rng = np.random.default_rng(c["seed"])
        scale = 1.0 / math.sqrt(128) if c["softmax_scale"] is None else float(c["softmax_scale"])
        kernel = config["kernel"]
        if kernel == "prepare":
            return {"o": _bf16(rng, b * h * sq * 128), "do": _bf16(rng, b * h * sq * 128),
                    "lse": rng.standard_normal(b * h * sq, dtype=np.float32),
                    "workspace": np.zeros(size, np.float32)}
        if kernel == "convert":
            return {"workspace": rng.standard_normal(size, dtype=np.float32),
                    "dq": np.zeros(b * h * sq * 128, ml_dtypes.bfloat16),
                    "dk": np.zeros(b * h * skv * 128, ml_dtypes.bfloat16),
                    "dv": np.zeros(b * h * skv * 128, ml_dtypes.bfloat16),
                    "softmax_scale": np.float32(scale)}
        offsets, indices, sizes = _csr(c)
        workspace = aligned_copy(np.zeros(size, np.float32))
        workspace[: 2 * b * h * q8] = rng.standard_normal(2 * b * h * q8, dtype=np.float32)
        maps = {}
        for name, rows in (("q", sq), ("k", skv), ("v", skv), ("do", sq)):
            values = _bf16(rng, b * h * rows * 128)
            maps[name + "_map"] = _tensor_map(values, "bfloat16", (128, rows, h, b),
                                              (256, rows * 256, h * rows * 256), (64, 64, 1, 1))
        dq = workspace[at["dq_acc"] : at["dk_acc"]]
        maps["dq_map"] = _tensor_map(dq, "float32", (128, q8, h, b), (512, q8 * 512, h * q8 * 512), (32, 64, 1, 1))
        return {**maps, "bucketed_offsets": offsets.reshape(-1), "bucketed_indices": indices.reshape(-1),
                "block_sizes": sizes.reshape(-1), "workspace": workspace,
                "edge_stride": np.int64(indices.shape[-1]), "softmax_scale": np.float32(scale)}





EXAMPLE = CudnnSm100BsaBackwardBlk64()
