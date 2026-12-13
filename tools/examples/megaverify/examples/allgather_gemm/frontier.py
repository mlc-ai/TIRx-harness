# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for AllGather + GEMM (one rank; records/allgather_gemm/plan.md, Scope).

A kernel is built at import time for one (M, N, K, world_size): the source executes its file under the
specialization environment (``load_specialized_module``). The frontiers are internal specializations: the model
shapes are the GPU cases. ``sms`` is the checker's SM count: one cluster runs at a time, the others start as it
finishes and find the queue drained.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np

from examples.example import Defect, Example, Fault, warned, without_after_fence
from examples.support import aligned_copy

try:
    import pytest  # noqa: F401
except ModuleNotFoundError:
    # The GPU server has no pytest; the pinned runtime helper imports tvm_tirx.testing, which marks tests with
    # pytest.mark.skipif when imported.
    sys.modules["pytest"] = types.SimpleNamespace(mark=types.SimpleNamespace(skipif=lambda *_, **__: None))

from . import program  # noqa: E402
from tirx_kernels.gemm import allgather_gemm as original  # noqa: E402

_PROGRAM = Path(__file__).with_name("program.py")
_ENV = ("TIRX_INTERNAL_ALLGATHER_GEMM_M", "TIRX_INTERNAL_ALLGATHER_GEMM_N", "TIRX_INTERNAL_ALLGATHER_GEMM_K",
        "TIRX_INTERNAL_ALLGATHER_GEMM_WORLD_SIZE")


def case(label, *, M, N, K, world_size=1, rank=0, sms=2):
    return {"label": label, "M": M, "N": N, "K": K, "world_size": world_size, "dtype": "float16",
            "scheduler": "dynamic", "rank": rank, "sms": sms}


# A task is one 512x256 output tile of a cluster; the K ring has 4 stages of 64. K/64 = 1 (no full cycle: only
# no-op stages after one loaded stage), 4 and 8 (no no-op stage: the original's code), 5 and 7 (one and three no-op
# stages after the full cycles).
_SMALL = (
    case("tp1_one_task_k64", M=512, N=256, K=64),
    case("tp1_one_task_k256", M=512, N=256, K=256),
    case("tp1_one_task_k448", M=512, N=256, K=448),
    # Four tasks on one cluster: the K ring, the accumulators and the staging across tasks.
    case("tp1_four_tasks_k320", M=1024, N=512, K=320),
    case("tp1_four_tasks_k512", M=1024, N=512, K=512),
    # Four ranks' rows: rank 0's local task first, then the gathered rows of the other three (rank 0: the GPU runs
    # one PE).
    case("tp4_rank0_k320", M=2048, N=1024, K=320, world_size=4),
    case("tp4_rank0_k256", M=2048, N=1024, K=256, world_size=4),
)
# The model shapes' K depths (4096 and 16384 = 64 and 256 stages) on one cluster, four tasks each.
_LARGE = (
    case("large_tp1_m1024_n512_k16384", M=1024, N=512, K=16384),
    case("large_tp4_m2048_n1024_k4096", M=2048, N=1024, K=4096, world_size=4),
)
# A benchmark row at its real shape on the device's 148 SMs (qwen3_8b at TP4: 384 tasks of K 4096).
_PRESSURE = (case("pressure_tp4_m8192_n24576_k4096_sms148", M=8192, N=24576, K=4096, world_size=4, sms=148),)
# Along K (one task) and along the task count (K 512), on one cluster.
_COST = tuple({**case(f"cost_k{k}", M=512, N=256, K=k), "series": "k", "size": k} for k in (1024, 2048, 4096)) + \
    tuple({**case(f"cost_tasks{4 * t}", M=1024, N=512 * t, K=512), "series": "tasks", "size": 4 * t} for t in (1, 2, 4))
_FRONTIERS = _SMALL + _LARGE + _PRESSURE
_NOOP = ("tp1_one_task_k448", "tp1_four_tasks_k320", "tp4_rank0_k320")
_ALL = tuple(c["label"] for c in _SMALL)
_MULTI = ("tp1_four_tasks_k320", "tp1_four_tasks_k512", "tp4_rank0_k320", "tp4_rank0_k256")


def _removed(marker):
    """The marker call ``marker`` (its text up to the link) with neither its instruction nor its permissions."""
    return marker.replace("mk.take(", "(lambda *_, **__: None)(").replace("mk.give(", "(lambda *_, **__: None)(")


# The original's benchmark rows (model shapes), timed at one PE: TP1, and a TP4 rank's GEMM with the gathered rows
# and semaphores given (records/allgather_gemm/plan.md, Scope).
_BENCH = (
    case("bench_tp1_qwen3_8b", M=8192, N=24576, K=4096, sms=148),
    case("bench_tp4_qwen3_8b", M=8192, N=24576, K=4096, world_size=4, sms=148),
    case("bench_tp4_llama_3_1_70b", M=8192, N=57344, K=8192, world_size=4, sms=148),
)


def _specialized(module, c):
    """``module``'s source executed under ``c``'s specialization (``load_specialized_module``, with the module's own
    source, a control's included)."""
    key = (c["M"], c["N"], c["K"], c["world_size"])
    name = f"{module.__name__}_specialized_{'_'.join(map(str, key))}"
    cached = sys.modules.get(name)
    if cached is not None:
        return cached
    source = getattr(module, "_example_source", None) or Path(module.__file__).read_text()
    previous = {variable: os.environ.get(variable) for variable in _ENV}
    os.environ.update({variable: str(value) for variable, value in zip(_ENV, key, strict=True)})
    try:
        specialized = types.ModuleType(name)
        specialized.__file__ = module.__file__
        specialized.__package__ = module.__package__
        sys.modules[name] = specialized
        exec(compile(source, module.__file__, "exec", dont_inherit=True), specialized.__dict__)
    finally:
        for variable, value in previous.items():
            if value is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = value
    return specialized


def _queue(m, rank):
    """The rank's queue (``original._queue_state``, which accepts model shapes only)."""
    tasks = []
    offset = rank * m.LOCAL_GEMM_M_CLUSTERS
    for begin in range(0, m.GEMM_M_CLUSTERS, m.GROUP_SIZE):
        for n_idx in range(m.GEMM_N_CLUSTERS):
            for m_idx in range(begin, min(begin + m.GROUP_SIZE, m.GEMM_M_CLUSTERS)):
                tasks.append(((offset + m_idx) % m.GEMM_M_CLUSTERS, n_idx))
    assert len(tasks) == m.TASK_COUNT
    types_ = np.full(m.CAPACITY, -1, np.int32)
    idxs = np.zeros((m.CAPACITY, 2), np.int32)
    types_[:len(tasks)] = m.TaskType.GEMM.value
    idxs[:len(tasks)] = tasks
    return types_, idxs, np.array([len(tasks)], np.int32)


def _fp16(rng, shape):
    return (rng.standard_normal(shape).astype(np.float32) * 0.05).astype(np.float16)


class AllgatherGemm(Example):
    original, program = original, program
    meta = frozenset(["rank", "sms"])
    small = _SMALL
    large = _LARGE
    pressure = _PRESSURE
    cost = _COST
    bench = _BENCH
    # The original's run_test takes the model shapes only (derive_config); the frontiers are single-rank
    # specializations.
    gpu_skip = {c["label"]: "run_test takes the model shapes only" for c in (*_SMALL, *_LARGE, *_PRESSURE)
                if (c["M"], c["N"], c["K"]) not in original._SUPPORTED_SHAPES}
    faults = {
        # ---- the repairs (the original's defects) ----
        # CTA 1's producer arrives on no ab_full generation (the source).
        "no_cta1_noop_arrival": Fault("CTA1_ARRIVES = PIPE_REMAIN_NUM > 0", "CTA1_ARRIVES = False",
                                      {label: "error" for label in _NOOP}),
        # The init fence after the cluster barrier (the source).
        "init_fence_after_cluster_barrier": Fault(
            ("        txl.ptx.fence.mbarrier_init.release.cluster()\n"
             "        txl.ptx.barrier.cluster.arrive()\n"
             "        txl.ptx.barrier.cluster.wait()\n"
             "        txl.cuda.cta_sync()\n"
             "        txl.ptx.fence.proxy.async_.shared__cta()\n"),
            ("        txl.ptx.barrier.cluster.arrive()\n"
             "        txl.ptx.barrier.cluster.wait()\n"
             "        txl.cuda.cta_sync()\n"
             "        txl.ptx.fence.proxy.async_.shared__cta()\n"
             "        txl.ptx.fence.mbarrier_init.release.cluster()\n"),
            {label: "error" for label in _ALL}),
        # No producer warpgroup barrier between two setmaxnreg (the source).
        "no_producer_warpgroup_sync": Fault("                            txl.cuda.warpgroup_sync(2)\n", "",
                                            {label: "error" for label in _MULTI}),
        # No fence before the epilogue's accumulator release (the source).
        "no_out_empty_fence": warned(Fault(
            "                                txl.ptx.tcgen05.fence__before_thread_sync()\n", "",
            {label: "error" for label in _MULTI}), "W-tcgen"),
        # ---- the K ring ----
        "no_ab_empty_take": Fault("mk.take(ab_empty, ", _removed("mk.take(ab_empty, "),
                                  {label: "error" for label in _ALL}, count=2),
        "no_ab_full_take": Fault("mk.take(ab_full, ", _removed("mk.take(ab_full, "),
                                 {label: "error" for label in _ALL}, count=2),
        "no_ab_full_target": Fault(
            ("                                                mk.give(ab_full, ks, at=(ks,), owns=ab_slot(ks),\n"
             "                                                        completion=\"target\",\n"
             "                                                        tx=NUM_CONSUMER"),
            ("                                                (lambda *_, **__: None)(ab_full, ks, at=(ks,), owns=ab_slot(ks),\n"
             "                                                        completion=\"target\",\n"
             "                                                        tx=NUM_CONSUMER"),
            {label: "error" for label in _ALL}),
        # ---- the accumulators ----
        "no_out_empty_take": Fault("mk.take(out_empty, ", _removed("mk.take(out_empty, "),
                                   {label: "error" for label in _MULTI}),
        "no_out_full_take": Fault("mk.take(out_full, ", _removed("mk.take(out_full, "),
                                  {label: "error" for label in _ALL}),
        "no_mma_after_fence": without_after_fence(_PROGRAM, "mk.take(out_empty, ",
                                                  {label: "warning" for label in _MULTI}),
        "no_output_after_fence": warned(Fault(
            ("                        out_state.advance()\n"
             "                        txl.ptx.tcgen05.fence__after_thread_sync()\n"),
            "                        out_state.advance()\n",
            {label: "error" for label in _ALL}), "W-tcgen"),
        "no_epilogue_wait_ld": Fault("                            txl.ptx.tcgen05.wait__ld.sync.aligned()\n", "",
                                     {label: "error" for label in _ALL}),
        # ---- the staging rows and the store ----
        "no_staging_sync": Fault(
            ("                            txl.cuda.warpgroup_sync(wg_id)\n"
             "                            txl.ptx.fence.proxy.async_.shared__cta()\n"),
            "                            txl.ptx.fence.proxy.async_.shared__cta()\n",
            {label: "error" for label in _ALL}),
        "no_store_proxy_fence": Fault(
            ("                            txl.cuda.warpgroup_sync(wg_id)\n"
             "                            txl.ptx.fence.proxy.async_.shared__cta()\n"),
            "                            txl.cuda.warpgroup_sync(wg_id)\n",
            {label: "error" for label in _ALL}),
        "no_chunk_wait_group": Fault(
            ("                                    with txl.then_():\n"
             "                                        txl.ptx.cp.async_.bulk.wait_group(0)\n"),
            "                                    with txl.then_():\n                                        pass\n",
            {label: "error" for label in _ALL}),
        "no_store_wait_group": Fault(
            ("                                txl.ptx.cp.async_.bulk.wait_group(0)\n"
             "                                mk.give(launcher, output_id, owns=output_box)\n"),
            "                                mk.give(launcher, output_id, owns=output_box)\n",
            {label: "error" for label in _ALL}),
    }
    defects = (
        Defect("no-op stages: CTA 1's producer contributes no ab_full arrival (parity wait two phases back)",
               kind="phase", ptx="9.7.15.16.19", control="no_cta1_noop_arrival"),
        Defect("setmaxnreg per task without a warpgroup barrier between two (producer warpgroup)",
               kind="usage", ptx="9.7.21.5", control="no_producer_warpgroup_sync"),
        Defect("no before_thread_sync before the epilogue's out_empty arrival", kind="tcgen05", ptx="9.7.18.6",
               control="no_out_empty_fence"),
    )

    def load_program(self, source, suffix):
        module = super().load_program(source, suffix)
        module._example_source = source
        return module

    def get_kernel(self, module, c):
        return _specialized(module, c)._make_device_kernel(backend_config=self.backend).func

    def checker_inputs(self, c):
        m = _specialized(self.original, c)
        rng = np.random.default_rng(c["rank"])
        A = _fp16(rng, (m.LOCAL_M, m.K))
        gathered = _fp16(rng, (m.M, m.K))
        gathered[c["rank"] * m.LOCAL_M:(c["rank"] + 1) * m.LOCAL_M] = A
        types_, idxs, tail = _queue(m, c["rank"])
        values = {
            "A": A,
            "B": _fp16(rng, (m.LOCAL_N, m.K)),
            "ag_out": gathered,
            # The host all-gather has set every peer's word (records/allgather_gemm/plan.md, Scope).
            "semaphore": np.ones(m.WORLD_SIZE, np.uint64),
            "out": np.zeros((m.M, m.LOCAL_N), np.float16),
            "profiler_buffer": np.zeros(m.PROFILER_BUFFER_SIZE, np.uint64),
            "gemm_task_types": types_,
            "gemm_task_idxs": idxs,
            "gemm_head": np.zeros(1, np.int32),
            "gemm_tail": tail,
        }
        return {key: aligned_copy(value) for key, value in values.items()}

    def checker_options(self, c):
        return {"num_sm": c["sms"],
                "execution_context": {"nvshmem_rank": c["rank"], "nvshmem_npes": c["world_size"]}}


EXAMPLE = AllgatherGemm()
