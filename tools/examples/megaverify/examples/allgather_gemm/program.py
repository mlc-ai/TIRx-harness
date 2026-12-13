# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Tensor-parallel AllGather + FP16 GEMM for SM100."""

import math
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import tvm_ffi

import tirx_kernels.tirx_lite as txl
import tvm_tirx
from tvm_tirx.ir.type import PrimType, PtrType

from tirx_harness import megaverify as mk

from tirx_kernels.gemm.utils._baselines import create_baseline_suite
from tirx_kernels.gemm.utils._baselines import ratios as baseline_ratios
from tirx_kernels.gemm.utils._model_shapes import (
    ALLGATHER_GEMM_MODEL_SHAPES,
    SUPPORTED_WORLD_SIZES,
    make_configs,
    shape_set,
)
from tirx_kernels.gemm.utils._runtime import (
    DistributedRuntime,
    barrier_on_compute_stream,
    prepare_distributed_bench,
    run_distributed,
    symmetric_empty,
    sync_communication_to_compute,
    sync_compute_to_communication,
    torch_view,
)
from tirx_kernels.gemm.utils._specialize import load_specialized_module

R, W = mk.permission.R, mk.permission.W


class TaskType(Enum):
    GEMM = 0
    AG = 1


class ProfileEventType(Enum):
    GEMM = 0
    AG = 1
    FETCH = 2


event_type_names = ["gemm", "ag", "fetch"]
ALLGATHER_HOST_ENTRYPOINT = "runtime.disco.transfer_to_peers_all_gather"
GEMM_DEVICE_ENTRYPOINT = "test_mma_ss_tma_2sm_persistent"

_SPECIALIZATION_M_ENV = "TIRX_INTERNAL_ALLGATHER_GEMM_M"
_SPECIALIZATION_N_ENV = "TIRX_INTERNAL_ALLGATHER_GEMM_N"
_SPECIALIZATION_K_ENV = "TIRX_INTERNAL_ALLGATHER_GEMM_K"
_SPECIALIZATION_WORLD_SIZE_ENV = "TIRX_INTERNAL_ALLGATHER_GEMM_WORLD_SIZE"

# Qwen3-32B TP4 remains the convenient default. Public CONFIGS cover all eight
# model shapes at TP1 and TP4.
M = int(os.environ.get(_SPECIALIZATION_M_ENV, "8192"))
N = int(os.environ.get(_SPECIALIZATION_N_ENV, "51200"))
K = int(os.environ.get(_SPECIALIZATION_K_ENV, "5120"))
WORLD_SIZE = int(os.environ.get(_SPECIALIZATION_WORLD_SIZE_ENV, "4"))
DTYPE = "float16"
_SUPPORTED_SHAPES = shape_set(ALLGATHER_GEMM_MODEL_SHAPES)

M_CLUSTER = 2
N_CLUSTER = 1
WG_NUMBER = 3
WARP_NUMBER = 4
NUM_CONSUMER = 2
NUM_THREADS = (32 * WARP_NUMBER) * WG_NUMBER
SM_NUMBER = 148

PIPELINE_DEPTH = 4

F16_BYTES = 2
F32_BYTES = 4
F128_BYTES = 16

d_type, a_type, b_type = DTYPE, DTYPE, DTYPE
LOCAL_M = M // WORLD_SIZE
LOCAL_N = N // WORLD_SIZE
BLK_M, BLK_N, BLK_K = 128, 128, 64
assert LOCAL_M * WORLD_SIZE == M, "M must be divisible by WORLD_SIZE"
assert LOCAL_M % BLK_M == 0, "LOCAL_M must be divisible by BLK_M"
assert LOCAL_N * WORLD_SIZE == N, "N must be divisible by WORLD_SIZE"
assert LOCAL_N % BLK_N == 0, "LOCAL_N must be divisible by BLK_N"

MMA_M, MMA_N, MMA_K = 256, 256, 16
EPI_TILE = 64
SWIZZLE = 3
SMEM_SIZE = (
    PIPELINE_DEPTH * NUM_CONSUMER * BLK_M * BLK_K * F16_BYTES
    + PIPELINE_DEPTH * BLK_N * BLK_K * F16_BYTES
    + NUM_CONSUMER * BLK_M * EPI_TILE * F16_BYTES
    + 1024
)
assert SMEM_SIZE <= 232448

TMEM_LD_SIZE = 64
N_COLS = 512
CTA_GROUP = 2
# TMA instruction spellings emitted by the former ``tma_auto`` calls.
_TMA_G2S_CG2 = (
    "cp.async.bulk.tensor.2d.shared::cluster.global"
    f".mbarrier::complete_tx::bytes.cta_group::{CTA_GROUP}"
)
_TMA_S2G = "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"
# tcgen05.mma spelling: kind::f16 from the (float32, DTYPE, DTYPE) dtypes.
_MMA_CHAIN = f"tcgen05.mma.cta_group::{CTA_GROUP}.kind::f16"
_MMA_ZERO_MASKS = [0] * (4 if CTA_GROUP == 1 else 8)
_TMEM_LD_64 = "tcgen05.ld.sync.aligned.32x32b.x64.b32"
_CVT_F32X2 = "cvt.rn.f16x2.f32"

PIPE_CYCLE = (K // BLK_K) // PIPELINE_DEPTH
PIPE_REMAIN_NUM = (K // BLK_K) % PIPELINE_DEPTH
assert PIPELINE_DEPTH == 4
# Port: with no-op stages CTA 1's producer also arrives on CTA 0's ab_full (records/allgather_gemm/plan.md, defect of the original).
CTA1_ARRIVES = PIPE_REMAIN_NUM > 0

assert M % (NUM_CONSUMER * BLK_M * CTA_GROUP) == 0
assert N % (BLK_N * CTA_GROUP) == 0
GEMM_M_CLUSTERS = M // (NUM_CONSUMER * BLK_M * CTA_GROUP)  # gemm tile m: 512
GEMM_N_CLUSTERS = LOCAL_N // (BLK_N * CTA_GROUP)  # gemm tile n: 256
LOCAL_GEMM_M_CLUSTERS = GEMM_M_CLUSTERS // WORLD_SIZE
GROUP_SIZE = LOCAL_GEMM_M_CLUSTERS
assert GROUP_SIZE == LOCAL_GEMM_M_CLUSTERS, (
    "AllGather queue grouping must match the rank-local GEMM M-cluster count"
)

# dyn scheduling
TASK_COUNT = GEMM_M_CLUSTERS * GEMM_N_CLUSTERS
CAPACITY = max(2048, 1 << (TASK_COUNT - 1).bit_length())
assert CAPACITY <= 8192, "AllGather+GEMM queue exceeds the supported capacity"
TASK_IDX_LEN = 2
ENABLE_WARP_BROADCAST = False
C2P_THREAD_COUNT = 12 * 2 if ENABLE_WARP_BROADCAST else NUM_THREADS * 2

# profiling
WARMUP_ITERS = 5
# WARMUP_ITERS = 0
TOTAL_ITERS = 30
# TOTAL_ITERS = 1

PROFILER_ON = False
NUM_GROUPS = 13
PROFILER_BUFFER_SIZE = int(1e7)
PROFILER_WRITE_STRIDE = SM_NUMBER * NUM_GROUPS
CUDA_EVENT_PROFILER = False
if CUDA_EVENT_PROFILER:
    PROFILER_ON = False
VALIDATE = True


@dataclass(frozen=True)
class AllGatherGemmConfig:
    M: int
    N: int
    K: int
    world_size: int
    dtype: str
    local_m: int
    local_n: int
    pipe_cycle: int
    pipe_remainder: int
    group_size: int
    gemm_m_clusters: int
    gemm_n_clusters: int
    local_gemm_m_clusters: int
    task_count: int
    capacity: int


def _mapa_u64_tx(ptr, rank):
    """`mapa.u64` into a declared register, returned as an ordinary value.

    PTX has no defining form, so mapa writes a register the caller declares;
    a one-element local buffer gives both a writable lvalue and an Expr.
    The scratch and the call both go through the full TIRx namespace.
    """
    mapped = txl.local_scalar("uint64")
    txl.ptx.mapa.u64(mapped, ptr, txl.uint32(rank))
    return mapped


def derive_config(
    M: int = M, N: int = N, K: int = K, world_size: int = WORLD_SIZE, dtype: str = DTYPE
) -> AllGatherGemmConfig:
    """Validate and derive one model-shape/world-size specialization."""

    if (M, N, K) not in _SUPPORTED_SHAPES:
        raise ValueError(f"AllGather+GEMM does not support shape M={M}, N={N}, K={K}")
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"AllGather+GEMM supports world_size in {SUPPORTED_WORLD_SIZES}; got {world_size}"
        )
    if dtype != DTYPE:
        raise ValueError(f"AllGather+GEMM supports only dtype={DTYPE!r}; got {dtype!r}")
    if M % world_size or N % world_size:
        raise ValueError("AllGather+GEMM M and N must be divisible by world_size")
    if K % BLK_K:
        raise ValueError(f"AllGather+GEMM K must be divisible by {BLK_K}")
    if M % (NUM_CONSUMER * BLK_M * CTA_GROUP) or N % (BLK_N * CTA_GROUP):
        raise ValueError("AllGather+GEMM M and N do not satisfy the 2-CTA tile geometry")
    local_m = M // world_size
    local_n = N // world_size
    if local_m % (NUM_CONSUMER * BLK_M * CTA_GROUP) or local_n % (BLK_N * CTA_GROUP):
        raise ValueError("AllGather+GEMM rank-local dimensions do not satisfy tile geometry")
    gemm_m_clusters = M // (NUM_CONSUMER * BLK_M * CTA_GROUP)
    gemm_n_clusters = local_n // (BLK_N * CTA_GROUP)
    local_gemm_m_clusters = gemm_m_clusters // world_size
    task_count = gemm_m_clusters * gemm_n_clusters
    capacity = max(2048, 1 << (task_count - 1).bit_length())
    if capacity > 8192:
        raise AssertionError(
            f"AllGather+GEMM requires queue capacity {capacity}, above the supported 8192"
        )
    return AllGatherGemmConfig(
        M=M,
        N=N,
        K=K,
        world_size=world_size,
        dtype=dtype,
        local_m=local_m,
        local_n=local_n,
        pipe_cycle=(K // BLK_K) // PIPELINE_DEPTH,
        pipe_remainder=(K // BLK_K) % PIPELINE_DEPTH,
        group_size=local_gemm_m_clusters,
        gemm_m_clusters=gemm_m_clusters,
        gemm_n_clusters=gemm_n_clusters,
        local_gemm_m_clusters=local_gemm_m_clusters,
        task_count=task_count,
        capacity=capacity,
    )


def _arrive_remote_u64(barrier_ptr, remote_cta):
    """Preserve the source's mapa.u64 + implicit-count remote arrive sequence."""
    mapped = txl.local_scalar("uint64")
    txl.ptx.mapa.shared__cluster.u64(mapped, barrier_ptr, txl.uint32(remote_cta))
    txl.ptx.mbarrier.arrive.b64(mapped, txl.uint32(1), pred=txl.bool(True))


def int_var(name: str, scope="local", dtype="int32", align=4):
    buf = txl.alloc_tensor([1], dtype, scope=scope, align=align)
    return buf


class Semaphore:
    def __init__(self, cnt, buffer):
        self.cnt = cnt
        self.sem = buffer
        self.state = txl.alloc_tensor([1], "uint64", scope="local", align=8)

    def semaphore_wait(self, *coord):
        # The semaphore is a declared synchronization word. One `ld` and then
        # the wait is the same instruction sequence the hand-written loop
        # spelled: load, test, and sleep only before a retry.
        txl.cuda.wait_until(
            self.state[0],
            self.sem.ptr_to(list(coord)),
            lambda value: value == self.cnt,
            scope="gpu",
            ptx_type="b64",
            backoff_ns=40,
        )


class MPMCQueue:
    def __init__(
        self,
        capacity: int,
        task_types: tvm_tirx.ir.Var,
        task_idxs: tvm_tirx.ir.Var,
        head: tvm_tirx.ir.Var,
        num_tot_tasks: int,
    ):
        if capacity & (capacity - 1):
            raise ValueError("capacity must be a power-of-two")
        self.mask = capacity - 1
        self.task_types = task_types
        self.task_idxs = task_idxs
        self.head = head
        self.head_r = int_var("head_r")
        self.masked_pos = int_var("masked_pos")
        self.num_tot_tasks = num_tot_tasks


class GEMMMPMCQueue(MPMCQueue):
    def dequeue(
        self,
        fetched_task_type: tvm_tirx.ir.Var,
        fetched_task_idx0: tvm_tirx.ir.Var,
        fetched_task_idx1: tvm_tirx.ir.Var,
        sem: Semaphore,
        rank,
    ):
        txl.ptx.atom.global_.add.s32(self.head_r[0], self.head.ptr_to([0]), txl.int32(1))
        with txl.if_(self.head_r[0] < self.num_tot_tasks):
            with txl.then_():
                # TODO: modify the wait logic to make it faster
                remote_rank = (
                    rank + (self.head_r[0] // (LOCAL_GEMM_M_CLUSTERS * GEMM_N_CLUSTERS))
                ) % WORLD_SIZE
                with txl.if_(remote_rank != rank):
                    with txl.then_():
                        sem.semaphore_wait(remote_rank)

                txl.assign(self.masked_pos[0], self.head_r[0] & self.mask)
                txl.ptx.ld.global_.acquire.gpu.b32(
                    fetched_task_type[0], self.task_types.ptr_to([self.masked_pos[0]])
                )
                with txl.while_(fetched_task_type[0] < 0):
                    txl.cuda.nano_sleep(40)
                    txl.ptx.ld.global_.acquire.gpu.b32(
                        fetched_task_type[0], self.task_types.ptr_to([self.masked_pos[0]])
                    )
                txl.ptx.st.global_.s32(self.task_types.ptr_to([self.masked_pos[0]]), txl.int32(-1))
                txl.ptx.ld.global_.s32(
                    fetched_task_idx0[0], self.task_idxs.ptr_to([self.masked_pos[0], 0])
                )
                txl.ptx.ld.global_.s32(
                    fetched_task_idx1[0], self.task_idxs.ptr_to([self.masked_pos[0], 1])
                )
            with txl.else_():
                txl.assign(fetched_task_type[0], -1)


class SingleDynamicTileScheduler:
    def __init__(
        self,
        queue: MPMCQueue,
        packed_value: tvm_tirx.ir.Var,
        sch_pipe,
        producer_state,
        consumer_state,
        sem: Semaphore,
    ):
        self.queue = queue
        self.sch_pipe = sch_pipe
        self.producer_state = producer_state
        self.consumer_state = consumer_state
        self.fetched_task_type = int_var("fetched_task_type")
        self.fetched_task_idx0 = int_var("fetched_task_idx0")
        self.fetched_task_idx1 = int_var("fetched_task_idx1")
        self.sem = sem
        self.rs_rem = int_var("rs_rem")
        self.packed_value = packed_value

    # fmt: off
    def publish(
        self,
        cbx,
        rank,
        lane_id,
    ):
        with txl.if_(lane_id == 0):
            with txl.then_():
                with txl.if_(cbx == 0):
                    with txl.then_():
                        self.sch_pipe.empty.wait(
                            self.producer_state.stage, self.producer_state.phase
                        )
                        self.queue.dequeue(
                            self.fetched_task_type,
                            self.fetched_task_idx0,
                            self.fetched_task_idx1,
                            self.sem,
                            rank,
                        )
                        txl.ptx.st.shared__cluster.v4.b32(
                            self.packed_value.ptr_to([0]),
                            self.rs_rem[0],
                            self.fetched_task_type[0],
                            self.fetched_task_idx0[0],
                            self.fetched_task_idx1[0],
                        )
                        _arrive_remote_u64(
                            self.sch_pipe.full.ptr_to([self.producer_state.stage]), 0
                        )
                        _arrive_remote_u64(
                            self.sch_pipe.full.ptr_to([self.producer_state.stage]), 1
                        )
                        self.producer_state.advance()

    def _fetch(self):
        self.sch_pipe.full.wait(
            self.consumer_state.stage, self.consumer_state.phase
        )
        txl.ptx.ld.shared__cluster.v4.b32(
            self.rs_rem[0],
            self.fetched_task_type[0],
            self.fetched_task_idx0[0],
            self.fetched_task_idx1[0],
            self.packed_value.ptr_to([0]),
        )
        _arrive_remote_u64(
            self.sch_pipe.empty.ptr_to([self.consumer_state.stage]), 0
        )
        self.consumer_state.advance()

    def receive(self, lane_id):
        if ENABLE_WARP_BROADCAST:
            with txl.if_(lane_id == 0):
                with txl.then_():
                    self._fetch()
            txl.ptx.shfl_sync.idx.b32(
                self.rs_rem[0],
                self.rs_rem[0],
                txl.uint32(0),
                txl.uint32(31),
                txl.uint32(0xFFFFFFFF),
            )
            txl.ptx.shfl_sync.idx.b32(
                self.fetched_task_type[0],
                self.fetched_task_type[0],
                txl.uint32(0),
                txl.uint32(31),
                txl.uint32(0xFFFFFFFF),
            )
            txl.ptx.shfl_sync.idx.b32(
                self.fetched_task_idx0[0],
                self.fetched_task_idx0[0],
                txl.uint32(0),
                txl.uint32(31),
                txl.uint32(0xFFFFFFFF),
            )
            txl.ptx.shfl_sync.idx.b32(
                self.fetched_task_idx1[0],
                self.fetched_task_idx1[0],
                txl.uint32(0),
                txl.uint32(31),
                txl.uint32(0xFFFFFFFF),
            )
        else:
            self._fetch()

    def init(self):
        txl.assign(self.rs_rem[0], -1)

    def valid(self):
        return (self.fetched_task_type[0] >= 0) | (self.rs_rem[0] >= 0)
    # fmt: on


def skip():
    pass


def _prepare_host(params):
    """Encode the six TensorMaps promised by the public PrimFunc ABI."""

    A_tensor_map = txl.stack_alloca("tensormap", 1)
    A_tensor_map_1 = txl.stack_alloca("tensormap", 1)
    ag_out_tensor_map = txl.stack_alloca("tensormap", 1)
    ag_out_tensor_map_1 = txl.stack_alloca("tensormap", 1)
    B_tensor_map = txl.stack_alloca("tensormap", 1)
    out_tensor_map = txl.stack_alloca("tensormap", 1)

    def encode(descriptor, data, dtype, dim0, dim1, stride, box0, box1):
        txl.call_packed(
            "runtime.cuTensorMapEncodeTiled",
            descriptor,
            dtype,
            2,
            data,
            dim0,
            dim1,
            stride,
            box0,
            box1,
            1,
            1,
            0,
            SWIZZLE,
            2,
            0,
        )

    A = params["A"]
    B = params["B"]
    ag_out = params["ag_out"]
    out = params["out"]
    encode(A_tensor_map, A.data, a_type, K, LOCAL_M, K * F16_BYTES, BLK_K, BLK_M)
    encode(A_tensor_map_1, A.data, a_type, K, LOCAL_M, K * F16_BYTES, BLK_K, BLK_M)
    encode(ag_out_tensor_map, ag_out.data, a_type, K, M, K * F16_BYTES, BLK_K, BLK_M)
    encode(ag_out_tensor_map_1, ag_out.data, a_type, K, M, K * F16_BYTES, BLK_K, BLK_M)
    encode(B_tensor_map, B.data, b_type, K, LOCAL_N, K * F16_BYTES, BLK_K, BLK_N)
    encode(out_tensor_map, out.data, d_type, LOCAL_N, M, LOCAL_N * F16_BYTES, EPI_TILE, BLK_M)
    return (
        A_tensor_map,
        A_tensor_map_1,
        ag_out_tensor_map,
        ag_out_tensor_map_1,
        B_tensor_map,
        out_tensor_map,
    )


def _make_device_kernel(*, backend_config=None):
    def test_mma_ss_tma_2sm_persistent(
        A: txl.Tensor((LOCAL_M, K), "float16"),
        B: txl.Tensor((LOCAL_N, K), "float16"),
        ag_out: txl.Tensor((M, K), "float16"),
        semaphore: txl.Tensor((WORLD_SIZE,), "uint64"),
        out: txl.Tensor((M, LOCAL_N), "float16"),
        profiler_buffer: txl.Tensor((PROFILER_BUFFER_SIZE,), "uint64"),
        gemm_task_types: txl.Tensor((CAPACITY,), "int32"),
        gemm_task_idxs: txl.Tensor((CAPACITY, 2), "int32"),
        gemm_head: txl.Tensor((1,), "int32"),
        gemm_tail: txl.Tensor((1,), "int32"),
    ):
        host = _prepare_host(
            {
                "A": A,
                "B": B,
                "ag_out": ag_out,
                "semaphore": semaphore,
                "out": out,
                "profiler_buffer": profiler_buffer,
                "gemm_task_types": gemm_task_types,
                "gemm_task_idxs": gemm_task_idxs,
                "gemm_head": gemm_head,
                "gemm_tail": gemm_tail,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                block=12 * 32, grid=SM_NUMBER, cluster=[M_CLUSTER, N_CLUSTER]
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        (
            A_tensor_map,
            A_tensor_map_1,
            ag_out_tensor_map,
            ag_out_tensor_map_1,
            B_tensor_map,
            out_tensor_map,
        ) = host
        semaphore = semaphore.view(WORLD_SIZE)
        gemm_task_types = gemm_task_types.view(CAPACITY)
        gemm_task_idxs = gemm_task_idxs.view(CAPACITY, 2)
        gemm_head = gemm_head.view(1)
        cbx_expr, cby_expr = (txl.cuda.cluster_cta_id("x"), txl.cuda.cluster_cta_id("y"))
        cbx = cbx_expr
        cby = cby_expr
        bx = txl.cta_id()
        warp_id_in_cta = txl.warp_id()
        wg_id = warp_id_in_cta // WARP_NUMBER
        warp_id = warp_id_in_cta % WARP_NUMBER
        tid = txl.thread_id()
        lane_id = tid % 32
        # The original parser materialises this assignment.  A plain traced
        # Python name would re-emit nvshmem_my_pe at every use site.
        rank = txl.alloc_local((1,), "int32")
        txl.assign(rank[0], txl.nvshmem.my_pe())
        # Shared-memory ownership. Padding preserves the source's externally
        # visible cluster addresses while each live region has one typed owner.
        smem = txl.smem_pool()
        tmem_addr = smem.alloc((1,), "uint32", align=4)
        smem.alloc((32 - smem.bytes,), "uint8")
        ab_pipe = txl.Pipeline(
            smem,
            PIPELINE_DEPTH,
            full="tma",
            empty="tcgen05",
            init_full=1,
            init_empty=NUM_CONSUMER,
            empty_phase_offset=1,
            leader=False,
        )
        out_pipe = txl.Pipeline(
            smem,
            NUM_CONSUMER,
            full="tcgen05",
            empty="mbar",
            init_full=1,
            init_empty=128 * NUM_CONSUMER,
            empty_phase_offset=1,
            leader=False,
        )
        if smem.bytes != 128:
            raise AssertionError(f"unexpected main-pipeline header size: {smem.bytes}")
        smem.alloc((512 - smem.bytes,), "uint8")
        packed_buf = smem.alloc((1,), "uint64", align=8)
        smem.alloc((544 - smem.bytes,), "uint8")
        sch_pipe = txl.Pipeline(
            smem,
            1,
            full="mbar",
            empty="mbar",
            init_full=1,
            init_empty=C2P_THREAD_COUNT,
            empty_phase_offset=1,
            leader=False,
        )
        if smem.bytes != 560:
            raise AssertionError(f"unexpected scheduler header size: {smem.bytes}")
        smem.alloc((1024 - smem.bytes,), "uint8")
        A_smem = smem.alloc((PIPELINE_DEPTH, NUM_CONSUMER * BLK_M, BLK_K), a_type, swizzle=SWIZZLE)
        B_smem = smem.alloc((PIPELINE_DEPTH, BLK_N, BLK_K), b_type, swizzle=SWIZZLE)
        D_smem = smem.alloc((NUM_CONSUMER * BLK_M, EPI_TILE), d_type, swizzle=SWIZZLE)
        if smem.bytes != SMEM_SIZE:
            raise AssertionError(f"unexpected shared-memory size: {smem.bytes} != {SMEM_SIZE}")
        smem.commit(SMEM_SIZE)

        # Local state.
        descA = txl.alloc_local((1,), "uint64")
        descB = txl.alloc_local((1,), "uint64")
        descI = txl.alloc_local((1,), "uint32")
        tmem_addr_local = txl.alloc_local((1,), "uint32")

        # ag + gemm
        sem = Semaphore(cnt=1, buffer=semaphore)
        gemm_queue = GEMMMPMCQueue(
            CAPACITY, gemm_task_types, gemm_task_idxs, gemm_head, GEMM_M_CLUSTERS * GEMM_N_CLUSTERS
        )
        # rank: 0 -- _mapa_u64_tx already materializes the mapa into a local
        # scalar, so the reinterpret over it is a pure type re-tag.
        packed_ptr = txl.reinterpret(
            _mapa_u64_tx(packed_buf.ptr_to([0]), 0), ty=PtrType(PrimType("uint64"))
        )
        packed_value = txl.decl_tensor([1], "uint64", data=packed_ptr, scope="shared")
        # Initialize in source order after the packed-value mapa.
        ab_pipe.full.leader = tid == 0
        ab_pipe.empty.leader = tid == 0
        out_pipe.full.leader = tid == 0
        out_pipe.empty.leader = tid == 0
        ab_pipe.full.init(2 if CTA1_ARRIVES else 1)
        ab_pipe.empty.init(NUM_CONSUMER)
        out_pipe.full.init(1)
        out_pipe.empty.init(128 * NUM_CONSUMER)
        ptr = txl.reinterpret(
            _mapa_u64_tx(ab_pipe.full.ptr_to([0]), 0), ty=PtrType(PrimType("uint64"))
        )
        tma_finished = txl.decl_tensor([PIPELINE_DEPTH], "uint64", data=ptr, scope="shared")
        ab_state = txl.PipelineState(1, phase=0)
        out_state = txl.PipelineState(1, phase=0)
        sch_producer_state = txl.PipelineState(1, phase=0)
        sch_consumer_state = txl.PipelineState(1, phase=0)
        sch_pipe.full.leader = tid == 0
        sch_pipe.empty.leader = (tid == 0) & (cbx == 0)
        sch_pipe.full.init(1)
        sch_pipe.empty.init(C2P_THREAD_COUNT)
        txl.ptx.fence.proxy.async_.shared__cta()
        tile_scheduler = SingleDynamicTileScheduler(
            gemm_queue, packed_value, sch_pipe, sch_producer_state, sch_consumer_state, sem
        )
        # Launch ids: a task's sources [0, 2 TASK_COUNT), output boxes [2, 6) TASK_COUNT, then staging rows and the
        # padded stages' slots.
        launcher = mk.link()
        # Both CTAs' copies complete on CTA 0's ab_full; with no-op stages CTA 1 also arrives there (records/allgather_gemm/plan.md).
        if CTA1_ARRIVES:
            ab_full = mk.link(mk.contracts.Mbarrier, ab_pipe.full, remote=0, scope="cluster")
        else:
            ab_full = mk.link(mk.contracts.Mbarrier, ab_pipe.full, domain="cluster")
        ab_empty = mk.link(mk.contracts.Mbarrier, ab_pipe.empty, cta_group=CTA_GROUP, cta_mask=3)
        out_full = mk.link(mk.contracts.Mbarrier, out_pipe.full, cta_group=CTA_GROUP, cta_mask=3)
        out_empty = mk.link(mk.contracts.Mbarrier, out_pipe.empty, remote=0)

        def ab_slot(stage, ctas=None, held=False):
            """A CTA's slot; ``held``: none of it (the load task already holds the slot, see below)."""
            a_rows = txl.Select(held, 0, NUM_CONSUMER * BLK_M) if held is not False else NUM_CONSUMER * BLK_M
            b_rows = txl.Select(held, 0, BLK_N) if held is not False else BLK_N
            return (W(A_smem.buf[stage, 0:a_rows, :], ctas=ctas), W(B_smem.buf[stage, 0:b_rows, :], ctas=ctas))

        def tail_stage(stage):
            return PIPE_REMAIN_NUM > 0 and stage >= PIPE_REMAIN_NUM

        def ab_panel(stage, own):
            """An MMA warp's A panel and the stage's B, in both CTAs."""
            return (own(A_smem.buf[stage, warp_id * BLK_M:warp_id * BLK_M + BLK_M, :], ctas=(0, 2)),
                    own(B_smem.buf[stage], ctas=(0, 2)))

        def accumulator(slot, own=W, ctas=None):
            return own((tmem_addr, slot * MMA_N, slot * MMA_N + MMA_N), ctas=ctas)

        # A no-op stage's handoffs carry nothing: its slot stays with the load task, which takes the slots of the
        # padded stages from the launch once and keeps them across the no-op stages (records/allgather_gemm/plan.md).
        for stage in range(PIPELINE_DEPTH):
            mk.give(ab_empty, stage, at=(stage, 0), owns=() if tail_stage(stage) else ab_slot(stage, ctas=(0, 2)),
                    completion="init")
        for slot in range(NUM_CONSUMER):
            mk.give(out_empty, slot, at=(slot, 0), owns=accumulator(slot, ctas=(0, 2)), completion="init")
        txl.cuda.tcgen05.encode_instr_descriptor(
            txl.address_of(descI[0]),
            d_dtype="float32",
            a_dtype=a_type,
            b_dtype=b_type,
            M=MMA_M,
            N=MMA_N,
            K=MMA_K,
            trans_a=False,
            trans_b=False,
            n_cta_groups=CTA_GROUP,
        )

        # The frozen kernel dispatches independent role predicates inside every
        # scheduled task. Keep that non-chained shape and exact register-switch
        # timing while K owns both allocation metadata and functional roles.
        sp = txl.specialize(chain_dispatch=False)
        mma_role = sp.role("mma", warps=[8, 9], regs=None, when=cbx == 0)
        sp.role("idle", warps=[10], regs=None)
        tma_scheduler_role = sp.role("tma_scheduler", warps=[11], regs=None)
        consumer = sp.role("consumer", warps=[0, 1, 2, 3, 4, 5, 6, 7], regs=None)
        producer_regs = sp.register_scope("producer_regs", warps=range(8, 12), regs=56)
        consumer_regs = sp.register_scope("consumer_regs", warps=range(8), regs=224)

        def fetch_next():
            with tma_scheduler_role:
                tile_scheduler.publish(cbx, rank[0], lane_id)
            tile_scheduler.receive(lane_id)

        # alloc TMEM
        with txl.if_((wg_id == 0) & (warp_id == 0)):
            with txl.then_():
                txl.ptx[f"tcgen05.alloc.cta_group::{CTA_GROUP}.sync.aligned.shared::cta.b32"](
                    tmem_addr.ptr_to([0]), txl.uint32(N_COLS)
                )

        # Port: the barriers' initialization fenced before the cluster barrier publishes it (records/allgather_gemm/plan.md).
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.barrier.cluster.arrive()
        txl.ptx.barrier.cluster.wait()
        txl.cuda.cta_sync()
        txl.ptx.fence.proxy.async_.shared__cta()
        tile_scheduler.init()
        fetch_next()

        txl.ptx.ld.shared.u32(tmem_addr_local[0], tmem_addr.ptr_to([0]))
        txl.cuda.trap_when_assert_failed(tmem_addr_local[0] == 0)

        def partitioned_loop(pipe_state, main_loop, epilogue1, epilogue2):
            with txl.serial(PIPE_CYCLE) as ko:
                with txl.unroll(PIPELINE_DEPTH) as ks:
                    main_loop(False, ks, ko * PIPELINE_DEPTH + ks)
                pipe_state.advance()
            if PIPE_REMAIN_NUM > 0:
                # last remained loop
                with txl.unroll(PIPE_REMAIN_NUM) as ks:
                    main_loop(True, ks, PIPE_CYCLE * PIPELINE_DEPTH + ks)
                epilogue1()
                # for unaligned cases
                with txl.unroll(PIPE_REMAIN_NUM, PIPELINE_DEPTH) as ks:
                    epilogue2(ks)
                pipe_state.advance()
            else:
                epilogue1()

        with txl.if_(warp_id_in_cta < NUM_CONSUMER * WARP_NUMBER), txl.then_():
            with mk.task("output", (bx, wg_id)):
                mk.take(launcher, 6 * TASK_COUNT + bx * NUM_CONSUMER + wg_id,
                        owns=W(D_smem.buf[wg_id * BLK_M:wg_id * BLK_M + BLK_M, :]))
        if PIPE_REMAIN_NUM > 0:
            with txl.if_((warp_id_in_cta == NUM_CONSUMER * WARP_NUMBER + 3) & (lane_id == 0)), txl.then_():
                with mk.task("load", (bx,)):
                    mk.take(launcher, 6 * TASK_COUNT + NUM_CONSUMER * SM_NUMBER + bx,
                            owns=sum((ab_slot(stage) for stage in range(PIPE_REMAIN_NUM, PIPELINE_DEPTH)), ()))
        with txl.while_(tile_scheduler.valid()):
            with txl.if_(tile_scheduler.fetched_task_type[0] == TaskType.GEMM.value):
                with txl.then_():
                    m_idx = tile_scheduler.fetched_task_idx0[0]
                    n_idx = tile_scheduler.fetched_task_idx1[0]

                    def emit_producer_roles():
                        def tma_body():
                            # GMEM -> SMEM  (tma)
                            with txl.if_(txl.cuda.elect_sync()):
                                with txl.then_():
                                    # Materialized, not plain: this is bound out
                                    # here but read inside `tma_load`, which the
                                    # pipeline emits once per unrolled stage. A
                                    # plain name would re-emit the expression --
                                    # re-loading n_idx -- in every iteration.
                                    n_start = txl.local_scalar(
                                        "int32", init=(n_idx * CTA_GROUP + cbx) * BLK_N
                                    )
                                    local = txl.And(
                                        rank[0] * LOCAL_GEMM_M_CLUSTERS <= m_idx,
                                        m_idx < (rank[0] + 1) * LOCAL_GEMM_M_CLUSTERS,
                                    )

                                    def sources(a_tensor, m_block):
                                        """The task's rows of A (or the gathered A) and B: the copies read them
                                        after the issue, so the task keeps them."""
                                        m0 = (m_block * NUM_CONSUMER * CTA_GROUP + cbx) * BLK_M
                                        m1 = (m_block * NUM_CONSUMER * CTA_GROUP + CTA_GROUP + cbx) * BLK_M
                                        return (R(a_tensor[m0:m0 + BLK_M, :]), R(a_tensor[m1:m1 + BLK_M, :]),
                                                R(B[(n_idx * CTA_GROUP + cbx) * BLK_N:
                                                    (n_idx * CTA_GROUP + cbx) * BLK_N + BLK_N, :]))

                                    def tma_load(is_remain, ks, tile_idx):
                                        stage_k = tile_idx * BLK_K
                                        # A padded stage's slot of the first cycle is held already (records/allgather_gemm/plan.md).
                                        held = ((ks >= PIPE_REMAIN_NUM) & (tile_idx < PIPELINE_DEPTH)
                                                if PIPE_REMAIN_NUM > 0 and not is_remain else False)
                                        mk.take(ab_empty, ks, at=(ks, ab_state.phase), owns=ab_slot(ks, held=held))
                                        with txl.if_(
                                            txl.And(
                                                rank[0] * LOCAL_GEMM_M_CLUSTERS <= m_idx,
                                                m_idx < (rank[0] + 1) * LOCAL_GEMM_M_CLUSTERS,
                                            )
                                        ):
                                            with txl.then_():
                                                m_start0 = (
                                                    (m_idx % LOCAL_GEMM_M_CLUSTERS)
                                                    * NUM_CONSUMER
                                                    * CTA_GROUP
                                                    + cbx
                                                ) * BLK_M
                                                m_start1 = (
                                                    (m_idx % LOCAL_GEMM_M_CLUSTERS)
                                                    * NUM_CONSUMER
                                                    * CTA_GROUP
                                                    + CTA_GROUP
                                                    + cbx
                                                ) * BLK_M
                                                txl.ptx[_TMA_G2S_CG2](
                                                    A_smem[ks].ptr_to(0, 0),
                                                    txl.address_of(A_tensor_map),
                                                    txl.cast(stage_k, "int32"),
                                                    txl.cast(m_start0, "int32"),
                                                    txl.cuda.cvta_generic_to_shared(
                                                        tma_finished.ptr_to([ks])
                                                    ),
                                                )
                                                txl.ptx[_TMA_G2S_CG2](
                                                    A_smem[ks].ptr_to(BLK_M, 0),
                                                    txl.address_of(A_tensor_map_1),
                                                    txl.cast(stage_k, "int32"),
                                                    txl.cast(m_start1, "int32"),
                                                    txl.cuda.cvta_generic_to_shared(
                                                        tma_finished.ptr_to([ks])
                                                    ),
                                                )
                                            with txl.else_():
                                                m_start0 = (
                                                    m_idx * NUM_CONSUMER * CTA_GROUP + cbx
                                                ) * BLK_M
                                                m_start1 = (
                                                    m_idx * NUM_CONSUMER * CTA_GROUP
                                                    + CTA_GROUP
                                                    + cbx
                                                ) * BLK_M
                                                txl.ptx[_TMA_G2S_CG2](
                                                    A_smem[ks].ptr_to(0, 0),
                                                    txl.address_of(ag_out_tensor_map),
                                                    txl.cast(stage_k, "int32"),
                                                    txl.cast(m_start0, "int32"),
                                                    txl.cuda.cvta_generic_to_shared(
                                                        tma_finished.ptr_to([ks])
                                                    ),
                                                )
                                                txl.ptx[_TMA_G2S_CG2](
                                                    A_smem[ks].ptr_to(BLK_M, 0),
                                                    txl.address_of(ag_out_tensor_map_1),
                                                    txl.cast(stage_k, "int32"),
                                                    txl.cast(m_start1, "int32"),
                                                    txl.cuda.cvta_generic_to_shared(
                                                        tma_finished.ptr_to([ks])
                                                    ),
                                                )
                                        txl.ptx[_TMA_G2S_CG2](
                                            B_smem[ks].ptr_to(0, 0),
                                            txl.address_of(B_tensor_map),
                                            txl.cast(stage_k, "int32"),
                                            txl.cast(n_start, "int32"),
                                            txl.cuda.cvta_generic_to_shared(
                                                tma_finished.ptr_to([ks])
                                            ),
                                        )
                                        with txl.if_(cbx == 0):
                                            with txl.then_():
                                                mk.give(ab_full, ks, at=(ks,), owns=ab_slot(ks),
                                                        completion="target",
                                                        tx=NUM_CONSUMER
                                                        * BLK_K
                                                        * (BLK_M * NUM_CONSUMER + BLK_N)
                                                        * F16_BYTES,
                                                        )
                                            with txl.else_():
                                                # Port: CTA 1's arrival of 0 bytes (records/allgather_gemm/plan.md).
                                                mk.give(ab_full, ks, at=(ks,), owns=ab_slot(ks),
                                                        completion="target", tx=0 if CTA1_ARRIVES else None)

                                    def tma_load_epilogue(ks):
                                        # The slot comes back from the last cycle's MMA and stays here.
                                        mk.take(ab_empty, ks, at=(ks, ab_state.phase),
                                                owns=ab_slot(ks) if PIPE_CYCLE > 0 else ())
                                        with txl.if_(cbx == 0):
                                            with txl.then_():
                                                mk.give(ab_full, ks, at=(ks,), owns=(), completion="thread")
                                        if CTA1_ARRIVES:
                                            # Port: CTA 1's arrival after its wait (records/allgather_gemm/plan.md).
                                            with txl.if_(cbx != 0):
                                                with txl.then_():
                                                    mk.give(ab_full, ks, at=(ks,), owns=(), completion="thread")

                                    with mk.task("load", (bx,)):
                                        with txl.if_(local):
                                            with txl.then_():
                                                mk.take(launcher, (m_idx * GEMM_N_CLUSTERS + n_idx) * 2 + cbx,
                                                        owns=sources(A, m_idx % LOCAL_GEMM_M_CLUSTERS))
                                            with txl.else_():
                                                mk.take(launcher, (m_idx * GEMM_N_CLUSTERS + n_idx) * 2 + cbx,
                                                        owns=sources(ag_out, m_idx))
                                        partitioned_loop(ab_state, tma_load, skip, tma_load_epilogue)

                        def mma_body():
                            with txl.if_(txl.cuda.elect_sync()):
                                with txl.then_():
                                  with mk.task("mma", (m_idx, n_idx, warp_id)):
                                    mk.take(out_empty, warp_id, at=(warp_id, out_state.phase),
                                            owns=accumulator(warp_id, ctas=(0, 2)))
                                    txl.ptx.tcgen05.fence__after_thread_sync()

                                    def mma(is_remain, ks, tile_idx):
                                        # wait tma
                                        mk.take(ab_full, ks, at=(ks, ab_state.phase), owns=ab_panel(ks, R))
                                        with txl.unroll(BLK_K // MMA_K) as ki:
                                            txl.cuda.tcgen05.encode_matrix_descriptor(
                                                txl.address_of(descA[0]),
                                                A_smem[ks].ptr_to(warp_id * BLK_M, ki * MMA_K),
                                                ldo=1,
                                                sdo=8 * BLK_K * F16_BYTES // F128_BYTES,
                                                swizzle=SWIZZLE,
                                            )
                                            txl.cuda.tcgen05.encode_matrix_descriptor(
                                                txl.address_of(descB[0]),
                                                B_smem[ks].ptr_to(0, ki * MMA_K),
                                                ldo=1,
                                                sdo=8 * BLK_K * F16_BYTES // F128_BYTES,
                                                swizzle=SWIZZLE,
                                            )

                                            with txl.if_(
                                                txl.And(
                                                    txl.And(tile_idx == 0, ki == 0),
                                                    txl.Or(
                                                        txl.Not(is_remain),
                                                        txl.And(is_remain, PIPE_CYCLE == 0),
                                                    ),
                                                )
                                            ):
                                                with txl.then_():
                                                    txl.ptx[_MMA_CHAIN](
                                                        txl.cast(warp_id * MMA_N, "uint32"),
                                                        descA[0],
                                                        descB[0],
                                                        descI[0],
                                                        *_MMA_ZERO_MASKS,
                                                        False,
                                                    )
                                                with txl.else_():
                                                    txl.ptx[_MMA_CHAIN](
                                                        txl.cast(warp_id * MMA_N, "uint32"),
                                                        descA[0],
                                                        descB[0],
                                                        descI[0],
                                                        *_MMA_ZERO_MASKS,
                                                        True,
                                                    )
                                        mk.give(ab_empty, ks, at=(ks,), owns=ab_panel(ks, W),
                                                completion="tcgen05")

                                    def mma_epilogue1():
                                        mk.give(out_full, warp_id, at=(warp_id,),
                                                owns=accumulator(warp_id, ctas=(0, 2)), completion="tcgen05")

                                    def mma_epilogue2(ks):
                                        mk.take(ab_full, ks, at=(ks, ab_state.phase), owns=())
                                        mk.give(ab_empty, ks, at=(ks,), owns=(), completion="tcgen05")

                                    partitioned_loop(ab_state, mma, mma_epilogue1, mma_epilogue2)
                                    out_state.advance()

                        with tma_scheduler_role:
                            tma_body()
                        with mma_role:
                            mma_body()

                    # setmaxnreg is warpgroup-collective, and the original keeps
                    # the functional warp dispatch inside that same reconvergence
                    # scope. K owns the transition without changing its predicate.
                    with txl.if_(
                        (NUM_CONSUMER * WARP_NUMBER <= warp_id_in_cta)
                        & (warp_id_in_cta < (NUM_CONSUMER + 1) * WARP_NUMBER)
                    ):
                        with txl.then_():
                            # Port: the warpgroup synchronizes between two setmaxnreg (records/allgather_gemm/plan.md).
                            txl.cuda.warpgroup_sync(2)
                            producer_regs.emit()
                            emit_producer_roles()

                    with consumer:
                      with mk.task("output", (bx, wg_id)):
                        consumer_regs.emit()
                        reg = txl.alloc_tensor((TMEM_LD_SIZE,), "float32", scope="local")
                        reg_fp16 = txl.alloc_tensor(
                            (TMEM_LD_SIZE // 2,), "uint32", scope="local", align=16
                        )

                        mk.take(out_full, wg_id, at=(wg_id, out_state.phase), owns=accumulator(wg_id, R))
                        out_state.advance()
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        output_box = W(out[(m_idx * NUM_CONSUMER * CTA_GROUP + wg_id * CTA_GROUP + cbx) * BLK_M:
                                           (m_idx * NUM_CONSUMER * CTA_GROUP + wg_id * CTA_GROUP + cbx) * BLK_M
                                           + BLK_M,
                                           n_idx * BLK_N * CTA_GROUP:(n_idx + 1) * BLK_N * CTA_GROUP])
                        output_id = (2 * TASK_COUNT
                                     + (m_idx * NUM_CONSUMER * CTA_GROUP + wg_id * CTA_GROUP + cbx) * GEMM_N_CLUSTERS
                                     + n_idx)
                        with txl.if_((lane_id == 0) & (warp_id == 0)):
                            with txl.then_():
                                mk.take(launcher, output_id, owns=output_box)
                        # TMEM -> RF (ld)
                        for i in range(MMA_N // TMEM_LD_SIZE):  # load (MMA_M // 2, MMA_N)
                            col_st = wg_id * MMA_N + i * TMEM_LD_SIZE
                            txl.ptx[_TMEM_LD_64](
                                *[reg[j] for j in range(TMEM_LD_SIZE)], txl.cast(col_st, "uint32")
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()

                            # Once the final asynchronous load has completed, no
                            # later instruction consumes TMEM: conversion and
                            # output staging read only the register payload.  Let
                            # the producer reuse TMEM while that tail executes.
                            if i == MMA_N // TMEM_LD_SIZE - 1:
                                # Port: the lane's TMEM loads before its arrival (records/allgather_gemm/plan.md).
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(out_empty, wg_id, at=(wg_id,), owns=accumulator(wg_id))

                            for j in range(TMEM_LD_SIZE // 2):
                                txl.ptx[_CVT_F32X2](reg_fp16[j], reg[j * 2 + 1], reg[j * 2])

                            # Keep the preceding TMA store in flight while this
                            # independent TMEM chunk is loaded and converted.  The
                            # staging buffer is not overwritten until the elected
                            # thread has observed completion and the warpgroup has
                            # rendezvoused.
                            if i > 0:
                                with txl.if_((lane_id == 0) & (warp_id == 0)):
                                    with txl.then_():
                                        txl.ptx.cp.async_.bulk.wait_group(0)
                                txl.cuda.warpgroup_sync(wg_id)

                            for jv in range(EPI_TILE // 8):
                                r0 = jv * 4
                                txl.ptx.st.shared.v4.u32(
                                    D_smem.ptr_to(wg_id * BLK_M + warp_id * 32 + lane_id, jv * 8),
                                    reg_fp16[r0],
                                    reg_fp16[r0 + 1],
                                    reg_fp16[r0 + 2],
                                    reg_fp16[r0 + 3],
                                )
                            txl.cuda.warpgroup_sync(wg_id)
                            txl.ptx.fence.proxy.async_.shared__cta()
                            # st to gmem
                            with txl.if_((lane_id == 0) & (warp_id == 0)):
                                with txl.then_():
                                    m_st = (
                                        m_idx * NUM_CONSUMER * CTA_GROUP + wg_id * CTA_GROUP + cbx
                                    ) * BLK_M
                                    n_st = n_idx * BLK_N * CTA_GROUP + i * EPI_TILE
                                    txl.ptx[_TMA_S2G](
                                        txl.address_of(out_tensor_map),
                                        txl.cast(n_st, "int32"),
                                        txl.cast(m_st, "int32"),
                                        D_smem.ptr_to(wg_id * BLK_M, 0),
                                    )
                                    txl.ptx.cp.async_.bulk.commit_group()

                        # The last store has no following TMEM load to hide its
                        # latency, but it still must complete before this staging
                        # buffer is reused by the next scheduled tile.
                        with txl.if_((lane_id == 0) & (warp_id == 0)):
                            with txl.then_():
                                txl.ptx.cp.async_.bulk.wait_group(0)
                                mk.give(launcher, output_id, owns=output_box)
                        txl.cuda.warpgroup_sync(wg_id)

            fetch_next()

        # All local and peer-CTA TMEM users must finish before collective deallocation.
        txl.ptx.barrier.cluster.arrive()
        txl.ptx.barrier.cluster.wait()

        # dealloc TMEM
        with txl.if_((wg_id == 0) & (warp_id == 0)):
            with txl.then_():
                txl.ptx[f"tcgen05.relinquish_alloc_permit.cta_group::{CTA_GROUP}.sync.aligned"]()
                txl.ptx.ld.shared.u32(tmem_addr_local[0], tmem_addr.ptr_to([0]))
                txl.ptx[f"tcgen05.dealloc.cta_group::{CTA_GROUP}.sync.aligned.b32"](
                    tmem_addr_local[0], txl.uint32(N_COLS)
                )

    return txl.kernel()(test_mma_ss_tma_2sm_persistent)


KERNEL_META = {"name": "allgather_gemm", "category": "gemm", "runtime_cuda_archs": ["sm_100a"]}
CONFIGS = make_configs(ALLGATHER_GEMM_MODEL_SHAPES)


def _check_config(M_: int, N_: int, K_: int, world_size: int, dtype: str) -> AllGatherGemmConfig:
    return derive_config(M_, N_, K_, world_size, dtype)


def _check_scheduler(scheduler: str) -> None:
    if scheduler != "dynamic":
        raise ValueError(f"AllGather+GEMM supports only scheduler='dynamic'; got {scheduler!r}")


def get_kernel(
    M: int = M,
    N: int = N,
    K: int = K,
    world_size: int = WORLD_SIZE,
    dtype: str = "float16",
    scheduler: str = "dynamic",
    *,
    backend_config=None,
    **_kwargs: Any,
):
    config = _check_config(M, N, K, world_size, dtype)
    _check_scheduler(scheduler)
    requested = (config.M, config.N, config.K, config.world_size)
    active = (globals()["M"], globals()["N"], globals()["K"], WORLD_SIZE)
    if requested != active:
        specialized = load_specialized_module(
            package=__package__,
            # Port: the program's own specialization (records/allgather_gemm/plan.md).
            stem="allgather_gemm_program",
            source=__file__,
            key=requested,
            environment={
                _SPECIALIZATION_M_ENV: config.M,
                _SPECIALIZATION_N_ENV: config.N,
                _SPECIALIZATION_K_ENV: config.K,
                _SPECIALIZATION_WORLD_SIZE_ENV: config.world_size,
            },
        )
        return specialized.get_kernel(backend_config=backend_config)
    return _make_device_kernel(backend_config=backend_config).func


def _get_benchmark_kernel(
    M: int = M,
    N: int = N,
    K: int = K,
    world_size: int = WORLD_SIZE,
    dtype: str = "float16",
    scheduler: str = "dynamic",
    *,
    backend_config=None,
):
    return get_kernel(
        M, N, K, world_size, dtype, scheduler=scheduler, backend_config=backend_config
    )


def prepare_data(
    M: int = M,
    N: int = N,
    K: int = K,
    world_size: int = WORLD_SIZE,
    dtype: str = "float16",
    seed: int = 42,
    scale: float = 0.05,
    rank: int = 0,
    scheduler: str = "dynamic",
    **_kwargs: Any,
) -> dict[str, torch.Tensor]:
    """Create deterministic inputs directly on one rank's CUDA device."""

    config = _check_config(M, N, K, world_size, dtype)
    _check_scheduler(scheduler)
    if not 0 <= rank < world_size:
        raise ValueError("rank must be in [0, world_size)")
    device = torch.device("cuda", rank)
    generator = torch.Generator(device=device).manual_seed(seed + rank)
    A = torch.randn(
        (config.local_m, config.K), dtype=torch.float16, device=device, generator=generator
    ).mul_(scale)
    B = torch.randn(
        (config.local_n, config.K), dtype=torch.float16, device=device, generator=generator
    ).mul_(scale)
    return {"A": A, "B": B}


def _queue_state(
    config: AllGatherGemmConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    config = config or derive_config()
    task_types = np.full((config.world_size, config.capacity), -1, dtype=np.int32)
    task_idxs = np.zeros((config.world_size, config.capacity, TASK_IDX_LEN), dtype=np.int32)
    heads = np.zeros((config.world_size, 1), dtype=np.int32)
    tails = np.zeros((config.world_size, 1), dtype=np.int32)

    for rank in range(config.world_size):
        tasks: list[tuple[int, int]] = []
        offset = rank * config.local_gemm_m_clusters
        group_count = math.ceil(config.gemm_m_clusters / config.group_size)
        for group in range(group_count):
            begin = group * config.group_size
            end = min((group + 1) * config.group_size, config.gemm_m_clusters)
            for n_idx in range(config.gemm_n_clusters):
                for m_idx in range(begin, end):
                    tasks.append(((offset + m_idx) % config.gemm_m_clusters, n_idx))
        if len(tasks) != config.task_count:
            raise AssertionError("incomplete AllGather+GEMM queue")
        if len(tasks) > config.capacity:
            raise AssertionError("AllGather+GEMM queue exceeds capacity")
        task_types[rank, : len(tasks)] = TaskType.GEMM.value
        task_idxs[rank, : len(tasks)] = tasks
        tails[rank, 0] = len(tasks)
    return task_types, task_idxs, heads, tails


@dataclass
class _Case:
    runtime: DistributedRuntime
    module: Any
    config: AllGatherGemmConfig
    A: Any
    B: Any
    ag_out: Any
    semaphore: Any
    out: Any
    profiler: Any
    task_types: Any
    task_idxs: Any
    head: Any
    tail: Any
    initial_task_types: Any
    initial_task_idxs: Any
    initial_tail: Any
    ag_out_torch: torch.Tensor
    semaphore_torch: torch.Tensor

    def reset(self) -> None:
        self.semaphore_torch.zero_()
        self.task_types.copy_(self.initial_task_types)
        self.task_idxs.copy_(self.initial_task_idxs)
        self.head.zero_()
        self.tail.copy_(self.initial_tail)

    def prepare(self) -> None:
        barrier_on_compute_stream(self.runtime)
        sync_compute_to_communication(self.runtime)

    def launch(self) -> None:
        tvm_ffi.get_global_func(ALLGATHER_HOST_ENTRYPOINT)(
            self.semaphore,
            self.A,
            self.ag_out,
            self.runtime.communication_stream,
            self.config.M,
            self.config.K,
            self.config.world_size,
        )
        self.module[GEMM_DEVICE_ENTRYPOINT](
            self.A,
            self.B,
            self.ag_out,
            self.semaphore,
            self.out,
            self.profiler,
            self.task_types,
            self.task_idxs,
            self.head,
            self.tail,
        )
        sync_communication_to_compute(self.runtime)


def _allocate_case(
    runtime: DistributedRuntime,
    module: Any,
    data: dict[str, torch.Tensor],
    config: AllGatherGemmConfig,
) -> _Case:
    task_types, task_idxs, heads, tails = _queue_state(config)
    device = torch.device("cuda", runtime.device_index)
    ag_out = symmetric_empty(runtime, (config.M, config.K), a_type)
    semaphore = symmetric_empty(runtime, (config.world_size,), "uint64")
    initial_task_types = torch.from_numpy(task_types[runtime.rank].copy()).to(device)
    initial_task_idxs = torch.from_numpy(task_idxs[runtime.rank].copy()).to(device)
    initial_tail = torch.from_numpy(tails[runtime.rank].copy()).to(device)
    case = _Case(
        runtime=runtime,
        module=module,
        config=config,
        A=data["A"],
        B=data["B"],
        ag_out=ag_out,
        semaphore=semaphore,
        out=torch.empty((config.M, config.local_n), dtype=torch.float16, device=device),
        profiler=torch.empty(PROFILER_BUFFER_SIZE, dtype=torch.uint64, device=device),
        task_types=torch.empty_like(initial_task_types),
        task_idxs=torch.empty_like(initial_task_idxs),
        head=torch.from_numpy(heads[runtime.rank].copy()).to(device),
        tail=torch.empty_like(initial_tail),
        initial_task_types=initial_task_types,
        initial_task_idxs=initial_task_idxs,
        initial_tail=initial_tail,
        ag_out_torch=torch_view(ag_out),
        semaphore_torch=torch_view(semaphore),
    )
    with torch.cuda.stream(runtime.timing_stream):
        case.reset()
    torch.cuda.synchronize(runtime.device_index)
    runtime.barrier()
    return case


def _check_correctness(case: _Case) -> None:
    config = case.config
    gathered_A = torch.empty((config.M, config.K), dtype=torch.float16, device=case.A.device)
    with torch.cuda.stream(case.runtime.timing_stream):
        dist.all_gather_into_tensor(gathered_A, case.A)
    case.runtime.timing_stream.synchronize()

    local = slice(case.runtime.rank * config.local_m, (case.runtime.rank + 1) * config.local_m)
    case.ag_out_torch[local].copy_(case.A)
    torch.testing.assert_close(case.ag_out_torch, gathered_A, rtol=0, atol=0)

    # cuBLAS baseline: torch.matmul dispatches to cuBLAS, so this IS the
    # library comparison.
    reference = torch.matmul(gathered_A, case.B.T)
    torch.testing.assert_close(case.out, reference, rtol=1e-3, atol=2e-2)


def _run_worker(
    runtime: DistributedRuntime, module: Any, mode: str, kwargs: dict[str, Any]
) -> dict[str, Any]:
    config = _check_config(
        kwargs["M"], kwargs["N"], kwargs["K"], kwargs["world_size"], kwargs["dtype"]
    )
    _check_scheduler(kwargs.get("scheduler", "dynamic"))
    data = prepare_data(rank=runtime.rank, **kwargs)
    case = _allocate_case(runtime, module, data, config)

    if mode == "test":
        with torch.cuda.stream(runtime.timing_stream):
            case.prepare()
            case.launch()
        runtime.device.sync(runtime.compute_stream)
        _check_correctness(case)
        return {"status": "OK"}
    if mode != "bench":
        raise ValueError(f"unsupported distributed worker mode {mode!r}")

    from tirx_kernels.runner import bench, external_references_enabled

    def prepare() -> None:
        case.reset()
        case.prepare()

    baselines = None
    if external_references_enabled():
        baselines = create_baseline_suite(
            runtime,
            data,
            workload="allgather_gemm",
            M=kwargs["M"],
            N=kwargs["N"],
            K=kwargs["K"],
            world_size=kwargs["world_size"],
        )
    try:
        result = bench(
            {"tirx": case.launch},
            references=baselines.references() if baselines is not None else None,
            timer=kwargs.get("timer", "kineto"),
            rounds=kwargs.get("rounds", 1),
            cooldown_s=kwargs.get("cooldown_s", 1.0),
            distributed=runtime.bench_context(),
            prepare={"tirx": prepare},
        )
        if baselines is not None:
            result["baseline_metadata"] = baselines.metadata()
            result["ratio_definition"] = "baseline_us / tirx_us"
            result["ratios"] = baseline_ratios(result)
        return {"status": "OK", **result}
    finally:
        if baselines is not None:
            baselines.close()


def run_test(
    M: int = M,
    N: int = N,
    K: int = K,
    world_size: int = WORLD_SIZE,
    dtype: str = "float16",
    seed: int = 42,
    scheduler: str = "dynamic",
    *,
    backend_config=None,
    **_kwargs: Any,
) -> None:
    """Compile, launch on the requested TP ranks, and compare with PyTorch."""

    _check_config(M, N, K, world_size, dtype)
    _check_scheduler(scheduler)
    run_distributed(
        get_kernel(M, N, K, world_size, dtype, scheduler=scheduler, backend_config=backend_config),
        world_size=world_size,
        worker=_run_worker,
        mode="test",
        worker_kwargs={
            "M": M,
            "N": N,
            "K": K,
            "world_size": world_size,
            "dtype": dtype,
            "seed": seed,
            "scheduler": scheduler,
        },
        backend_config=backend_config,
    )


def run_bench(
    M: int = M,
    N: int = N,
    K: int = K,
    world_size: int = WORLD_SIZE,
    dtype: str = "float16",
    *,
    warmup: int | None = None,
    repeat: int | None = None,
    timer: str | None = None,
    rounds: int = 1,
    cooldown_s: float = 1.0,
    scheduler: str = "dynamic",
    backend_config=None,
    **_kwargs: Any,
) -> dict[str, Any]:
    """Return cold-cache Kineto full-span timings for TIRx and both baselines."""

    _check_config(M, N, K, world_size, dtype)
    _check_scheduler(scheduler)
    if timer not in {None, "kineto"}:
        raise ValueError("distributed AllGather+GEMM supports only timer='kineto'")
    if warmup is not None or repeat is not None:
        raise ValueError("timer='kineto' uses fixed iteration counts and rejects overrides")
    return prepare_bench(
        M=M,
        N=N,
        K=K,
        world_size=world_size,
        dtype=dtype,
        scheduler=scheduler,
        backend_config=backend_config,
    ).run_gpu(warmup=warmup, repeat=repeat, timer=timer, rounds=rounds, cooldown_s=cooldown_s)


def run_gpu(prepared, *, backend_config=None, **kwargs: Any) -> dict[str, Any]:
    """Start distributed ranks only after the complete GPU claim exists."""
    return prepared.run_gpu(**kwargs)


def prepare_bench(
    M: int = M,
    N: int = N,
    K: int = K,
    world_size: int = WORLD_SIZE,
    dtype: str = "float16",
    *,
    scheduler: str = "dynamic",
    backend_config=None,
    **_kwargs: Any,
):
    """Compile/export before assignment; ranks start CUDA in run_gpu."""
    from tirx_kernels.runner import prepared_gpu_benchmark

    _check_config(M, N, K, world_size, dtype)
    _check_scheduler(scheduler)
    state = prepare_distributed_bench(
        _get_benchmark_kernel(
            M, N, K, world_size, dtype, scheduler=scheduler, backend_config=backend_config
        ),
        world_size=world_size,
        worker=_run_worker,
        worker_kwargs={
            "M": M,
            "N": N,
            "K": K,
            "world_size": world_size,
            "dtype": dtype,
            "scheduler": scheduler,
        },
        required_timer="kineto",
        backend_config=backend_config,
    )
    return prepared_gpu_benchmark(
        run_gpu,
        state,
        required_num_gpus=world_size,
        close=state.close,
        backend_config=backend_config,
    )


__all__ = [
    "CONFIGS",
    "KERNEL_META",
    "AllGatherGemmConfig",
    "_get_benchmark_kernel",
    "derive_config",
    "get_kernel",
    "prepare_data",
    "run_bench",
    "run_test",
]
