# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Native TIRx Alpha-MoE FP8 block-scale megakernel for SM100 (Qwen3-Next TP4).

Supported shapes: M in {1, 8, 16, 32, 64, 128}, hidden size 2048,
intermediate size 128, 512 experts, top-10 routing, block-128 FP32 scales,
FP8 E4M3 weights, and BF16 inputs/outputs. Routes and FP32 weights are supplied;
the kernel neither recomputes nor renormalizes them. Quantization, routing,
both projections, and the final route reduction share one timed launch.

The compute pipeline derives from optimization run ``alphamoe-20260916-193749``
(member ``cluster-split``), with the BF16 atomic reduction replaced by a
fixed-order FP32 weighted sum. Each unweighted expert result rounds to BF16,
matching FlashInfer's GEMM2 output precision. Route weights are scaled in FP32;
ten FP32 FMAs accumulate their products before one final BF16 conversion.
Explicit PTX preserves subnormal values in the weight scaling and reduction.
For finite, normal-range arithmetic the reduction error is bounded by
``gamma_10(u32) * sum(abs(expert * weight))`` before final BF16 rounding.
This removes the original repeated BF16 accumulation rounding and its
nondeterminism. GEMM1 remains FP32 until SwiGLU/activation quantization, omitting
FlashInfer's extra FP8 GEMM1 output quantization. These are stagewise precision
guarantees, not a claim that every output is pointwise closer to exact real
arithmetic across nonlinear and FP8 rounding boundaries.

M >= 8 uses persistent 2-CTA clusters with 12 warps per CTA. Each cluster
walks a static round-robin sequence of (expert, up-to-16-token chunk) tasks.
Gate/up is split over intermediate channels and down over hidden channels.
M=8/16/64 exchanges quantized activation halves through DSMEM; M=32/128
exchanges FP32 slices. Narrow TMEM loads and activation work specialize small
token counts while the MMA tile remains N=16; M=128 also has an eight-token
consumer path.

M=1 assigns one 8-CTA cluster to each supplied route: K-split gate/up,
DSMEM all-reduce, replicated SwiGLU/FP8 quantization, and H-split down.
The final route's threads reduce all ten expert results in route order.

For M <= 32, two BF16 results and a generation tag share an aligned 64-bit
word. Scalar GPU-scope relaxed loads/stores atomically observe the payload and
tag together. M=1 toggles a per-record phase on each ordered launch; the other
small shapes use per-CTA device generation counters, including graph replays.
M >= 64 stores compact BF16 scratch and
publishes completion through a release counter, acquired before reduction.
Scratch belongs to one launcher; calls sharing it must execute in order.

``run_test`` checks a high-precision route-sum oracle, bitwise repeatability,
exact cancellation, and subnormal arithmetic regressions. The general oracle
bound allows upstream GEMM/FP8 rounding differences and is not the precision
argument. FlashInfer's multi-kernel baseline is graph captured; Proton
instrumentation distorts that comparison, so use ``run_bench(timer="event")``
for reference speedups.
"""

import contextlib
import ctypes
from dataclasses import dataclass, fields
from typing import Any
from unittest import SkipTest

import numpy as np
import torch
import tvm_ffi

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import backend_config_key, cuda_target, resolve_backend_config
from tvm_tirx import ir
from tvm_tirx.backend.cuda.cpp.descriptors import encode_instr_descriptor_dense_uint32

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W, tensor_map

BK = 128
BM = 128
NT = 16
NWARPS = 12
MATH_WARP0 = 4
QUANT_WARP0 = 8
NMATH = 4 * 32
NQUANT = 4 * 32
NTB = 32
TASK_RING = 4
TASK_W = 4 + 2 * NT + 3 * 16
TOK_OFF = 4
RID_OFF = 4 + NT
W1_OFF = 4 + 2 * NT
W2_OFF = 4 + 2 * NT + 32
TMEM_COLS = NTB * NT
FP8_MAX = 448.0
INV_FP8_MAX = float(np.float32(1.0) / np.float32(FP8_MAX))
LOG2E = 1.4426950408889634
EVICT_FIRST = 0x12F0000000000000
EVICT_LAST = 0x14F0000000000000
TMA_G2S_2D = (
    "cp.async.bulk.tensor.2d.shared::cluster.global"
    ".mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
)
TMA_G2S_3D = (
    "cp.async.bulk.tensor.3d.shared::cluster.global"
    ".mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
)
MMA = "tcgen05.mma.cta_group::1.kind::f8f6f4"
TMEM_LD64 = "tcgen05.ld.sync.aligned.32x32b.x64.b32"
FMA_F32 = "fma.rn.f32"
BULK_S2C = "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes"
BAR_MATH = 1
BAR_QUANT = 2
BAR_ROWS = 3
DONE = 32
PRODUCERS_DONE = 64
WORK_SLOTS = 64
N_TASK_CONSUMERS = 1 + 1 + 4 + 4
REGS_WG0 = 112
REGS_MATH = 224
REGS_QUANT = 152
CS = 2
W1_TMA3D = True
W2_TMA3D_MS = (16, 64, 128)
CH = 128 // CS
HBC = 16 // CS


def _f32(v):
    return txl.local_scalar("float32", init=v)


def _i32(v):
    return txl.local_scalar("int32", init=v)


def _u32(v):
    return txl.local_scalar("uint32", init=v)


def _bf16_lo(word):
    return txl.reinterpret(txl.shift_left(word, txl.uint32(16)), ty="float32")


def _bf16_hi(word):
    return txl.reinterpret(txl.bitwise_and(word, txl.uint32(0xFFFF0000)), ty="float32")


def _load_route_weights(topk_w, base, rsf, topk):
    """The token is warp-uniform; each pair is naturally eight-byte aligned."""
    weights = txl.alloc_local((topk,), "float32")
    for pair in range(topk // 2):
        txl.ptx.ld.global_.nc.v2.f32(
            weights[2 * pair], weights[2 * pair + 1], topk_w.ptr_to([base + 2 * pair])
        )
    for route in range(topk):
        txl.ptx.mul.rn.f32(weights[route], weights[route], rsf)
    return weights


def _route_sum_bf16x2(values, weights, topk, packed_f32):
    """Fixed route order, FP32 FMA, one final BF16 rounding; preserve denormals."""
    a0 = _f32(txl.float32(0.0))
    a1 = _f32(txl.float32(0.0))
    if packed_f32:
        acc2 = txl.local_scalar("uint64")
        txl.ptx.mov.b64(acc2, txl.float32(0), txl.float32(0))
        for route in range(topk):
            value2 = txl.local_scalar("uint64")
            weight2 = txl.local_scalar("uint64")
            txl.ptx.mov.b64(value2, _bf16_lo(values[route]), _bf16_hi(values[route]))
            txl.ptx.mov.b64(weight2, weights[route], weights[route])
            txl.ptx.fma.rn.f32x2(acc2, value2, weight2, acc2)
        txl.ptx.mov.b64(a0, a1, acc2)
    else:
        for route in range(topk):
            txl.ptx.fma.rn.f32(a0, _bf16_lo(values[route]), weights[route], a0)
            txl.ptx.fma.rn.f32(a1, _bf16_hi(values[route]), weights[route], a1)
    packed = txl.local_scalar("uint32")
    txl.ptx.cvt.rn.bf16x2.f32(packed, a1, a0)
    return packed


def _rng(name):
    token = txl.alloc_local([1], "uint32")
    txl.assign(token[0], txl.cuda.iket.range_start(name))
    return token


def _rng_end(token):
    txl.cuda.iket.range_end(token[0])


class _Resumable:
    """A Task that its code leaves and re-enters (re-entering continues the instance)."""

    def __init__(self, name, item):
        self.name, self.item = name, item

    def __enter__(self):
        self.task = mk.task(self.name, self.item)
        self.task.__enter__()

    def __exit__(self, *exc):
        return self.task.__exit__(*exc)

    @contextlib.contextmanager
    def paused(self):
        self.task.__exit__(None, None, None)
        yield
        self.__enter__()


def build_kernel(G, M, TOPK, E, HID, INTER, cs=CS, *, backend_config=None):
    TAGGED = M <= 32
    assert cs == CS
    NGU = 2 * INTER
    KB = HID // BK
    assert INTER == BK and HID % BK == 0 and KB == 16
    assert G % CS == 0
    NCL = G // CS
    SB_MAX = 8
    SHARED_B = M <= SB_MAX
    GLOBAL_Q = M > SB_MAX
    PAIR_D = M in (16, 64, 128)
    RANK_ACT = M in (8, 16, 64)
    ROWS_PER_CTA = (M + G - 1) // G
    STAGES = 8 if M == 64 else (6 if PAIR_D else (8 if SHARED_B else 7))
    NB = 1 if SHARED_B else 2
    P = M * TOPK
    NTHREADS = NWARPS * 32
    MW = (M + 31) // 32
    IDS_PER_T = (P + NTHREADS - 1) // NTHREADS
    EPT = (E + NTHREADS - 1) // NTHREADS
    ROUTE_IDS = 0 if M == 1 else IDS_PER_T
    ROUTE_EPT = 0 if M == 1 else EPT
    MASK_COUNT = 0 if M == 1 else E * MW
    TILE_A = BM * BK
    HALF_A = CH * BK
    B_BYTES = KB * NT * BK
    AMX_BYTES = NT * 4
    ACT_BYTES = CH * NT
    HV_BYTES = CH * NT * 4
    RQ_T = 2
    assert RQ_T * KB == 32
    # Early token-list / idle-warp row publication only where it measured faster (M <= 32); the
    # M >= 64 shapes keep the quantizer-warp row publication and task_full-driven quantizers.
    FIRST_TILE = GLOBAL_Q and M <= 32
    TASK_PAYLOAD = not FIRST_TILE
    assert TOPK <= 32 and NT <= 32 and HBC % 4 == 0 and KB % 4 == 0
    if SHARED_B:
        assert MW == 1
    IDESC = encode_instr_descriptor_dense_uint32(
        M=BM,
        N=NT,
        K=32,
        d_dtype="float32",
        a_dtype="float8_e4m3fn",
        b_dtype="float8_e4m3fn",
        trans_a=False,
        trans_b=False,
        cta_group=1,
    )

    @txl.kernel()
    def alphamoe_cluster(
        topk_ids: txl.Tensor((txl.int64(),), "int32"),
        topk_w: txl.Tensor((txl.int64(),), "float32"),
        hidden: txl.Tensor((txl.int64(),), "int32"),
        w1s: txl.Tensor((txl.int64(),), "float32"),
        w2s: txl.Tensor((txl.int64(),), "float32"),
        out: txl.Tensor((txl.int64(),), "uint64" if TAGGED else "uint16"),
        final_out: txl.Tensor((txl.int64(),), "uint16"),
        sync_ctr: txl.Tensor((txl.int64(),), "uint32"),
        xq_g: txl.Tensor((txl.int64(),), "uint32"),
        xs_g: txl.Tensor((txl.int64(),), "float32"),
        xflag_g: txl.Tensor((txl.int64(),), "uint32"),
        tm_w1h: txl.Ptr(txl.TensorMap),
        tm_w2: txl.Ptr(txl.TensorMap),
        rsf: "float32",
        epoch: "uint32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=G, block=NWARPS * 32, cluster=(CS,)),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        launcher = mk.link()
        cta = txl.cta_id()
        rank = txl.cuda.cluster_cta_id("x")
        peer = txl.int32(CS - 1) - rank
        warp = txl.warp_id()
        lane = txl.lane_id()
        tid = txl.thread_id()
        cl = cta // CS

        smem = txl.smem_pool()
        a_tile = smem.alloc((STAGES, BM, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        b_gu = smem.alloc((NB * KB, NT, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        if RANK_ACT:
            b_act = smem.alloc((2 * CS, NT, CH), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_64B_ATOM)
            s_amx = smem.alloc((2, CS, NT), "float32", align=16)
        else:
            b_act = smem.alloc((2, NT, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
            s_hvx = smem.alloc((2, CH, NT), "float32", align=16)
        s_xs = smem.alloc((NB, NT * KB), "float32", align=16)
        s_prod = smem.alloc((2, 2 * KB, NT), "float32", align=16)
        s_ids = smem.alloc((P + 16,), "int32", align=16)
        s_mask = smem.alloc((E * MW,), "uint32", align=16)
        s_cnt = smem.alloc((E,), "int32", align=16)
        s_chunk = smem.alloc((P + 16,), "int32", align=16)
        s_wsum = smem.alloc((NWARPS,), "int32", align=16)
        s_task = smem.alloc((TASK_RING, TASK_W), "int32", align=16)
        s_amax = smem.alloc((NT, 4), "float32", align=16)
        s_scl = smem.alloc((NT, 2), "float32", align=16)
        s_misc = smem.alloc((8,), "int32", align=16)
        if TAGGED:
            with txl.if_(tid == 0), txl.then_():
                txl.ptx.red.relaxed.gpu.global_.add.u32(sync_ctr.ptr_to([cta]), txl.uint32(1))
        s_stg = smem.alloc((2, NT, BM), "uint16", align=128)

        def s_up_ptr(ch, t4):
            return txl.ptx.addr(s_stg.ptr_to([0, 0, 0]), (ch * NT + t4) * 4)

        s_ridx = smem.alloc((TASK_RING,), "int32", align=16)
        tmem_slot = smem.alloc((1,), "uint32", align=4)

        full_bar = txl.TMABar(smem, STAGES)
        empty_bar = txl.TCGen05Bar(smem, STAGES)
        tfull = txl.TCGen05Bar(smem, NTB)
        tempty = txl.MBarrier(smem, NTB)
        task_full = txl.MBarrier(smem, TASK_RING)
        task_hdr = txl.MBarrier(smem, TASK_RING)
        task_empty = txl.MBarrier(smem, TASK_RING)
        task_header_ready = mk.link(mk.contracts.Mbarrier, task_hdr)
        task_header_full = mk.link(mk.contracts.Mbarrier, task_full)
        task_header_free = mk.link(mk.contracts.Mbarrier, task_empty)
        # The scheduler warp's lanes hand task fields to each other at its __syncwarp.
        warp_join = mk.link(mk.contracts.WarpSync)

        def task_header(stage, access=R):
            return access(s_task[stage, 0:4])

        def task_payload(stage, access=R, active=True):
            return access(s_task[stage, 4:4 + txl.Select(active if TASK_PAYLOAD else False, TASK_W - 4, 0)])

        def task_token_writer(stage, active=True):
            return W(s_task[stage, TOK_OFF + txl.min(lane, NT):
                TOK_OFF + txl.min(lane, NT) + txl.Select(txl.And(lane < NT, active), 1, 0)])

        def task_payload_writer(stage, token=True):
            return (W(s_task[stage, W1_OFF + lane:W1_OFF + lane + 1]),
                    W(s_task[stage, W2_OFF + txl.min(lane, KB):
                        W2_OFF + txl.min(lane, KB) + txl.Select(lane < KB, 1, 0)]),
                    task_token_writer(stage, token),
                    W(s_task[stage, RID_OFF + txl.min(lane, NT):
                        RID_OFF + txl.min(lane, NT) + txl.Select(lane < NT, 1, 0)]))

        def task_scale_sources(expert):
            return (R(w1s[expert * (2 * KB) + lane:expert * (2 * KB) + lane + 1]),
                    R(w2s[expert * KB + txl.min(lane, KB):
                        expert * KB + txl.min(lane, KB) + txl.Select(lane < KB, 1, 0)]))

        def load_task_payload(dst, stage, field, floating=False):
            def load():
                if floating:
                    txl.ptx.ld.shared.f32(dst, s_task.ptr_to([stage, field]))
                else:
                    txl.ptx.ld.shared.s32(dst, s_task.ptr_to([stage, field]))
            if TASK_PAYLOAD:
                with mk.task("task_consumer_payload", (stage, warp)):
                    piece = R(s_task[stage, field:field + 1])
                    load()
            else:
                load()

        def wait_task_header(stage, phase):
            if TASK_PAYLOAD:
                task_hdr.wait(stage, phase)
            else:
                with mk.task("task_header_consumer", (stage, warp)):
                    mk.take(task_header_ready, stage, at=(stage, phase), owns=task_header(stage))

        def wait_task_full(stage, phase):
            if TASK_PAYLOAD:
                with mk.task("task_consumer_payload", (stage, warp)):
                    mk.take(task_header_full, stage, at=(stage, phase), owns=task_payload(stage))
            else:
                with mk.task("task_header_consumer", (stage, warp)):
                    # Quantizer warps already hold the header from task_tok.
                    header = R(s_task[stage, 0:txl.Select(warp < QUANT_WARP0, 4, 0)])
                    mk.take(task_header_full, stage, at=(stage, phase),
                            owns=(header, task_payload(stage)))

        def load_task_header(dst, stage, field, unsigned=False):
            def load():
                if unsigned:
                    txl.ptx.ld.shared.u32(dst, s_task.ptr_to([stage, field]))
                else:
                    txl.ptx.ld.shared.s32(dst, s_task.ptr_to([stage, field]))
            if TASK_PAYLOAD:
                load()
            else:
                with mk.task("task_header_consumer", (stage, warp)):
                    load()

        def return_task_header(stage):
            if TASK_PAYLOAD:
                with mk.task("task_consumer_payload", (stage, warp)):
                    reader_payload = task_payload(stage, active=warp >= MATH_WARP0)
                    mk.give(task_header_free, stage, at=(stage,), owns=reader_payload)
            else:
                with mk.task("task_header_consumer", (stage, warp)):
                    reader_payload = task_payload(stage, active=warp >= MATH_WARP0)
                    mk.give(task_header_free, stage, at=(stage,), owns=(task_header(stage), reader_payload))
        bq_full = txl.MBarrier(smem, 2)
        bq_empty = txl.TCGen05Bar(smem, 2)
        prod_empty = txl.MBarrier(smem, 2)
        # The quantizer warps hand each item's B buffer and scale products to the MMA lane and
        # the math warps at bq_full; the math warps return the products at prod_empty.
        scale_product_free = mk.link(mk.contracts.Mbarrier, prod_empty)
        scale_product_ready = mk.link(mk.contracts.Mbarrier, bq_full)

        def scale_product_fragment(stage):
            return tuple(W(s_prod[stage, (tq + NQUANT * i) // NT,
                                       (tq + NQUANT * i) % NT:(tq + NQUANT * i) % NT + 1])
                         for i in range((2 * KB * NT) // NQUANT))

        def scale_product_warp(stage):
            return tuple(W(s_prod[stage, (tq // 32 * 32 + NQUANT * i) // NT:
                                         (tq // 32 * 32 + NQUANT * i) // NT + 32 // NT, 0:NT])
                         for i in range((2 * KB * NT) // NQUANT))
        bready = txl.MBarrier(smem, 1)
        initialized_input = mk.link(mk.contracts.NamedBarrier, count=NTHREADS, rendezvous=True)
        if SHARED_B:
            shared_input_ready = mk.link(mk.contracts.Mbarrier, bready)
        initial_b_bytes = txl.decl_tensor(
            (NB * B_BYTES,),
            "uint8",
            data=txl.reinterpret(
                b_gu[0].ptr_to(0, 0),
                ty=ir.PtrType(ir.PrimType("uint8"), "shared.dyn"),
            ),
            scope="shared.dyn",
        )

        def initialized_input_fragment():
            return tuple(W(initial_b_bytes[txl.min((tid + NTHREADS * i) * 16, NB * B_BYTES):
                txl.min((tid + NTHREADS * i) * 16, NB * B_BYTES)
                    + txl.Select((tid + NTHREADS * i) * 16 < NB * B_BYTES, 16, 0)])
                for i in range((NB * B_BYTES + NTHREADS * 16 - 1) // (NTHREADS * 16)))

        def shared_input_fragment(tq8, active=True):
            threads_per_unit = 1
            while threads_per_unit * 2 <= min(8, 256 // (M * KB)):
                threads_per_unit *= 2
            return tuple(W(b_gu.buf[((tq8 // 32 * 32 + 256 * ps) // threads_per_unit + unit) % KB,
                ((tq8 // 32 * 32 + 256 * ps) // threads_per_unit + unit) // KB:
                ((tq8 // 32 * 32 + 256 * ps) // threads_per_unit + unit) // KB + txl.Select(active, 1, 0), 0:BK])
                for ps in range((NT * KB * threads_per_unit + 255) // 256)
                for unit in range(32 // threads_per_unit))

        def shared_hidden_fragment(tq8):
            threads_per_unit = 1
            while threads_per_unit * 2 <= min(8, 256 // (M * KB)):
                threads_per_unit *= 2
            return tuple(R(hidden[txl.min((tq8 // 32 * 32 + 256 * ps) // threads_per_unit, M * KB) * (BK // 2):
                txl.min((tq8 // 32 * 32 + 256 * ps) // threads_per_unit + 32 // threads_per_unit, M * KB) * (BK // 2)])
                for ps in range((M * KB * threads_per_unit + 255) // 256))

        def shared_scale_fragment(tq8):
            threads_per_unit = 1
            while threads_per_unit * 2 <= min(8, 256 // (M * KB)):
                threads_per_unit *= 2
            return tuple(W(s_xs[0, txl.min((tq8 // 32 * 32 + 256 * ps) // threads_per_unit, M * KB):
                txl.min((tq8 // 32 * 32 + 256 * ps) // threads_per_unit + 32 // threads_per_unit, M * KB)])
                for ps in range((M * KB * threads_per_unit + 255) // 256)) + (
                W(s_xs[0, M * KB:M * KB + txl.Select(tq8 // 32 == 0, (NT - M) * KB, 0)]),)
        if RANK_ACT:
            act_empty = txl.TCGen05Bar(smem, 2)
            afull = txl.TMABar(smem, 2)
            actfull = txl.TMABar(smem, 2)
            xchg_free = txl.MBarrier(smem, 2)
            slot_free = xchg_free
        else:
            hvfull = txl.TMABar(smem, 2)
            hvfree = txl.MBarrier(smem, 2)
            slot_free = hvfree
        aq_full = txl.MBarrier(smem, 2)
        activation_ready = mk.link(mk.contracts.Mbarrier, aq_full)
        if not RANK_ACT:
            # The math warps' BAR_MATH before an activation write: each warp hands the slot's
            # read share it got back from the down MMAs to the writing Tile.
            activation_join = mk.link(mk.contracts.NamedBarrier, count=NMATH, rendezvous=True)
        if RANK_ACT:
            activation_exchange = mk.link(mk.contracts.Mbarrier, actfull, scope="cluster", wait_hint="none")
            amax_exchange = mk.link(mk.contracts.Mbarrier, afull, scope="cluster", wait_hint="none")
            activation_slot_free = mk.link(mk.contracts.Mbarrier, xchg_free, remote=peer,
                scope="cluster", wait_hint="none")
            up_values = txl.decl_tensor(
                (CH, NT),
                "float32",
                data=txl.reinterpret(
                    s_stg.ptr_to([0, 0, 0]),
                    ty=ir.PtrType(ir.PrimType("float32"), "shared.dyn"),
                ),
                scope="shared.dyn",
            )

        def activation_local_writes(stage, active=True, access=W):
            rows = NT if active is True else txl.Select(active, NT, 0)
            peer_rows = (
                NT - min(M, NT)
                if active is True
                else txl.Select(active, NT - min(M, NT), 0)
            )
            return (
                access(b_act.buf[stage * CS + rank, 0:rows, 0:CH]),
                access(
                    b_act.buf[
                        stage * CS + peer,
                        min(M, NT):min(M, NT) + peer_rows,
                        0:CH,
                    ]
                ),
            )

        def activation_remote_writes(stage):
            return (W(b_act.buf[stage * CS + rank, 0:min(M,NT), 0:CH], ctas=(peer, peer + 1)),
                    W(s_amx[stage, rank, 0:min(M,NT)], ctas=(peer, peer + 1)))

        def activation_source(stage, active=True):
            # This CTA's exchanged rows, read in place by the bulk copy to the peer: they travel in a
            # share of their own, through the exchange and back by the peer's slot release.
            rows = min(M, NT) if active is True else txl.Select(active, min(M, NT), 0)
            return R(b_act.buf[stage * CS + rank, 0:rows, 0:CH])

        def activation_source_at_peer(stage):
            # The peer's exchanged rows in its own shared memory (its activation_source).
            return R(b_act.buf[stage * CS + peer, 0:min(M, NT), 0:CH], ctas=(peer, peer + 1))

        def activation_incoming(stage):
            return R(b_act.buf[stage * CS + peer, 0:min(M,NT), 0:CH])

        def amax_incoming(stage):
            return R(s_amx[stage, peer, 0:min(M,NT)])
        if RANK_ACT:
            activation_free = mk.link(mk.contracts.Mbarrier, act_empty)
        task_tok = txl.MBarrier(smem, TASK_RING)
        if FIRST_TILE:
            task_header_token = mk.link(mk.contracts.Mbarrier, task_tok)

        def publish_task_token(stage):
            with mk.task("task_header_publish_token", stage):
                mk.take(launcher, 7503, owns=task_header(stage))
                mk.give(task_header_token, stage, at=(stage,), owns=task_header(stage))

        def wait_task_token(stage, phase):
            with mk.task("task_header_consumer", (stage, warp)):
                mk.take(task_header_token, stage, at=(stage, phase), owns=task_header(stage))
        ridx_full = txl.TMABar(smem, TASK_RING)
        ridx_free = txl.MBarrier(smem, TASK_RING)

        weight_ready = mk.link(mk.contracts.Mbarrier, full_bar)
        weight_free = mk.link(mk.contracts.Mbarrier, empty_bar)
        if not TAGGED:
            # M >= 64: the stores reach other CTAs' reducers through the original completion counter,
            # which counts across ordered launches (records/alphamoe_fp8_blockscale_qwen3next/plan.md, untagged route output).
            routes_done = mk.link(mk.contracts.Counter, sync_ctr, poll="relaxed")
            routes_written = mk.permission.collection()
            # Thread 0 hands the acquired route words to every reducer thread at __syncthreads.
            routes_join = mk.link(mk.contracts.NamedBarrier, count=NTHREADS, rendezvous=True)
        input_free = mk.link(mk.contracts.Mbarrier, bq_empty)
        accumulator_ready = mk.link(mk.contracts.Mbarrier, tfull)
        accumulator_free = mk.link(mk.contracts.Mbarrier, tempty)

        if GLOBAL_Q:
            global_row_ready = mk.link(mk.contracts.Counter, xflag_g, publication="eq")
            if not FIRST_TILE:
                # The quantizer warps hand their row segments to the idle warp at BAR_ROWS.
                rows_join = mk.link(mk.contracts.NamedBarrier, count=NQUANT + 32, rendezvous=True)

        def global_quantized_row(row, access, active=True):
            row_words = HID // 4 if active is True else txl.Select(active, HID // 4, 0)
            row_scales = KB if active is True else txl.Select(active, KB, 0)
            return (access(xq_g[row * (HID // 4):row * (HID // 4) + row_words]),
                    access(xs_g[row * KB:row * KB + row_scales]))

        def publish_global_quantized_row(row):
            # First-tile rows: lane 0 publishes the segments its warp's lanes wrote, at their __syncwarp.
            with mk.task("persistent_publish_global_row", row):
                whole = global_quantized_row(row, W)
                mk.take(warp_join, 4, owns=whole)
                mk.give(global_row_ready, row, at=(row, generation), owns=whole)

        def accumulator(stage, count=1, row=0, rows=128):
            return W((tmem_slot, row, row + rows, stage * NT, (stage + count) * NT))

        def weight_stage(stage):
            return W(a_tile.buf[stage, 0:BM, 0:BK])

        def gate_up_weight_source(expert, kb):
            return R(
                tensor_map(
                    txl.address_of(tm_w1h),
                    (kb * BK, (kb + 1) * BK),
                    (rank * CH, (rank + 1) * CH),
                    (expert * 2, expert * 2 + 2),
                )
            )

        def down_weight_pair_source(expert, h):
            return R(
                tensor_map(
                    txl.address_of(tm_w2),
                    (0, BK),
                    (0, BM),
                    (
                        expert * (HID // BM) + h,
                        expert * (HID // BM) + h + 2,
                    ),
                )
            )

        def down_weight_source(expert, h):
            return R(
                tensor_map(
                    txl.address_of(tm_w2),
                    (0, BK),
                    (expert * HID + h * BM, expert * HID + (h + 1) * BM),
                )
            )

        full_bar.init(1)
        empty_bar.init(1)
        for stage in range(STAGES):
            mk.give(weight_free, stage, at=(stage, 1), completion="init",
                    owns=weight_stage(stage))
        tfull.init(1)
        tempty.init(4)
        for stage in range(NTB):
            mk.give(accumulator_free, stage, at=(stage, 1), completion="init",
                    owns=accumulator(stage))
        task_full.init(1)
        task_hdr.init(1)
        task_empty.init(N_TASK_CONSUMERS)
        for stage in range(TASK_RING):
            mk.give(task_header_free, stage, at=(stage, 1), completion="init",
                    owns=task_payload(stage, W) if TASK_PAYLOAD else (task_header(stage, W), task_payload(stage, W)))
        bq_full.init(4)
        bq_empty.init(1)
        prod_empty.init(4)
        if not SHARED_B:
            mk.give(input_free, 1, at=(1, 1), owns=(), completion="init")
            mk.give(scale_product_free, 1, at=(1, 1), owns=(), completion="init")
        else:
            for stage in range(2):
                mk.give(input_free, stage, at=(stage, 1), owns=(), completion="init")
        if SHARED_B:
            for stage in range(2):
                mk.give(scale_product_free, stage, at=(stage, 1), completion="init",
                        owns=W(s_prod[stage, 0:2 * KB, 0:NT]))
        bready.init(8)
        if RANK_ACT:
            act_empty.init(1)
            afull.init(1)
            actfull.init(1)
            xchg_free.init(1)
            for stage in range(2):
                mk.give(activation_slot_free, stage * CS + rank, at=(stage, 1), completion="init",
                        owns=activation_remote_writes(stage))
        else:
            hvfull.init(1)
            hvfree.init(1)
        aq_full.init(1)
        task_tok.init(1)
        ridx_full.init(1)
        ridx_free.init(1)
        txl.ptx.fence.mbarrier_init.release.cluster()

        if not TAGGED:
            mk.give(routes_done, -1, at=(PRODUCERS_DONE, (epoch - txl.uint32(1)) * txl.uint32(G)),
                    owns=(), completion="init")
            with txl.if_(txl.And(cta == 0, tid == 0)), txl.then_():
                txl.ptx.st.global_.u32(sync_ctr.ptr_to([txl.cast((epoch + txl.uint32(1)) % txl.uint32(WORK_SLOTS), "int32")]), txl.uint32(0))
        with txl.if_(warp == 1), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(tmem_slot[0]), txl.uint32(TMEM_COLS)
            )
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        with txl.if_(txl.And(warp == 0, lane == 0)), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(tm_w1h))
            txl.ptx.prefetch.tensormap(txl.address_of(tm_w2))
        if not TAGGED or M == 8:
            with txl.if_(tid < (M + G - 1) // G), txl.then_():
                row = cta + G * tid
                with txl.if_(row < M), txl.then_():
                    txl.ptx["cp.async.bulk.prefetch.L2.global"](
                        hidden.ptr_to([row * (HID // 2)]), txl.uint32(HID * 2)
                    )

        for i in range((MASK_COUNT + NTHREADS - 1) // NTHREADS):
            idx = tid + NTHREADS * i
            with txl.if_(idx < MASK_COUNT), txl.then_():
                txl.ptx.st.shared.u32(s_mask.ptr_to([idx]), txl.uint32(0))
        def zero_input_storage():
            for i in range((NB * B_BYTES + NTHREADS * 16 - 1) // (NTHREADS * 16)):
                with txl.if_((tid + NTHREADS * i) * 16 < NB * B_BYTES), txl.then_():
                    txl.ptx.st.shared.v4.b32(
                        txl.ptx.addr(b_gu[0].ptr_to(0, 0), (tid + NTHREADS * i) * 16),
                        txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0),
                    )
        if SHARED_B:
            with mk.task("initialize_shared_input", 0):
                mk.take(launcher, 7100, owns=initialized_input_fragment())
                zero_input_storage()
                mk.give(initialized_input, 0, at=(0,), owns=initialized_input_fragment())
        else:
            with mk.task("initialize_global_input_storage", 0):
                mk.take(launcher, 7100, owns=initialized_input_fragment())
                zero_input_storage()
                mk.give(initialized_input, 0, at=(0,), owns=initialized_input_fragment())
        idv = txl.alloc_local((IDS_PER_T,), txl.i32)
        for i in range(ROUTE_IDS):
            txl.assign(idv[i], txl.int32(0))
            p = tid + NTHREADS * i
            with txl.if_(p < P), txl.then_():
                txl.ptx.ld.global_.nc.s32(idv[i], topk_ids.ptr_to([p]))
        if SHARED_B:
            with mk.task("retain_initialized_input", 0):
                mk.take(initialized_input, 0, at=(0,), owns=shared_input_fragment((warp % 8) * 32, warp >= 4))
                mk.give(launcher, 7100, owns=shared_input_fragment((warp % 8) * 32, warp >= 4))
        else:
            with mk.task("retain_global_input_storage", 0):
                # The quantizer warps keep the whole B storage; their item Tiles take it back.
                storage = W(b_gu.buf[0:txl.Select(warp >= QUANT_WARP0, NB * KB, 0), 0:NT, 0:BK])
                mk.take(initialized_input, 0, at=(0,), owns=storage)
                mk.give(launcher, 7100, owns=storage)
        for i in range(ROUTE_IDS):
            p = tid + NTHREADS * i
            with txl.if_(p < P), txl.then_():
                v = idv[i]
                txl.ptx.st.shared.s32(s_ids.ptr_to([p]), v)
                t_p = p // TOPK
                bit = txl.shift_left(txl.uint32(1), txl.cast(t_p % 32, "uint32"))
                old_m = txl.local_scalar("uint32")
                txl.ptx.atom.shared.or_.b32(old_m, s_mask.ptr_to([v * MW + t_p // 32]), bit)
        txl.cuda.cta_sync()
        cnt_l = txl.alloc_local((EPT,), "int32")
        nch_l = txl.alloc_local((EPT,), "int32")
        local_sum = _i32(txl.int32(0))
        for i in range(ROUTE_EPT):
            e_i = tid * EPT + i
            txl.assign(cnt_l[i], txl.int32(0))
            with txl.if_(e_i < E), txl.then_():
                for w_ in range(MW):
                    mwv = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.u32(mwv, s_mask.ptr_to([e_i * MW + w_]))
                    txl.assign(cnt_l[i], cnt_l[i] + txl.cast(txl.popcount(mwv), "int32"))
            txl.assign(nch_l[i], (cnt_l[i] + (NT - 1)) // NT)
            txl.assign(local_sum, local_sum + nch_l[i])
        incl = _i32(local_sum)
        if M != 1:
            for d in (1, 2, 4, 8, 16):
                o = txl.local_scalar("int32")
                txl.ptx.shfl_sync.up.b32(
                    o, incl, txl.uint32(d), txl.uint32(0), txl.uint32(0xFFFFFFFF)
                )
                txl.assign(incl, incl + txl.Select(lane >= d, o, txl.int32(0)))
            with txl.if_(lane == 31), txl.then_():
                txl.ptx.st.shared.s32(s_wsum.ptr_to([warp]), incl)
            txl.cuda.cta_sync()
        pre = _i32(txl.int32(0))
        tot = _i32(txl.int32(0))
        for w in range(0 if M == 1 else NWARPS):
            v_w = txl.local_scalar("int32")
            txl.ptx.ld.shared.s32(v_w, s_wsum.ptr_to([w]))
            txl.assign(pre, pre + txl.Select(warp > w, v_w, txl.int32(0)))
            txl.assign(tot, tot + v_w)
        excl = _i32(pre + incl - local_sum)
        for i in range(ROUTE_EPT):
            e_i = tid * EPT + i
            with txl.if_(e_i < E), txl.then_():
                txl.ptx.st.shared.s32(s_cnt.ptr_to([e_i]), cnt_l[i])
                with txl.serial(0, nch_l[i]) as c_:
                    txl.ptx.st.shared.s32(
                        s_chunk.ptr_to([excl + c_]), e_i + txl.shift_left(c_, txl.int32(16))
                    )
            txl.assign(excl, excl + nch_l[i])
        if M == 1:
            with txl.if_(tid < TOPK), txl.then_():
                route_e = txl.local_scalar("int32")
                txl.ptx.ld.global_.nc.s32(route_e, topk_ids.ptr_to([tid]))
                txl.ptx.st.shared.s32(s_chunk.ptr_to([tid]), route_e)
            with txl.if_(tid == 0), txl.then_():
                txl.ptx.st.shared.s32(s_misc.ptr_to([0]), txl.int32(TOPK))
        else:
            with txl.if_(tid == 0), txl.then_():
                txl.ptx.st.shared.s32(s_misc.ptr_to([0]), tot)
        txl.cuda.cta_sync()

        txl.ptx.barrier.cluster.arrive.relaxed()
        with txl.if_(warp == 0), txl.then_():
            txl.cuda.iket.mark("tables-ready")
        C = txl.local_scalar("int32")
        txl.ptx.ld.shared.s32(C, s_misc.ptr_to([0]))
        generation = txl.local_scalar("uint32")
        if not TAGGED:
            txl.assign(generation, epoch)
        # Shape-only round-robin ownership removes the global work counter and
        # the per-item peer-index handoff at every routed shape.
        dyn = txl.int32(0) != txl.int32(0)
        tmem_base = txl.local_scalar("uint32")
        txl.ptx.ld.shared.u32(tmem_base, tmem_slot.ptr_to([0]))

        def rcp_refined(scale):
            rcp0 = txl.local_scalar("float32")
            txl.ptx.rcp.approx.ftz.f32(rcp0, scale)
            rerr = txl.local_scalar("float32")
            txl.ptx[FMA_F32](rerr, txl.float32(0.0) - scale, rcp0, txl.float32(1.0))
            rcp1 = txl.local_scalar("float32")
            txl.ptx[FMA_F32](rcp1, rerr, rcp0, rcp0)
            return rcp1

        def div_rn(x, scale, rcp1):
            q0 = _f32(x * rcp1)
            err = txl.local_scalar("float32")
            txl.ptx[FMA_F32](err, txl.float32(0.0) - q0, scale, x)
            q = txl.local_scalar("float32")
            txl.ptx[FMA_F32](q, err, rcp1, q0)
            return q

        def finalize_routes(thread, threads, packed_f32):
            if TAGGED:
                for chunk in range((M * HID // 2 + G * threads - 1) // (G * threads)):
                    pair = cta * threads + thread + chunk * G * threads
                    with txl.if_(pair < M * HID // 2), txl.then_():
                        token = pair // (HID // 2)
                        column_pair = pair % (HID // 2)
                        records = txl.alloc_local((TOPK,), "uint64")
                        pending = _u32(txl.uint32(1))
                        with txl.while_(pending != txl.uint32(0)):
                            txl.assign(pending, txl.uint32(0))
                            for route in range(TOPK):
                                txl.ptx.ld.relaxed.gpu.global_.u64(
                                    records[route],
                                    out.ptr_to([(token * TOPK + route) * (HID // 2) + column_pair]),
                                )
                            for route in range(TOPK):
                                stamp = txl.cast(
                                    txl.shift_right(records[route], txl.uint64(32)), "uint32"
                                )
                                txl.assign(pending, pending | (stamp ^ generation))
                        values = txl.alloc_local((TOPK,), "uint32")
                        for route in range(TOPK):
                            txl.assign(values[route], txl.cast(records[route], "uint32"))
                        with mk.task("persistent_finalize_route_sum", (token, column_pair)):
                            final_col = (column_pair // BM) * 2 * BM + column_pair % BM
                            weights_region = R(topk_w[token * TOPK:(token + 1) * TOPK])
                            output_region = (W(final_out[token * HID + final_col:token * HID + final_col + 1]),
                                W(final_out[token * HID + final_col + BM:token * HID + final_col + BM + 1]))
                            mk.take(launcher, 7700, owns=(weights_region,) + output_region)
                            weights = _load_route_weights(topk_w, token * TOPK, rsf, TOPK)
                            packed = _route_sum_bf16x2(values, weights, TOPK, packed_f32)
                            col = (column_pair // BM) * 2 * BM + column_pair % BM
                            txl.ptx.st.global_.u16(final_out.ptr_to([token * HID + col]), txl.cast(packed,"uint16"))
                            txl.ptx.st.global_.u16(final_out.ptr_to([token * HID + col + BM]), txl.cast(txl.shift_right(packed,txl.uint32(16)),"uint16"))
                            mk.give(launcher, 7700, owns=(weights_region,) + output_region)

            else:
                if M == 64:
                    # Read-only weights can overlap the producers' completion wait.
                    weight_chunks = (M * HID // 2 + G * threads - 1) // (G * threads)
                    route_weights = txl.alloc_local((weight_chunks, TOPK), "float32")
                    for chunk in range(weight_chunks):
                        pair = cta * threads + thread + chunk * G * threads
                        with txl.if_(pair < M * HID // 2), txl.then_():
                            token = pair // (HID // 2)
                            with mk.task("persistent_prefetch_route_weights", (token, pair)):
                                fragment = R(topk_w[token * TOPK:(token + 1) * TOPK])
                                mk.take(launcher, 7710, owns=fragment)
                                for route in range(TOPK):
                                    txl.ptx.ld.global_.nc.f32(route_weights[chunk, route], topk_w.ptr_to([token * TOPK + route]))
                                mk.give(launcher, 7710, owns=fragment)
                with txl.if_(thread == 0), txl.then_():
                    # Consecutive release RMWs publish all producers; acquire
                    # the completed sequence before the CTA shares its results.
                    with mk.task("persistent_acquire_routes", cta):
                        # Exactly the route words this CTA's reducers read below; the loops hold
                        # only checker metadata and disappear with the markers.
                        reads = mk.permission.collection()
                        pairs = M * HID // 2
                        for chunk in range((pairs + G * threads - 1) // (G * threads)):
                            for route in range(TOPK):
                                with txl.serial(0, threads) as reader:
                                    pair = cta * threads + reader + chunk * G * threads
                                    word = txl.min(pair, pairs - 1)
                                    first = (word // (HID // 2) * TOPK + route) * HID + word % (HID // 2) * 2
                                    mk.permission.collect(
                                        reads, R(out[first:first + txl.Select(pair < pairs, 2, 0)]))
                        mk.take(routes_done, 0, at=(PRODUCERS_DONE, generation * txl.uint32(G)), owns=reads)
                        mk.give(routes_join, 0, at=(0,), owns=reads)
                with mk.task("persistent_route_reads", thread):
                    mine = []
                    for chunk in range((M * HID // 2 + G * threads - 1) // (G * threads)):
                        pair = cta * threads + thread + chunk * G * threads
                        word = txl.min(pair, M * HID // 2 - 1)
                        for route in range(TOPK):
                            first = (word // (HID // 2) * TOPK + route) * HID + word % (HID // 2) * 2
                            mine.append(R(out[first:first + txl.Select(pair < M * HID // 2, 2, 0)]))
                    mk.take(routes_join, 0, at=(0,), owns=tuple(mine))
                    mk.give(launcher, 7714, owns=tuple(mine))
                for chunk in range((M * HID // 2 + G * threads - 1) // (G * threads)):
                    pair = cta * threads + thread + chunk * G * threads
                    with txl.if_(pair < M * HID // 2), txl.then_():
                        token = pair // (HID // 2)
                        col = pair % (HID // 2) * 2
                        with mk.task("persistent_untagged_route_sum", (token, pair)):
                            route_fragments = tuple(R(out[(token * TOPK + route) * HID + col:
                                (token * TOPK + route) * HID + col + 2]) for route in range(TOPK))
                            output_fragment = W(final_out[pair * 2:pair * 2 + 2])
                            weights_fragment = R(topk_w[token * TOPK:token * TOPK + (0 if M == 64 else TOPK)])
                            mk.take(launcher, 7711, owns=route_fragments + (output_fragment, weights_fragment))
                            values = txl.alloc_local((TOPK,), txl.u32)
                            weights = txl.alloc_local((TOPK,), txl.f32)
                            if M == 64:
                                for route in range(TOPK):
                                    txl.ptx.ld.relaxed.gpu.global_.u32(values[route], out.ptr_to([(token * TOPK + route) * HID + col]))
                                for route in range(TOPK):
                                    txl.ptx.mul.rn.f32(weights[route], route_weights[chunk, route], rsf)
                            else:
                                for route in range(TOPK):
                                    txl.ptx.ld.relaxed.gpu.global_.u32(values[route], out.ptr_to([(token * TOPK + route) * HID + col]))
                                    txl.ptx.ld.global_.nc.f32(weights[route], topk_w.ptr_to([token * TOPK + route]))
                                    txl.ptx.mul.rn.f32(weights[route], weights[route], rsf)
                            packed = _route_sum_bf16x2(values, weights, TOPK, True)
                            txl.ptx.st.global_.u32(final_out.ptr_to([pair * 2]), packed)
                            mk.give(launcher, 7711, owns=route_fragments + (output_fragment, weights_fragment))

        def read_task(ts, e_dst, ntok_dst):
            wait_task_full(ts.stage, ts.phase)
            load_task_header(e_dst, ts.stage, 0)
            load_task_header(ntok_dst, ts.stage, 2)

        def release_task(ts, single_lane):
            if single_lane:
                return_task_header(ts.stage)
            elif TASK_PAYLOAD:
                # The warp join runs inside the consumer task: it orders every lane's field reads
                # before lane 0's return.
                with mk.task("task_consumer_payload", (ts.stage, warp)):
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        reader_payload = task_payload(ts.stage, active=warp >= MATH_WARP0)
                        mk.give(task_header_free, ts.stage, at=(ts.stage,), owns=reader_payload)
            else:
                # As above: the warp join orders every lane's header reads before lane 0's return.
                with mk.task("task_header_consumer", (ts.stage, warp)):
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        reader_payload = task_payload(ts.stage, active=warp >= MATH_WARP0)
                        mk.give(task_header_free, ts.stage, at=(ts.stage,), owns=(task_header(ts.stage), reader_payload))
            ts.advance()

        def remote_u32(ptr, peer_):
            """shared::cluster address of this CTA-local pointer in CTA `peer_` of the cluster."""
            r = txl.local_scalar("uint32")
            txl.ptx.mapa.shared__cluster.u32(
                r, txl.cuda.cvta_generic_to_shared(ptr), txl.cast(peer_, "uint32")
            )
            return r

        def cluster_wait(bar, stage, phase):
            """mbarrier phase wait with cluster-scope acquire (tracked bytes were written by the peer)."""
            ok = txl.local_scalar("uint32", init=txl.uint32(0))
            with txl.while_(ok == txl.uint32(0)):
                txl.ptx.mbarrier.try_wait.parity.acquire.cluster.shared.b64(
                    ok, bar.ptr_to([stage]), txl.cast(phase, "uint32")
                )

        def quant_unit_T(T, n, kb, gbuf, tok, sub, to_global=False, item=None):
            if to_global:
                with mk.task("persistent_quantize_global_row", (tok, kb, sub)):
                    hidden_fragment = R(hidden[tok * (HID // 2) + kb * (BK // 2) + sub * (64 // T):
                        tok * (HID // 2) + kb * (BK // 2) + (sub + 1) * (64 // T)])
                    row_fragment = W(xq_g[tok * (HID // 4) + kb * 32 + sub * (32 // T):
                        tok * (HID // 4) + kb * 32 + (sub + 1) * (32 // T)])
                    scale_fragment = W(xs_g[tok * KB + kb:
                        tok * KB + kb + txl.Select(sub == 0, 1, 0)])
                    mk.take(launcher, 7600, owns=(hidden_fragment, row_fragment, scale_fragment))
                    quant_unit_T_payload(T, n, kb, gbuf, tok, sub, to_global=True)
                    mk.give(launcher, 7600, owns=hidden_fragment)
                    # The row's publisher collects the segments: at the warp's __syncwarp (first
                    # tile, the idle warp's own lanes) or at BAR_ROWS (the quantizer warps).
                    if FIRST_TILE:
                        mk.give(warp_join, 4, owns=(row_fragment, scale_fragment))
                    else:
                        mk.give(rows_join, 0, at=(BAR_ROWS,), owns=(row_fragment, scale_fragment))
            elif not SHARED_B:
                # The item Tile holds the B buffer, its scales and the input rows.
                with item():
                    quant_unit_T_payload(T, n, kb, gbuf, tok, sub, to_global=False)
            else:
                quant_unit_T_payload(T, n, kb, gbuf, tok, sub, to_global=False)

        def quant_unit_T_payload(T, n, kb, gbuf, tok, sub, to_global=False):
            """T consecutive lanes quantize one (token row, k-block) unit; lane `sub` owns 128/T values.
            Destination: B row `n` of buffer `gbuf` (shared) or the global fp8 row buffer."""
            NW = 64 // T
            w = txl.alloc_local((NW,), "uint32")
            src = hidden.ptr_to([tok * (HID // 2) + kb * (BK // 2) + sub * NW])
            for i in range(NW // 4):
                txl.ptx.ld.global_.nc.v4.b32(
                    w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3], txl.ptx.addr(src, 16 * i)
                )
            am4 = [_f32(txl.float32(0.0)) for _ in range(4)]
            for j in range(NW):
                txl.assign(
                    am4[j % 4],
                    txl.max(
                        am4[j % 4], txl.max(txl.fabs(_bf16_lo(w[j])), txl.fabs(_bf16_hi(w[j])))
                    ),
                )
            amax = _f32(txl.max(txl.max(am4[0], am4[1]), txl.max(am4[2], am4[3])))
            m_ = T // 2
            while m_ >= 1:
                o = txl.local_scalar("float32")
                txl.ptx.shfl_sync.bfly.b32(
                    o, amax, txl.uint32(m_), txl.uint32(0x1F), txl.uint32(0xFFFFFFFF)
                )
                txl.assign(amax, txl.max(amax, o))
                m_ //= 2
            scale = _f32(txl.max(amax, txl.float32(1.0e-8)) * txl.float32(INV_FP8_MAX))
            rcp1 = rcp_refined(scale)

            for i in range(NW // 8):
                qw = txl.alloc_local((4,), "uint32")
                for jx in range(4):
                    a = 8 * i + 2 * jx
                    h_lo = txl.local_scalar("uint16")
                    h_hi = txl.local_scalar("uint16")
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(
                        h_lo, _bf16_hi(w[a]) * rcp1, _bf16_lo(w[a]) * rcp1
                    )
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(
                        h_hi, _bf16_hi(w[a + 1]) * rcp1, _bf16_lo(w[a + 1]) * rcp1
                    )
                    txl.assign(
                        qw[jx],
                        txl.bitwise_or(
                            txl.cast(h_lo, "uint32"),
                            txl.shift_left(txl.cast(h_hi, "uint32"), txl.uint32(16)),
                        ),
                    )
                if to_global:
                    txl.ptx.st.global_.v4.b32(
                        xq_g.ptr_to([tok * (HID // 4) + kb * 32 + sub * (32 // T) + 4 * i]),
                        qw[0],
                        qw[1],
                        qw[2],
                        qw[3],
                    )
                else:
                    txl.ptx.st.shared.v4.b32(
                        b_gu[gbuf * KB + kb].ptr_to(n, sub * (128 // T) + 16 * i),
                        qw[0],
                        qw[1],
                        qw[2],
                        qw[3],
                    )
            with txl.if_(sub == 0), txl.then_():
                if to_global:
                    txl.ptx.st.global_.f32(xs_g.ptr_to([tok * KB + kb]), scale)
                else:
                    txl.ptx.st.shared.f32(s_xs.ptr_to([gbuf, n * KB + kb]), scale)

        def prologue_quant(tq8):
            """M <= 16: quantize all token rows into B buffer 0 (row n = token n); 256 threads (tq8 in [0, 256))."""
            with mk.task("persistent_quantize_shared_input", 0):
                mk.take(launcher, 7100, owns=shared_input_fragment(tq8))
                mk.take(launcher, 7200, owns=shared_scale_fragment(tq8) + shared_hidden_fragment(tq8))
                T = 1
                while T * 2 <= min(8, 256 // (M * KB)):
                    T *= 2
                UNITS = M * KB
                for ps in range((UNITS * T + 255) // 256):
                    u = (tq8 + 256 * ps) // T
                    sub = tq8 % T
                    if (ps + 1) * (256 // T) <= UNITS:
                        quant_unit_T(T, u // KB, u % KB, txl.int32(0), u // KB, sub)
                    else:
                        with txl.if_(u < UNITS), txl.then_():
                            quant_unit_T(T, u // KB, u % KB, txl.int32(0), u // KB, sub)
                for n in range(M, NT):
                    with txl.if_(tq8 < KB), txl.then_():
                        txl.ptx.st.shared.f32(s_xs.ptr_to([0, n * KB + tq8]), txl.float32(0.0))
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(shared_input_ready, 0, at=(0, 0), owns=shared_input_fragment(tq8) + shared_scale_fragment(tq8))


                mk.give(launcher, 7200, owns=shared_hidden_fragment(tq8))

        def first_item_quant(slot, ntok_, item):
            """Chunk mode, item 0: the 4 quantizer warps quantize the chunk's rows straight into B buffer 0
            (lane count per (row, k-block) unit chosen from the token count), so the first item never waits
            for other CTAs' row flags."""

            def variant(T):
                units = ntok_ * KB
                max_rows = {8: 2, 4: 4, 2: 8, 1: NT}[T]
                for ps in range((max_rows * KB * T + NQUANT - 1) // NQUANT):
                    u = (tq + NQUANT * ps) // T
                    sub = tq % T
                    with txl.if_(u < units), txl.then_():
                        tok = txl.local_scalar(txl.i32)
                        load_task_payload(tok, slot, TOK_OFF + u // KB)
                        quant_unit_T(T, u // KB, u % KB, txl.int32(0), tok, sub, item=item)

            with txl.if_(ntok_ <= 2):
                with txl.then_():
                    variant(8)
                with txl.else_():
                    with txl.if_(ntok_ <= 4):
                        with txl.then_():
                            variant(4)
                        with txl.else_():
                            with txl.if_(ntok_ <= 8):
                                with txl.then_():
                                    variant(2)
                                with txl.else_():
                                    variant(1)
            for n in range(NT):
                with txl.if_(txl.And(n >= ntok_, tq < KB)), txl.then_():
                    with item():
                        txl.ptx.st.shared.f32(s_xs.ptr_to([0, n * KB + tq]), txl.float32(0.0))

        roles = txl.specialize()
        wg0 = roles.warpgroup("wg0", warps=[0, 1, 2, 3], regs=REGS_WG0)
        prod_role = roles.role("prod", warps=[0], group=wg0)
        mma_role = roles.role("mma", warps=[1], group=wg0)
        sched_role = roles.role("sched", warps=[2], group=wg0)
        idle_role = roles.role("idle", warps=[3], group=wg0)
        math_role = roles.role(
            "math", warps=list(range(MATH_WARP0, QUANT_WARP0)), regs=240 if M == 64 else REGS_MATH
        )
        quant_role = roles.role("quant", warps=list(range(QUANT_WARP0, NWARPS)), regs=REGS_QUANT)

        with wg0:
            with sched_role:
                ts = txl.PipelineState(TASK_RING, phase=0)
                rst = txl.PipelineState(TASK_RING, phase=0)
                idx = _i32(cl)
                nxt_idx = _i32(txl.int32(0))
                nxt = txl.local_scalar("uint32", init=txl.uint32(0))
                work_slot = txl.cast(generation % txl.uint32(WORK_SLOTS), "int32")
                lane_lt = txl.shift_left(txl.uint32(1), txl.cast(lane, "uint32")) - txl.uint32(1)
                running = _i32(txl.int32(1))
                txl.ptx.barrier.cluster.wait()
                txl.cuda.iket.mark("sched-start")

                with txl.if_(txl.And(dyn, txl.And(rank == 0, lane == 0))), txl.then_():
                    txl.ptx.atom.relaxed.gpu.global_.add.u32(
                        nxt, sync_ctr.ptr_to([work_slot]), txl.uint32(1)
                    )
                with txl.while_(running == 1):
                    tk_s = _rng("s-decode")
                    e = _i32(txl.int32(-1))
                    c = _i32(txl.int32(0))
                    ntok = _i32(txl.int32(0))
                    mask0 = _u32(txl.uint32(0))
                    with txl.if_(idx < C), txl.then_():
                        packed = txl.local_scalar("int32")
                        txl.ptx.ld.shared.s32(packed, s_chunk.ptr_to([idx]))
                        txl.assign(e, txl.bitwise_and(packed, txl.int32(0xFFFF)))
                        txl.assign(c, txl.shift_right(packed, txl.int32(16)))
                    if TASK_PAYLOAD:
                        with mk.task("task_payload_reserve", (ts.stage, ts.phase)):
                            mk.take(task_header_free, ts.stage, at=(ts.stage, ts.phase ^ 1), owns=task_payload(ts.stage, W))
                            mk.give(launcher, 7501, owns=task_payload(ts.stage, W))
                    else:
                        with mk.task("task_header_reserve", (ts.stage, ts.phase)):
                            mk.take(task_header_free, ts.stage, at=(ts.stage, ts.phase ^ 1),
                                    owns=(task_header(ts.stage, W), task_payload(ts.stage, W)))
                            mk.give(launcher, 7500, owns=task_header(ts.stage, W))
                            mk.give(launcher, 7501, owns=task_payload(ts.stage, W))
                    with txl.if_(e >= 0), txl.then_():
                        if M == 1:
                            txl.assign(ntok, txl.int32(1))
                            txl.assign(mask0, txl.uint32(1))
                        else:
                            cnt_e = txl.local_scalar("int32")
                            txl.ptx.ld.shared.s32(cnt_e, s_cnt.ptr_to([e]))
                            txl.assign(ntok, txl.min(cnt_e - c * NT, txl.int32(NT)))
                            txl.ptx.ld.shared.u32(mask0, s_mask.ptr_to([e * MW]))

                    with txl.if_(lane == 0), txl.then_():
                        if TASK_PAYLOAD:
                            txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, 0]), e)
                            txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, 1]), c)
                            txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, 2]), ntok)
                            txl.ptx.st.shared.u32(s_task.ptr_to([ts.stage, 3]), mask0)
                            task_hdr.arrive(ts.stage)
                        else:
                            with mk.task("task_header_publish_early", (ts.stage, ts.phase)):
                                mk.take(launcher, 7500, owns=task_header(ts.stage, W))
                                txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, 0]), e)
                                txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, 1]), c)
                                txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, 2]), ntok)
                                txl.ptx.st.shared.u32(s_task.ptr_to([ts.stage, 3]), mask0)
                                mk.give(launcher, 7500, owns=task_header(ts.stage, W))
                                if FIRST_TILE:
                                    mk.take(launcher, 7500, owns=(task_header(ts.stage), task_header(ts.stage), task_header(ts.stage)))
                                    mk.give(launcher, 7503, owns=task_header(ts.stage))
                                else:
                                    mk.take(launcher, 7500, owns=(task_header(ts.stage), task_header(ts.stage)))
                                mk.give(task_header_ready, ts.stage, at=(ts.stage,), owns=task_header(ts.stage))
                                mk.give(launcher, 7500, owns=task_header(ts.stage))
                    with txl.if_(e >= 0), txl.then_():
                        t_l = _i32(txl.int32(0))
                        route_id = _i32(txl.int32(0))
                        if SHARED_B:
                            if M == 1:
                                with txl.if_(lane == 0), txl.then_():
                                    txl.assign(route_id, idx)
                                    if M < 32 and M != 16:
                                        # Warm the readonly weight cache for the route reducer.
                                        cached_weight = txl.local_scalar("float32")
                                        txl.ptx.ld.global_.nc.f32(
                                            cached_weight, topk_w.ptr_to([route_id])
                                        )
                            else:
                                with txl.if_(lane < M), txl.then_():
                                    txl.assign(t_l, lane)
                                    routed = txl.bitwise_and(
                                        txl.shift_right(mask0, txl.cast(lane, "uint32")),
                                        txl.uint32(1),
                                    ) == txl.uint32(1)
                                    k_l = _i32(txl.int32(0))
                                    for kk in range(TOPK):
                                        idk = txl.local_scalar("int32")
                                        txl.ptx.ld.shared.s32(idk, s_ids.ptr_to([lane * TOPK + kk]))
                                        txl.assign(k_l, txl.Select(idk == e, txl.int32(kk), k_l))
                                    with txl.if_(routed), txl.then_():
                                        txl.assign(route_id, lane * TOPK + k_l)
                                        if M < 32 and M != 16:
                                            cached_weight = txl.local_scalar("float32")
                                            txl.ptx.ld.global_.nc.f32(
                                                cached_weight, topk_w.ptr_to([route_id])
                                            )
                        else:
                            base = _i32(txl.int32(0))
                            for w_ in range(MW):
                                mwv = txl.local_scalar("uint32")
                                txl.ptx.ld.shared.u32(mwv, s_mask.ptr_to([e * MW + w_]))
                                mine_t = txl.bitwise_and(txl.shift_right(mwv, txl.cast(lane, "uint32")), txl.uint32(1)) == txl.uint32(1)
                                r = base + txl.cast(txl.popcount(txl.bitwise_and(mwv, lane_lt)), "int32") - c * NT
                                with txl.if_(txl.And(mine_t, txl.And(r >= 0, r < NT))), txl.then_():
                                    if TASK_PAYLOAD:
                                        with mk.task("task_compact_token", (ts.stage, ts.phase, w_, lane)):
                                            fragment = W(s_task[ts.stage, TOK_OFF + r:TOK_OFF + r + 1])
                                            mk.take(launcher, 7501, owns=fragment)
                                            txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, TOK_OFF + r]), txl.int32(32 * w_) + lane)
                                            mk.give(warp_join, 1, owns=fragment)
                                    else:
                                        txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, TOK_OFF + r]), txl.int32(32 * w_) + lane)
                                txl.assign(base, base + txl.cast(txl.popcount(mwv), "int32"))
                            txl.cuda.warp_sync()
                            if FIRST_TILE:
                                # The token list is complete: publish it before the global route-weight
                                # and scale loads so the quantizer warps start the item's B tile at once.
                                with txl.if_(lane == 0), txl.then_():
                                    publish_task_token(ts.stage)
                            with txl.if_(lane < NT), txl.then_():
                                if TASK_PAYLOAD:
                                    with mk.task("task_decode_token", (ts.stage, ts.phase, lane)):
                                        field = TOK_OFF + txl.min(lane, ntok - 1)
                                        fragment = R(s_task[ts.stage, field:field + 1])
                                        mk.take(warp_join, 1, owns=fragment)
                                        txl.ptx.ld.shared.s32(t_l, s_task.ptr_to([ts.stage, field]))
                                        mk.give(warp_join, 2, owns=fragment)
                                else:
                                    txl.ptx.ld.shared.s32(t_l, s_task.ptr_to([ts.stage, TOK_OFF + txl.min(lane, ntok - 1)]))
                                k_l = _i32(txl.int32(0))
                                for kk in range(TOPK):
                                    idk = txl.local_scalar("int32")
                                    txl.ptx.ld.shared.s32(idk, s_ids.ptr_to([t_l * TOPK + kk]))
                                    txl.assign(k_l, txl.Select(idk == e, txl.int32(kk), k_l))
                                txl.assign(route_id, t_l * TOPK + k_l)
                                if M < 32 and M != 16:
                                    cached_weight = txl.local_scalar(txl.f32)
                                    txl.ptx.ld.global_.nc.f32(cached_weight, topk_w.ptr_to([route_id]))
                        def write_task_payload():
                            w1v = txl.local_scalar(txl.f32)
                            txl.ptx.ld.global_.nc.f32(w1v, w1s.ptr_to([e * (2 * KB) + lane]))
                            w2v = _f32(txl.float32(0.0))
                            with txl.if_(lane < KB), txl.then_():
                                txl.ptx.ld.global_.nc.f32(w2v, w2s.ptr_to([e * KB + lane]))
                            txl.cuda.warp_sync()
                            if TASK_PAYLOAD and not SHARED_B:
                                # Compacted token fields come from the decoding lanes; the rest
                                # from this warp's own reserve.
                                mk.take(warp_join, 2, owns=task_token_writer(ts.stage, lane < ntok))
                                mk.take(launcher, 7501, owns=task_payload_writer(ts.stage, token=lane >= ntok))
                            txl.ptx.st.shared.f32(s_task.ptr_to([ts.stage, W1_OFF + lane]), w1v)
                            with txl.if_(lane < KB), txl.then_():
                                txl.ptx.st.shared.f32(s_task.ptr_to([ts.stage, W2_OFF + lane]), w2v)
                            with txl.if_(lane < NT), txl.then_():
                                if not FIRST_TILE:
                                    txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, TOK_OFF + lane]), t_l)
                                else:
                                    # Entries [0, ntok) were published with task_tok and may already be
                                    # read by the quantizer warps; only fill the padding rows here.
                                    with txl.if_(lane >= ntok), txl.then_():
                                        txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, TOK_OFF + lane]), t_l)
                                txl.ptx.st.shared.s32(s_task.ptr_to([ts.stage, RID_OFF + lane]), route_id)
                        if TASK_PAYLOAD:
                            with mk.task("task_payload_write", (ts.stage, ts.phase, tid)):
                                if SHARED_B:
                                    mk.take(launcher, 7501, owns=task_payload_writer(ts.stage))
                                mk.take(launcher, 7502, owns=task_scale_sources(e))
                                write_task_payload()
                                mk.give(warp_join, 3, owns=task_payload_writer(ts.stage))
                                mk.give(launcher, 7502, owns=task_scale_sources(e))
                        else:
                            write_task_payload()
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        if FIRST_TILE:
                            with txl.if_(e < 0), txl.then_():
                                publish_task_token(ts.stage)
                        if TASK_PAYLOAD:
                            with mk.task("task_payload_publish", (ts.stage, ts.phase)):
                                # The writing lanes' fields at the __syncwarp above; with no task
                                # (e < 0) nothing was written and the reserve returns whole.
                                mk.take(warp_join, 3, owns=task_payload(ts.stage, W, active=e >= 0))
                                mk.take(launcher, 7501, owns=task_payload(ts.stage, W, active=e < 0))
                                mk.give(task_header_full, ts.stage, at=(ts.stage,), owns=task_payload(ts.stage, W))
                        else:
                            with mk.task("task_header_publish_full", (ts.stage, ts.phase)):
                                mk.take(launcher, 7500, owns=task_header(ts.stage))
                                mk.take(launcher, 7501, owns=task_payload(ts.stage, W))
                                mk.give(task_header_full, ts.stage, at=(ts.stage,),
                                        owns=(task_header(ts.stage), task_payload(ts.stage, W)))
                    ts.advance()

                    with txl.if_(dyn):
                        with txl.then_():
                            with txl.if_(rank == 0):
                                with txl.then_():
                                    nxt_b = txl.local_scalar("uint32")
                                    txl.ptx.shfl_sync.idx.b32(
                                        nxt_b,
                                        nxt,
                                        txl.uint32(0),
                                        txl.uint32(0x1F),
                                        txl.uint32(0xFFFFFFFF),
                                    )
                                    txl.assign(nxt_idx, txl.int32(NCL) + txl.cast(nxt_b, "int32"))
                                    with txl.if_(lane == 0), txl.then_():
                                        ridx_free.wait(rst.stage, rst.phase ^ 1)
                                        r_slot = remote_u32(s_ridx.ptr_to([rst.stage]), peer)
                                        r_bar = remote_u32(ridx_full.ptr_to([rst.stage]), peer)
                                        txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.b32(
                                            r_slot, txl.cast(nxt_idx, "uint32"), r_bar
                                        )
                                        with txl.if_(nxt_idx < C), txl.then_():
                                            txl.ptx.atom.relaxed.gpu.global_.add.u32(
                                                nxt, sync_ctr.ptr_to([work_slot]), txl.uint32(1)
                                            )
                                with txl.else_():
                                    with txl.if_(lane == 0), txl.then_():
                                        ridx_full.arrive(rst.stage, tx_count=4)
                                    cluster_wait(ridx_full, rst.stage, rst.phase)
                                    txl.ptx.ld.shared.s32(nxt_idx, s_ridx.ptr_to([rst.stage]))
                                    txl.cuda.warp_sync()
                                    with txl.if_(lane == 0), txl.then_():
                                        txl.ptx.mbarrier.arrive.release.cluster.shared__cluster.b64(
                                            remote_u32(ridx_free.ptr_to([rst.stage]), peer)
                                        )
                            rst.advance()
                        with txl.else_():
                            txl.assign(nxt_idx, idx + txl.int32(NCL))
                    _rng_end(tk_s)
                    with txl.if_(e < 0):
                        with txl.then_():
                            txl.assign(running, txl.int32(0))
                        with txl.else_():
                            txl.assign(idx, nxt_idx)

            with idle_role:
                if TAGGED:
                    txl.ptx.ld.relaxed.gpu.global_.u32(generation, sync_ctr.ptr_to([cta]))
                if FIRST_TILE:
                    # Quantize and publish this CTA's own token row(s) for other CTAs' gathers (two
                    # lanes per k-block), so the quantizer warps start the first item's B tile at once.
                    tk_i = _rng("i-rowpub")
                    for r_ in range(ROWS_PER_CTA):
                        row = cta + G * r_
                        with txl.if_(row < M), txl.then_():
                            quant_unit_T(
                                RQ_T,
                                txl.int32(0),
                                lane // RQ_T,
                                txl.int32(0),
                                row,
                                lane % RQ_T,
                                to_global=True,
                            )
                        txl.cuda.warp_sync()
                        with txl.if_(txl.And(row < M, lane == 0)), txl.then_():
                            publish_global_quantized_row(row)
                    _rng_end(tk_i)
                if GLOBAL_Q and not FIRST_TILE:
                    for r_ in range(ROWS_PER_CTA):
                        row = cta + G * r_
                        # The idle and quantizer warps rendezvous at distinct sites.
                        # The Task's own arrival before its wait, in an occurrence of its own (a give and its take
                        # belong to different Tile occurrences).
                        with mk.task("persistent_publish_global_row_arrive", row):
                            mk.give(rows_join, 0, at=(BAR_ROWS,), owns=())
                        with mk.task("persistent_publish_global_row", row):
                            publisher = txl.And(row < M, lane == 0)
                            mk.take(rows_join, 0, at=(BAR_ROWS,),
                                    owns=global_quantized_row(row, W, active=publisher))
                            with txl.if_(publisher), txl.then_():
                                mk.give(global_row_ready, row, at=(row, generation),
                                        owns=global_quantized_row(row, W))
                # Cluster slot-release agent (see v47 notes): release the peer's slot k%2 once this
                # CTA published item k's activation (aq_full) and, in the rank path, its down MMAs
                # finished reading the activation slot (act_empty).  Only items with a successor k+2
                # are released, so the peer is always alive when the remote arrive lands.
                n_items = _i32(
                    txl.Select(
                        cl < C, (C - cl + txl.int32(NCL - 1)) // txl.int32(NCL), txl.int32(0)
                    )
                )
                k_i = _i32(txl.int32(0))
                with txl.while_(k_i + txl.int32(2) < n_items):
                    par_i = _i32(k_i % 2)
                    ph_i = _i32((k_i // 2) % 2)
                    if RANK_ACT:
                        with mk.task("persistent_return_peer_activation_slot", (k_i, par_i, ph_i)):
                            mk.take(activation_ready, par_i, at=(par_i, ph_i),
                                    owns=(amax_incoming(par_i), activation_source_at_peer(par_i)))
                            mk.take(activation_free, par_i, at=(par_i, ph_i),
                                    owns=activation_incoming(par_i))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            txl.cuda.warp_sync()
                            with txl.if_(lane == 0), txl.then_():
                                mk.give(activation_slot_free, par_i * CS + peer, at=(par_i,),
                                        owns=(amax_incoming(par_i), activation_incoming(par_i),
                                              activation_source_at_peer(par_i)))
                    else:
                        aq_full.wait(par_i, ph_i)
                        if RANK_ACT:
                            act_empty.wait(par_i, ph_i)
                            txl.ptx.tcgen05.fence__after_thread_sync()
                        txl.cuda.warp_sync()
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.mbarrier.arrive.release.cluster.shared__cluster.b64(
                                remote_u32(slot_free.ptr_to([par_i]), peer)
                            )
                    txl.assign(k_i, k_i + txl.int32(1))
                with txl.while_(k_i < n_items):
                    par_i = _i32(k_i % 2)
                    ph_i = _i32((k_i // 2) % 2)
                    if RANK_ACT:
                        with mk.task(
                            "persistent_drain_final_activation_slot",
                            (k_i, par_i, ph_i),
                        ):
                            mk.take(
                                activation_ready,
                                par_i,
                                at=(par_i, ph_i),
                                owns=(amax_incoming(par_i), activation_source_at_peer(par_i)),
                            )
                            mk.take(
                                activation_free,
                                par_i,
                                at=(par_i, ph_i),
                                owns=(
                                    *activation_local_writes(par_i, access=R),
                                    activation_incoming(par_i),
                                ),
                            )
                            mk.give(
                                launcher,
                                5001,
                                owns=(
                                    *activation_local_writes(par_i, access=R),
                                    amax_incoming(par_i),
                                    activation_incoming(par_i),
                                    activation_source_at_peer(par_i),
                                ),
                            )
                    txl.assign(k_i, k_i + txl.int32(1))
                txl.ptx.barrier.cluster.wait()

            with prod_role:
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    st = txl.PipelineState(STAGES, phase=0)
                    ts = txl.PipelineState(TASK_RING, phase=0)
                    e = _i32(txl.int32(0))

                    def issue_gu(kb):
                        """One source 3D TMA: my 64 gate and 64 up rows."""
                        with mk.task("load_gate_up_weight", (e, kb, st.stage)):
                            mk.take(weight_free, st.stage, at=(st.stage, st.phase ^ 1),
                                    owns=weight_stage(st.stage))
                            source = gate_up_weight_source(e, kb)
                            mk.take(launcher, st.stage, owns=source)
                            mk.give(weight_ready, st.stage, at=(st.stage,), owns=(), completion="target", tx=TILE_A)
                            txl.ptx[TMA_G2S_3D](
                                a_tile[st.stage].ptr_to(0, 0), txl.address_of(tm_w1h),
                                kb * BK, rank * CH, e * 2,
                                full_bar.ptr_to([st.stage]), txl.uint64(EVICT_FIRST),
                            )
                            mk.give(weight_ready, st.stage, at=(st.stage,),
                                    owns=(weight_stage(st.stage), source), completion="target")
                        st.advance()

                    def issue_w2_pair(h):
                        with mk.task("load_down_weight_pair", (e, h, st.stage)):
                            mk.take(weight_free, st.stage, at=(st.stage, st.phase ^ 1),
                                    owns=weight_stage(st.stage))
                            mk.take(weight_free, st.stage + 1, at=(st.stage + 1, st.phase ^ 1),
                                    owns=weight_stage(st.stage + 1))
                            source = down_weight_pair_source(e, h)
                            mk.take(launcher, st.stage, owns=source)
                            mk.give(weight_ready, st.stage, at=(st.stage,), owns=(), completion="target", tx=2 * TILE_A)
                            txl.ptx[TMA_G2S_3D](
                                a_tile[st.stage].ptr_to(0, 0), txl.address_of(tm_w2),
                                txl.int32(0), txl.int32(0), e * (HID // BM) + h,
                                full_bar.ptr_to([st.stage]), txl.uint64(EVICT_FIRST),
                            )
                            mk.give(weight_ready, st.stage, at=(st.stage,),
                                    owns=(weight_stage(st.stage), weight_stage(st.stage + 1), source),
                                    completion="target")
                        st.advance()
                        st.advance()

                    def issue_w2(h):
                        with mk.task("load_down_weight", (e, h, st.stage)):
                            mk.take(weight_free, st.stage, at=(st.stage, st.phase ^ 1),
                                    owns=weight_stage(st.stage))
                            source = down_weight_source(e, h)
                            mk.take(launcher, st.stage, owns=source)
                            mk.give(weight_ready, st.stage, at=(st.stage,), owns=(), completion="target", tx=TILE_A)
                            txl.ptx[TMA_G2S_2D](
                                a_tile[st.stage].ptr_to(0, 0), txl.address_of(tm_w2),
                                txl.int32(0), e * HID + h * BM,
                                full_bar.ptr_to([st.stage]), txl.uint64(EVICT_FIRST),
                            )
                            mk.give(weight_ready, st.stage, at=(st.stage,),
                                    owns=(weight_stage(st.stage), source), completion="target")
                        st.advance()

                    def peek_next(dst):
                        nst = _i32(ts.stage + 1)
                        nph = _i32(ts.phase)
                        with txl.if_(nst == TASK_RING), txl.then_():
                            txl.assign(nst, txl.int32(0))
                            txl.assign(nph, nph ^ 1)
                        wait_task_header(nst, nph)
                        load_task_header(dst, nst, 0)

                    e_cur = _i32(txl.int32(-1))
                    e_nxt = _i32(txl.int32(-1))
                    txl.cuda.iket.mark("prod-start")

                    with txl.if_(cl < C), txl.then_():
                        packed0 = txl.local_scalar("int32")
                        txl.ptx.ld.shared.s32(packed0, s_chunk.ptr_to([cl]))
                        txl.assign(e_cur, txl.bitwise_and(packed0, txl.int32(0xFFFF)))
                    with txl.if_(e_cur >= 0), txl.then_():
                        txl.assign(e, e_cur)
                        tk_p = _rng("p-gu")
                        with txl.serial(0, KB) as kb:
                            issue_gu(kb)
                        _rng_end(tk_p)
                    wait_task_header(ts.stage, ts.phase)
                    with txl.while_(e_cur >= 0):


                        peek_next(e_nxt)
                        with txl.if_(e_nxt >= 0), txl.then_():
                            txl.assign(e, e_nxt)
                            tk_p = _rng("p-gu")
                            with txl.serial(0, KB) as kb:
                                issue_gu(kb)
                            _rng_end(tk_p)
                        txl.assign(e, e_cur)
                        tk_p = _rng("p-d")
                        if PAIR_D:
                            with txl.serial(0, HBC // 2) as hp:
                                issue_w2_pair(rank * HBC + 2 * hp)
                        else:
                            with txl.serial(0, HBC) as h:
                                issue_w2(rank * HBC + h)
                        _rng_end(tk_p)
                        release_task(ts, True)
                        txl.assign(e_cur, e_nxt)
                    release_task(ts, True)
                txl.ptx.barrier.cluster.wait()

            with mma_role:
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    sst = txl.PipelineState(STAGES, phase=0)
                    tst = txl.PipelineState(NTB, phase=0)
                    ts = txl.PipelineState(TASK_RING, phase=0)
                    gst = txl.PipelineState(2, phase=0)
                    par = _i32(txl.int32(0))
                    ast = txl.PipelineState(2, phase=0)
                    e = _i32(txl.int32(0))
                    ntok = _i32(txl.int32(0))
                    shared_input_uses = _i32(txl.int32(0))

                    def mma_issue(bview):
                        a_desc, a_off = a_tile[sst.stage].encode(major="k", mma_k=32)
                        b_desc, b_off = bview.encode(major="k", mma_k=32)
                        d_addr = tmem_base + txl.cast(tst.stage, "uint32") * txl.uint32(NT)
                        for ki in range(BK // 32):
                            txl.ptx[MMA](
                                d_addr,
                                a_desc + a_off(ki),
                                b_desc + b_off(ki),
                                txl.uint32(IDESC),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.ptx.pred(txl.uint32(1 if ki > 0 else 0)),
                            )

                    def mma_issue_d(act_par):
                        a_desc, a_off = a_tile[sst.stage].encode(major="k", mma_k=32)
                        b0_desc, b0_off = b_act[act_par * CS].encode(major="k", mma_k=32)
                        b1_desc, b1_off = b_act[act_par * CS + 1].encode(major="k", mma_k=32)
                        d_addr = tmem_base + txl.cast(tst.stage, "uint32") * txl.uint32(NT)
                        for ki in range(CH // 32):
                            txl.ptx[MMA](
                                d_addr,
                                a_desc + a_off(ki),
                                b0_desc + b0_off(ki),
                                txl.uint32(IDESC),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.ptx.pred(txl.uint32(1 if ki > 0 else 0)),
                            )
                        for ki in range(CH // 32):
                            txl.ptx[MMA](
                                d_addr,
                                a_desc + a_off(CH // 32 + ki),
                                b1_desc + b1_off(ki),
                                txl.uint32(IDESC),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.ptx.pred(txl.uint32(1)),
                            )

                    def mma_tile(bview, source=None, wait_full=True, extra=(), held=False):
                        if wait_full:
                            if source is None and held:
                                # The second stage of a pair: the wait on the arrival of mma_pair's own Task.
                                mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase), owns=())
                            elif source is None:
                                mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase), owns=weight_stage(sst.stage))
                            else:
                                mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase),
                                        owns=(weight_stage(sst.stage), source))
                                mk.give(launcher, sst.stage, owns=source)
                        mk.take(accumulator_free, tst.stage, at=(tst.stage, tst.phase ^ 1),
                                owns=accumulator(tst.stage))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mma_issue(bview)
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(weight_free, sst.stage, at=(sst.stage,),
                                owns=weight_stage(sst.stage), completion="tcgen05")
                        with txl.if_(tst.stage % 4 == 3), txl.then_():
                            mk.give(accumulator_ready, tst.stage, at=(tst.stage,),
                                    owns=(accumulator(tst.stage - 3, 4), *extra), completion="tcgen05")
                        sst.advance()
                        tst.advance()

                    def mma_pair(bview, source, extra=()):
                        with mk.task("persistent_mma_activation", 0):
                            mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase),
                                    owns=(weight_stage(sst.stage), weight_stage(sst.stage + 1), source))
                            mk.give(launcher, sst.stage, owns=source)
                        # The source's own arrive on the second stage's barrier, in a Task of its own, and the wait:
                        # the first take holds both stages, so neither carries bytes (records/alphamoe_fp8_blockscale_qwen3next/plan.md).
                        with mk.task("persistent_weight_pair_arrive", 0):
                            mk.give(weight_ready, sst.stage + 1, at=(sst.stage + 1,), owns=())
                        with mk.task("persistent_mma_activation", 0):
                            mma_tile(bview, wait_full=False)
                            mma_tile(bview, extra=extra, held=True)

                    def mma_tile_d(act_par, source=None, wait_full=True, held=False):
                        if wait_full:
                            if source is None and held:
                                # The second stage of a pair: the wait on the arrival of mma_pair's own Task.
                                mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase), owns=())
                            elif source is None:
                                mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase), owns=weight_stage(sst.stage))
                            else:
                                mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase),
                                        owns=(weight_stage(sst.stage), source))
                                mk.give(launcher, sst.stage, owns=source)
                        mk.take(accumulator_free, tst.stage, at=(tst.stage, tst.phase ^ 1),
                                owns=accumulator(tst.stage))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mma_issue_d(act_par)
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(weight_free, sst.stage, at=(sst.stage,),
                                owns=weight_stage(sst.stage), completion="tcgen05")
                        with txl.if_(tst.stage % 4 == 3), txl.then_():
                            mk.give(accumulator_ready, tst.stage, at=(tst.stage,),
                                    owns=accumulator(tst.stage - 3, 4), completion="tcgen05")
                        sst.advance()
                        tst.advance()

                    def mma_pair_d(act_par, source):
                        with mk.task("persistent_mma_activation", 0):
                            mk.take(weight_ready, sst.stage, at=(sst.stage, sst.phase),
                                    owns=(weight_stage(sst.stage), weight_stage(sst.stage + 1), source))
                            mk.give(launcher, sst.stage, owns=source)
                        # The source's own arrive on the second stage's barrier, in a Task of its own, and the wait:
                        # the first take holds both stages, so neither carries bytes (records/alphamoe_fp8_blockscale_qwen3next/plan.md).
                        with mk.task("persistent_weight_pair_arrive", 0):
                            mk.give(weight_ready, sst.stage + 1, at=(sst.stage + 1,), owns=())
                        with mk.task("persistent_mma_activation", 0):
                            mma_tile_d(act_par, wait_full=False)
                            mma_tile_d(act_par, held=True)

                    def peek_next(dst):
                        nst = _i32(ts.stage + 1)
                        nph = _i32(ts.phase)
                        with txl.if_(nst == TASK_RING), txl.then_():
                            txl.assign(nst, txl.int32(0))
                            txl.assign(nph, nph ^ 1)
                        wait_task_header(nst, nph)
                        load_task_header(dst, nst, 0)

                    def gu_mmas(expert):
                        gbuf = _i32(txl.int32(0))
                        with mk.task("persistent_mma_gate_up", (ts.stage, ts.phase, tst.stage, tst.phase)):
                            if not SHARED_B:
                                tk_m = _rng("mma-wait-b")
                                mk.take(scale_product_ready, gst.stage, at=(gst.stage, gst.phase),
                                        owns=R(b_gu.buf[gst.stage * KB:(gst.stage + 1) * KB, 0:NT, 0:BK]))
                                txl.assign(gbuf, gst.stage)
                                _rng_end(tk_m)
                            if SHARED_B:
                                prior = R(
                                    b_gu.buf[
                                        0:txl.Select(shared_input_uses >= 2, KB, 0),
                                        0:NT,
                                        0:BK,
                                    ]
                                )
                                mk.take(
                                    input_free,
                                    gst.stage,
                                    at=(gst.stage, gst.phase ^ 1),
                                    owns=prior,
                                )
                                mk.give(launcher, 5000, owns=prior)
                                mk.take(launcher, 5000, owns=R(b_gu.buf[gbuf * KB:(gbuf + 1) * KB, 0:NT, 0:BK]))
                            tk_m = _rng("mma-gu")
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            with txl.serial(0, KB) as kb:
                                mma_tile(
                                    b_gu[gbuf * KB + kb],
                                    gate_up_weight_source(expert, kb),
                                )
                            if not SHARED_B:
                                mk.give(input_free, gst.stage, at=(gst.stage,), owns=R(b_gu.buf[gbuf * KB:(gbuf + 1) * KB, 0:NT, 0:BK]), completion="tcgen05")
                                gst.advance()
                            else:
                                mk.give(
                                    input_free,
                                    gst.stage,
                                    at=(gst.stage,),
                                    owns=R(b_gu.buf[0:KB, 0:NT, 0:BK]),
                                    completion="tcgen05",
                                )
                                gst.advance()
                                txl.assign(shared_input_uses, shared_input_uses + 1)
                            _rng_end(tk_m)
                    if SHARED_B:
                        with mk.task("persistent_acquire_shared_input", 0):
                            mk.take(shared_input_ready, 0, at=(0, 0), owns=R(b_gu))
                            mk.give(launcher, 5000, owns=R(b_gu))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                    e_cur = _i32(txl.int32(-1))
                    e_nxt = _i32(txl.int32(-1))
                    wait_task_header(ts.stage, ts.phase)
                    load_task_header(e_cur, ts.stage, 0)
                    with txl.if_(e_cur >= 0), txl.then_():
                        gu_mmas(e_cur)
                    with txl.while_(e_cur >= 0):
                        peek_next(e_nxt)
                        with txl.if_(e_nxt >= 0), txl.then_():
                            gu_mmas(e_nxt)
                        tk_m = _rng("mma-wait-act")
                        if RANK_ACT:
                            with mk.task("persistent_mma_activation", 0):
                                mk.take(activation_ready, ast.stage, at=(ast.stage, ast.phase),
                                        owns=(activation_incoming(ast.stage),
                                              *activation_local_writes(ast.stage, access=R)))
                        else:
                            with mk.task("persistent_mma_activation", 0):
                                mk.take(activation_ready, ast.stage, at=(ast.stage, ast.phase),
                                        owns=R(b_act.buf[ast.stage:ast.stage + 1, 0:NT, 0:BK]))
                        ast.advance()
                        _rng_end(tk_m)
                        act_task = _Resumable("persistent_mma_activation", 0)
                        with act_task:
                            tk_m = _rng("mma-d")
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            if RANK_ACT:
                                if PAIR_D:
                                    # Each pair enters the Task itself, around its own arrive's Task.
                                    with act_task.paused(), txl.serial(0, HBC // 2) as _hp:
                                            mma_pair_d(
                                                par,
                                                down_weight_pair_source(
                                                    e_cur, rank * HBC + 2 * _hp
                                                ),
                                            )
                                else:
                                    with txl.serial(0, HBC) as _h:
                                        mma_tile_d(
                                            par,
                                            down_weight_source(
                                                e_cur, rank * HBC + _h
                                            ),
                                        )
                                mk.give(activation_free, par, at=(par,),
                                        owns=(*activation_local_writes(par, access=R), activation_incoming(par)),
                                        completion="tcgen05")
                            else:
                                # The last down accumulator's commit returns the slot's read share.
                                if PAIR_D:
                                    # Each pair enters the Task itself, around its own arrive's Task.
                                    with act_task.paused(), txl.serial(0, HBC // 2) as _hp:
                                            mma_pair(
                                                b_act[par],
                                                down_weight_pair_source(
                                                    e_cur, rank * HBC + 2 * _hp
                                                ),
                                                extra=(R(b_act.buf[par:par + txl.Select(_hp == HBC // 2 - 1, 1, 0), 0:NT, 0:BK]),),
                                            )
                                else:
                                    with txl.serial(0, HBC) as _h:
                                            mma_tile(
                                                b_act[par],
                                                down_weight_source(
                                                    e_cur, rank * HBC + _h
                                                ),
                                                extra=(R(b_act.buf[par:par + txl.Select(_h == HBC - 1, 1, 0), 0:NT, 0:BK]),),
                                            )
                        txl.assign(par, par ^ 1)
                        _rng_end(tk_m)
                        release_task(ts, True)
                        txl.assign(e_cur, e_nxt)
                    release_task(ts, True)
                    if SHARED_B:
                        for drain in range(2):
                            with mk.task("persistent_drain_shared_input", drain):
                                prior = R(
                                    b_gu.buf[
                                        0:txl.Select(
                                            shared_input_uses + drain >= 2,
                                            KB,
                                            0,
                                        ),
                                        0:NT,
                                        0:BK,
                                    ]
                                )
                                mk.take(
                                    input_free,
                                    gst.stage,
                                    at=(gst.stage, gst.phase ^ 1),
                                    owns=prior,
                                )
                                mk.give(launcher, 5000, owns=prior)
                            gst.advance()
                txl.ptx.barrier.cluster.wait()

        with quant_role:
            if TAGGED:
                txl.ptx.ld.relaxed.gpu.global_.u32(generation, sync_ctr.ptr_to([cta]))
            tq = tid - QUANT_WARP0 * 32
            ts = txl.PipelineState(TASK_RING, phase=0)
            gst = txl.PipelineState(2, phase=0)
            e = _i32(txl.int32(0))
            ntok = _i32(txl.int32(0))
            running = _i32(txl.int32(1))

            def gather_rows(gbuf, nrows, tok_of, item):
                """B rows n < nrows <- quantized global rows tok_of(n) (16-byte chunks, loads issued first)."""
                cch = tq % 8
                kbg = tq // 8

                for row_lane in range(NT):
                    if isinstance(nrows, int) and row_lane >= nrows:
                        continue
                    with txl.if_(tq == row_lane), txl.then_():
                        with txl.if_(txl.int32(row_lane) < nrows), txl.then_():
                            tokf = tok_of(txl.int32(row_lane))
                            # The row stays with the item Tile; its lanes read it after BAR_QUANT.
                            with item():
                                mk.take(global_row_ready, tokf, at=(tokf, generation),
                                        owns=global_quantized_row(tokf, R))
                with item():
                    txl.ptx.bar.sync(txl.uint32(BAR_QUANT), txl.uint32(NQUANT))
                wv = txl.alloc_local((4 * NT,), "uint32")
                xv2 = [txl.local_scalar("float32") for _ in range(2)]
                for n in range(NT):
                    if isinstance(nrows, int) and n >= nrows:
                        continue
                    cond = txl.int32(n) < nrows
                    with txl.if_(cond), txl.then_():
                        tok = tok_of(n)
                        with item():
                            txl.ptx.ld.global_.nc.v4.b32(wv[4 * n], wv[4 * n + 1], wv[4 * n + 2], wv[4 * n + 3],
                                                         xq_g.ptr_to([tok * (HID // 4) + kbg * 32 + cch * 4]))

                for half in range(2):
                    n = tq // KB + 8 * half
                    kb2 = tq % KB
                    txl.assign(xv2[half], txl.float32(0.0))
                    if isinstance(nrows, int) and 8 * half >= nrows:
                        continue
                    with txl.if_(n < nrows), txl.then_():
                        tok = tok_of(n)
                        with item():
                            txl.ptx.ld.global_.nc.f32(xv2[half], xs_g.ptr_to([tok * KB + kb2]))
                for n in range(NT):
                    if isinstance(nrows, int) and n >= nrows:
                        continue
                    with txl.if_(txl.int32(n) < nrows), txl.then_():
                        with item():
                            txl.ptx.st.shared.v4.b32(b_gu[gbuf * KB + kbg].ptr_to(n, cch * 16), wv[4 * n], wv[4 * n + 1], wv[4 * n + 2], wv[4 * n + 3])
                for half in range(2):
                    n = tq // KB + 8 * half
                    kb2 = tq % KB
                    with item():
                        txl.ptx.st.shared.f32(s_xs.ptr_to([gbuf, n * KB + kb2]), xv2[half])

            def publish_global_input_proxy(item):
                with item():
                    txl.ptx.fence.proxy.async_.shared__cta()

            def scale_products(gbuf, xbuf, item=None):
                """s_prod[gbuf][tile*KB + kb][n] = w1s[e][tile][kb] * xs[n][kb] for every row n."""
                for i in range((2 * KB * NT) // NQUANT):
                    idx = tq + NQUANT * i
                    tile = idx // (KB * NT)
                    rem = idx % (KB * NT)
                    kb2 = rem // NT
                    n2 = rem % NT
                    wv = txl.local_scalar(txl.f32)
                    load_task_payload(wv, ts.stage, W1_OFF + tile * KB + kb2, True)
                    if SHARED_B:
                        with mk.task("persistent_scale_product", (ts.stage, ts.phase, gbuf, idx)):
                            xs = R(s_xs[xbuf, n2 * KB + kb2:n2 * KB + kb2 + 1])
                            result = W(s_prod[gbuf, tile * KB + kb2, n2:n2 + 1])
                            mk.take(launcher, 7300, owns=xs)
                            mk.take(launcher, 7400, owns=result)
                            xv = txl.local_scalar(txl.f32)
                            txl.ptx.ld.shared.f32(xv, s_xs.ptr_to([xbuf, n2 * KB + kb2]))
                            txl.ptx.st.shared.f32(s_prod.ptr_to([gbuf, tile * KB + kb2, n2]), wv * xv)
                            mk.give(launcher, 7300, owns=xs)
                            mk.give(launcher, 7400, owns=result)
                    else:
                        with item():
                            xv = txl.local_scalar(txl.f32)
                            txl.ptx.ld.shared.f32(xv, s_xs.ptr_to([xbuf, n2 * KB + kb2]))
                            txl.ptx.st.shared.f32(s_prod.ptr_to([gbuf, tile * KB + kb2, n2]), wv * xv)

            if GLOBAL_Q and not FIRST_TILE:
                tk_q = _rng("q-quant")
                for r_ in range(ROWS_PER_CTA):
                    row = cta + G * r_
                    with txl.if_(row < M), txl.then_():
                        quant_unit_T(
                            8, txl.int32(0), tq // 8, txl.int32(0), row, tq % 8, to_global=True
                        )
                    with mk.task("persistent_join_global_row", (r_, tq)):
                        mk.take(rows_join, 0, at=(BAR_ROWS,), owns=())
                _rng_end(tk_q)

            if SHARED_B:
                tk_q = _rng("q-quant")
                prologue_quant(tq)
                with mk.task("persistent_acquire_input_scales", 0):
                    mk.take(shared_input_ready, 0, at=(0, 0), owns=R(s_xs))
                    mk.give(launcher, 7300, owns=R(s_xs))
                _rng_end(tk_q)
                with txl.while_(running == 1):
                    read_task(ts, e, ntok)
                    with txl.if_(e < 0):
                        with txl.then_():
                            txl.assign(running, txl.int32(0))
                        with txl.else_():
                            tk_q = _rng("q-prod")
                            with mk.task("persistent_acquire_scale_storage", (gst.stage, gst.phase)):
                                mk.take(scale_product_free, gst.stage, at=(gst.stage, gst.phase ^ 1),
                                        owns=scale_product_fragment(gst.stage))
                                mk.give(launcher, 7400, owns=scale_product_fragment(gst.stage))
                            scale_products(_i32(gst.stage), txl.int32(0))
                            txl.ptx.bar.sync(txl.uint32(BAR_QUANT), txl.uint32(NQUANT))
                            with mk.task("persistent_publish_scale_products", (gst.stage, gst.phase)):
                                mk.take(launcher, 7400, owns=scale_product_fragment(gst.stage))
                                with txl.if_(lane == 0), txl.then_():
                                    mk.give(scale_product_ready, gst.stage, at=(gst.stage,),
                                            owns=scale_product_warp(gst.stage))
                            gst.advance()
                            _rng_end(tk_q)
                    release_task(ts, False)
            else:
                # Used only by permission metadata; dead after marker erasure.
                input_reclaims = txl.local_scalar("int32", init=0)

                def quant_item():
                    # One Tile of the quantizer warps per item (input_reclaims counts the items):
                    # it owns the item's B buffer, scales and scale products, and its lanes'
                    # accesses are ordered at BAR_QUANT inside it.
                    return mk.task("persistent_quantize_item", input_reclaims)

                def begin_item(gbuf, reads_input=False):
                    with quant_item():
                        mk.take(launcher, 7604, owns=(W(b_gu.buf[gbuf * KB:(gbuf + 1) * KB, 0:NT, 0:BK]),
                                                      W(s_xs[gbuf, 0:NT * KB]),
                                                      W(s_prod[gbuf, 0:2 * KB, 0:NT])))
                        if reads_input:
                            # The first item quantizes its rows straight from the input.
                            mk.take(launcher, 7601, owns=R(hidden))

                def publish_item(gbuf, reads_input=False):
                    # Each warp's lane 0 hands its quarter of the B buffer and of the products to
                    # bq_full; the scales stay with the quantizer warps.
                    with quant_item():
                        txl.ptx.bar.sync(txl.uint32(BAR_QUANT), txl.uint32(NQUANT))
                        with txl.if_(lane == 0), txl.then_():
                            mk.give(scale_product_ready, gst.stage, at=(gst.stage,),
                                    owns=(W(b_gu.buf[gbuf * KB + (KB // 4) * (tq // 32):
                                                     gbuf * KB + (KB // 4) * (tq // 32 + 1), 0:NT, 0:BK]),
                                          W(s_prod[gbuf, (KB // 2) * (tq // 32):(KB // 2) * (tq // 32 + 1), 0:NT])))
                        mk.give(launcher, 7604, owns=W(s_xs[gbuf, 0:NT * KB]))
                        if reads_input:
                            mk.give(launcher, 7601, owns=R(hidden))

                def quantize_item():
                    gbuf = _i32(gst.stage)
                    tk_q = _rng("q-wait-bempty")
                    with mk.task("persistent_reclaim_gathered_input", (gst.stage, gst.phase)):
                        region = W(b_gu.buf[gbuf * KB:gbuf * KB + txl.Select(input_reclaims > 0, KB, 0), 0:NT, 0:BK])
                        mk.take(input_free, gst.stage, at=(gst.stage, gst.phase ^ 1), owns=region)
                        # The MMA read the buffer through the async proxy; this fence after the observed
                        # completion orders the gather's generic rewrite, so the Tile returns it after.
                        # The original fences after the prod_empty wait (records/alphamoe_fp8_blockscale_qwen3next/plan.md).
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.give(launcher, 7604, owns=region)
                    txl.assign(input_reclaims, input_reclaims + 1)
                    with mk.task("persistent_reclaim_scale_products", (gst.stage, gst.phase)):
                        products = W(s_prod[gbuf, 0:txl.Select(input_reclaims > 1, 2 * KB, 0), 0:NT])
                        mk.take(scale_product_free, gst.stage, at=(gst.stage, gst.phase ^ 1), owns=products)
                        mk.give(launcher, 7604, owns=products)
                    _rng_end(tk_q)
                    tk_q = _rng("q-gather")
                    begin_item(gbuf)

                    def tok_of(n):
                        t_ = txl.local_scalar(txl.i32)
                        load_task_payload(t_, ts.stage, TOK_OFF + n)
                        return t_

                    gather_rows(gbuf, ntok, tok_of, quant_item)
                    if FIRST_TILE:
                        wait_task_full(ts.stage, ts.phase)
                    with quant_item():
                        txl.ptx.bar.sync(txl.uint32(BAR_QUANT), txl.uint32(NQUANT))
                    scale_products(gbuf, gbuf, quant_item)
                    publish_global_input_proxy(quant_item)
                    publish_item(gbuf)
                    gst.advance()
                    _rng_end(tk_q)

                first_q = _i32(txl.int32(1))
                with txl.while_(running == 1):
                    if FIRST_TILE:
                        # The token list (task_tok) is published before the scheduler's global scale
                        # loads; task_full (scales) is only required by scale_products below.
                        wait_task_token(ts.stage, ts.phase)
                        load_task_header(e, ts.stage, 0)
                        load_task_header(ntok, ts.stage, 2)
                    else:
                        read_task(ts, e, ntok)
                    with txl.if_(e < 0):
                        with txl.then_():
                            if FIRST_TILE:
                                wait_task_full(ts.stage, ts.phase)
                            txl.assign(running, txl.int32(0))
                        with txl.else_():
                            with txl.if_(first_q == 1):
                                with txl.then_():
                                    tk_q = _rng("q-quant0")
                                    begin_item(0, reads_input=True)
                                    first_item_quant(ts.stage, ntok, quant_item)
                                    if FIRST_TILE:
                                        wait_task_full(ts.stage, ts.phase)
                                    with quant_item():
                                        txl.ptx.bar.sync(txl.uint32(BAR_QUANT), txl.uint32(NQUANT))
                                    scale_products(_i32(gst.stage), _i32(gst.stage), quant_item)
                                    publish_global_input_proxy(quant_item)
                                    publish_item(0, reads_input=True)
                                    gst.advance()
                                    _rng_end(tk_q)
                                with txl.else_():
                                    quantize_item()
                            txl.assign(first_q, txl.int32(0))
                    release_task(ts, False)
            txl.ptx.barrier.cluster.wait()

        with math_role:
            if TAGGED:
                txl.ptx.ld.relaxed.gpu.global_.u32(generation, sync_ctr.ptr_to([cta]))
            mw = warp - MATH_WARP0
            tm = mw * 32 + lane
            is_gate = mw < 2
            ch_l = tm % CH
            tst = txl.PipelineState(NTB, phase=0)
            ts = txl.PipelineState(TASK_RING, phase=0)
            gst = txl.PipelineState(2, phase=0)
            xst = txl.PipelineState(2, phase=0)
            e = _i32(txl.int32(0))
            ntok = _i32(txl.int32(0))
            if RANK_ACT:
                items = _i32(txl.int32(0))
            acc = txl.alloc_local((NT,), "float32")
            pv = txl.alloc_local((4 * NT,), "float32")
            acts = txl.alloc_local((NT,), "float32")
            hv = txl.alloc_local((NT,), "float32")

            def named_bar():
                txl.ptx.bar.sync(txl.uint32(BAR_MATH), txl.uint32(NMATH))

            def drain_quad_payload(nblk, extra=()):
                s0 = _i32(tst.stage)
                mk.take(accumulator_ready, s0 + 3, at=(s0 + 3, tst.phase),
                        owns=(accumulator(s0, 4, mw * 32, 32), *extra))
                if extra:
                    # This warp's lanes keep the read share until the slot's next write.
                    mk.give(launcher, 5001, owns=extra)
                for _ in range(4):
                    tst.advance()
                txl.ptx.tcgen05.fence__after_thread_sync()
                taddr = tmem_base + txl.cast(s0, "uint32") * txl.uint32(NT)
                if nblk == NT:
                    txl.ptx[TMEM_LD64](*[pv[i] for i in range(4 * NT)], taddr)
                else:
                    for q in range(4):
                        txl.ptx[f"tcgen05.ld.sync.aligned.32x32b.x{nblk}.b32"](
                            *[pv[q * NT + i] for i in range(nblk)], taddr + txl.uint32(q * NT)
                        )
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    for q in range(4):
                        mk.give(accumulator_free, s0 + q, at=(s0 + q,),
                                owns=accumulator(s0 + q, 1, mw * 32, 32))

            def drain_quad(nblk=NT, extra=()):
                with mk.task("persistent_drain_quad", (tst.stage, tst.phase)):
                    drain_quad_payload(nblk, extra)

            def promote(gbuf, prow, off, nblk):
                for q4 in range(nblk // 4):
                    x0 = txl.local_scalar(txl.f32)
                    x1 = txl.local_scalar(txl.f32)
                    x2 = txl.local_scalar(txl.f32)
                    x3 = txl.local_scalar(txl.f32)
                    txl.ptx.ld.shared.v4.f32(x0, x1, x2, x3, s_prod.ptr_to([gbuf, prow, 4 * q4]))
                    if M in (16, 64, 128):
                        pair01 = txl.local_scalar("uint64")
                        pair23 = txl.local_scalar("uint64")
                        txl.ptx.fma.rn.f32x2(
                            pair01,
                            txl.cuda.make_float2(pv[off + 4 * q4], pv[off + 4 * q4 + 1]),
                            txl.cuda.make_float2(x0, x1),
                            txl.cuda.make_float2(acc[4 * q4], acc[4 * q4 + 1]),
                        )
                        txl.ptx.fma.rn.f32x2(
                            pair23,
                            txl.cuda.make_float2(pv[off + 4 * q4 + 2], pv[off + 4 * q4 + 3]),
                            txl.cuda.make_float2(x2, x3),
                            txl.cuda.make_float2(acc[4 * q4 + 2], acc[4 * q4 + 3]),
                        )
                        txl.ptx.mov.b64(acc[4 * q4], acc[4 * q4 + 1], pair01)
                        txl.ptx.mov.b64(acc[4 * q4 + 2], acc[4 * q4 + 3], pair23)
                    else:
                        txl.assign(acc[4 * q4], acc[4 * q4] + pv[off + 4 * q4] * x0)
                        txl.assign(acc[4 * q4 + 1], acc[4 * q4 + 1] + pv[off + 4 * q4 + 1] * x1)
                        txl.assign(acc[4 * q4 + 2], acc[4 * q4 + 2] + pv[off + 4 * q4 + 2] * x2)
                        txl.assign(acc[4 * q4 + 3], acc[4 * q4 + 3] + pv[off + 4 * q4 + 3] * x3)

            def gu_drain(nblk):
                with mk.task("persistent_drain_scaled_products", (gst.stage, gst.phase, mw)):
                    tk_w = _rng("m-wait-b")
                    product_half = txl.Select(is_gate, txl.int32(0), txl.int32(KB))
                    product_reads = R(s_prod[gst.stage, product_half:product_half + KB, 0:nblk])
                    unused_products = W(s_prod[gst.stage, product_half:product_half + txl.Select(mw % 2 == 0, KB, 0), nblk:NT])
                    mk.take(scale_product_ready, gst.stage, at=(gst.stage, gst.phase), owns=(product_reads, unused_products))
                    gbuf = _i32(gst.stage)
                    _rng_end(tk_w)
                    tk_w = _rng("m-gu")
                    for t_ in range(nblk):
                        txl.assign(acc[t_], txl.float32(0.0))
                    tile_row = txl.Select(is_gate, txl.int32(0), txl.int32(KB))
                    with txl.serial(0, KB // 4) as kk:
                        drain_quad_payload(NT if M == 16 else nblk)
                        for q in range(4):
                            promote(gbuf, tile_row + 4 * kk + q, q * NT, nblk)
                    txl.cuda.warp_sync()
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(scale_product_free, gst.stage, at=(gst.stage,), owns=(product_reads, unused_products))
                    gst.advance()
                    _rng_end(tk_w)

            def swiglu_exchange_rank(par, slot, acts_dst, nblk):
                with mk.task("persistent_activation", 0):
                    """Exchange half-amax values, quantize owned channels once, and exchange fp8 slices.
                    `slot` is the task slot of this item; the epilogue scales land in `acts_dst`."""
                    tk_w = _rng("m-swiglu")
                    scratch = (W(up_values[0:CH, 0:nblk]), W(s_amax[0:nblk, 0:2]),
                               W(s_scl[0:nblk, 0:2]), W(s_amx[par, rank, 0:nblk]))
                    mk.take(launcher, 8000, owns=scratch)
                    with txl.if_(items >= txl.int32(2)), txl.then_():
                        mk.take(
                            activation_free,
                            par,
                            at=(par, xst.phase ^ 1),
                            owns=activation_local_writes(par, access=R),
                        )


                        txl.ptx.tcgen05.fence__after_thread_sync()
                    with txl.if_(tm == 0), txl.then_():
                        mk.give(amax_exchange, par, at=(par,), owns=(), completion="target", tx=nblk * 4)
                        mk.give(activation_exchange, par, at=(par,), owns=(), completion="target", tx=nblk * CH)

                    with txl.if_(txl.Not(is_gate)), txl.then_():
                        for q4 in range(nblk // 4):
                            txl.ptx.st.shared.v4.f32(s_up_ptr(ch_l, 4 * q4), acc[4 * q4], acc[4 * q4 + 1], acc[4 * q4 + 2], acc[4 * q4 + 3])
                    named_bar()
                    # The Task armed the amax exchange; its wait is the next occurrence's (a give and its take belong
                    # to different Tile occurrences). The math threads' barrier orders their accesses before the
                    # returns to the launch.
                    held = scratch + (*activation_local_writes(par, active=items >= 2, access=R),)
                    mk.give(launcher, 8200, owns=held)
                with mk.task("persistent_activation_amax", 0):
                    mk.take(launcher, 8200, owns=held)
                    with txl.if_(is_gate), txl.then_():
                        for q4 in range(nblk // 4):
                            u4 = [txl.local_scalar(txl.f32) for _ in range(4)]
                            txl.ptx.ld.shared.v4.f32(u4[0], u4[1], u4[2], u4[3], s_up_ptr(ch_l, 4 * q4))
                            for q in range(4):
                                t_ = 4 * q4 + q
                                ex = txl.local_scalar(txl.f32)
                                txl.ptx.ex2.approx.ftz.f32(ex, acc[t_] * txl.float32(-LOG2E))
                                sig = txl.local_scalar(txl.f32)
                                txl.ptx.rcp.approx.ftz.f32(sig, ex + txl.float32(1.0))
                                txl.assign(hv[t_], acc[t_] * sig * u4[q])
                        for t_ in range(nblk):
                            am = txl.local_scalar(txl.f32)
                            txl.ptx.redux_sync.max.abs.f32(am, hv[t_], txl.uint32(0xFFFFFFFF))
                            with txl.if_(lane == 0), txl.then_():
                                txl.ptx.st.shared.f32(s_amax.ptr_to([t_, mw]), am)
                    named_bar()
                    # The peer's idle warp releases slot `par` once the peer consumed our item k-2 push
                    # and its down MMAs finished reading the activation slot (see idle_role).
                    mk.take(
                        activation_slot_free,
                        par * CS + rank,
                        at=(par, xst.phase ^ 1),
                        owns=(*activation_remote_writes(par), activation_source(par, active=items >= 2)),
                    )
                    # The first two slots come from launch. A reused slot's two shares return
                    # separately, from the down MMAs (act_empty) and from the peer once our bulk copy
                    # out of it completed (xchg_free); together they are the whole slot again.
                    mk.give(
                        launcher,
                        8100,
                        owns=(*activation_local_writes(par, active=items >= 2, access=R),
                              activation_source(par, active=items >= 2)),
                    )
                    mk.take(launcher, 8100, owns=activation_local_writes(par))
                    with txl.if_(txl.And(mw == 0, lane < nblk)), txl.then_():
                        am0 = txl.local_scalar(txl.f32)
                        am1 = txl.local_scalar(txl.f32)
                        txl.ptx.ld.shared.v2.f32(am0, am1, s_amax.ptr_to([lane, 0]))
                        am = _f32(txl.max(am0, am1))
                        txl.ptx.st.shared.f32(s_amx.ptr_to([par, rank, lane]), am)
                        txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.f32(
                            remote_u32(s_amx.ptr_to([par, rank, lane]), peer), am,
                            remote_u32(afull.ptr_to([par]), peer),
                        )
                        mk.give(amax_exchange, par, at=(par,), completion="target",
                                owns=W(s_amx[par, rank, lane:lane + 1], ctas=(peer, peer + 1)))
                    mk.take(amax_exchange, par, at=(par, xst.phase), owns=amax_incoming(par))
                    named_bar()
                    with txl.if_(txl.And(mw == 0, lane < nblk)), txl.then_():
                        am0 = txl.local_scalar(txl.f32)
                        am1 = txl.local_scalar(txl.f32)
                        txl.ptx.ld.shared.f32(am0, s_amx.ptr_to([par, rank, lane]))
                        txl.ptx.ld.shared.f32(am1, s_amx.ptr_to([par, peer, lane]))
                        am = _f32(txl.max(am0, am1))
                        sc = _f32(txl.max(am, txl.float32(1.0e-8)) * txl.float32(INV_FP8_MAX))
                        txl.ptx.st.shared.v2.f32(s_scl.ptr_to([lane, 0]), sc, sc)
                    named_bar()




                    txl.ptx.fence.proxy.async_.shared__cta()
                    col = ch_l
                    scs = txl.alloc_local((NT,), txl.f32)
                    rcps = txl.alloc_local((NT,), txl.f32)
                    qbs = txl.alloc_local((NT,), txl.u16)
                    for t_ in range(nblk):
                        txl.ptx.ld.shared.v2.f32(scs[t_], acts_dst[t_], s_scl.ptr_to([t_, 0]))
                    with txl.if_(is_gate), txl.then_():
                        for t_ in range(nblk):
                            txl.ptx.rcp.approx.ftz.f32(rcps[t_], scs[t_])
                        for t_ in range(nblk):
                            rerr = txl.local_scalar(txl.f32)
                            txl.ptx[FMA_F32](rerr, txl.float32(0.0) - scs[t_], rcps[t_], txl.float32(1.0))
                            txl.ptx[FMA_F32](rcps[t_], rerr, rcps[t_], rcps[t_])
                        for t_ in range(nblk):
                            txl.ptx.cvt.rn.satfinite.e4m3x2.f32(qbs[t_], txl.float32(0.0), hv[t_] * rcps[t_])
                        for t_ in range(nblk):
                            w0 = _u32(txl.cast(qbs[t_], "uint32"))
                            w1 = txl.local_scalar(txl.u32)
                            txl.ptx.shfl_sync.down.b32(w1, w0, txl.uint32(1), txl.uint32(0x1F), txl.uint32(0xFFFFFFFF))
                            txl.assign(w0, txl.bitwise_or(w0, txl.shift_left(w1, txl.uint32(8))))
                            txl.ptx.shfl_sync.down.b32(w1, w0, txl.uint32(2), txl.uint32(0x1F), txl.uint32(0xFFFFFFFF))
                            txl.assign(w0, txl.bitwise_or(w0, txl.shift_left(w1, txl.uint32(16))))
                            with txl.if_(lane % 4 == 0), txl.then_():
                                txl.ptx.st.shared.b32(b_act[par * CS + rank].ptr_to(t_, col), w0)
                        for t_ in range(nblk, NT):
                            with txl.if_(lane % 4 == 0), txl.then_():
                                txl.ptx.st.shared.b32(b_act[par * CS + rank].ptr_to(t_, col), txl.uint32(0))
                                txl.ptx.st.shared.b32(b_act[par * CS + peer].ptr_to(t_, col), txl.uint32(0))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    named_bar()
                    # The bulk copy reads the slice in place until the peer's barrier completes: the
                    # send task carries one read share of those rows into the exchange, apart from the
                    # down MMAs' share.
                    mk.give(launcher, 8101, owns=(*activation_local_writes(par), activation_remote_writes(par)[0],
                                                 amax_incoming(par)))
                    mk.give(launcher, 8000, owns=scratch)
                with mk.task("persistent_send_activation", 0):
                    with txl.if_(tm == 0), txl.then_():
                        mk.take(launcher, 8101, owns=(activation_source(par), activation_remote_writes(par)[0]))
                        r_bar = remote_u32(actfull.ptr_to([par]), peer)
                        src = b_act[par * CS + rank].ptr_to(0, 0)
                        txl.ptx[BULK_S2C](remote_u32(src, peer), src, txl.uint32(nblk * CH), r_bar)
                        mk.give(activation_exchange, par, at=(par,), completion="target",
                                owns=(activation_remote_writes(par)[0], activation_source(par)))
                # The activation exchange's wait, after the Task that armed it and the send.
                with mk.task("persistent_activation_recv", 0):
                    mk.take(launcher, 8101, owns=(*activation_local_writes(par, access=R), amax_incoming(par)))
                    mk.take(activation_exchange, par, at=(par, xst.phase),
                            owns=(activation_incoming(par), activation_source_at_peer(par)))
                    named_bar()
                    with txl.if_(tm == 0), txl.then_():
                        mk.give(activation_ready, par, at=(par,),
                                owns=(amax_incoming(par), activation_incoming(par),
                                      *activation_local_writes(par, access=R), activation_source_at_peer(par)))
                    _rng_end(tk_w)

            def swiglu_exchange_legacy(par, slot, acts_dst, nblk):
                """Legacy fp32 slice exchange used on shapes where paired timing favors it."""
                tk_w = _rng("m-swiglu")
                with txl.if_(tm == 0), txl.then_():
                    hvfull.arrive(par, tx_count=nblk * CH * 4)

                with txl.if_(txl.Not(is_gate)), txl.then_():
                    for q4 in range(nblk // 4):
                        txl.ptx.st.shared.v4.f32(
                            s_up_ptr(ch_l, 4 * q4),
                            acc[4 * q4],
                            acc[4 * q4 + 1],
                            acc[4 * q4 + 2],
                            acc[4 * q4 + 3],
                        )
                named_bar()
                with txl.if_(is_gate), txl.then_():
                    for q4 in range(nblk // 4):
                        u4 = [txl.local_scalar("float32") for _ in range(4)]
                        txl.ptx.ld.shared.v4.f32(u4[0], u4[1], u4[2], u4[3], s_up_ptr(ch_l, 4 * q4))
                        for q in range(4):
                            t_ = 4 * q4 + q
                            ex = txl.local_scalar("float32")
                            txl.ptx.ex2.approx.ftz.f32(ex, acc[t_] * txl.float32(-LOG2E))
                            sig = txl.local_scalar("float32")
                            txl.ptx.rcp.approx.ftz.f32(sig, ex + txl.float32(1.0))
                            txl.assign(hv[t_], acc[t_] * sig * u4[q])
                    # The peer's idle warp releases s_hvx slot `par` once the peer consumed our
                    # item k-2 push (see idle_role).
                    cluster_wait(hvfree, par, xst.phase ^ 1)
                    r_dst = remote_u32(s_hvx.ptr_to([par, ch_l, 0]), peer)
                    r_bar = remote_u32(hvfull.ptr_to([par]), peer)
                    for q4 in range(nblk // 4):
                        txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v4.f32(
                            r_dst + txl.uint32(16 * q4),
                            hv[4 * q4],
                            hv[4 * q4 + 1],
                            hv[4 * q4 + 2],
                            hv[4 * q4 + 3],
                            r_bar,
                        )
                with txl.if_(txl.Not(is_gate)), txl.then_():
                    cluster_wait(hvfull, par, xst.phase)
                    for q4 in range(nblk // 4):
                        txl.ptx.ld.shared.v4.f32(
                            hv[4 * q4],
                            hv[4 * q4 + 1],
                            hv[4 * q4 + 2],
                            hv[4 * q4 + 3],
                            s_hvx.ptr_to([par, ch_l, 4 * q4]),
                        )
                for t_ in range(nblk):
                    am = txl.local_scalar("float32")
                    txl.ptx.redux_sync.max.abs.f32(am, hv[t_], txl.uint32(0xFFFFFFFF))
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.st.shared.f32(s_amax.ptr_to([t_, mw]), am)
                named_bar()
                with txl.if_(txl.And(mw == 0, lane < nblk)), txl.then_():
                    am0 = txl.local_scalar("float32")
                    am1 = txl.local_scalar("float32")
                    am2 = txl.local_scalar("float32")
                    am3 = txl.local_scalar("float32")
                    txl.ptx.ld.shared.v4.f32(am0, am1, am2, am3, s_amax.ptr_to([lane, 0]))
                    am = _f32(txl.max(txl.max(am0, am1), txl.max(am2, am3)))
                    sc = _f32(txl.max(am, txl.float32(1.0e-8)) * txl.float32(INV_FP8_MAX))
                    txl.ptx.st.shared.v2.f32(s_scl.ptr_to([lane, 0]), sc, sc)
                # Each warp's read share of the slot (fresh from the launch, or returned by its
                # drain of the slot's last down accumulator) goes to the writing Tile here.
                with mk.task("persistent_return_activation_slot", (par, mw)):
                    share = R(b_act.buf[par:par + 1, 0:NT, 0:BK])
                    mk.take(launcher, 5001, owns=share)
                    mk.give(activation_join, 0, at=(BAR_MATH,), owns=share)
                with mk.task("persistent_write_activation", par):
                    mk.take(activation_join, 0, at=(BAR_MATH,), owns=W(b_act.buf[par:par + 1, 0:NT, 0:BK]))

                txl.ptx.fence.proxy.async_.shared__cta()
                col = txl.Select(is_gate, rank * CH, peer * CH) + ch_l
                scs = txl.alloc_local((NT,), "float32")
                rcps = txl.alloc_local((NT,), "float32")
                qbs = txl.alloc_local((NT,), "uint16")
                for t_ in range(nblk):
                    txl.ptx.ld.shared.v2.f32(scs[t_], acts_dst[t_], s_scl.ptr_to([t_, 0]))
                for t_ in range(nblk):
                    txl.ptx.rcp.approx.ftz.f32(rcps[t_], scs[t_])
                for t_ in range(nblk):
                    rerr = txl.local_scalar("float32")
                    txl.ptx[FMA_F32](rerr, txl.float32(0.0) - scs[t_], rcps[t_], txl.float32(1.0))
                    txl.ptx[FMA_F32](rcps[t_], rerr, rcps[t_], rcps[t_])
                for t_ in range(nblk):
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(
                        qbs[t_], txl.float32(0.0), hv[t_] * rcps[t_]
                    )
                with mk.task("persistent_write_activation", par):
                    for t_ in range(nblk):
                        txl.ptx.st.shared.u8(
                            b_act[par].ptr_to(t_, col), txl.cast(qbs[t_], "uint8")
                        )
                    for t_ in range(nblk, NT):
                        txl.ptx.st.shared.u8(b_act[par].ptr_to(t_, col), txl.uint8(0))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    named_bar()
                    with txl.if_(tm == 0), txl.then_():
                        mk.give(activation_ready, par, at=(par,), owns=W(b_act.buf[par:par + 1, 0:NT, 0:BK]))
                _rng_end(tk_w)

            def d_epilogue():
                mask_w = _u32(txl.uint32(0))
                if SHARED_B:
                    load_task_header(mask_w, ts.stage, 3, True)

                def quad_loop(nblk):
                    routes = txl.alloc_local((nblk,), "int32")
                    for t_ in range(nblk):
                        load_task_payload(routes[t_], ts.stage, RID_OFF + t_)
                    with txl.serial(0, HBC // 4) as hh:
                        if RANK_ACT:
                            drain_quad()
                        else:
                            # The drained item's slot: the next item's swiglu already advanced xst.
                            drained_slot = txl.Select(e_nxt >= 0, xst.stage, xst.stage ^ 1)
                            drain_quad(extra=(R(b_act.buf[drained_slot:drained_slot + txl.Select(hh == HBC // 4 - 1, 1, 0),
                                                          0:NT, 0:BK]),))
                        w2s4 = [txl.local_scalar("float32") for _ in range(4)]
                        for q in range(4):
                            load_task_payload(w2s4[q], ts.stage, W2_OFF + rank * HBC + 4 * hh + q, True)
                        if TAGGED:
                            for pair in range(2):
                                h_pair = (rank * HBC + 4 * hh) // 2 + pair
                                for t_ in range(nblk):
                                    if SHARED_B:
                                        valid = txl.local_scalar(
                                            "bool",
                                            init=txl.bitwise_and(
                                                txl.shift_right(mask_w, txl.uint32(t_)),
                                                txl.uint32(1),
                                            )
                                            != 0,
                                        )
                                    else:
                                        valid = txl.local_scalar("bool", init=t_ < ntok)
                                    payload = txl.local_scalar("uint32")
                                    lo = _f32(
                                        pv[(2 * pair) * NT + t_] * (w2s4[2 * pair] * acts[t_])
                                    )
                                    hi = _f32(
                                        pv[(2 * pair + 1) * NT + t_]
                                        * (w2s4[2 * pair + 1] * acts[t_])
                                    )
                                    txl.ptx.cvt.rn.bf16x2.f32(payload, hi, lo)
                                    record = txl.local_scalar("uint64")
                                    txl.ptx.mov.b64(record, payload, generation)
                                    txl.ptx.st.relaxed.gpu.global_.u64(
                                        out.ptr_to([routes[t_] * (HID // 2) + h_pair * BM + tm]),
                                        record,
                                        pred=valid,
                                    )
                        else:
                            for q in range(4):
                                h = rank * HBC + 4 * hh + q
                                for t_ in range(nblk):
                                    valid = txl.local_scalar("bool", init=t_ < ntok)
                                    value = txl.local_scalar(txl.u16)
                                    txl.ptx.cvt.rn.bf16.f32(value, pv[q * NT + t_] * (w2s4[q] * acts[t_]))
                                    # One Tile of the math warps keeps every route output until the
                                    # final BAR_MATH, after which thread 0 publishes them.
                                    with mk.task("persistent_untagged_routes", 0):
                                        fragment = W(out[routes[t_] * HID + h * BM + tm:
                                            routes[t_] * HID + h * BM + tm + txl.Select(valid, 1, 0)])
                                        mk.take(launcher, 7712, owns=fragment)
                                        txl.ptx.st.global_.u16(out.ptr_to([routes[t_] * HID + h * BM + tm]), value, pred=valid)
                                        mk.permission.collect(routes_written, fragment)

                if SHARED_B:
                    quad_loop(M)
                else:
                    with txl.if_(ntok <= 4):
                        with txl.then_():
                            quad_loop(4)
                        with txl.else_():
                            if M == 128:
                                with txl.if_(ntok <= 8):
                                    with txl.then_():
                                        quad_loop(8)
                                    with txl.else_():
                                        quad_loop(NT)
                            else:
                                quad_loop(NT)

            def peek_next(dst):
                nst = _i32(ts.stage + 1)
                nph = _i32(ts.phase)
                with txl.if_(nst == TASK_RING), txl.then_():
                    txl.assign(nst, txl.int32(0))
                    txl.assign(nph, nph ^ 1)
                wait_task_header(nst, nph)
                load_task_header(dst, nst, 0)

            if SHARED_B:
                tk_w = _rng("m-quant")
                prologue_quant(128 + tm)
                _rng_end(tk_w)
            acts_n = txl.alloc_local((NT,), "float32")
            for t_ in range(NT):
                txl.assign(acts_n[t_], txl.float32(0.0))
            e_nxt = _i32(txl.int32(-1))
            ntok_n = _i32(txl.int32(0))

            def swiglu(slot, acts_dst, nblk):
                """SwiGLU + activation exchange of the item whose gate/up sums are in `acc`."""
                par = _i32(xst.stage)
                if RANK_ACT:
                    swiglu_exchange_rank(par, slot, acts_dst, nblk)
                else:
                    swiglu_exchange_legacy(par, slot, acts_dst, nblk)
                xst.advance()
                if RANK_ACT:
                    txl.assign(items, items + txl.int32(1))

            def process_gu(slot, count, acts_dst):
                if SHARED_B:
                    gu_drain(M)
                    swiglu(slot, acts_dst, M)
                else:
                    with txl.if_(count <= 4):
                        with txl.then_():
                            gu_drain(4)
                            swiglu(slot, acts_dst, 4)
                        with txl.else_():
                            if M == 128:
                                with txl.if_(count <= 8):
                                    with txl.then_():
                                        gu_drain(8)
                                        swiglu(slot, acts_dst, 8)
                                    with txl.else_():
                                        gu_drain(NT)
                                        swiglu(slot, acts_dst, NT)
                            else:
                                gu_drain(NT)
                                swiglu(slot, acts_dst, NT)

            txl.ptx.barrier.cluster.wait()
            read_task(ts, e, ntok)
            with txl.if_(e >= 0), txl.then_():
                process_gu(ts.stage, ntok, acts)
            with txl.while_(e >= 0):
                nst = _i32(ts.stage + 1)
                nph = _i32(ts.phase)
                with txl.if_(nst == TASK_RING), txl.then_():
                    txl.assign(nst, txl.int32(0))
                    txl.assign(nph, nph ^ 1)
                wait_task_full(nst, nph)
                load_task_header(e_nxt, nst, 0)
                load_task_header(ntok_n, nst, 2)
                with txl.if_(e_nxt >= 0), txl.then_():
                    process_gu(nst, ntok_n, acts_n)
                tk_w = _rng("m-d")
                d_epilogue()
                _rng_end(tk_w)
                release_task(ts, False)
                txl.assign(e, e_nxt)
                txl.assign(ntok, ntok_n)
                for t_ in range(NT):
                    txl.assign(acts[t_], acts_n[t_])
            release_task(ts, False)
            if not TAGGED:
                with mk.task("persistent_untagged_routes", 0):
                    named_bar()
                    with txl.if_(tm == 0), txl.then_():
                        mk.give(routes_done, 0, at=(PRODUCERS_DONE, epoch * txl.uint32(G)), owns=routes_written)

        txl.cuda.cta_sync()
        if M == 8:
            with txl.if_(warp == 1), txl.then_():
                txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                    tmem_base, txl.uint32(TMEM_COLS)
                )
        if M >= 8:
            if TAGGED:
                with txl.if_(warp < 3), txl.then_():
                    txl.ptx.ld.relaxed.gpu.global_.u32(generation, sync_ctr.ptr_to([cta]))
            finalize_routes(tid, NTHREADS, True)
        if M != 8:
            with txl.if_(warp == 1), txl.then_():
                txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                    tmem_base, txl.uint32(TMEM_COLS)
                )

        with txl.if_(dyn), txl.then_():
            txl.ptx.barrier.cluster.arrive()
            txl.ptx.barrier.cluster.wait()

    return alphamoe_cluster


def build_wide_kernel(G, M, TOPK, E, HID, INTER, *, backend_config=None):
    """M=1: one 8-CTA cluster per route (K-split gate/up, DSMEM all-reduce, H-split down); loads first (v2)."""

    CS8 = 8
    NWARPS = 6
    MATH_WARP0 = 2
    NMATH = 4 * 32
    NTHREADS = NWARPS * 32
    KBC = 2
    HBC = 2
    STAGES = 2 * KBC + HBC
    TILE_A = BM * BK
    TMEM_COLS = 128
    TMEM_LD1 = "tcgen05.ld.sync.aligned.32x32b.x1.b32"
    RED_ROW_BYTES = 2 * 4
    RED_BYTES = BM * RED_ROW_BYTES
    assert M == 1
    KB = HID // BK
    assert INTER == BK and KB == CS8 * KBC and HID // BM == CS8 * HBC
    assert G == TOPK * CS8
    IDESC = encode_instr_descriptor_dense_uint32(
        M=BM,
        N=NT,
        K=32,
        d_dtype="float32",
        a_dtype="float8_e4m3fn",
        b_dtype="float8_e4m3fn",
        trans_a=False,
        trans_b=False,
        cta_group=1,
    )

    @txl.kernel()
    def alphamoe_wide_m1(
        topk_ids: txl.Tensor((txl.int64(),), "int32"),
        topk_w: txl.Tensor((txl.int64(),), "float32"),
        hidden: txl.Tensor((txl.int64(),), "int32"),
        w1s: txl.Tensor((txl.int64(),), "float32"),
        w2s: txl.Tensor((txl.int64(),), "float32"),
        out: txl.Tensor((txl.int64(),), "uint64"),
        final_out: txl.Tensor((txl.int64(),), "uint16"),
        tm_w1: txl.Ptr(txl.TensorMap),
        tm_w2: txl.Ptr(txl.TensorMap),
        rsf: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=G, block=NWARPS * 32, cluster=(CS8,)),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        launcher = mk.link()
        cta = txl.cta_id()
        rank = txl.cuda.cluster_cta_id("x")
        warp = txl.warp_id()
        lane = txl.lane_id()
        tid = txl.thread_id()
        cl = cta // CS8

        e_pre = _i32(txl.int32(0))
        with txl.if_(txl.And(warp == 0, lane == 0)), txl.then_():
            with mk.task("wide_read_route", cl):
                mk.take(launcher, cl, owns=R(topk_ids[cl:cl + 1]))
                txl.ptx.ld.global_.nc.s32(e_pre, topk_ids.ptr_to([cl]))
                mk.give(launcher, cl, owns=R(topk_ids[cl:cl + 1]))
        QT = 16
        QNW = 64 // QT
        wpre = txl.alloc_local((QNW,), "uint32")
        for j in range(QNW):
            txl.assign(wpre[j], txl.uint32(0))
        with txl.if_(warp == MATH_WARP0 + 2), txl.then_():
            with mk.task("wide_load_hidden_fragment", (cl, rank, lane)):
                offset = (rank * KBC + lane // QT) * (BK // 2) + (lane % QT) * QNW
                mk.take(launcher, lane, owns=R(hidden[offset:offset + QNW]))
                q_kb = rank * KBC + lane // QT
                txl.ptx.ld.global_.nc.v4.b32(wpre[0], wpre[1], wpre[2], wpre[3],
                                             hidden.ptr_to([q_kb * (BK // 2) + (lane % QT) * QNW]))

                mk.give(launcher, lane, owns=R(hidden[offset:offset + QNW]))
        smem = txl.smem_pool()
        a_tile = smem.alloc((STAGES, BM, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        b_gu = smem.alloc((KBC, NT, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        b_act = smem.alloc((NT, BK), "float8_e4m3fn", align=1024, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_red = smem.alloc((CS8, BM, 2), "float32", align=16)
        s_xs = smem.alloc((4,), "float32", align=16)
        s_amax = smem.alloc((4,), "float32", align=16)
        s_misc = smem.alloc((4,), "int32", align=16)
        tmem_slot = smem.alloc((1,), "uint32", align=4)

        full_bar = txl.TMABar(smem, STAGES)
        tfull = txl.TCGen05Bar(smem, STAGES)
        bready = txl.MBarrier(smem, 1)
        e_ready = txl.MBarrier(smem, 1)
        red_full = txl.TMABar(smem, 1)
        act_full = txl.MBarrier(smem, 1)
        weight_ready = mk.link(mk.contracts.Mbarrier, full_bar)
        input_ready = mk.link(mk.contracts.Mbarrier, bready)
        expert_ready = mk.link(mk.contracts.Mbarrier, e_ready)
        accumulator_ready = mk.link(mk.contracts.Mbarrier, tfull)
        activation_ready = mk.link(mk.contracts.Mbarrier, act_full)
        reduce_ready = mk.link(mk.contracts.Mbarrier, red_full, scope="cluster", wait_hint="none")

        def accumulator_piece(last, own=W, row=0, rows=128):
            begin = 0 if last == 2 * KBC - 1 else 2 * KBC * NT
            end = (last + 1) * NT
            return own((tmem_slot, row, row + rows, begin, end))

        def weight_pair(stage):
            return W(a_tile.buf[stage:stage + 2, 0:BM, 0:BK])

        # The global weight boxes one TMA reads. The MMA returns them after its full_bar wait, the only
        # observation of the TMA's completion; it names the route's expert through the immutable topk_ids
        # entry, a metadata input (no device load).
        def gate_up_weight_box(e_, u):
            kb = rank * KBC + u
            return R(tensor_map(txl.address_of(tm_w1), (kb * BK, (kb + 1) * BK), (0, BM), (e_ * 2, e_ * 2 + 2)))

        def down_weight_box(e_):
            h = rank * HBC
            return R(tensor_map(txl.address_of(tm_w2), (0, BK), (0, BM),
                                (e_ * (HID // BM) + h, e_ * (HID // BM) + h + 2)))

        # The shared operands of the gate/up and down MMAs. The MMAs read them asynchronously, so they ride
        # the MMA's tcgen05 commit on accumulator_ready, and one math thread returns them after its wait.
        def gate_up_mma_inputs(mine):
            return (W(a_tile.buf[0:txl.Select(mine, 2 * KBC, 0), 0:BM, 0:BK]),
                    R(b_gu.buf[0:txl.Select(mine, KBC, 0), 0:NT, 0:BK]))

        def down_mma_inputs(mine):
            return (W(a_tile.buf[2 * KBC:2 * KBC + txl.Select(mine, 2, 0), 0:BM, 0:BK]),
                    R(b_act.buf[0:txl.Select(mine, NT, 0), 0:BK]))

        def quantized_input_payload():
            return (W(b_gu), W(s_xs[0:KBC]))

        def quantized_input_warp_payload():
            def rows(tile, begin, end, owner):
                return W(
                    b_gu.buf[
                        tile:tile + txl.Select(warp == owner, 1, 0),
                        begin:end,
                        0:BK,
                    ]
                )

            return (
                rows(0, 0, 5, MATH_WARP0 + 2),
                rows(1, 0, 1, MATH_WARP0 + 2),
                rows(1, 2, 6, MATH_WARP0 + 2),
                rows(0, 5, 9, MATH_WARP0 + 3),
                rows(1, 6, 10, MATH_WARP0 + 3),
                rows(0, 9, 13, MATH_WARP0),
                rows(1, 10, 14, MATH_WARP0),
                rows(0, 13, 16, MATH_WARP0 + 1),
                rows(1, 1, 2, MATH_WARP0 + 1),
                rows(1, 14, 16, MATH_WARP0 + 1),
                W(s_xs[0:txl.Select(warp == MATH_WARP0 + 2, KBC, 0)]),
            )

        def activation_warp_payload():
            def rows(begin, end, owner):
                return W(
                    b_act.buf[
                        begin:begin + txl.Select(warp == owner, end - begin, 0),
                        0:BK,
                    ]
                )

            pieces = []
            for owner in range(MATH_WARP0, MATH_WARP0 + 4):
                column = (owner % 4) * 32
                pieces.append(
                    W(
                        b_act.buf[
                            0:txl.Select(warp == owner, 1, 0),
                            column:column + 32,
                        ]
                    )
                )
            pieces.extend(
                (
                    rows(3, 7, MATH_WARP0 + 2),
                    rows(7, 11, MATH_WARP0 + 3),
                    rows(11, 15, MATH_WARP0),
                    rows(1, 3, MATH_WARP0 + 1),
                    rows(15, 16, MATH_WARP0 + 1),
                )
            )
            return tuple(pieces)
        full_bar.init(1)
        tfull.init(1)
        bready.init(4)
        e_ready.init(1)
        red_full.init(1)
        act_full.init(4)
        txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp == 1), txl.then_():
            txl.ptx["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"](
                txl.address_of(tmem_slot[0]), txl.uint32(TMEM_COLS)
            )
            txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
        with txl.if_(txl.And(warp == 0, lane == 0)), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(tm_w1))
            txl.ptx.prefetch.tensormap(txl.address_of(tm_w2))

        txl.cuda.cta_sync()
        with txl.if_(tid == 0), txl.then_():

            with mk.task("wide_arm_gate_up_exchange", (cl, rank)):
                mk.give(reduce_ready, 0, at=(0, 0), owns=(), completion="target", tx=(CS8 - 1) * RED_BYTES)
        txl.ptx.barrier.cluster.arrive.relaxed()

        def remote_u32(ptr, peer_):
            r = txl.local_scalar("uint32")
            txl.ptx.mapa.shared__cluster.u32(
                r, txl.cuda.cvta_generic_to_shared(ptr), txl.cast(peer_, "uint32")
            )
            return r

        def cluster_wait(bar, stage, phase):
            ok = txl.local_scalar("uint32", init=txl.uint32(0))
            with txl.while_(ok == txl.uint32(0)):
                txl.ptx.mbarrier.try_wait.parity.acquire.cluster.shared.b64(
                    ok, bar.ptr_to([stage]), txl.cast(phase, "uint32")
                )

        def rcp_refined(scale):
            rcp0 = txl.local_scalar("float32")
            txl.ptx.rcp.approx.ftz.f32(rcp0, scale)
            rerr = txl.local_scalar("float32")
            txl.ptx[FMA_F32](rerr, txl.float32(0.0) - scale, rcp0, txl.float32(1.0))
            rcp1 = txl.local_scalar("float32")
            txl.ptx[FMA_F32](rcp1, rerr, rcp0, rcp0)
            return rcp1

        def named_bar():
            txl.ptx.bar.sync(txl.uint32(BAR_MATH), txl.uint32(NMATH))

        with txl.if_(warp == 0), txl.then_():
            with txl.if_(lane == 0), txl.then_():
                e = e_pre
                tk_p = _rng("p-gu")
                for u in range(KBC):
                    s = 2 * u
                    kb = rank * KBC + u
                    with mk.task("wide_load_gate_up_weight", (cl, rank, u)):
                        source = gate_up_weight_box(e, u)
                        mk.take(launcher, s, owns=(weight_pair(s), source))
                        mk.give(weight_ready, s, at=(s, 0), owns=(), completion="target", tx=2 * TILE_A)
                        txl.ptx[TMA_G2S_3D](
                            a_tile[s].ptr_to(0, 0), txl.address_of(tm_w1),
                            kb * BK, txl.int32(0), e * 2,
                            full_bar.ptr_to([s]), txl.uint64(EVICT_FIRST),
                        )
                        mk.give(weight_ready, s, at=(s, 0), owns=(weight_pair(s), source), completion="target")
                _rng_end(tk_p)
                tk_p = _rng("p-d")
                s = 2 * KBC
                h = rank * HBC
                with mk.task("wide_load_down_weight", (cl, rank)):
                    source = down_weight_box(e)
                    mk.take(launcher, s, owns=(weight_pair(s), source))
                    mk.give(weight_ready, s, at=(s, 0), owns=(), completion="target", tx=2 * TILE_A)
                    txl.ptx[TMA_G2S_3D](
                        a_tile[s].ptr_to(0, 0), txl.address_of(tm_w2),
                        txl.int32(0), txl.int32(0), e * (HID // BM) + h,
                        full_bar.ptr_to([s]), txl.uint64(EVICT_FIRST),
                    )
                    mk.give(weight_ready, s, at=(s, 0), owns=(weight_pair(s), source), completion="target")
                _rng_end(tk_p)
                with mk.task("wide_publish_expert", cl):
                    mk.take(launcher, cl, owns=W(s_misc[0:1]))
                    txl.ptx.st.shared.s32(s_misc.ptr_to([0]), e)
                    mk.give(expert_ready, 0, at=(0, 0), owns=W(s_misc[0:1]))
                txl.cuda.iket.mark("e-ready")
            txl.ptx.barrier.cluster.wait()

        with txl.if_(warp == 1), txl.then_():
            with txl.if_(lane == 0), txl.then_():
                tmem_base = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(tmem_base, tmem_slot.ptr_to([0]))

                def mma_stage(s, bview, wait_full=True, extra=()):
                    if wait_full:
                        full_bar.wait(s, 0)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    a_desc, a_off = a_tile[s].encode(major="k", mma_k=32)
                    b_desc, b_off = bview.encode(major="k", mma_k=32)
                    d_addr = tmem_base + txl.uint32(s * NT)
                    for ki in range(BK // 32):
                        txl.ptx[MMA](
                            d_addr,
                            a_desc + a_off(ki),
                            b_desc + b_off(ki),
                            txl.uint32(IDESC),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.uint32(0),
                            txl.ptx.pred(txl.uint32(1 if ki > 0 else 0)),
                        )
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    # A commit covers all earlier MMA operations from this thread.
                    if s in (2 * KBC - 1, STAGES - 1):
                        mk.give(accumulator_ready, s, at=(s, 0), owns=(accumulator_piece(s), *extra), completion="tcgen05")

                with mk.task("wide_mma_gate_up", (cl, rank)):
                    mk.take(launcher, 0, owns=accumulator_piece(2 * KBC - 1))
                    mk.take(input_ready, 0, at=(0, 0), owns=R(b_gu))
                    tk_m = _rng("mma-gu")
                    for u in range(KBC):
                        s = 2 * u
                        source = gate_up_weight_box(topk_ids[cl], u)
                        mk.take(weight_ready, s, at=(s, 0), owns=(weight_pair(s), source))
                        mk.give(launcher, s, owns=source)
                        # The one TMA completion covers both contiguous stages.
                        mma_stage(s, b_gu[u], wait_full=False)
                        mma_stage(s + 1, b_gu[u], wait_full=False, extra=gate_up_mma_inputs(True))
                    _rng_end(tk_m)
                with mk.task("wide_mma_down", (cl, rank)):
                    mk.take(launcher, 2, owns=accumulator_piece(STAGES - 1))
                    tk_m = _rng("mma-wait-act")
                    mk.take(activation_ready, 0, at=(0, 0), owns=R(b_act))
                    _rng_end(tk_m)
                    tk_m = _rng("mma-d")
                    s = 2 * KBC
                    source = down_weight_box(topk_ids[cl])
                    mk.take(weight_ready, s, at=(s, 0), owns=(weight_pair(s), source))
                    mk.give(launcher, s, owns=source)
                    mma_stage(s, b_act, wait_full=False)
                    mma_stage(s + 1, b_act, wait_full=False, extra=down_mma_inputs(True))
                    _rng_end(tk_m)
            txl.ptx.barrier.cluster.wait()

        with txl.if_(warp >= MATH_WARP0), txl.then_():
            tm = (warp % 4) * 32 + lane
            # Every route writes every record on each ordered launch. The phase
            # and its two BF16 values must remain one aligned scalar u64 access.
            record_index = cl * (HID // 2) + rank * BM + tm
            old_record = txl.local_scalar("uint64")
            txl.ptx.ld.relaxed.gpu.global_.u64(old_record, out.ptr_to([record_index]))
            phase = _u32(
                txl.cast(txl.shift_right(old_record, txl.uint64(32)), "uint32") ^ txl.uint32(1)
            )
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tmem_base, tmem_slot.ptr_to([0]))



            with mk.task("wide_load_scales", (cl, rank, warp, lane)):
                mk.take(expert_ready, 0, at=(0, 0), owns=R(s_misc[0:1]))
                e = txl.local_scalar(txl.i32)
                txl.ptx.ld.shared.s32(e, s_misc.ptr_to([0]))
                scale_regions = tuple(R(w1s[e * (2 * KB) + t * KB + rank * KBC:e * (2 * KB) + t * KB + rank * KBC + KBC]) for t in range(2)) + (R(w2s[e * KB + rank * HBC:e * KB + rank * HBC + HBC]),)
                mk.take(launcher, tid, owns=scale_regions)
                w1v = txl.alloc_local((2 * KBC,), txl.f32)
                for t_ in range(2):
                    txl.ptx.ld.global_.nc.v2.f32(w1v[t_ * KBC], w1v[t_ * KBC + 1], w1s.ptr_to([e * (2 * KB) + t_ * KB + rank * KBC]))
                w2v = txl.alloc_local((HBC,), txl.f32)
                txl.ptx.ld.global_.nc.v2.f32(w2v[0], w2v[1], w2s.ptr_to([e * KB + rank * HBC]))
                mk.give(launcher, tid, owns=scale_regions)
                mk.give(launcher, tid + NTHREADS, owns=R(s_misc[0:1]))

            with mk.task("wide_quantize_hidden", (cl, rank)):
                # The zeroing stores below address row n, 16-byte chunk c unswizzled: under the 128B swizzle that is
                # logical chunk c ^ (n % 8).
                def zero_chunk(j):
                    n = 1 + (j % ((NT - 1) * 8)) // 8
                    return ((j % 8) ^ (n % 8)) * 16
                act_zero = tuple(W(b_act.buf[1 + ((tm + NMATH * i) % ((NT - 1) * 8)) // 8:2 + ((tm + NMATH * i) % ((NT - 1) * 8)) // 8,
                                  zero_chunk(tm + NMATH * i):zero_chunk(tm + NMATH * i) + txl.Select(txl.And(tm + NMATH * i >= KBC * (NT - 1) * 8, tm + NMATH * i < (KBC + 1) * (NT - 1) * 8), 16, 0)]) for i in range(((KBC + 1) * (NT - 1) * 8 + NMATH - 1) // NMATH))
                mk.take(launcher, 1000, owns=quantized_input_payload())
                mk.take(launcher, 2000 + tid, owns=act_zero)
                tk_w = _rng("m-quant")
                T = QT
                NW = QNW
                assert KBC * T == 32
                with txl.if_(tm < KBC * T), txl.then_():
                    u = tm // T
                    sub = tm % T
                    w = wpre
                    amax = _f32(txl.float32(0.0))
                    for j in range(NW):
                        txl.assign(amax, txl.max(amax, txl.max(txl.fabs(_bf16_lo(w[j])), txl.fabs(_bf16_hi(w[j])))))
                    m_ = T // 2
                    while m_ >= 1:
                        o = txl.local_scalar(txl.f32)
                        txl.ptx.shfl_sync.bfly.b32(o, amax, txl.uint32(m_), txl.uint32(0x1F), txl.uint32(0xFFFFFFFF))
                        txl.assign(amax, txl.max(amax, o))
                        m_ //= 2
                    scale = _f32(txl.max(amax, txl.float32(1.0e-8)) * txl.float32(INV_FP8_MAX))
                    rcp1 = rcp_refined(scale)
                    qw = txl.alloc_local((2,), txl.u32)
                    for jx in range(2):
                        a = 2 * jx
                        h_lo = txl.local_scalar(txl.u16)
                        h_hi = txl.local_scalar(txl.u16)
                        txl.ptx.cvt.rn.satfinite.e4m3x2.f32(h_lo, _bf16_hi(w[a]) * rcp1, _bf16_lo(w[a]) * rcp1)
                        txl.ptx.cvt.rn.satfinite.e4m3x2.f32(h_hi, _bf16_hi(w[a + 1]) * rcp1, _bf16_lo(w[a + 1]) * rcp1)
                        txl.assign(qw[jx], txl.bitwise_or(txl.cast(h_lo, "uint32"),
                                                         txl.shift_left(txl.cast(h_hi, "uint32"), txl.uint32(16))))
                    txl.ptx.st.shared.v2.b32(b_gu[u].ptr_to(0, sub * (BK // T)), qw[0], qw[1])
                    with txl.if_(sub == 0), txl.then_():
                        txl.ptx.st.shared.f32(s_xs.ptr_to([u]), scale)

                ZCH = (KBC + 1) * (NT - 1) * 8
                for i in range((ZCH + NMATH - 1) // NMATH):
                    j = tm + NMATH * i
                    tile = j // ((NT - 1) * 8)
                    rem = j % ((NT - 1) * 8)
                    n_ = 1 + rem // 8
                    c_ = rem % 8
                    cond = txl.int32(1) == 1 if (i + 1) * NMATH <= ZCH else j < ZCH
                    with txl.if_(cond), txl.then_():
                        base = txl.Select(tile == 0, txl.cuda.cvta_generic_to_shared(b_gu[0].ptr_to(0, 0)),
                                          txl.Select(tile == 1, txl.cuda.cvta_generic_to_shared(b_gu[1].ptr_to(0, 0)),
                                                     txl.cuda.cvta_generic_to_shared(b_act.ptr_to(0, 0))))
                        txl.ptx.st.shared.v4.b32(base + txl.cast(n_ * BK + 16 * c_, "uint32"),
                                                 txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0))
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(
                        input_ready,
                        0,
                        at=(0, 0),
                        owns=quantized_input_warp_payload(),
                    )
            with mk.task("wide_read_input_scales", (cl, rank, warp, lane)):
                mk.take(input_ready, 0, at=(0, 0), owns=R(s_xs[0:KBC]))
                _rng_end(tk_w)


                xs = txl.alloc_local((KBC,), txl.f32)
                txl.ptx.ld.shared.v2.f32(xs[0], xs[1], s_xs.ptr_to([0]))

                mk.give(launcher, 3000 + tid, owns=R(s_xs[0:KBC]))
            with mk.task("wide_drain_gate_up", (cl, rank)):
                tk_w = _rng("m-gu")
                gu_values = txl.alloc_local((2 * KBC,), txl.f32)
                part = txl.alloc_local((2,), txl.f32)
                for t_ in range(2):
                    txl.assign(part[t_], txl.float32(0.0))
                mk.take(accumulator_ready, 2 * KBC - 1, at=(2 * KBC - 1, 0),
                        owns=(accumulator_piece(2 * KBC - 1, W, (warp % 4) * 32, 32), *gate_up_mma_inputs(tm == 0)))
                txl.ptx.tcgen05.fence__after_thread_sync()
                for s in range(2 * KBC):
                    txl.ptx[TMEM_LD1](gu_values[s], tmem_base + txl.uint32(s * NT))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for s in range(2 * KBC):
                    t_ = s % 2
                    u = s // 2
                    txl.assign(part[t_], part[t_] + gu_values[s] * (w1v[t_ * KBC + u] * xs[u]))
                txl.ptx.tcgen05.fence__before_thread_sync()
                _rng_end(tk_w)


                mk.give(launcher, 4000 + tid, owns=(accumulator_piece(2 * KBC - 1, W, tm, 1), *gate_up_mma_inputs(tm == 0)))
            with mk.task("wide_exchange_gate_up", (cl, rank)):
                mk.take(launcher, 5000, owns=W(s_red[rank, 0:BM, 0:2]))
                tk_w = _rng("m-reduce")
                txl.ptx.barrier.cluster.wait()
                txl.ptx.st.shared.v2.f32(s_red.ptr_to([rank, tm, 0]), part[0], part[1])
                g1 = txl.local_scalar(txl.f32)
                u1 = txl.local_scalar(txl.f32)
                txl.ptx.shfl_sync.down.b32(g1, part[0], txl.uint32(1), txl.uint32(0x1F), txl.uint32(0xFFFFFFFF))
                txl.ptx.shfl_sync.down.b32(u1, part[1], txl.uint32(1), txl.uint32(0x1F), txl.uint32(0xFFFFFFFF))
                with txl.if_(lane % 2 == 0), txl.then_():

                    for p in range(CS8):
                        with txl.if_(p != rank), txl.then_():
                            remote_rows = W(s_red[rank, tm:tm + 2, 0:2], ctas=(p, p + 1))
                            mk.take(launcher, 5100 + p, owns=remote_rows)
                            r_dst = remote_u32(s_red.ptr_to([rank, tm, 0]), p)
                            r_bar = remote_u32(red_full.ptr_to([0]), p)
                            txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v4.u32(
                                r_dst,
                                txl.reinterpret(part[0], ty="uint32"),
                                txl.reinterpret(part[1], ty="uint32"),
                                txl.reinterpret(g1, ty="uint32"),
                                txl.reinterpret(u1, ty="uint32"),
                                r_bar,
                            )
                            mk.give(reduce_ready, 0, at=(0, 0), owns=remote_rows, completion="target")
                incoming = tuple(R(s_red[r, tm:tm + txl.Select(rank != r, 1, 0), 0:2]) for r in range(CS8))
                mk.take(reduce_ready, 0, at=(0, 0), owns=incoming)
                parts = txl.alloc_local((CS8, 2), txl.f32)
                for r_ in range(CS8):
                    txl.ptx.ld.shared.v2.f32(parts[r_, 0], parts[r_, 1], s_red.ptr_to([r_, tm, 0]))
                gsum = _f32(txl.float32(0.0))
                usum = _f32(txl.float32(0.0))
                for r_ in range(CS8):
                    txl.assign(gsum, gsum + parts[r_, 0])
                    txl.assign(usum, usum + parts[r_, 1])
                mk.give(launcher, 5200 + tid, owns=W(s_red[rank, tm:tm + 1, 0:2]))
                mk.give(launcher, 5300 + tid, owns=incoming)
                _rng_end(tk_w)


            # Keep each thread's disjoint padding fragment in the same task role
            # until its final activation write.  Returning it between these two
            # lexical scopes lets one participant's launcher give release the
            # collective task while sibling warps are still writing.
            with mk.task("wide_quantize_hidden", (cl, rank)):
                mk.take(launcher, 6000, owns=(W(b_act.buf[0:1, 0:BK]), W(s_amax)))
                tk_w = _rng("m-swiglu")
                ex = txl.local_scalar(txl.f32)
                txl.ptx.ex2.approx.ftz.f32(ex, gsum * txl.float32(-LOG2E))
                sig = txl.local_scalar(txl.f32)
                txl.ptx.rcp.approx.ftz.f32(sig, ex + txl.float32(1.0))
                hv = _f32(gsum * sig * usum)
                am = txl.local_scalar(txl.f32)
                txl.ptx.redux_sync.max.abs.f32(am, hv, txl.uint32(0xFFFFFFFF))
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.f32(s_amax.ptr_to([warp % 4]), am)
                named_bar()
                am0 = txl.local_scalar(txl.f32)
                am1 = txl.local_scalar(txl.f32)
                am2 = txl.local_scalar(txl.f32)
                am3 = txl.local_scalar(txl.f32)
                txl.ptx.ld.shared.v4.f32(am0, am1, am2, am3, s_amax.ptr_to([0]))
                amx = _f32(txl.max(txl.max(am0, am1), txl.max(am2, am3)))
                sc = _f32(txl.max(amx, txl.float32(1.0e-8)) * txl.float32(INV_FP8_MAX))
                rcp_a = rcp_refined(sc)
                qb = txl.local_scalar(txl.u16)
                txl.ptx.cvt.rn.satfinite.e4m3x2.f32(qb, txl.float32(0.0), hv * rcp_a)
                txl.ptx.st.shared.u8(b_act.ptr_to(0, tm), txl.cast(qb, "uint8"))
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.cuda.warp_sync()
                with txl.if_(lane == 0), txl.then_():
                    mk.give(
                        activation_ready,
                        0,
                        at=(0, 0),
                        owns=activation_warp_payload(),
                    )
                afac = _f32(sc)
                _rng_end(tk_w)


            with mk.task("wide_drain_down", (cl, rank)):
                tk_w = _rng("m-d")
                rounded = txl.alloc_local((HBC,), txl.u16)
                down_values = txl.alloc_local((HBC,), txl.f32)
                mk.take(accumulator_ready, STAGES - 1, at=(STAGES - 1, 0),
                        owns=(accumulator_piece(STAGES - 1, W, (warp % 4) * 32, 32), *down_mma_inputs(tm == 0)))
                txl.ptx.tcgen05.fence__after_thread_sync()
                for hh in range(HBC):
                    txl.ptx[TMEM_LD1](down_values[hh], tmem_base + txl.uint32((2 * KBC + hh) * NT))
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                for hh in range(HBC):
                    txl.ptx.cvt.rn.bf16.f32(rounded[hh], down_values[hh] * (w2v[hh] * afac))
                txl.ptx.tcgen05.fence__before_thread_sync()
                mk.give(launcher, 7000 + tid, owns=(accumulator_piece(STAGES - 1, W, tm, 1), *down_mma_inputs(tm == 0)))
            # All four producer warps read every AMAX slot before quantizing.
            # Keep those slots in the persistent quantizer task until this real
            # four-warp join, then return each warp's disjoint slot directly to
            # the launcher.  The activation-ready handoff carries only b_act.
            # The join runs inside the task: it orders the slot reads before the returns.
            with mk.task("wide_quantize_hidden", (cl, rank)):
                # Every math warp has drained TMEM before this collective release.
                named_bar()
                mk.give(
                    launcher,
                    6001 + warp,
                    owns=W(s_amax[warp % 4:(warp % 4) + 1]),
                )
            with txl.if_(warp == MATH_WARP0), txl.then_():
                txl.ptx["tcgen05.dealloc.cta_group::1.sync.aligned.b32"](
                    tmem_base, txl.uint32(TMEM_COLS)
                )
            payload = _u32(
                txl.cast(rounded[0], "uint32")
                | txl.shift_left(txl.cast(rounded[1], "uint32"), txl.uint32(16))
            )
            record = txl.local_scalar("uint64")
            txl.ptx.mov.b64(record, payload, phase)
            txl.ptx.st.relaxed.gpu.global_.u64(out.ptr_to([record_index]), record)
            with txl.if_(cl == TOPK - 1), txl.then_():
                # One byte address lets the nine polls use constant offsets.
                record_base = txl.local_scalar("uint64")
                txl.assign(
                    record_base,
                    txl.reinterpret(out.ptr_to([rank * BM + tm]), ty="uint64"),
                )
                weights = txl.alloc_local((TOPK,), txl.f32)
                with mk.task("wide_load_route_weights", (rank, tm)):
                    mk.take(launcher, 7701, owns=R(topk_w[0:TOPK]))
                    for route in range(TOPK):
                        txl.ptx.ld.global_.nc.f32(weights[route], topk_w.ptr_to([route]))
                    mk.give(launcher, 7701, owns=R(topk_w[0:TOPK]))
                records = txl.alloc_local((TOPK-1,), "uint64")
                for route in range(TOPK-1):
                    txl.ptx.mov.b64(records[route], txl.uint32(0), phase ^ txl.uint32(1))
                pending = _u32(txl.uint32(1))
                with txl.while_(pending != txl.uint32(0)):
                    txl.assign(pending, txl.uint32(0))
                    for route in range(TOPK - 1):
                        # Keep the payload from a completed publication while others wait.
                        needs_load = txl.local_scalar(
                            "bool",
                            init=txl.cast(txl.shift_right(records[route], txl.uint64(32)), "uint32")
                            != phase,
                        )
                        txl.ptx.ld.relaxed.gpu.global_.u64(
                            records[route],
                            record_base + txl.uint64(route * (HID // 2) * 8),
                            pred=needs_load,
                            preserve_dst=True,
                        )
                    # Tags only take values 0 and 1 on this ordered-launch path.
                    stamp_sum = txl.uint32(0)
                    for route in range(TOPK-1):
                        stamp_sum = stamp_sum + txl.cast(txl.shift_right(records[route], txl.uint64(32)), "uint32")
                    txl.assign(pending, txl.cast(stamp_sum != phase * txl.uint32(TOPK-1), "uint32"))
                with mk.task("wide_finalize_route_sum", (rank, tm)):
                    output_region = (W(final_out[rank * HBC * BM + tm:rank * HBC * BM + tm + 1]),
                        W(final_out[(rank * HBC + 1) * BM + tm:(rank * HBC + 1) * BM + tm + 1]))
                    mk.take(launcher, 7702, owns=output_region)
                    values = txl.alloc_local((TOPK,), txl.u32)
                    for route in range(TOPK-1):
                        txl.assign(values[route], txl.cast(records[route], "uint32"))
                    txl.assign(values[TOPK-1], payload)
                    for route in range(TOPK):
                        txl.ptx.mul.rn.f32(weights[route], weights[route], rsf)
                    packed = _route_sum_bf16x2(values, weights, TOPK, True)
                    txl.ptx.st.global_.u16(final_out.ptr_to([rank * HBC * BM + tm]), txl.cast(packed, "uint16"))
                    txl.ptx.st.global_.u16(final_out.ptr_to([(rank * HBC + 1) * BM + tm]), txl.cast(txl.shift_right(packed, txl.uint32(16)), "uint16"))
                    mk.give(launcher, 7702, owns=output_region)
            _rng_end(tk_w)

    return alphamoe_wide_m1


class _TensorMap:
    def __init__(self):
        self._buf = ctypes.create_string_buffer(256)
        self.ptr = ctypes.c_void_p((ctypes.addressof(self._buf) + 127) & ~127)


def _encode_2d(tensor, dtype_name, inner, outer, stride_bytes, box_inner, box_outer, swizzle):
    enc = tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")
    tm = _TensorMap()
    enc(
        tm.ptr,
        dtype_name,
        2,
        ctypes.c_void_p(int(tensor.data_ptr())),
        int(inner),
        int(outer),
        int(stride_bytes),
        int(box_inner),
        int(box_outer),
        1,
        1,
        0,
        int(swizzle),
        3,
        0,
    )
    return tm


def _encode_3d(tensor, dtype_name, dims, strides_bytes, box, swizzle):
    tm = _TensorMap()
    enc = tvm_ffi.get_global_func("runtime.cuTensorMapEncodeTiled")
    enc(
        tm.ptr,
        dtype_name,
        3,
        ctypes.c_void_p(int(tensor.data_ptr())),
        int(dims[0]),
        int(dims[1]),
        int(dims[2]),
        int(strides_bytes[0]),
        int(strides_bytes[1]),
        int(box[0]),
        int(box[1]),
        int(box[2]),
        1,
        1,
        1,
        0,
        int(swizzle),
        3,
        0,
    )
    return tm


def choose_splits(M):
    return (CS,)


_COMPILED = {}


def _executable(G, M, TOPK, E, HID, INTER, cs, *, backend_config=None):
    backend_config = resolve_backend_config(backend_config)
    cache_config = backend_config_key(backend_config)
    key = (G, M, TOPK, E, HID, INTER, cs)
    if (cache_config, key) not in _COMPILED:
        _COMPILED[(cache_config, key)] = build_kernel(
            G, M, TOPK, E, HID, INTER, cs, backend_config=backend_config
        ).compile(target=cuda_target(backend_config=backend_config))
    return _COMPILED[(cache_config, key)]


SHAPES = (1, 8, 16, 32, 64, 128)
_SHAPE_GRID = {1: 20, 8: 80, 32: 128, 64: 124, 128: 134}


def _grid_for(M, topk, sms):
    """The shape-only persistent grid.  M=1 runs one 8-CTA cluster per route."""
    if int(M) == 1:
        return int(topk) * 8
    G = _SHAPE_GRID.get(int(M), int(sms))
    (cs,) = choose_splits(int(M))
    return G - G % cs


def _precompile(M, topk, E, HID, INTER, sms, *, backend_config=None):
    """Populate the compile cache with the exact keys ``setup`` will look up."""
    backend_config = resolve_backend_config(backend_config)
    cache_config = backend_config_key(backend_config)
    G = _grid_for(M, topk, sms)
    if int(M) == 1:
        key = ("wide", G, 1, topk, int(E), int(HID), INTER)
        if (cache_config, key) not in _COMPILED:
            _COMPILED[(cache_config, key)] = build_wide_kernel(
                G, 1, topk, int(E), int(HID), INTER, backend_config=backend_config
            ).compile(target=cuda_target(backend_config=backend_config))
        return _COMPILED[(cache_config, key)]
    (cs,) = choose_splits(int(M))
    return _executable(G, int(M), topk, int(E), int(HID), INTER, cs, backend_config=backend_config)


def setup(data, M, *, backend_config=None):
    backend_config = resolve_backend_config(backend_config)
    cache_config = backend_config_key(backend_config)
    hidden = data["hidden_states"]
    w1 = data["gemm1_weights"]
    w2 = data["gemm2_weights"]
    topk = int(data["top_k"])
    M_h, HID = hidden.shape
    E, NGU, HID_w = w1.shape
    INTER = int(w2.shape[2])
    assert int(M_h) == int(M) and HID_w == HID and NGU == 2 * INTER
    device = hidden.device
    G_full = int(torch.cuda.get_device_properties(device).multi_processor_count)
    G = _grid_for(int(M), topk, G_full)
    if int(M) == 1:
        key = ("wide", G, 1, topk, int(E), int(HID), INTER)
        if (cache_config, key) not in _COMPILED:
            _COMPILED[(cache_config, key)] = build_wide_kernel(
                G, 1, topk, int(E), int(HID), INTER, backend_config=backend_config
            ).compile(target=cuda_target(backend_config=backend_config))
        return make_wide_runner(_COMPILED[(cache_config, key)], data, M)
    (cs,) = choose_splits(int(M))
    executable = _executable(
        G, int(M), topk, int(E), int(HID), INTER, cs, backend_config=backend_config
    )
    return make_runner(executable, data, M, cs)


def make_runner(executable, data, M, cs):
    hidden = data["hidden_states"]
    topk_ids = data["topk_ids"]
    topk_w = data["topk_weights"]
    w1 = data["gemm1_weights"]
    w1s = data["gemm1_weights_scale"]
    w2 = data["gemm2_weights"]
    w2s = data["gemm2_weights_scale"]
    out = data["output"]
    topk = int(data["top_k"])
    rsf = float(data["routed_scaling_factor"])
    device = hidden.device
    M_h, HID = hidden.shape
    E, NGU, _ = w1.shape
    INTER = int(w2.shape[2])
    assert INTER == BK and HID % BK == 0
    assert hidden.dtype == torch.bfloat16 and w1.dtype == torch.float8_e4m3fn
    assert w2.dtype == torch.float8_e4m3fn and out.dtype == torch.bfloat16
    assert topk_ids.dtype == torch.int32 and topk_w.dtype == torch.float32
    assert tuple(topk_ids.shape) == (M, topk) and tuple(topk_w.shape) == (M, topk)
    assert tuple(w1s.shape) == (E, NGU // BK, HID // BK)
    assert tuple(w2s.shape) == (E, HID // BK, INTER // BK)
    for t in (hidden, topk_ids, topk_w, w1, w1s, w2, w2s, out):
        assert t.is_contiguous()

    counter_size = max(
        128, _grid_for(M, topk, torch.cuda.get_device_properties(device).multi_processor_count)
    )
    sync_ctr = torch.zeros(counter_size, dtype=torch.uint32, device=device)
    if M <= 32:
        partials = torch.zeros(int(M) * topk * (HID // 2), dtype=torch.uint64, device=device)
    else:
        partials = torch.empty(int(M) * topk * HID, dtype=torch.uint16, device=device)
    merge_out = out.view(torch.uint16).view(-1)
    xq_g = torch.zeros(int(M) * HID // 4, dtype=torch.uint32, device=device)
    xs_g = torch.zeros(int(M) * (HID // BK), dtype=torch.float32, device=device)
    xflag_g = torch.zeros(int(M), dtype=torch.uint32, device=device)

    tm_w1h = _encode_3d(
        w1, "float8_e4m3fn", (HID, INTER, 2 * E), (HID, INTER * HID), (BK, CH, 2), 3
    )
    if int(M) in W2_TMA3D_MS:
        tm_w2 = _encode_3d(
            w2, "float8_e4m3fn", (INTER, BM, E * (HID // BM)), (INTER, BM * INTER), (BK, BM, 2), 3
        )
    else:
        tm_w2 = _encode_2d(w2, "float8_e4m3fn", INTER, E * HID, INTER, BK, BM, 3)

    state = {"epoch": 0}
    fixed = (
        topk_ids.view(-1),
        topk_w.view(-1),
        hidden.view(torch.int32).view(-1),
        w1s.view(-1),
        w2s.view(-1),
        partials,
        merge_out,
        sync_ctr,
        xq_g,
        xs_g,
        xflag_g,
        tm_w1h.ptr,
        tm_w2.ptr,
        rsf,
    )

    launch_kernel = executable.jit().main

    def run():
        state["epoch"] = (state["epoch"] + 1) & 0xFFFFFFFF
        launch_kernel(*fixed, state["epoch"])

    run._keep_alive = (fixed, tm_w1h, tm_w2, xq_g, xs_g, xflag_g)
    run()
    torch.cuda.synchronize(device)
    return run


def make_wide_runner(executable, data, M):
    hidden = data["hidden_states"]
    topk_ids = data["topk_ids"]
    topk_w = data["topk_weights"]
    w1 = data["gemm1_weights"]
    w1s = data["gemm1_weights_scale"]
    w2 = data["gemm2_weights"]
    w2s = data["gemm2_weights_scale"]
    out = data["output"]
    topk = int(data["top_k"])
    rsf = float(data["routed_scaling_factor"])
    device = hidden.device
    M_h, HID = hidden.shape
    E, NGU, _ = w1.shape
    INTER = int(w2.shape[2])
    assert INTER == BK and HID % BK == 0
    assert hidden.dtype == torch.bfloat16 and w1.dtype == torch.float8_e4m3fn
    assert w2.dtype == torch.float8_e4m3fn and out.dtype == torch.bfloat16
    assert topk_ids.dtype == torch.int32 and topk_w.dtype == torch.float32
    assert tuple(topk_ids.shape) == (M, topk) and tuple(topk_w.shape) == (M, topk)
    assert tuple(w1s.shape) == (E, NGU // BK, HID // BK)
    assert tuple(w2s.shape) == (E, HID // BK, INTER // BK)
    for t in (hidden, topk_ids, topk_w, w1, w1s, w2, w2s, out):
        assert t.is_contiguous()

    partials = torch.zeros(int(M) * topk * (HID // 2), dtype=torch.uint64, device=device)
    merge_out = out.view(torch.uint16).view(-1)
    tm_w1 = _encode_3d(w1, "float8_e4m3fn", (HID, INTER, 2 * E), (HID, INTER * HID), (BK, BM, 2), 3)
    tm_w2 = _encode_3d(
        w2, "float8_e4m3fn", (INTER, BM, E * (HID // BM)), (INTER, BM * INTER), (BK, BM, 2), 3
    )
    fixed = (
        topk_ids.view(-1),
        topk_w.view(-1),
        hidden.view(torch.int32).view(-1),
        w1s.view(-1),
        w2s.view(-1),
        partials,
        merge_out,
        tm_w1.ptr,
        tm_w2.ptr,
        rsf,
    )

    launch_kernel = executable.jit().main

    def run():
        launch_kernel(*fixed)

    run._keep_alive = (fixed, tm_w1, tm_w2)
    run()
    torch.cuda.synchronize(device)
    return run


# ---------------------------------------------------------------------------
# Registered benchmark surface
# ---------------------------------------------------------------------------

KERNEL_META = {
    "name": "alphamoe_fp8_blockscale_qwen3next",
    "category": "moe",
    "runtime_cuda_archs": ["sm_100a"],
    "provenance": {
        "generator": "kda_flow",
        "run": "alphamoe-20260916-193749",
        "selected_version": "cluster-split",
    },
}

HIDDEN = 2048
INTERMEDIATE = 128
NUM_EXPERTS = 512
NUM_SHARED_EXPERTS = 0
TOPK = 10
BLOCK_SIZE = BK
MAX_CTAS = 148

# The official rows' input distribution (Alpha-MoE benchmark task).
HIDDEN_STATES_STD = 0.25
WEIGHT_STD = 0.125
OFFICIAL_SEED = 42
OFFICIAL_ROW = "alphamoe-qwen3-next-tp4-m{m}-e512-top10-k2048-i128-fp8"


@dataclass(frozen=True, slots=True)
class AlphaMoEConfig:
    label: str = "m128_official"
    num_tokens: int = 128
    seed: int = OFFICIAL_SEED
    routed_scaling_factor: float = 1.0
    balancedness: float = 1.0

    def validate(self) -> None:
        if self.num_tokens not in SHAPES:
            raise ValueError(
                f"num_tokens must be one of the official rows {SHAPES}, got {self.num_tokens}"
            )
        if self.routed_scaling_factor <= 0:
            raise ValueError("routed_scaling_factor must be positive")
        if not 0.0 < self.balancedness <= 1.0:
            raise ValueError(f"balancedness must be in (0, 1], got {self.balancedness}")


def _official(num_tokens: int) -> dict[str, Any]:
    return {
        "label": f"m{num_tokens}_official",
        "num_tokens": num_tokens,
        "seed": OFFICIAL_SEED,
        "routed_scaling_factor": 1.0,
        "balancedness": 1.0,
    }


CONFIGS = [_official(m) for m in SHAPES] + [
    # A hot routed expert 0 and a non-unit scaling factor exercise the
    # multi-chunk expert path and the route-weight multiplication that the
    # optimization run's correctness failures came from.  M=128 covers the
    # chunked M >= 8 kernel, M=1 the per-route wide-cluster kernel.
    {
        "label": "m128_hot_expert",
        "num_tokens": 128,
        "seed": 7,
        "routed_scaling_factor": 2.5,
        "balancedness": 0.25,
    },
    {
        "label": "m1_hot_expert",
        "num_tokens": 1,
        "seed": 7,
        "routed_scaling_factor": 2.5,
        "balancedness": 0.25,
    },
]

BENCH_CONFIGS = [_official(m) for m in SHAPES]


def _cfg(**kwargs: Any) -> AlphaMoEConfig:
    names = {field.name for field in fields(AlphaMoEConfig)}
    cfg = AlphaMoEConfig(**{name: value for name, value in kwargs.items() if name in names})
    cfg.validate()
    return cfg


def _num_ctas(**kwargs: Any) -> int:
    """The SM budget.  Each row's persistent grid is derived from it by shape."""
    if "num_ctas" in kwargs:
        value = int(kwargs["num_ctas"])
    else:
        from tirx_kernels.runner import hardware_num_sms

        value = min(hardware_num_sms(), MAX_CTAS)
    if not 1 <= value <= MAX_CTAS:
        raise ValueError(f"num_ctas must be in [1, {MAX_CTAS}], got {value}")
    return value


def get_kernel(*, backend_config=None, **kwargs: Any):
    """The tirx-lite PrimFunc for the configured row (wide cluster at M=1)."""
    cfg = _cfg(**kwargs)
    num_tokens = int(cfg.num_tokens)
    grid = _grid_for(num_tokens, TOPK, _num_ctas(**kwargs))
    if num_tokens == 1:
        return build_wide_kernel(
            grid, 1, TOPK, NUM_EXPERTS, HIDDEN, INTERMEDIATE, backend_config=backend_config
        ).func
    (cs,) = choose_splits(num_tokens)
    return build_kernel(
        grid, num_tokens, TOPK, NUM_EXPERTS, HIDDEN, INTERMEDIATE, cs, backend_config=backend_config
    ).func


def _assert_supported_arch() -> None:
    if not torch.cuda.is_available():
        raise SkipTest("CUDA is required for native TIRx Alpha-MoE")
    capability = torch.cuda.get_device_capability()
    runtime_arch = f"sm_{capability[0]}{capability[1]}a"
    if runtime_arch not in KERNEL_META["runtime_cuda_archs"]:
        raise SkipTest(
            "native TIRx Alpha-MoE requires one of "
            f"{KERNEL_META['runtime_cuda_archs']}, got {runtime_arch}"
        )


# ---------------------------------------------------------------------------
# Inputs (the official rows' generator)
# ---------------------------------------------------------------------------


def _quantize_block_2d(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-expert 128x128 block FP8 E4M3 quantization of ``[E, rows, cols]``."""
    experts, rows, columns = values.shape
    groups = values.float().reshape(
        experts, rows // BLOCK_SIZE, BLOCK_SIZE, columns // BLOCK_SIZE, BLOCK_SIZE
    )
    scales = groups.abs().amax(dim=(2, 4)).clamp_min(1.0e-8) / FP8_MAX
    quantized = (groups / scales[:, :, None, :, None]).clamp(-FP8_MAX, FP8_MAX)
    return (
        quantized.to(torch.float8_e4m3fn).reshape(experts, rows, columns).contiguous(),
        scales.contiguous(),
    )


def _make_routing(
    generator: torch.Generator, device: torch.device, num_tokens: int, balancedness: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded top-k routing; ``balancedness`` < 1 makes routed expert 0 hot."""
    routed_top_k = TOPK - NUM_SHARED_EXPERTS
    routed_experts = NUM_EXPERTS - NUM_SHARED_EXPERTS
    scores = torch.randn(
        (num_tokens, routed_experts), dtype=torch.float32, device=device, generator=generator
    )
    scores[:, 0] += (1.0 - balancedness) * 6.0
    topk_ids = torch.topk(scores, routed_top_k, dim=-1).indices.to(torch.int32)
    topk_weights = torch.softmax(
        torch.randn((num_tokens, TOPK), dtype=torch.float32, device=device, generator=generator),
        dim=-1,
    )
    return topk_ids.contiguous(), topk_weights.contiguous()


def prepare_data(**kwargs: Any) -> dict[str, Any]:
    cfg = _cfg(**kwargs)
    device = torch.device(kwargs.get("device", "cuda"))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SkipTest("CUDA is required for native TIRx Alpha-MoE")
    num_tokens = int(cfg.num_tokens)
    num_ctas = _num_ctas(**kwargs)
    actual_sms = torch.cuda.get_device_properties(device).multi_processor_count
    if num_ctas > actual_sms:
        raise ValueError(
            f"kernel was built for {num_ctas} CTAs but the GPU has only {actual_sms} SMs"
        )

    generator = torch.Generator(device=device).manual_seed(int(cfg.seed))
    hidden_states = (
        torch.randn((num_tokens, HIDDEN), dtype=torch.bfloat16, device=device, generator=generator)
        * HIDDEN_STATES_STD
    ).contiguous()
    gemm1 = (
        torch.randn(
            (NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        * WEIGHT_STD
    )
    gemm2 = (
        torch.randn(
            (NUM_EXPERTS, HIDDEN, INTERMEDIATE),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        * WEIGHT_STD
    )
    gemm1_weights, gemm1_weights_scale = _quantize_block_2d(gemm1)
    gemm2_weights, gemm2_weights_scale = _quantize_block_2d(gemm2)
    del gemm1, gemm2
    topk_ids, topk_weights = _make_routing(generator, device, num_tokens, cfg.balancedness)

    # The nine contract inputs plus the preallocated output, exactly as the
    # task's ``setup(data, M)`` entry point consumes them.
    data = {
        "hidden_states": hidden_states,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "gemm1_weights": gemm1_weights,
        "gemm1_weights_scale": gemm1_weights_scale,
        "gemm2_weights": gemm2_weights,
        "gemm2_weights_scale": gemm2_weights_scale,
        "top_k": TOPK,
        "routed_scaling_factor": float(cfg.routed_scaling_factor),
        "output": torch.empty(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device),
    }
    case: dict[str, Any] = {"config": cfg, "num_ctas": num_ctas, "data": data}
    case.update(data)
    return case


def _launcher(case: dict[str, Any], *, backend_config=None):
    """``setup`` compiles for the row's shape and returns the timed callable."""
    launch = setup(case["data"], int(case["config"].num_tokens), backend_config=backend_config)
    launch._keep_alive_case = case
    return launch


# ---------------------------------------------------------------------------
# Correctness (the task's independent oracle and element-wise bound)
# ---------------------------------------------------------------------------


def _quantize_per_token_group(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, columns = values.shape
    groups = values.float().reshape(rows, columns // BLOCK_SIZE, BLOCK_SIZE)
    scales = groups.abs().amax(dim=-1).clamp_min(1.0e-8) / FP8_MAX
    quantized = (groups / scales.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX)
    return quantized.to(torch.float8_e4m3fn).reshape(rows, columns), scales


def _expand_block_scales(scales: torch.Tensor) -> torch.Tensor:
    return scales.float().repeat_interleave(BLOCK_SIZE, dim=1).repeat_interleave(BLOCK_SIZE, dim=2)


@torch.no_grad()
def _torch_reference(case: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent expert oracle with BF16 expert outputs and an FP64 route sum.

    GEMM1 and SwiGLU remain FP32 before the activation FP8 quantization.
    This is an algorithmic oracle, not a bitwise emulation of FlashInfer.
    The high-precision route sum avoids accepting BF16 running-sum errors.
    """
    cfg: AlphaMoEConfig = case["config"]
    device = case["hidden_states"].device
    num_tokens = int(cfg.num_tokens)
    x_q, x_scale = _quantize_per_token_group(case["hidden_states"])
    topk_ids = case["topk_ids"]
    topk_weights = case["topk_weights"]

    pair_expert = topk_ids.reshape(-1).to(torch.int64)
    x = x_q.float() * x_scale.repeat_interleave(BLOCK_SIZE, dim=1)
    w1 = case["gemm1_weights"].float() * _expand_block_scales(case["gemm1_weights_scale"])
    w2 = case["gemm2_weights"].float() * _expand_block_scales(case["gemm2_weights_scale"])

    partials = torch.zeros((num_tokens * TOPK, HIDDEN), dtype=torch.bfloat16, device=device)
    for expert in range(NUM_EXPERTS):
        pair_indices = torch.nonzero(pair_expert == expert, as_tuple=False).flatten()
        if pair_indices.numel() == 0:
            continue
        tokens = torch.div(pair_indices, TOPK, rounding_mode="floor")
        gate_up = x[tokens] @ w1[expert].t()
        gate, up = gate_up[:, :INTERMEDIATE], gate_up[:, INTERMEDIATE:]
        activated = torch.nn.functional.silu(gate) * up
        act_q, act_scale = _quantize_per_token_group(activated)
        activated = act_q.float() * act_scale.repeat_interleave(BLOCK_SIZE, dim=1)
        for base in range(0, INTERMEDIATE, BLOCK_SIZE):
            down = (
                activated[:, base : base + BLOCK_SIZE] @ w2[expert, :, base : base + BLOCK_SIZE].t()
            )
            partials[pair_indices] = down.to(torch.bfloat16)
    weights = (topk_weights * float(cfg.routed_scaling_factor)).double()
    contributions = partials.view(num_tokens, TOPK, HIDDEN).double() * weights[:, :, None]
    return contributions.sum(dim=1).to(torch.bfloat16), contributions.abs().sum(dim=1).float()


def check_correctness(outputs: dict[str, Any], **kwargs: Any) -> None:
    """Quantized end-to-end sanity bound plus exact repeatability.

    The broad oracle bound allows upstream GEMM/FP8 rounding differences;
    the exact rounding and cancellation regressions separately check the
    reduction. Passing this bound is not the numerical-error argument.
    """
    _cfg(**kwargs)
    first, actual = outputs["first"], outputs["actual"]
    reference, abs_sum = outputs["reference"], outputs["abs_sum"]
    for name, tensor in (("first", first), ("actual", actual), ("reference", reference)):
        if not torch.isfinite(tensor).all():
            raise AssertionError(f"{name} output contains non-finite values")
    ref = reference.float()
    bound = torch.maximum(0.1 + 0.1 * ref.abs(), 2.0 * abs_sum * 2.0**-7)
    for name, tensor in (("first", first), ("actual", actual)):
        diff = (tensor.float() - ref).abs()
        outside = int((diff > bound).sum())
        if outside:
            raise AssertionError(
                f"{name}: {outside} of {diff.numel()} elements exceed the "
                f"quantized oracle bound; max abs diff={float(diff.max())}"
            )
    if not torch.equal(first, actual):
        raise AssertionError("fixed-order route accumulation is not repeatable")


def _check_route_rounding(packed_f32: bool, *, backend_config=None) -> None:
    """Exact counterexamples for cancellation and split/FTZ regressions."""
    experts = torch.zeros((4, TOPK, 2), dtype=torch.bfloat16, device="cuda")
    weights = torch.zeros((4, TOPK), dtype=torch.float32, device="cuda")
    experts[0, :3, 0] = torch.tensor([1, 1, -1], device="cuda", dtype=torch.bfloat16)
    weights[0, :3] = torch.tensor([1, 2.0**-9, 1], device="cuda")
    experts[1, :, 0] = 2.0**-124
    weights[1, 0] = 0.5
    weights[1, 1:] = 1.0 / 18.0
    experts[2, 0, 0] = 2.0**100
    weights[2, 0] = 2.0**-149
    experts[3, 0, 0] = 2.0**-133
    weights[3, 0] = 2.0**100
    experts[:, :, 1] = -experts[:, :, 0]
    scales = torch.tensor([1, 1, 2.0**126, 1], device="cuda")
    expected = torch.tensor(
        [2.0**-9, 2.0**-124, 2.0**77, 2.0**-33], dtype=torch.bfloat16, device="cuda"
    )
    expected = torch.stack((expected, -expected), dim=1)
    actual = torch.empty_like(expected)

    @txl.kernel()
    def check(
        expert: txl.Tensor((txl.int64(),), "uint32"),
        weight: txl.Tensor((txl.int64(),), "float32"),
        scale: txl.Tensor((txl.int64(),), "float32"),
        output: txl.Tensor((txl.int64(),), "uint32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=4, block=1 * 32), backend_config=backend_config
        )

        row = txl.cta_id()
        values = txl.alloc_local((TOPK,), "uint32")
        for route in range(TOPK):
            txl.ptx.ld.global_.u32(values[route], expert.ptr_to([row * TOPK + route]))
        rsf = txl.local_scalar("float32")
        txl.ptx.ld.global_.f32(rsf, scale.ptr_to([row]))
        route_weights = _load_route_weights(weight, row * TOPK, rsf, TOPK)
        packed = _route_sum_bf16x2(values, route_weights, TOPK, packed_f32)
        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.st.global_.u32(output.ptr_to([row]), packed)

    check.compile()(
        experts.view(torch.uint32).view(-1),
        weights.view(-1),
        scales,
        actual.view(torch.uint32).view(-1),
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.no_grad()
def _check_cancellation(case: dict[str, Any], launch) -> None:
    """Identical experts with opposite down weights must retain a small residual."""
    for name in ("gemm1_weights", "gemm1_weights_scale", "gemm2_weights", "gemm2_weights_scale"):
        tensor = case[name]
        tensor[1:TOPK].copy_(tensor[0:1].expand_as(tensor[1:TOPK]))
    num_tokens = case["config"].num_tokens
    case["topk_ids"].copy_(
        torch.arange(TOPK, dtype=torch.int32, device="cuda").expand(num_tokens, TOPK)
    )
    weights = case["topk_weights"]
    weights.zero_()
    weights[:, 0] = 1
    launch()
    single = case["output"].clone()
    case["gemm2_weights"][2].copy_((-case["gemm2_weights"][0].float()).to(torch.float8_e4m3fn))
    weights[:, 1] = 2.0**-9
    weights[:, 2] = 1
    expected = (single.float() * 2.0**-9).to(torch.bfloat16)
    for _ in range(2):
        case["output"].fill_(float("nan"))
        launch()
        torch.testing.assert_close(case["output"], expected, atol=0, rtol=0)
    case["topk_ids"][:, 0] = 2
    case["topk_ids"][:, 2] = 0
    launch()
    torch.testing.assert_close(case["output"], expected, atol=0, rtol=0)


def run_test(*, backend_config=None, **kwargs: Any) -> None:
    _assert_supported_arch()
    config = dict(kwargs)
    config.pop("num_ctas", None)
    num_ctas = _num_ctas(**config)
    case = prepare_data(**config, num_ctas=num_ctas)
    launch = _launcher(case, backend_config=backend_config)
    case["output"].fill_(float("nan"))
    launch()
    torch.cuda.synchronize()
    first = case["output"].clone()
    case["output"].fill_(42.0)
    launch()
    torch.cuda.synchronize()
    actual = case["output"].clone()
    reference, abs_sum = _torch_reference(case)
    torch.cuda.synchronize()
    check_correctness(
        {"first": first, "actual": actual, "reference": reference, "abs_sum": abs_sum}, **config
    )
    _check_route_rounding(packed_f32=case["config"].num_tokens != 8, backend_config=backend_config)
    if case["config"].num_tokens in (1, 128):
        _check_cancellation(case, launch)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


def _flashinfer_builder(case: dict[str, Any]):
    """The packaged TRT-LLM baseline, called exactly as the locked harness does.

    ``trtllm_fp8_block_scale_routed_moe`` consumes preselected routes, so the
    routed scaling factor is folded into the supplied weights and the call is
    made with ``routed_scaling_factor=1.0``.  TRT-LLM wants [up; gate] and a
    multiple of four experts; the activation quantization stays inside the
    timed region, as the contract requires.

    The baseline is autotuned, warmed up on a side stream and then captured
    into a CUDA graph, so the timed callable is one ``graph.replay()``.  This
    mirrors the evaluation harness, whose alphamoe baseline captures the whole
    quantize-plus-expert operator in ``prepare()`` and times ``run_prepared``.
    Timing an uncaptured baseline instead charges it per-launch CPU dispatch
    that the harness does not, which inflates the reported speedup.
    """

    def build():
        from flashinfer import autotune
        from flashinfer.fused_moe import trtllm_fp8_block_scale_routed_moe

        cfg: AlphaMoEConfig = case["config"]
        num_tokens = int(cfg.num_tokens)
        gemm1_weights = case["gemm1_weights"]
        gemm1_weights_scale = case["gemm1_weights_scale"]
        gate, up = gemm1_weights.chunk(2, dim=1)
        gemm1_weights = torch.cat((up, gate), dim=1).contiguous()
        gate_s, up_s = gemm1_weights_scale.chunk(2, dim=1)
        gemm1_weights_scale = torch.cat((up_s, gate_s), dim=1).contiguous()
        weights = case["topk_weights"]
        if float(cfg.routed_scaling_factor) != 1.0:
            weights = (weights * float(cfg.routed_scaling_factor)).contiguous()

        def launch() -> None:
            x_q, x_scale = _quantize_per_token_group(case["hidden_states"])
            trtllm_fp8_block_scale_routed_moe(
                topk_ids=(case["topk_ids"], weights),
                routing_bias=None,
                hidden_states=x_q,
                hidden_states_scale=x_scale.t().contiguous(),
                gemm1_weights=gemm1_weights,
                gemm1_weights_scale=gemm1_weights_scale,
                gemm2_weights=case["gemm2_weights"],
                gemm2_weights_scale=case["gemm2_weights_scale"],
                num_experts=NUM_EXPERTS,
                top_k=TOPK,
                n_group=None,
                topk_group=None,
                intermediate_size=INTERMEDIATE,
                local_expert_offset=0,
                local_num_experts=NUM_EXPERTS,
                routed_scaling_factor=1.0,
                routing_method_type=5,
                use_shuffled_weight=False,
                tune_max_num_tokens=num_tokens,
            )

        with autotune(tuning_buckets=(max(1, num_tokens),)):
            launch()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            launch()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        return graph.replay

    return build


def prepare_bench(*, backend_config=None, **kwargs: Any):
    """Trace and compile before the bench suite assigns a GPU."""
    from tirx_kernels.runner import prepared_gpu_benchmark

    num_ctas = _num_ctas(**kwargs)
    config = dict(kwargs)
    config.pop("num_ctas", None)
    cfg = _cfg(**config)
    _precompile(
        int(cfg.num_tokens),
        TOPK,
        NUM_EXPERTS,
        HIDDEN,
        INTERMEDIATE,
        num_ctas,
        backend_config=backend_config,
    )
    state = {"config": config, "num_ctas": num_ctas}
    return prepared_gpu_benchmark(run_gpu, state, backend_config=backend_config)


def run_gpu(
    prepared,
    *,
    warmup: int | None = None,
    repeat: int | None = None,
    timer: str | None = None,
    backend_config=None,
    **kwargs: Any,
) -> dict[str, Any]:
    _assert_supported_arch()
    config = dict(prepared["config"])
    config.update(kwargs)
    rounds = config.pop("rounds", 5)
    cooldown_s = config.pop("cooldown_s", 1.0)
    config.pop("num_ctas", None)
    case = prepare_data(**config, num_ctas=prepared["num_ctas"])
    launch = _launcher(case, backend_config=backend_config)
    launch()
    torch.cuda.synchronize()

    from tirx_kernels.runner import bench

    return bench(
        {"tirx": launch},
        references={"flashinfer_trtllm_fp8_block_scale_routed_moe": _flashinfer_builder(case)},
        warmup=warmup,
        repeat=repeat,
        timer=timer,
        rounds=rounds,
        cooldown_s=cooldown_s,
    )


def run_bench(
    *,
    warmup: int | None = None,
    repeat: int | None = None,
    timer: str | None = None,
    backend_config=None,
    **kwargs: Any,
) -> dict[str, Any]:
    config = dict(kwargs)
    protocol = {name: config.pop(name) for name in ("rounds", "cooldown_s") if name in config}
    prepared = prepare_bench(**config, backend_config=backend_config)
    return prepared.run_gpu(warmup=warmup, repeat=repeat, timer=timer, **protocol)


__all__ = [
    "BENCH_CONFIGS",
    "CONFIGS",
    "KERNEL_META",
    "check_correctness",
    "get_kernel",
    "prepare_bench",
    "prepare_data",
    "run_bench",
    "run_test",
]
