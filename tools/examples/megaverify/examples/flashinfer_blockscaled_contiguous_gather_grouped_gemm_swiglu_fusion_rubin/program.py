# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
# may be used to endorse or promote products derived from this software without
# specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DAMAGES ARISING IN ANY WAY
# OUT OF THE USE OF THIS SOFTWARE.
#
# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ 012cfdb97f217e0d48bc9352c17a74068c9e495b)
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors
# ruff: noqa: SIM117

"""SM107 gathered grouped block-scaled GEMM with fused SwiGLU and FP4 output.

Upstream source:
- flashinfer/fused_moe/cute_dsl/rubin/
  blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion.py
"""

import importlib
import sys
from functools import cache

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk

R, W = mk.permission.R, mk.permission.W
from tirx_kernels.ported.flashinfer.utils.source_checkout import flashinfer_source_root
from tirx_kernels.runner import cache_backend_config

KERNEL_META = {
    "name": "blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin",
    "category": "ported.flashinfer",
    "runtime_cuda_archs": ["sm_107a"],
    "reference_requirements": (
        {
            "package": "flashinfer-python",
            "git": {
                "url": "https://github.com/flashinfer-ai/flashinfer.git",
                "commit": "012cfdb97f217e0d48bc9352c17a74068c9e495b",
            },
            "import": "flashinfer",
        },
        {
            "package": "nvidia-cutlass-dsl",
            "specifier": "==4.8.0.dev0",
            "import": "cutlass",
        },
    ),
}

_TRY_WAIT_TICKS = 10_000_000
_TILE_M = 128
_TILE_N = 128
_TILE_K = 256
_EPI_N = 64
_AB_STAGES = 8
_C_STAGES = 9
_ACC_STAGES = 2
_TILE_STAGES = 2
_SFA_TMEM_STAGES = 4
_KERNEL_THREADS = 640
_SMEM_BYTES = 332_800
_TMEM_COLUMNS = 576

_INFO_OFFSET = 0
_A_FULL_OFFSET = 40
_B_FULL_OFFSET = 168
_SFA_FULL_OFFSET = 296
_SFA_T_FULL_OFFSET = 424
_ACC_FULL_OFFSET = 488
_TILE_FULL_OFFSET = 520
_TMEM_DEALLOC_OFFSET = 552
_TMEM_PTR_OFFSET = 560
_C_OFFSET = 1024
_SFA_OFFSET = 37_888
_A_OFFSET = 54_272
_B_OFFSET = 185_344
_SFB_OFFSET = 316_416


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _routing_counts(num_experts, seq_len, routing="balanced"):
    total = seq_len * 8
    if routing == "empty_edges" and num_experts > 2:
        live = num_experts - 2
        base, extra = divmod(total, live)
        return (0, *(base + (index < extra) for index in range(live)), 0)
    base, extra = divmod(total, num_experts)
    return tuple(base + (index < extra) for index in range(num_experts))


def _problem(num_experts, seq_len, N, K_dim, routing="balanced"):
    if min(num_experts, seq_len, N, K_dim) <= 0:
        raise ValueError("num_experts, seq_len, N, and K must be positive")
    if N % 128 or K_dim % 256:
        raise ValueError(
            "the Rubin production tactic requires N%128 == 0 and K%256 == 0"
        )
    counts = _routing_counts(num_experts, seq_len, routing)
    aligned = tuple(_ceil_div(count, 128) * 128 for count in counts)
    return counts, sum(aligned), sum(value // 128 for value in aligned)


def _case(label, num_experts, seq_len, N, K_dim, routing="balanced"):
    counts = _routing_counts(num_experts, seq_len, routing)
    return {
        "label": label,
        "num_experts": num_experts,
        "seq_len": seq_len,
        "expected_m_per_expert": min(counts) if counts else 0,
        "N": N,
        "K": K_dim,
        "routing": routing,
        "a_dtype": "float4_e2m1fn",
        "b_dtype": "float4_e2m1fn",
        "sf_dtype": "float8_e4m3fn",
        "sf_vec_size": 16,
        "c_dtype": "float4_e2m1fn",
        "topk": 8,
        "tactic": 0,
        "a_path": "cpasync",
        "vectorized_f32": True,
        "raster_along_m": False,
        "use_pdl": True,
        "alpha": 1.0,
        "ugpu_half_gemm": False,
    }


CONFIGS = [
    _case("tiny_single", 1, 16, 128, 256),
    _case("k_multistage", 3, 33, 256, 512),
    _case("n_multitile", 6, 64, 384, 768),
    _case("routing_tail", 8, 129, 512, 1024),
    _case("empty_edge_experts", 6, 17, 256, 512, "empty_edges"),
    _case("many_experts", 72, 64, 128, 256),
    _case("production_shape_smoke", 1, 128, 4096, 7168),
]


def _production_profiles():
    profiles = [
        (6, 768, 1024),
        (6, 384, 512),
        (1, 128, 1024),
        (2, 128, 512),
        (4, 128, 256),
    ]
    for ranks in (4, 8, 16, 32, 36, 48, 72):
        for tokens in (64, 128, 256, 384, 512, 768, 1024):
            groups = 288 // ranks
            profiles.append((groups, tokens, tokens * 8 // groups))
    answer = []
    for groups, tokens, expected in profiles:
        if not any(g == groups and e == expected for g, _, e in answer):
            answer.append((groups, tokens, expected))
    return tuple(answer)


BENCH_CONFIGS = [
    {
        **_case(f"bench_g{groups}_m{expected}_n4096_k7168", groups, tokens, 4096, 7168),
        "expected_m_per_expert": expected,
    }
    for groups, tokens, expected in _production_profiles()
]
assert len(BENCH_CONFIGS) == 51


def _descriptor_base(ldo, sdo, swizzle):
    arrangement = {0: 0, 1: 6, 2: 4, 3: 2, 4: 1}[swizzle]
    value = (ldo & 0x3FFF) << 16
    value |= (sdo & 0x3FFF) << 32
    value |= 1 << 46
    value |= (arrangement & 7) << 61
    return value & 0xFFFFFFFFFFFFFFFF


def _descriptor_with_address(base, shared_address):
    field = txl.cast(
        txl.bitwise_and(
            txl.shift_right(shared_address, txl.uint32(4)), txl.uint32(0x7FFF)
        ),
        "uint64",
    )
    return txl.bitwise_or(txl.uint64(base), field)


def _instruction_descriptor():
    # PTX FP4 descriptor: K128 and SM107 sparsity-version v1 (also for dense MMA).
    value = (1 << 3) | (1 << 7) | (1 << 10) | (1 << 12)
    value |= ((128 >> 3) & 0x3F) << 17
    value |= (0 & 3) << 23
    value |= ((128 >> 4) & 0x1F) << 24
    return value & 0xFFFFFFFF


def _advance(state):
    state.advance()


def _elected():
    lane = txl.local_scalar("uint32")
    pred = txl.local_scalar("uint32")
    txl.ptx.elect_sync(lane, pred, txl.uint32(0xFFFFFFFF))
    return pred == txl.uint32(1)


def _try_wait(dst, barrier, phase):
    txl.ptx.mbarrier.try_wait.parity.acquire.cta.shared__cta.b64(
        dst, barrier, txl.cast(phase, "uint32")
    )


def _wait(barrier, phase):
    ready = txl.local_scalar("uint32", init=txl.uint32(0))
    with txl.while_(ready == txl.uint32(0)):
        txl.ptx.mbarrier.try_wait.parity.shared.b64(
            ready, barrier, txl.cast(phase, "uint32"), txl.uint32(_TRY_WAIT_TICKS)
        )


def _validate_config(config):
    required = {
        "a_dtype": "float4_e2m1fn",
        "b_dtype": "float4_e2m1fn",
        "sf_dtype": "float8_e4m3fn",
        "sf_vec_size": 16,
        "c_dtype": "float4_e2m1fn",
        "topk": 8,
        "tactic": 0,
        "a_path": "cpasync",
        "vectorized_f32": True,
        "raster_along_m": False,
        "ugpu_half_gemm": False,
    }
    for key, expected in required.items():
        if config.get(key, expected) != expected:
            raise ValueError(
                f"production Rubin specialization requires {key}={expected!r}"
            )


@cache_backend_config
def _make_kernel(
    num_experts, seq_len, N, K_dim, routing, num_sms, use_pdl, *, backend_config=None
):
    counts, permuted_m, permuted_tiles = _problem(
        num_experts, seq_len, N, K_dim, routing
    )
    del counts
    n_tiles = N // _TILE_N
    k_tiles = K_dim // _TILE_K
    total_work = permuted_tiles * n_tiles
    num_clusters = min(total_work, num_sms)
    if num_clusters <= 0:
        raise ValueError("routing must contain at least one active tile")
    balance_persistent_grid = routing == "balanced" and (
        (num_experts == 9 and permuted_tiles in (36, 72))
        or (num_experts == 18 and permuted_tiles == 72)
    )
    materialize_gather_a = (
        routing == "balanced" and num_experts == 9 and permuted_tiles == 72
    )
    if balance_persistent_grid:
        persistent_rounds = _ceil_div(total_work, num_clusters)
        num_clusters = _ceil_div(total_work, persistent_rounds)
    a_desc_base = _descriptor_base(1, 64, 3)
    b_desc_base = _descriptor_base(1, 64, 3)
    sf_desc_base = _descriptor_base(1, 8, 0)
    instr_desc = _instruction_descriptor()

    def prepare_host(params):
        b = params["b"]
        sfb = params["sfb"]
        c = params["c"]
        b_map = txl.stack_alloca("tensormap", 1)
        sfb_map = txl.stack_alloca("tensormap", 1)
        c_map = txl.stack_alloca("tensormap", 1)

        def encode(desc, dtype, rank, data, *fields):
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled", desc, dtype, rank, data, *fields
            )

        encode(
            b_map,
            "float4_e2m1fn",
            3,
            b.data,
            K_dim,
            N,
            num_experts,
            K_dim // 2,
            N * K_dim // 2,
            256,
            128,
            1,
            1,
            1,
            1,
            0,
            3,
            2,
            0,
            13,
        )
        sf_k_groups = K_dim // 64
        sf_n_groups = N // 128
        encode(
            sfb_map,
            "uint16",
            4,
            sfb.data,
            256,
            sf_k_groups,
            sf_n_groups,
            num_experts,
            512,
            sf_k_groups * 512,
            sf_n_groups * sf_k_groups * 512,
            256,
            4,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            2,
            0,
        )
        encode(
            c_map,
            "float4_e2m1fn",
            3,
            c.data,
            N // 2,
            permuted_m,
            1,
            N // 4,
            permuted_m * N // 4,
            64,
            128,
            1,
            1,
            1,
            1,
            0,
            1,
            2,
            0,
            13,
        )
        return b_map, sfb_map, c_map

    def kernel(
        a,
        b,
        sfa,
        sfb,
        c,
        sfc,
        alpha,
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
        token_id_mapping,
        num_non_exiting_tiles,
        global_scale,
    ):
        host = prepare_host(
            {
                "a": a,
                "b": b,
                "sfa": sfa,
                "sfb": sfb,
                "c": c,
                "sfc": sfc,
                "alpha": alpha,
                "tile_idx_to_expert_idx": tile_idx_to_expert_idx,
                "tile_idx_to_mn_limit": tile_idx_to_mn_limit,
                "token_id_mapping": token_id_mapping,
                "num_non_exiting_tiles": num_non_exiting_tiles,
                "global_scale": global_scale,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                block=20 * 32,
                grid=(1, 1, num_clusters),
                cluster=[1, 1],
                preferred_cluster=[1, 1],
                # The original launches with programmatic stream serialization when `use_pdl`.
                programmatic_stream_serialization=use_pdl,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(
                min_blocks_per_sm=1, required_block_size=True
            ),
            backend_config=backend_config,
        )

        del b, sfb, c
        b_map, sfb_map, c_map = host
        _bx, _by, work_id = txl.cta_id()
        cluster_x, cluster_y = (
            txl.cuda.cluster_cta_id("x"),
            txl.cuda.cluster_cta_id("y"),
        )
        del _bx, _by, cluster_x, cluster_y
        warp = txl.warp_id()
        lane = txl.lane_id()

        roles = txl.specialize(chain_dispatch=True)
        epilogue_role = roles.role("epilogue", warps=[0, 1, 2, 3], regs=168)
        gather_a_role = roles.role("gather_a", warps=[4, 5, 6, 7], regs=80)
        # These four warps retain the entry allocation.  The source calls
        # setmaxnreg only for the epilogue, A/SFA gather, and SFA transform
        # warps; assigning an explicit target here would both invent an
        # instruction and over-subscribe the rounded 20-warp CTA pool.
        mma_role = roles.role("mma", warps=[8])
        tma_role = roles.role("tma", warps=[9])
        scheduler_role = roles.role("scheduler", warps=[10])
        idle_role = roles.role("idle", warps=[11])
        gather_sfa_role = roles.role("gather_sfa", warps=[12, 13, 14, 15], regs=80)
        transform_role = roles.role("transform_sfa", warps=[16, 17, 18, 19], regs=48)

        smem = txl.alloc_tensor((_SMEM_BYTES,), "uint8", scope="shared.dyn", align=1024)
        pool = txl.smem_pool(base=smem)
        info = pool.alloc((10,), "int32", align=4)
        a_full_bar = txl.MBarrier(pool, 8)
        a_empty_bar = txl.TCGen05Bar(pool, 8)
        b_full_bar = txl.TMABar(pool, 8)
        b_empty_bar = txl.TCGen05Bar(pool, 8)
        sfa_full_bar = txl.MBarrier(pool, 8)
        sfa_empty_bar = txl.MBarrier(pool, 8)
        sfa_t_full_bar = txl.MBarrier(pool, 4)
        sfa_t_empty_bar = txl.TCGen05Bar(pool, 4)
        acc_full_bar = txl.TCGen05Bar(pool, 2)
        acc_empty_bar = txl.MBarrier(pool, 2)
        tile_full_bar = txl.MBarrier(pool, 2)
        tile_empty_bar = txl.MBarrier(pool, 2)
        if pool.bytes != _TMEM_DEALLOC_OFFSET:
            raise AssertionError(f"protocol layout changed: {pool.bytes}")
        _tmem_dealloc = pool.alloc((1,), "uint64", align=8)
        tmem_slot = pool.alloc((1,), "uint32", align=4)
        del _tmem_dealloc
        if pool.bytes != _TMEM_PTR_OFFSET + 4:
            raise AssertionError(f"protocol header changed: {pool.bytes}")

        launcher = mk.link()
        a_full = mk.link(mk.contracts.Mbarrier, a_full_bar, wait_hint=_TRY_WAIT_TICKS)
        a_empty = mk.link(mk.contracts.Mbarrier, a_empty_bar, wait_hint=_TRY_WAIT_TICKS)
        b_full = mk.link(mk.contracts.Mbarrier, b_full_bar, wait_hint=_TRY_WAIT_TICKS)
        b_empty = mk.link(mk.contracts.Mbarrier, b_empty_bar, wait_hint=_TRY_WAIT_TICKS)
        sfa_full = mk.link(
            mk.contracts.Mbarrier, sfa_full_bar, wait_hint=_TRY_WAIT_TICKS
        )
        sfa_empty = mk.link(
            mk.contracts.Mbarrier, sfa_empty_bar, wait_hint=_TRY_WAIT_TICKS
        )
        sfa_t_full = mk.link(
            mk.contracts.Mbarrier, sfa_t_full_bar, wait_hint=_TRY_WAIT_TICKS
        )
        sfa_t_empty = mk.link(
            mk.contracts.Mbarrier, sfa_t_empty_bar, wait_hint=_TRY_WAIT_TICKS
        )
        acc_full = mk.link(
            mk.contracts.Mbarrier, acc_full_bar, wait_hint=_TRY_WAIT_TICKS
        )
        acc_empty = mk.link(
            mk.contracts.Mbarrier, acc_empty_bar, wait_hint=_TRY_WAIT_TICKS
        )
        tile_full = mk.link(
            mk.contracts.Mbarrier, tile_full_bar, wait_hint=_TRY_WAIT_TICKS
        )
        tile_empty = mk.link(
            mk.contracts.Mbarrier, tile_empty_bar, wait_hint=_TRY_WAIT_TICKS
        )
        stored = mk.link(mk.contracts.BulkGroup)

        def a_piece(stage):
            return W(smem[_A_OFFSET + stage * 16384 : _A_OFFSET + (stage + 1) * 16384])

        def b_pieces(stage):
            return (
                W(smem[_B_OFFSET + stage * 16384 : _B_OFFSET + (stage + 1) * 16384]),
                W(smem[_SFB_OFFSET + stage * 2048 : _SFB_OFFSET + (stage + 1) * 2048]),
            )

        def sf_piece(stage, own=W):
            return own(
                smem[_SFA_OFFSET + stage * 2048 : _SFA_OFFSET + (stage + 1) * 2048]
            )

        def sf_t_piece(stage, lo=0, hi=128):
            return W((tmem_slot, lo, hi, 256 + stage * 16, 256 + (stage + 1) * 16))

        def acc_piece(stage, lo=0, hi=128):
            if isinstance(lo, int) and isinstance(hi, int) and lo == 0 and hi == 128:
                return tuple(
                    W((tmem_slot, r, r + 32, stage * 128, (stage + 1) * 128))
                    for r in range(0, 128, 32)
                )
            return W((tmem_slot, lo, hi, stage * 128, (stage + 1) * 128))

        def c_row(stage, on=True):
            start = _C_OFFSET + stage * 4096 + warp * 1024 + lane * 32
            return W(smem[start : start + (32 if on is True else txl.if_then_else(on, 32, 0))])

        def c_stored(stage, on):
            start = _C_OFFSET + stage * 4096
            return W(smem[start : start + txl.if_then_else(on, 4096, 0)])

        def c_window(tile_m, tile_n, on):
            # on=False names no bytes in either dimension (a work id past the active tiles has no rows).
            n = txl.if_then_else(on, tile_n * 64, 0)
            m = txl.if_then_else(on, tile_m * 128, 0)
            return W(
                (
                    c_map,
                    (n, txl.if_then_else(on, n + 64, n)),
                    (m, txl.if_then_else(on, m + 128, m)),
                    (0, 1),
                )
            )

        def gathered_a(stage, thread):
            pieces = []
            for item in range(8):
                unswizzled = (
                    _A_OFFSET
                    + stage * 16384
                    + (thread // 8 + item * 16) * 128
                    + (thread % 8) * 16
                )
                swizzled = txl.bitwise_xor(
                    unswizzled, txl.bitwise_and(txl.shift_right(unswizzled, 3), 112)
                )
                pieces.append(W(smem[swizzled : swizzled + 16]))
            return tuple(pieces)

        def gathered_row(tile_m, row):
            # Marker-only lookups of the immutable routing tables: the producer's token row and validity.
            global_row = tile_m * 128 + row
            valid = global_row < tile_idx_to_mn_limit[tile_m]
            return txl.if_then_else(valid, token_id_mapping[global_row] // 8, 0), valid

        def a_sources(tile_m, count, rows):
            pieces = []
            for row in rows:
                token_row, valid = gathered_row(tile_m, row)
                begin = token_row * K_dim // 2 + count * 128
                pieces.append(R(a[begin : begin + txl.if_then_else(valid, 128, 0)]))
            return tuple(pieces)

        def sfa_source(tile_m, count, row):
            token_row, valid = gathered_row(tile_m, row)
            begin = token_row * (K_dim // 16) + count * 16
            return R(sfa[begin : begin + txl.if_then_else(valid, 16, 0)])

        def source_item(tile_m, tile_n, count):
            # One launcher identity per K-stage item: every lane's source share is one loan.
            return (tile_m * n_tiles + tile_n) * k_tiles + count

        def b_sources(tile_n, expert, count):
            return (
                R(
                    (
                        b_map,
                        (count * 256, (count + 1) * 256),
                        (tile_n * 128, (tile_n + 1) * 128),
                        (expert, expert + 1),
                    )
                ),
                R(
                    (
                        sfb_map,
                        (0, 256),
                        (count * 4, (count + 1) * 4),
                        (tile_n, tile_n + 1),
                        (expert, expert + 1),
                    )
                ),
            )

        with txl.if_((warp == 0) & (lane == 0)), txl.then_():
            for stage in range(8):
                mk.give(
                    a_empty,
                    stage,
                    at=(stage, 1),
                    completion="init",
                    owns=a_piece(stage),
                )
                mk.give(
                    b_empty,
                    stage,
                    at=(stage, 1),
                    completion="init",
                    owns=b_pieces(stage),
                )
                mk.give(
                    sfa_empty,
                    stage,
                    at=(stage, 1),
                    completion="init",
                    owns=sf_piece(stage),
                )
            for stage in range(4):
                mk.give(
                    sfa_t_empty,
                    stage,
                    at=(stage, 1),
                    completion="init",
                    owns=sf_t_piece(stage),
                )
            for stage in range(2):
                mk.give(
                    acc_empty,
                    stage,
                    at=(stage, 1),
                    completion="init",
                    owns=acc_piece(stage),
                )
                mk.give(
                    tile_empty,
                    stage,
                    at=(stage, 1),
                    completion="init",
                    owns=W(info[stage * 5 : (stage + 1) * 5]),
                )

        with tma_role:
            txl.ptx.prefetch.tensormap(txl.address_of(b_map))
            txl.ptx.prefetch.tensormap(txl.address_of(sfb_map))
            txl.ptx.prefetch.tensormap(txl.address_of(c_map))

        def init_pipe(full_bar, empty_bar, stages, full_arrivals, empty_arrivals):
            with txl.if_(_elected()), txl.then_():
                with txl.unroll(0, stages) as stage:
                    txl.ptx.mbarrier.init.shared.b64(
                        full_bar.ptr_to([stage]), txl.uint32(full_arrivals)
                    )
            with txl.if_(_elected()), txl.then_():
                with txl.unroll(0, stages) as stage:
                    txl.ptx.mbarrier.init.shared.b64(
                        empty_bar.ptr_to([stage]), txl.uint32(empty_arrivals)
                    )

        with txl.if_(warp == 0), txl.then_():
            init_pipe(sfa_full_bar, sfa_empty_bar, 8, 128, 128)
            init_pipe(sfa_t_full_bar, sfa_t_empty_bar, 4, 128, 1)
            init_pipe(a_full_bar, a_empty_bar, 8, 128, 1)
            init_pipe(b_full_bar, b_empty_bar, 8, 1, 1)
            init_pipe(acc_full_bar, acc_empty_bar, 2, 1, 4)
            init_pipe(tile_full_bar, tile_empty_bar, 2, 32, 576)
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(_KERNEL_THREADS))
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.bar.sync(txl.uint32(0), txl.uint32(_KERNEL_THREADS))
        if use_pdl:
            txl.ptx.griddepcontrol.wait()

        smem_base = txl.local_scalar("uint32")
        txl.assign(smem_base, txl.cuda.cvta_generic_to_shared(smem.ptr_to([0])))
        a_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(a_desc_base, smem_base + _A_OFFSET)
        )
        b_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(b_desc_base, smem_base + _B_OFFSET)
        )

        def wait_and_read_info(state, tile_m, tile_n, expert, valid, mn_limit=None):
            with mk.task("receive_work", (state.stage, warp, lane)):
                mk.take(
                    tile_full,
                    state.stage,
                    at=(state.stage, state.phase),
                    owns=R(info[state.stage * 5 : (state.stage + 1) * 5]),
                )
                base = state.stage * 5
                txl.ptx.ld.shared.b32(tile_m, info.ptr_to([base]))
                txl.ptx.ld.shared.b32(tile_n, info.ptr_to([base + 1]))
                txl.ptx.ld.shared.b32(expert, info.ptr_to([base + 2]))
                txl.ptx.ld.shared.b32(valid, info.ptr_to([base + 3]))
                if mn_limit is not None:
                    txl.ptx.ld.shared.b32(mn_limit, info.ptr_to([base + 4]))
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(
                    tile_empty,
                    state.stage,
                    at=(state.stage, state.phase),
                    owns=W(info[state.stage * 5 : (state.stage + 1) * 5]),
                )
            _advance(state)

        def drain_empty(empty_bar, state, stages):
            with txl.unroll(0, stages) as _stage:
                _wait(empty_bar.ptr_to([state.stage]), state.phase)
                _advance(state)
            del _stage

        with scheduler_role:
            state = txl.PipelineState(2, phase=1)
            work = txl.local_scalar("int32", init=work_id)
            active_tiles = txl.local_scalar("int32")
            with mk.task("active_work_count", lane):
                mk.take(launcher, warp * 32 + lane, owns=R(num_non_exiting_tiles[0:1]))
                txl.ptx.ld.global_.s32(active_tiles, num_non_exiting_tiles.ptr_to([0]))
                mk.give(launcher, warp * 32 + lane, owns=R(num_non_exiting_tiles[0:1]))
            with txl.while_(work < active_tiles * n_tiles):
                tile_m = work // n_tiles
                tile_n = work % n_tiles
                with mk.task("publish_work", work):
                    mk.take(
                        tile_empty,
                        state.stage,
                        at=(state.stage, state.phase),
                        owns=W(info[state.stage * 5 : (state.stage + 1) * 5]),
                    )
                    expert = txl.local_scalar("int32")
                    limit = txl.local_scalar("int32")
                    routes = (
                        R(tile_idx_to_expert_idx[tile_m : tile_m + 1]),
                        R(tile_idx_to_mn_limit[tile_m : tile_m + 1]),
                    )
                    mk.take(launcher, work, owns=routes)
                    txl.ptx.ld.global_.s32(
                        expert, tile_idx_to_expert_idx.ptr_to([tile_m])
                    )
                    txl.ptx.ld.global_.s32(limit, tile_idx_to_mn_limit.ptr_to([tile_m]))
                    with txl.if_(_elected()), txl.then_():
                        base = state.stage * 5
                        txl.ptx.st.shared.b32(info.ptr_to([base]), tile_m)
                        txl.ptx.st.shared.b32(info.ptr_to([base + 1]), tile_n)
                        txl.ptx.st.shared.b32(info.ptr_to([base + 2]), expert)
                        txl.ptx.st.shared.b32(info.ptr_to([base + 3]), txl.int32(1))
                        txl.ptx.st.shared.b32(info.ptr_to([base + 4]), limit)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.bar.sync(txl.uint32(4), txl.uint32(32))
                    mk.give(launcher, work, owns=routes)
                    mk.give(
                        tile_full,
                        state.stage,
                        at=(state.stage, state.phase ^ 1),
                        owns=W(info[state.stage * 5 : (state.stage + 1) * 5]),
                    )
                _advance(state)
                txl.assign(work, work + num_clusters)
            with mk.task("publish_end", work):
                mk.take(
                    tile_empty,
                    state.stage,
                    at=(state.stage, state.phase),
                    owns=W(info[state.stage * 5 : (state.stage + 1) * 5]),
                )
                with txl.if_(_elected()), txl.then_():
                    base = state.stage * 5
                    txl.ptx.st.shared.b32(info.ptr_to([base]), txl.int32(0))
                    txl.ptx.st.shared.b32(info.ptr_to([base + 1]), txl.int32(0))
                    txl.ptx.st.shared.b32(info.ptr_to([base + 2]), txl.int32(-1))
                    txl.ptx.st.shared.b32(info.ptr_to([base + 3]), txl.int32(0))
                    txl.ptx.st.shared.b32(info.ptr_to([base + 4]), txl.int32(-1))
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.sync(txl.uint32(4), txl.uint32(32))
                mk.give(
                    tile_full,
                    state.stage,
                    at=(state.stage, state.phase ^ 1),
                    owns=W(info[state.stage * 5 : (state.stage + 1) * 5]),
                )
            _advance(state)
            drain_empty(tile_empty_bar, state, 2)

        with gather_a_role:
            thread = (warp - 4) * 32 + lane
            tile_state = txl.PipelineState(2, phase=0)
            producer = txl.PipelineState(8, phase=1)
            if materialize_gather_a:
                source_bases = txl.alloc_local((8,), "uint64")
                row_base = txl.local_scalar("int32", init=thread // 8)
                byte_base = txl.local_scalar("int32", init=(thread % 8) * 16)
                unswizzled_base = txl.local_scalar(
                    "uint32",
                    init=smem_base
                    + txl.uint32(_A_OFFSET)
                    + txl.cast(row_base * 128 + byte_base, "uint32"),
                )
                swizzled_base = txl.local_scalar(
                    "int32",
                    init=txl.cast(
                        txl.bitwise_xor(
                            unswizzled_base,
                            txl.bitwise_and(
                                txl.shift_right(unswizzled_base, txl.uint32(3)),
                                txl.uint32(112),
                            ),
                        )
                        - smem_base,
                        "int32",
                    ),
                )
            else:
                token_rows = txl.alloc_local((8,), "int32")
            predicates = txl.alloc_local((8,), "uint32")
            tile_m = txl.local_scalar("int32")
            tile_n = txl.local_scalar("int32")
            expert = txl.local_scalar("int32")
            valid = txl.local_scalar("int32")
            mn_limit = txl.local_scalar("int32")
            wait_and_read_info(tile_state, tile_m, tile_n, expert, valid, mn_limit)
            with txl.while_(valid != 0):
                input_rows = []
                for item in range(8):
                    row = thread // 8 + item * 16
                    global_row = tile_m * 128 + row
                    token = txl.local_scalar("int32")
                    with mk.task("a_route", (tile_m, tile_n, item, thread)):
                        mk.take(
                            launcher,
                            warp * 32 + lane,
                            owns=R(token_id_mapping[global_row : global_row + 1]),
                        )
                        txl.ptx.ld.global_.s32(
                            token, token_id_mapping.ptr_to([global_row])
                        )
                        mk.give(
                            launcher,
                            warp * 32 + lane,
                            owns=R(token_id_mapping[global_row : global_row + 1]),
                        )
                    txl.assign(
                        predicates[item], txl.cast(global_row < mn_limit, "uint32")
                    )
                    token_row = txl.local_scalar(
                        "int32",
                        init=txl.if_then_else(global_row < mn_limit, token // 8, 0),
                    )
                    input_rows.append(token_row)
                    if materialize_gather_a:
                        txl.assign(
                            source_bases[item],
                            txl.reinterpret(
                                a.ptr_to(
                                    [
                                        txl.cast(token_row, "int64") * K_dim // 2
                                        + txl.cast(byte_base, "int64")
                                    ]
                                ),
                                ty="uint64",
                            ),
                        )
                    else:
                        txl.assign(token_rows[item], token_row)
                count = txl.local_scalar("int32", init=0)
                with txl.while_(count < k_tiles):
                    with mk.task("gather_a_stage", (tile_m, tile_n, count, warp)):
                        destination_pieces = gathered_a(producer.stage, thread)
                        mk.take(
                            a_empty,
                            producer.stage,
                            at=(producer.stage, producer.phase),
                            owns=destination_pieces,
                        )
                        source_pieces = tuple(
                            R(
                                a[
                                    input_rows[item] * K_dim // 2
                                    + count * 128
                                    + (thread % 8) * 16 : input_rows[item] * K_dim // 2
                                    + count * 128
                                    + (thread % 8) * 16
                                    + txl.if_then_else(predicates[item] != 0, 16, 0)
                                ]
                            )
                            for item in range(8)
                        )
                        mk.take(
                            launcher,
                            source_item(tile_m, tile_n, count),
                            owns=source_pieces,
                        )
                        # The prior MMA reads A through the async proxy; cp.async
                        # reuses it through the generic proxy after this handoff.
                        txl.ptx.fence.proxy.async_.shared__cta()
                        if materialize_gather_a:
                            count_uniform = txl.uniform(count)
                            k_offset = txl.local_scalar("uint64")
                            txl.ptx.shl.b64(
                                k_offset,
                                txl.cast(count_uniform, "uint64"),
                                txl.uint32(7),
                            )
                            stage_offset = txl.local_scalar(
                                "int32", init=producer.stage * 16_384
                            )
                            for item in range(8):
                                destination = (
                                    swizzled_base + stage_offset + item * 2_048
                                )
                                txl.ptx["cp.async.cg.shared.global.L2::128B"](
                                    smem.ptr_to([destination]),
                                    txl.reinterpret(
                                        source_bases[item] + k_offset, ty="handle"
                                    ),
                                    16,
                                    txl.cast(
                                        txl.if_then_else(predicates[item] != 0, 16, 0),
                                        "uint32",
                                    ),
                                )
                        else:
                            for item in range(8):
                                row = thread // 8 + item * 16
                                byte = (thread % 8) * 16
                                unswizzled = (
                                    smem_base
                                    + _A_OFFSET
                                    + producer.stage * 16_384
                                    + row * 128
                                    + byte
                                )
                                swizzled = txl.bitwise_xor(
                                    unswizzled,
                                    txl.bitwise_and(
                                        txl.shift_right(unswizzled, txl.uint32(3)),
                                        txl.uint32(112),
                                    ),
                                )
                                source = (
                                    txl.cast(token_rows[item], "int64") * K_dim // 2
                                    + txl.cast(count, "int64") * 128
                                    + byte
                                )
                                txl.ptx["cp.async.cg.shared.global.L2::128B"](
                                    smem.ptr_to(
                                        [txl.cast(swizzled - smem_base, "int32")]
                                    ),
                                    a.ptr_to([source]),
                                    16,
                                    txl.cast(
                                        txl.if_then_else(predicates[item] != 0, 16, 0),
                                        "uint32",
                                    ),
                                )
                        mk.give(
                            a_full,
                            producer.stage,
                            at=(producer.stage, producer.phase ^ 1),
                            completion="cp_async",
                            owns=(*destination_pieces, *source_pieces),
                        )
                    _advance(producer)
                    txl.assign(count, count + 1)
                wait_and_read_info(tile_state, tile_m, tile_n, expert, valid, mn_limit)
            drain_empty(a_empty_bar, producer, 8)

        with gather_sfa_role:
            thread = (warp - 12) * 32 + lane
            tile_state = txl.PipelineState(2, phase=0)
            producer = txl.PipelineState(8, phase=1)
            tile_m = txl.local_scalar("int32")
            tile_n = txl.local_scalar("int32")
            expert = txl.local_scalar("int32")
            valid = txl.local_scalar("int32")
            mn_limit = txl.local_scalar("int32")
            wait_and_read_info(tile_state, tile_m, tile_n, expert, valid, mn_limit)
            with txl.while_(valid != 0):
                global_row = tile_m * 128 + thread
                token = txl.local_scalar("int32")
                with mk.task("sfa_route", (tile_m, tile_n, thread)):
                    mk.take(
                        launcher,
                        warp * 32 + lane,
                        owns=R(token_id_mapping[global_row : global_row + 1]),
                    )
                    txl.ptx.ld.global_.s32(token, token_id_mapping.ptr_to([global_row]))
                    mk.give(
                        launcher,
                        warp * 32 + lane,
                        owns=R(token_id_mapping[global_row : global_row + 1]),
                    )
                source_row = txl.local_scalar(
                    "int32", init=txl.if_then_else(global_row < mn_limit, token // 8, 0)
                )
                predicate = txl.local_scalar(
                    "uint32", init=txl.cast(global_row < mn_limit, "uint32")
                )
                count = txl.local_scalar("int32", init=0)
                with txl.while_(count < k_tiles):
                    with mk.task("gather_scale_stage", (tile_m, tile_n, count, warp)):
                        destination_piece = W(
                            smem[
                                _SFA_OFFSET
                                + producer.stage * 2048
                                + thread * 16 : _SFA_OFFSET
                                + producer.stage * 2048
                                + (thread + 1) * 16
                            ]
                        )
                        mk.take(
                            sfa_empty,
                            producer.stage,
                            at=(producer.stage, producer.phase),
                            owns=destination_piece,
                        )
                        source = (
                            txl.cast(source_row, "int64") * (K_dim // 16)
                            + txl.cast(count, "int64") * 16
                        )
                        source_piece = R(
                            sfa[
                                source : source
                                + txl.if_then_else(predicate != 0, 16, 0)
                            ]
                        )
                        mk.take(
                            launcher,
                            source_item(tile_m, tile_n, count),
                            owns=source_piece,
                        )
                        txl.ptx["cp.async.cg.shared.global.L2::128B"](
                            smem.ptr_to(
                                [_SFA_OFFSET + producer.stage * 2048 + thread * 16]
                            ),
                            sfa.ptr_to([source]),
                            16,
                            txl.cast(txl.if_then_else(predicate != 0, 16, 0), "uint32"),
                        )
                        mk.give(
                            sfa_full,
                            producer.stage,
                            at=(producer.stage, producer.phase ^ 1),
                            completion="cp_async",
                            owns=(destination_piece, source_piece),
                        )
                    _advance(producer)
                    txl.assign(count, count + 1)
                wait_and_read_info(tile_state, tile_m, tile_n, expert, valid, mn_limit)
            drain_empty(sfa_empty_bar, producer, 8)

        with transform_role:
            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(288))
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            tile_state = txl.PipelineState(2, phase=0)
            consumer = txl.PipelineState(8, phase=0)
            producer = txl.PipelineState(4, phase=1)
            words = txl.alloc_local((16,), "uint32")
            tile_m = txl.local_scalar("int32")
            tile_n = txl.local_scalar("int32")
            expert = txl.local_scalar("int32")
            valid = txl.local_scalar("int32")
            mn_limit = txl.local_scalar("int32")
            wait_and_read_info(tile_state, tile_m, tile_n, expert, valid, mn_limit)
            with txl.while_(valid != 0):
                count = txl.local_scalar("int32", init=0)
                with txl.while_(count < k_tiles):
                    with mk.task(
                        "transform_scale_stage", (tile_m, tile_n, count, warp)
                    ):
                        # The thread of the same row also returns that row's completed source read.
                        source = sfa_source(tile_m, count, (warp - 16) * 32 + lane)
                        mk.take(
                            sfa_full,
                            consumer.stage,
                            at=(consumer.stage, consumer.phase),
                            owns=(sf_piece(consumer.stage, R), source),
                        )
                        mk.give(
                            launcher, source_item(tile_m, tile_n, count), owns=source
                        )
                        for row_group in range(4):
                            address = (
                                _SFA_OFFSET
                                + consumer.stage * 2048
                                + (row_group * 32 + lane) * 16
                            )
                            txl.ptx.ld.shared.v4.b32(
                                words[row_group * 4],
                                words[row_group * 4 + 1],
                                words[row_group * 4 + 2],
                                words[row_group * 4 + 3],
                                smem.ptr_to([address]),
                            )
                        transformed = sf_t_piece(
                            producer.stage, (warp - 16) * 32, (warp - 15) * 32
                        )
                        mk.take(
                            sfa_t_empty,
                            producer.stage,
                            at=(producer.stage, producer.phase),
                            owns=transformed,
                        )
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        for group in range(4):
                            txl.ptx["tcgen05.st.sync.aligned.32x32b.x4.b32"](
                                txl.cast(
                                    tmem_base + 256 + producer.stage * 16 + group * 4,
                                    "uint32",
                                ),
                                words[group],
                                words[4 + group],
                                words[8 + group],
                                words[12 + group],
                            )
                        txl.ptx["tcgen05.wait::st.sync.aligned"]()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(
                            sfa_t_full,
                            producer.stage,
                            at=(producer.stage, producer.phase ^ 1),
                            owns=transformed,
                        )
                        mk.give(
                            sfa_empty,
                            consumer.stage,
                            at=(consumer.stage, consumer.phase),
                            owns=sf_piece(consumer.stage),
                        )
                    _advance(producer)
                    _advance(consumer)
                    txl.assign(count, count + 1)
                wait_and_read_info(tile_state, tile_m, tile_n, expert, valid, mn_limit)
            drain_empty(sfa_t_empty_bar, producer, 4)

        with idle_role:
            pass

        with tma_role:
            tile_state = txl.PipelineState(2, phase=0)
            producer = txl.PipelineState(8, phase=1)
            tile_m = txl.local_scalar("int32")
            tile_n = txl.local_scalar("int32")
            expert = txl.local_scalar("int32")
            valid = txl.local_scalar("int32")
            wait_and_read_info(tile_state, tile_m, tile_n, expert, valid)
            with txl.while_(valid != 0):
                count = txl.local_scalar("int32", init=0)
                with txl.while_(count < k_tiles):
                    speculative = txl.local_scalar("uint32")
                    _try_wait(
                        speculative,
                        b_empty_bar.ptr_to([producer.stage]),
                        producer.phase,
                    )
                    with txl.if_(speculative == txl.uint32(0)):
                        with txl.then_():
                            _wait(b_empty_bar.ptr_to([producer.stage]), producer.phase)
                    with mk.task("load_b_stage", (tile_m, tile_n, count)):
                        mk.take(
                            b_empty,
                            producer.stage,
                            at=(producer.stage, producer.phase),
                            owns=b_pieces(producer.stage),
                        )
                        source = (
                            R(
                                (
                                    b_map,
                                    (count * 256, (count + 1) * 256),
                                    (tile_n * 128, (tile_n + 1) * 128),
                                    (expert, expert + 1),
                                )
                            ),
                            R(
                                (
                                    sfb_map,
                                    (0, 256),
                                    (count * 4, (count + 1) * 4),
                                    (tile_n, tile_n + 1),
                                    (expert, expert + 1),
                                )
                            ),
                        )
                        mk.take(
                            launcher, source_item(tile_m, tile_n, count), owns=source
                        )
                        with txl.if_(_elected()):
                            with txl.then_():
                                mk.give(
                                    b_full,
                                    producer.stage,
                                    at=(producer.stage, producer.phase ^ 1),
                                    completion="target",
                                    tx=18432,
                                    owns=(),
                                )
                                txl.ptx[
                                    "cp.async.bulk.tensor.3d.shared::cta.global.tile"
                                    ".mbarrier::complete_tx::bytes.L2::cache_hint"
                                ](
                                    smem.ptr_to([_B_OFFSET + producer.stage * 16_384]),
                                    txl.address_of(b_map),
                                    txl.cast(count * 256, "int32"),
                                    txl.cast(tile_n * 128, "int32"),
                                    txl.cast(expert, "int32"),
                                    b_full_bar.ptr_to([producer.stage]),
                                    txl.uint64(0),
                                )
                                txl.ptx[
                                    "cp.async.bulk.tensor.4d.shared::cta.global.tile"
                                    ".mbarrier::complete_tx::bytes.L2::cache_hint"
                                ](
                                    smem.ptr_to([_SFB_OFFSET + producer.stage * 2048]),
                                    txl.address_of(sfb_map),
                                    txl.int32(0),
                                    txl.cast(count * 4, "int32"),
                                    txl.cast(tile_n, "int32"),
                                    txl.cast(expert, "int32"),
                                    b_full_bar.ptr_to([producer.stage]),
                                    txl.uint64(0),
                                )
                        mk.give(
                            b_full,
                            producer.stage,
                            at=(producer.stage, producer.phase ^ 1),
                            completion="target",
                            owns=(*b_pieces(producer.stage), *source),
                        )
                    _advance(producer)
                    txl.assign(count, count + 1)
                wait_and_read_info(tile_state, tile_m, tile_n, expert, valid)
            drain_empty(b_empty_bar, producer, 8)

        with mma_role:
            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(288))
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            sfb_descriptor = txl.local_scalar(
                "uint64",
                init=_descriptor_with_address(sf_desc_base, smem_base + _SFB_OFFSET),
            )

            def runtime_descriptor(sfa_addr, sfb_addr):
                desc = txl.bitwise_and(txl.uint32(instr_desc), txl.uint32(0x9FFFFFCF))
                desc = txl.bitwise_or(
                    desc,
                    txl.bitwise_and(
                        txl.shift_right(sfa_addr, txl.uint32(1)), txl.uint32(0x60000000)
                    ),
                )
                return txl.bitwise_or(
                    desc,
                    txl.bitwise_and(
                        txl.shift_right(sfb_addr, txl.uint32(26)), txl.uint32(0x30)
                    ),
                )

            tile_state = txl.PipelineState(2, phase=0)
            a_consumer = txl.PipelineState(8, phase=0)
            b_consumer = txl.PipelineState(8, phase=0)
            sfa_t_consumer = txl.PipelineState(4, phase=0)
            acc_producer = txl.PipelineState(2, phase=1)
            tile_m = txl.local_scalar("int32")
            tile_n = txl.local_scalar("int32")
            expert = txl.local_scalar("int32")
            valid = txl.local_scalar("int32")
            with mk.task("mma_output", 0):
                mk.take(launcher, 320, owns=W((tmem_slot, 320, 336)))
            wait_and_read_info(tile_state, tile_m, tile_n, expert, valid)
            with txl.while_(valid != 0):
                with mk.task("mma_output", 0):
                    mk.take(
                        acc_empty,
                        acc_producer.stage,
                        at=(acc_producer.stage, acc_producer.phase),
                        owns=acc_piece(acc_producer.stage),
                    )
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    count = txl.local_scalar("int32", init=0)
                    accumulate = txl.local_scalar("uint32", init=txl.uint32(0))
                    with txl.while_(count < k_tiles):
                        # Each lane also returns four gathered rows' completed source reads, and B/SFB.
                        a_read = a_sources(
                            tile_m, count, [lane * 4 + i for i in range(4)]
                        )
                        b_read = b_sources(tile_n, expert, count)
                        mk.take(
                            a_full,
                            a_consumer.stage,
                            at=(a_consumer.stage, a_consumer.phase),
                            owns=(a_piece(a_consumer.stage), *a_read),
                        )
                        # cp.async (not bulk) writes through the generic proxy.
                        txl.ptx.fence.proxy.async_.shared__cta()
                        mk.take(
                            b_full,
                            b_consumer.stage,
                            at=(b_consumer.stage, b_consumer.phase),
                            owns=(*b_pieces(b_consumer.stage), *b_read),
                        )
                        mk.give(
                            launcher,
                            source_item(tile_m, tile_n, count),
                            owns=(*a_read, *b_read),
                        )
                        mk.take(
                            sfa_t_full,
                            sfa_t_consumer.stage,
                            at=(sfa_t_consumer.stage, sfa_t_consumer.phase),
                            owns=sf_t_piece(sfa_t_consumer.stage),
                        )
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        for chunk in range(4):
                            with txl.if_(_elected()):
                                with txl.then_():
                                    txl.ptx["tcgen05.cp.cta_group::1.32x128b.warpx4"](
                                        txl.cast(tmem_base + 320 + chunk * 4, "uint32"),
                                        sfb_descriptor
                                        + txl.cast(
                                            b_consumer.stage * 128 + chunk * 32,
                                            "uint64",
                                        ),
                                    )
                        for kblock in range(2):
                            sfa_addr = txl.cast(
                                tmem_base
                                + 256
                                + sfa_t_consumer.stage * 16
                                + kblock * 8,
                                "uint32",
                            )
                            sfb_addr = txl.cast(tmem_base + 320 + kblock * 8, "uint32")
                            mma_desc = runtime_descriptor(sfa_addr, sfb_addr)
                            with txl.if_(_elected()):
                                with txl.then_():
                                    txl.ptx[
                                        "tcgen05.mma.cta_group::1.kind::mxf4nvf4"
                                        ".block_scale.block16.collector::a::discard"
                                    ](
                                        txl.cast(
                                            tmem_base + acc_producer.stage * 128,
                                            "uint32",
                                        ),
                                        a_descriptor
                                        + txl.cast(
                                            a_consumer.stage * 1024 + kblock * 4,
                                            "uint64",
                                        ),
                                        b_descriptor
                                        + txl.cast(
                                            b_consumer.stage * 1024 + kblock * 4,
                                            "uint64",
                                        ),
                                        mma_desc,
                                        sfa_addr,
                                        sfb_addr,
                                        txl.ptx.pred(
                                            txl.cast(
                                                txl.if_then_else(
                                                    kblock == 0,
                                                    accumulate,
                                                    txl.uint32(1),
                                                ),
                                                "bool",
                                            )
                                        ),
                                    )
                        txl.assign(accumulate, txl.uint32(1))
                        with txl.if_(_elected()):
                            with txl.then_():
                                mk.give(
                                    a_empty,
                                    a_consumer.stage,
                                    at=(a_consumer.stage, a_consumer.phase),
                                    completion="tcgen05",
                                    owns=a_piece(a_consumer.stage),
                                )
                        with txl.if_(_elected()):
                            with txl.then_():
                                mk.give(
                                    b_empty,
                                    b_consumer.stage,
                                    at=(b_consumer.stage, b_consumer.phase),
                                    completion="tcgen05",
                                    owns=b_pieces(b_consumer.stage),
                                )
                        with txl.if_(_elected()):
                            with txl.then_():
                                mk.give(
                                    sfa_t_empty,
                                    sfa_t_consumer.stage,
                                    at=(sfa_t_consumer.stage, sfa_t_consumer.phase),
                                    completion="tcgen05",
                                    owns=sf_t_piece(sfa_t_consumer.stage),
                                )
                        _advance(a_consumer)
                        _advance(b_consumer)
                        _advance(sfa_t_consumer)
                        txl.assign(count, count + 1)
                    with txl.if_(_elected()):
                        with txl.then_():
                            mk.give(
                                acc_full,
                                acc_producer.stage,
                                at=(acc_producer.stage, acc_producer.phase ^ 1),
                                completion="tcgen05",
                                owns=acc_piece(acc_producer.stage),
                            )
                _advance(acc_producer)
                wait_and_read_info(tile_state, tile_m, tile_n, expert, valid)
            drain_empty(acc_empty_bar, acc_producer, 2)
            with mk.task("mma_output", 0):
                mk.give(launcher, 320, owns=W((tmem_slot, 320, 336)))

        with epilogue_role:
            with txl.if_(warp == 0):
                with txl.then_():
                    txl.ptx[
                        "tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32"
                    ](tmem_slot.ptr_to([0]), txl.uint32(_TMEM_COLUMNS))
            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(288))
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            tile_state = txl.PipelineState(2, phase=0)
            acc_consumer = txl.PipelineState(2, phase=0)
            up = txl.alloc_local((64,), "float32")
            gate = txl.alloc_local((64,), "float32")
            raw_scales = txl.alloc_local((4,), "float32")
            decoded_scales = txl.alloc_local((4,), "float32")
            scale_pairs = txl.alloc_local((2,), "uint16")
            decoded_pairs = txl.alloc_local((2,), "uint32")
            quant_scales = txl.alloc_local((4,), "float32")
            fp4_pairs = txl.alloc_local((32,), "uint8")
            packed = txl.alloc_local((8,), "uint32")
            norm = txl.local_scalar("float32")
            with mk.task("load_quant_scale", (warp, lane)):
                mk.take(launcher, warp * 32 + lane, owns=R(global_scale[0:1]))
                txl.ptx.ld.global_.b32(norm, global_scale.ptr_to([0]))
                mk.give(launcher, warp * 32 + lane, owns=R(global_scale[0:1]))
            executed = txl.local_scalar("int32", init=0)
            tile_m = txl.local_scalar("int32")
            tile_n = txl.local_scalar("int32")
            expert = txl.local_scalar("int32")
            valid = txl.local_scalar("int32")

            def multiply_pair(dst0, dst1, left0, left1, right0, right1):
                both = txl.local_scalar("uint64")
                txl.ptx.mul.rn.f32x2(
                    both,
                    txl.cuda.make_float2(left0, left1),
                    txl.cuda.make_float2(right0, right1),
                )
                txl.ptx.mov.b64(dst0, dst1, both)

            def add_pair(dst0, dst1, left0, left1, right0, right1):
                both = txl.local_scalar("uint64")
                txl.ptx.add.rn.f32x2(
                    both,
                    txl.cuda.make_float2(left0, left1),
                    txl.cuda.make_float2(right0, right1),
                )
                txl.ptx.mov.b64(dst0, dst1, both)

            wait_and_read_info(tile_state, tile_m, tile_n, expert, valid)
            with txl.while_(valid != 0):
                alpha_value = txl.local_scalar("float32")
                with mk.task("load_activation_parameter", (tile_m, tile_n, warp, lane)):
                    parameters = R(alpha[expert : expert + 1])
                    mk.take(launcher, 300, owns=parameters)
                    txl.ptx.ld.global_.b32(alpha_value, alpha.ptr_to([expert]))
                    mk.give(launcher, 300, owns=parameters)
                with mk.task("swiglu_quantize_output", (tile_m, tile_n)):
                    accumulator = acc_piece(
                        acc_consumer.stage, warp * 32, (warp + 1) * 32
                    )
                    mk.take(
                        acc_full,
                        acc_consumer.stage,
                        at=(acc_consumer.stage, acc_consumer.phase),
                        owns=accumulator,
                    )
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    c_stage = (executed + 1) % 9
                    mk.take(launcher, 100 + c_stage, owns=c_row(c_stage))
                    storer = (warp == 0) & (lane == 0)
                    output = c_window(tile_m, tile_n, storer)
                    mk.take(launcher, 200, owns=output)
                    load_base = txl.local_scalar(
                        "uint32",
                        init=tmem_base + (warp << 21) + acc_consumer.stage * 128,
                    )
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x64.b32"](
                        *[up[index] for index in range(64)], load_base
                    )
                    txl.ptx["tcgen05.ld.sync.aligned.32x32b.x64.b32"](
                        *[gate[index] for index in range(64)],
                        load_base + txl.uint32(64),
                    )
                    for index in range(0, 64, 2):
                        scaled_up0 = txl.local_scalar("float32")
                        scaled_up1 = txl.local_scalar("float32")
                        scaled_gate0 = txl.local_scalar("float32")
                        scaled_gate1 = txl.local_scalar("float32")
                        reciprocal0 = txl.local_scalar("float32")
                        reciprocal1 = txl.local_scalar("float32")
                        multiply_pair(
                            scaled_up0,
                            scaled_up1,
                            up[index],
                            up[index + 1],
                            alpha_value,
                            alpha_value,
                        )
                        multiply_pair(
                            scaled_gate0,
                            scaled_gate1,
                            gate[index],
                            gate[index + 1],
                            alpha_value,
                            alpha_value,
                        )
                        multiply_pair(
                            reciprocal0,
                            reciprocal1,
                            scaled_gate0,
                            scaled_gate1,
                            txl.float32(-1.4426950408889634),
                            txl.float32(-1.4426950408889634),
                        )
                        txl.ptx.ex2.approx.ftz.f32(reciprocal0, reciprocal0)
                        txl.ptx.ex2.approx.ftz.f32(reciprocal1, reciprocal1)
                        add_pair(
                            reciprocal0,
                            reciprocal1,
                            reciprocal0,
                            reciprocal1,
                            txl.float32(1.0),
                            txl.float32(1.0),
                        )
                        txl.ptx.rcp.approx.ftz.f32(reciprocal0, reciprocal0)
                        txl.ptx.rcp.approx.ftz.f32(reciprocal1, reciprocal1)
                        multiply_pair(
                            reciprocal0,
                            reciprocal1,
                            reciprocal0,
                            reciprocal1,
                            scaled_gate0,
                            scaled_gate1,
                        )
                        multiply_pair(
                            up[index],
                            up[index + 1],
                            reciprocal0,
                            reciprocal1,
                            scaled_up0,
                            scaled_up1,
                        )

                    for group in range(4):
                        group_max = txl.local_scalar("float32", init=txl.float32(0.0))
                        for inner in range(16):
                            absolute = txl.local_scalar("float32")
                            txl.ptx.abs.f32(absolute, up[group * 16 + inner])
                            txl.ptx.max.NaN.f32(group_max, group_max, absolute)
                        txl.assign(raw_scales[group], group_max)
                    multiply_pair(
                        raw_scales[0],
                        raw_scales[1],
                        raw_scales[0],
                        raw_scales[1],
                        txl.float32(1.0 / 6.0),
                        txl.float32(1.0 / 6.0),
                    )
                    multiply_pair(
                        raw_scales[2],
                        raw_scales[3],
                        raw_scales[2],
                        raw_scales[3],
                        txl.float32(1.0 / 6.0),
                        txl.float32(1.0 / 6.0),
                    )
                    multiply_pair(
                        raw_scales[0],
                        raw_scales[1],
                        raw_scales[0],
                        raw_scales[1],
                        norm,
                        norm,
                    )
                    multiply_pair(
                        raw_scales[2],
                        raw_scales[3],
                        raw_scales[2],
                        raw_scales[3],
                        norm,
                        norm,
                    )
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(
                        scale_pairs[0], raw_scales[1], raw_scales[0]
                    )
                    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(
                        scale_pairs[1], raw_scales[3], raw_scales[2]
                    )
                    global_row = tile_m * 128 + warp * 32 + lane
                    rest_k = N // 128
                    sfc_offset = (
                        (tile_m * rest_k + tile_n) * 32 + global_row % 32
                    ) * 16 + ((global_row // 32) % 4) * 4
                    scale_output = W(sfc[sfc_offset : sfc_offset + 4])
                    mk.take(launcher, warp * 32 + lane, owns=scale_output)
                    txl.ptx.st.global_.v2.b16(
                        sfc.ptr_to([sfc_offset]), scale_pairs[0], scale_pairs[1]
                    )
                    mk.give(launcher, warp * 32 + lane, owns=scale_output)
                    for pair in range(2):
                        txl.ptx.cvt.rn.f16x2.e4m3x2(
                            decoded_pairs[pair], scale_pairs[pair]
                        )
                        txl.ptx.cvt.f32.f16(
                            decoded_scales[pair * 2],
                            txl.cast(
                                txl.bitwise_and(
                                    decoded_pairs[pair], txl.uint32(0xFFFF)
                                ),
                                "uint16",
                            ),
                        )
                        txl.ptx.cvt.f32.f16(
                            decoded_scales[pair * 2 + 1],
                            txl.cast(
                                txl.shift_right(decoded_pairs[pair], txl.uint32(16)),
                                "uint16",
                            ),
                        )
                    for group in range(4):
                        txl.ptx.rcp.approx.ftz.f32(
                            quant_scales[group], decoded_scales[group]
                        )
                    multiply_pair(
                        quant_scales[0],
                        quant_scales[1],
                        quant_scales[0],
                        quant_scales[1],
                        norm,
                        norm,
                    )
                    multiply_pair(
                        quant_scales[2],
                        quant_scales[3],
                        quant_scales[2],
                        quant_scales[3],
                        norm,
                        norm,
                    )
                    for group in range(4):
                        txl.ptx["min.NaN.f32"](
                            quant_scales[group],
                            quant_scales[group],
                            txl.float32(3.4028234663852886e38),
                        )
                        for inner in range(0, 16, 2):
                            index = group * 16 + inner
                            multiply_pair(
                                up[index],
                                up[index + 1],
                                up[index],
                                up[index + 1],
                                quant_scales[group],
                                quant_scales[group],
                            )
                    for index in range(32):
                        txl.ptx.cvt.rn.satfinite.e2m1x2.f32(
                            fp4_pairs[index], up[index * 2 + 1], up[index * 2]
                        )
                    for word in range(8):
                        txl.assign(
                            packed[word],
                            txl.bitwise_or(
                                txl.bitwise_or(
                                    txl.cast(fp4_pairs[word * 4], "uint32"),
                                    txl.shift_left(
                                        txl.cast(fp4_pairs[word * 4 + 1], "uint32"),
                                        txl.uint32(8),
                                    ),
                                ),
                                txl.bitwise_or(
                                    txl.shift_left(
                                        txl.cast(fp4_pairs[word * 4 + 2], "uint32"),
                                        txl.uint32(16),
                                    ),
                                    txl.shift_left(
                                        txl.cast(fp4_pairs[word * 4 + 3], "uint32"),
                                        txl.uint32(24),
                                    ),
                                ),
                            ),
                        )
                    c_stage = (executed + 1) % 9
                    for vector in range(2):
                        unswizzled = (
                            smem_base
                            + _C_OFFSET
                            + c_stage * 4096
                            + warp * 1024
                            + lane * 32
                            + vector * 16
                        )
                        swizzled = txl.bitwise_xor(
                            unswizzled,
                            txl.bitwise_and(
                                txl.shift_right(unswizzled, txl.uint32(3)),
                                txl.uint32(16),
                            ),
                        )
                        txl.ptx.st.shared.v4.b32(
                            smem.ptr_to([txl.cast(swizzled - smem_base, "int32")]),
                            packed[vector * 4],
                            packed[vector * 4 + 1],
                            packed[vector * 4 + 2],
                            packed[vector * 4 + 3],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.bar.sync(txl.cast(2, "uint32"), txl.uint32(128))
                    with txl.if_(warp == 0):
                        with txl.then_():
                            with txl.if_(_elected()):
                                with txl.then_():
                                    txl.ptx[
                                        "cp.async.bulk.tensor.3d.global.shared::cta.tile"
                                        ".bulk_group.L2::cache_hint"
                                    ](
                                        txl.address_of(c_map),
                                        txl.cast(tile_n * 64, "int32"),
                                        txl.cast(tile_m * 128, "int32"),
                                        txl.int32(0),
                                        smem.ptr_to([_C_OFFSET + c_stage * 4096]),
                                        txl.uint64(0),
                                    )
                                    # The stage and output ride the commit; the read wait completes the store
                                    # eight tiles back, whose stage returns to the writers.
                                    mk.give(
                                        stored,
                                        0,
                                        owns=(c_stored(c_stage, True), output),
                                    )
                                    freed = (executed + 2) % 9
                                    # Before the ninth store, wait_group.read 8 completes no group, so it is
                                    # a plain physical wait rather than a BulkGroup handoff.
                                    with txl.if_(executed >= 8):
                                        with txl.then_():
                                            mk.take(
                                                stored,
                                                0,
                                                at=(8, "read"),
                                                owns=c_stored(freed, True),
                                            )
                                        with txl.else_():
                                            txl.ptx.cp.async_.bulk.wait_group.read(8)
                    # Every warp completes its accumulator loads before the barrier that the elected
                    # thread's release follows (records/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/plan.md).
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    # After the barrier, which follows the storer's read wait, each writer returns its row of the
                    # freed stage for its own take in the tile that writes the stage.
                    freed_stage = (executed + 2) % 9
                    txl.ptx.bar.sync(txl.cast(2, "uint32"), txl.uint32(128))
                    mk.give(launcher, 100 + freed_stage, owns=c_row(freed_stage, executed >= 8))
                    with txl.if_(_elected()):
                        with txl.then_():
                            mk.give(
                                acc_empty,
                                acc_consumer.stage,
                                at=(acc_consumer.stage, acc_consumer.phase),
                                owns=accumulator,
                            )

                _advance(acc_consumer)
                txl.assign(executed, executed + 1)
                wait_and_read_info(tile_state, tile_m, tile_n, expert, valid)
            with txl.if_(warp == 0), txl.then_():
                txl.ptx["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned"]()
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))
            with txl.if_(warp == 0), txl.then_():
                txl.ptx["tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32"](
                    tmem_base, txl.uint32(_TMEM_COLUMNS)
                )
            # Only a full wait completes the output writes (records/flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin/plan.md: the original's .read wait does not).
            # Warp 0 issued every store; for the other warps the wait has no group to complete.
            with txl.if_(warp == 0):
                with txl.then_():
                    with txl.if_(_elected()):
                        with txl.then_():
                            with mk.task("drain_output", work_id):
                                active = num_non_exiting_tiles[0]
                                windows = []
                                for k in range(_ceil_div(total_work, num_clusters)):
                                    work = work_id + k * num_clusters
                                    windows.append(
                                        c_window(
                                            work // n_tiles,
                                            work % n_tiles,
                                            work < active * n_tiles,
                                        )
                                    )
                                total = executed
                                held = tuple(
                                    c_stored(
                                        stage,
                                        (stage != (total + 1) % 9)
                                        & (
                                            (total >= 8)
                                            | ((stage >= 1) & (stage <= total))
                                        ),
                                    )
                                    for stage in range(9)
                                )
                                mk.take(stored, 0, at=(0,), owns=(*held, *windows))
                                mk.give(launcher, 100, owns=held)
                                mk.give(launcher, 200, owns=tuple(windows))
                        with txl.else_():
                            txl.ptx.cp.async_.bulk.wait_group(0)
                with txl.else_():
                    txl.ptx.cp.async_.bulk.wait_group(0)

        if use_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    kernel.__annotations__ = {
        "a": txl.Tensor((seq_len * K_dim // 2,), "uint8"),
        "b": txl.Tensor((num_experts * N * K_dim // 2,), "uint8"),
        "sfa": txl.Tensor((seq_len * K_dim // 16,), "uint8"),
        "sfb": txl.Tensor((num_experts * N * K_dim // 16,), "uint8"),
        "c": txl.Tensor((permuted_m * N // 4,), "uint8"),
        "sfc": txl.Tensor((permuted_m * N // 32,), "uint8"),
        "alpha": txl.Tensor((num_experts,), "float32"),
        "tile_idx_to_expert_idx": txl.Tensor((permuted_tiles,), "int32"),
        "tile_idx_to_mn_limit": txl.Tensor((permuted_tiles,), "int32"),
        "token_id_mapping": txl.Tensor((permuted_m,), "int32"),
        "num_non_exiting_tiles": txl.Tensor((1,), "int32"),
        "global_scale": txl.Tensor((1,), "float32"),
    }
    return txl.kernel()(kernel)


def _config_dict(**config):
    answer = {
        "num_experts": int(config["num_experts"]),
        "seq_len": int(config["seq_len"]),
        "expected_m_per_expert": int(config.get("expected_m_per_expert", 0)),
        "N": int(config["N"]),
        "K": int(config["K"]),
        "routing": config.get("routing", "balanced"),
        "a_dtype": config.get("a_dtype", "float4_e2m1fn"),
        "b_dtype": config.get("b_dtype", "float4_e2m1fn"),
        "sf_dtype": config.get("sf_dtype", "float8_e4m3fn"),
        "sf_vec_size": int(config.get("sf_vec_size", 16)),
        "c_dtype": config.get("c_dtype", "float4_e2m1fn"),
        "topk": int(config.get("topk", 8)),
        "tactic": int(config.get("tactic", 0)),
        "a_path": config.get("a_path", "cpasync"),
        "vectorized_f32": bool(config.get("vectorized_f32", True)),
        "raster_along_m": bool(config.get("raster_along_m", False)),
        "use_pdl": bool(config.get("use_pdl", True)),
        "alpha": float(config.get("alpha", 1.0)),
        "ugpu_half_gemm": bool(config.get("ugpu_half_gemm", False)),
        "label": config.get("label", ""),
    }
    _validate_config(answer)
    if answer["alpha"] != 1.0:
        raise ValueError("production Rubin specialization requires alpha=1.0")
    _problem(
        answer["num_experts"],
        answer["seq_len"],
        answer["N"],
        answer["K"],
        answer["routing"],
    )
    return answer


def get_kernel(*, backend_config=None, **raw_config):
    """Return the fixed production Rubin specialization for one concrete shape."""
    from tirx_kernels.runner import hardware_num_sms

    config = _config_dict(**raw_config)
    return _make_kernel(
        config["num_experts"],
        config["seq_len"],
        config["N"],
        config["K"],
        config["routing"],
        hardware_num_sms(216),
        config["use_pdl"],
        backend_config=backend_config,
    ).func


@cache
def _source_module():
    root = flashinfer_source_root()
    source = (
        root / "flashinfer/fused_moe/cute_dsl/rubin/"
        "blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion.py"
    )
    if not source.is_file():
        raise RuntimeError(f"FlashInfer source is unavailable: {source}")
    source_root = str(root)
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    return importlib.import_module(
        "flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion"
    )


def _physical_u8(torch, tensor):
    return torch.as_strided(tensor, (tensor.numel(),), (1,)).view(torch.uint8)


def prepare_data(**raw_config):
    """Create deterministic raw FP4/E4M3 inputs accepted by both implementations."""
    import torch

    config = _config_dict(**raw_config)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        raise RuntimeError("this Rubin kernel requires an SM107 CUDA device")
    counts, permuted_m, _ = _problem(
        config["num_experts"],
        config["seq_len"],
        config["N"],
        config["K"],
        config["routing"],
    )
    seed = (
        config["num_experts"] * 1_000_003
        + config["seq_len"] * 10_009
        + config["N"] * 101
        + config["K"]
    ) & 0x7FFFFFFF
    torch.manual_seed(seed)
    device = torch.device("cuda")
    a = torch.empty(
        (config["seq_len"], config["K"] // 2), device=device, dtype=torch.uint8
    ).random_(0, 256)
    b = torch.empty(
        (config["num_experts"], config["N"], config["K"] // 2),
        device=device,
        dtype=torch.uint8,
    ).random_(0, 256)
    # 0x38 is exactly +1.0 in E4M3.  Constant scales keep data creation cheap
    # for the 1 GiB production weight profiles while the random FP4 payloads
    # exercise every finite E2M1 code and sign bit.
    sfa = torch.full(
        (config["seq_len"], config["K"] // 16), 0x38, device=device, dtype=torch.uint8
    )
    sfb = torch.full(
        (config["num_experts"] * config["N"] * config["K"] // 16,),
        0x38,
        device=device,
        dtype=torch.uint8,
    )
    source = _source_module()
    (
        token_id_mapping,
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
        num_non_exiting_tiles,
        source_permuted_m,
        _aligned_counts,
    ) = source.create_gather_gemm_tensors(
        config["seq_len"], config["topk"], list(counts), _TILE_M
    )
    if source_permuted_m != permuted_m:
        raise AssertionError(
            f"routing layout mismatch: TIRx={permuted_m}, source={source_permuted_m}"
        )
    alpha = torch.ones(config["num_experts"], device=device, dtype=torch.float32)
    global_scale = torch.ones(1, device=device, dtype=torch.float32)
    tirx_c = torch.full(
        (permuted_m, config["N"] // 4), 0xA5, device=device, dtype=torch.uint8
    )
    source_c = torch.full_like(tirx_c, 0xA5)
    sfc_shape = (32, 4, permuted_m // 128, 4, config["N"] // 128, 1)
    tirx_sfc = torch.full(sfc_shape, 0xA5, device=device, dtype=torch.uint8)
    source_sfc = torch.full_like(tirx_sfc, 0xA5)
    return {
        "config": config,
        "source": source,
        "a": a,
        "b": b,
        "sfa": sfa,
        "sfb": sfb,
        "tirx_c": tirx_c,
        "source_c": source_c,
        "tirx_sfc": tirx_sfc,
        "source_sfc": source_sfc,
        "alpha": alpha,
        "tile_idx_to_expert_idx": tile_idx_to_expert_idx,
        "tile_idx_to_mn_limit": tile_idx_to_mn_limit,
        "token_id_mapping": token_id_mapping,
        "num_non_exiting_tiles": num_non_exiting_tiles,
        "global_scale": global_scale,
    }


@cache_backend_config
def _compile_executable(
    num_experts, seq_len, N, K_dim, routing, use_pdl, *, backend_config=None
):
    from tirx_kernels.runner import compile_kernel

    return compile_kernel(
        get_kernel(
            num_experts=num_experts,
            seq_len=seq_len,
            N=N,
            K=K_dim,
            routing=routing,
            use_pdl=use_pdl,
            backend_config=backend_config,
        ),
        backend_config=backend_config,
    )


def _tirx_launch(executable, data):
    def launch():
        executable(
            data["a"].flatten(),
            data["b"].flatten(),
            data["sfa"].flatten(),
            data["sfb"],
            data["tirx_c"].flatten(),
            data["tirx_sfc"].flatten(),
            data["alpha"],
            data["tile_idx_to_expert_idx"],
            data["tile_idx_to_mn_limit"],
            data["token_id_mapping"],
            data["num_non_exiting_tiles"],
            data["global_scale"],
        )

    launch._keep_alive = data
    return launch


def _source_launch(data):
    config = data["config"]
    source = data["source"]

    def launch():
        source.blockscaled_contiguous_gather_grouped_gemm_act_fusion_nvfp4(
            data["a"],
            data["b"],
            data["sfa"],
            data["sfb"],
            data["alpha"],
            data["tile_idx_to_expert_idx"],
            data["tile_idx_to_mn_limit"],
            data["token_id_mapping"],
            data["num_non_exiting_tiles"],
            out=data["source_c"],
            out_scale=data["source_sfc"],
            global_scale=data["global_scale"],
            topk=config["topk"],
            ab_dtype=config["a_dtype"],
            sf_dtype=config["sf_dtype"],
            c_dtype=config["c_dtype"],
            sf_vec_size=config["sf_vec_size"],
            mma_tiler=(_TILE_M, _TILE_N, _TILE_K),
            mma_inst_shape=(128, 128, 128),
            cluster_shape_mn=(1, 1),
            vectorized_f32=config["vectorized_f32"],
            raster_along_m=config["raster_along_m"],
            enable_pdl=config["use_pdl"],
        )

    launch._keep_alive = data
    return launch


def _check_outputs(data, with_source):
    import torch

    if not with_source:
        if bool((data["tirx_c"] == 0xA5).any().item()):
            raise AssertionError(
                "TIRx left poison bytes in the full FP4 output allocation"
            )
        if bool((data["tirx_sfc"] == 0xA5).any().item()):
            raise AssertionError("TIRx left poison bytes in the full SFC allocation")
        return {"bitwise": None}
    mismatches = []
    for name in ("c", "sfc"):
        actual = data[f"tirx_{name}"]
        expected = data[f"source_{name}"]
        if not torch.equal(actual, expected):
            differing = int((actual != expected).sum().item())
            mismatches.append(f"{name}: differing_bytes={differing}/{actual.numel()}")
    if mismatches:
        raise AssertionError(
            "Rubin fused gather GEMM full-allocation bitwise mismatch: "
            + "; ".join(mismatches)
        )
    return {"bitwise": True, "differing_bytes": 0}


def _executable_for(config, *, backend_config=None):
    return _compile_executable(
        config["num_experts"],
        config["seq_len"],
        config["N"],
        config["K"],
        config["routing"],
        config["use_pdl"],
        backend_config=backend_config,
    )


def run_test(*, backend_config=None, **raw_config):
    import torch

    config = _config_dict(**raw_config)
    data = prepare_data(**config)
    tirx = _tirx_launch(_executable_for(config, backend_config=backend_config), data)
    source = _source_launch(data)
    tirx()
    source()
    torch.cuda.synchronize()
    result = _check_outputs(data, True)
    c_snapshot = data["tirx_c"].clone()
    sfc_snapshot = data["tirx_sfc"].clone()
    data["tirx_c"].fill_(0xA5)
    data["tirx_sfc"].fill_(0xA5)
    tirx()
    torch.cuda.synchronize()
    if not torch.equal(data["tirx_c"], c_snapshot):
        raise AssertionError(
            "TIRx FP4 output is not bitwise deterministic on repeat launch"
        )
    if not torch.equal(data["tirx_sfc"], sfc_snapshot):
        raise AssertionError(
            "TIRx SFC output is not bitwise deterministic on repeat launch"
        )
    return result


def prepare_bench(*, backend_config=None, **raw_config):
    from tirx_kernels.runner import prepared_gpu_benchmark

    config = _config_dict(**raw_config)
    return prepared_gpu_benchmark(
        run_gpu,
        {
            "config": config,
            "executable": _executable_for(config, backend_config=backend_config),
        },
        backend_config=backend_config,
    )


def run_gpu(
    prepared,
    *,
    warmup=None,
    repeat=None,
    timer=None,
    rounds=1,
    cooldown_s=1.0,
    backend_config=None,
    **_,
):
    import torch
    from tirx_kernels.runner import bench, external_references_enabled

    data = prepare_data(**prepared["config"])
    tirx = _tirx_launch(prepared["executable"], data)
    tirx()
    torch.cuda.synchronize()
    with_source = external_references_enabled()
    references = None
    if with_source:
        source = _source_launch(data)
        source()
        torch.cuda.synchronize()
        references = {"flashinfer": lambda: source}
    _check_outputs(data, with_source)
    torch.cuda.empty_cache()
    return bench(
        {"tirx": tirx},
        references=references,
        warmup=warmup,
        repeat=repeat,
        timer=timer,
        rounds=rounds,
        cooldown_s=cooldown_s,
    )


def run_bench(
    *,
    warmup=None,
    repeat=None,
    timer=None,
    rounds=1,
    cooldown_s=1.0,
    backend_config=None,
    **config,
):
    return prepare_bench(**config, backend_config=backend_config).run_gpu(
        warmup=warmup, repeat=repeat, timer=timer, rounds=rounds, cooldown_s=cooldown_s
    )


__all__ = [
    "BENCH_CONFIGS",
    "CONFIGS",
    "KERNEL_META",
    "get_kernel",
    "prepare_bench",
    "prepare_data",
    "run_bench",
    "run_gpu",
    "run_test",
]

MK_FACTORIES = ("get_kernel",)
