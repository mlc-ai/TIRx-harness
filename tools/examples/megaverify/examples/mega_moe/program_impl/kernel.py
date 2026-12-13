# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""The MegaMoE dispatch, GEMM, and combine megakernel.

Configuration and layout derivation live in :mod:`.spec`; nothing here reaches
back into :mod:`.data`. K owns the warp partition, register heads, shared and
tensor storage, and reusable pipeline cursors. Kernel-specific cross-rank,
task-publication, instruction-order, and synchronization semantics remain
explicit in low-level TIRx.

GUARD: the ``@txl.prim_func def mega_moe`` name and the ``"main"`` global var are
part of the emitted CUDA symbol -- never rename them.

Upstream sources: deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh, csrc/apis/mega.h,
csrc/jit_kernels/heuristics/mega_moe.h.
"""

import math
import os

import tirx_kernels.tirx_lite as txl
from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import ADD, APPEND, R, W, tensor_map
from tvm_tirx.ir.type import PrimType, PtrType

from .spec import (
    MegaMoeConfig,
    _align_up,
    _ceil_div,
    get_deepgemm_launch_config,
    get_deepgemm_symm_buffer_layout,
    get_deepgemm_workspace_layout,
)

__all__ = ["get_kernel"]

# ---------------------------------------------------------------------------
# PTX wrappers
#
# Pure functions of their arguments: each names one instruction (or one small
# instruction pair) so the kernel body below reads as the upstream CUDA does.
# Nothing here depends on the launch configuration, so none of it belongs in
# the builder's closure.
# ---------------------------------------------------------------------------


def load_global_s64(dst, address):
    return txl.ptx.ld.global_.s64(dst, address)


def load_global_u64(dst, address):
    return txl.ptx.ld.global_.u64(dst, address)


def load_global_u32(dst, address):
    return txl.ptx.ld.global_.u32(dst, address)


# Workspace control words (counts, task counters) are synchronization variables: the port accesses them
# with strong operations, so concurrent accesses are morally strong (PTX memory model) rather than ordered
# by a grid barrier that carries no permission. `.sys` for words other ranks write.
def load_relaxed_u64(dst, address, scope="gpu"):
    return getattr(txl.ptx.ld.relaxed, scope).global_.u64(dst, address)


def store_relaxed_u64(address, value, scope="gpu"):
    return getattr(txl.ptx.st.relaxed, scope).global_.u64(address, value)


def store_relaxed_u32(address, value):
    return txl.ptx.st.relaxed.gpu.global_.u32(address, value)


def peer_store_relaxed_u64(peer_base, byte_offset, value):
    return txl.ptx.st.relaxed.sys.global_.u64(peer_ptr(peer_base, byte_offset), value)


def store_global_u64(address, value):
    return txl.ptx.st.global_.u64(address, value)


def store_global_u32(address, value):
    return txl.ptx.st.global_.u32(address, value)


def store_global_u8(address, value):
    return txl.ptx.st.global_.u8(address, value)


# Destination-first, mirroring the PTX these wrap: the caller declares the
# register and passes it in.
def load_acq_sys_s32(dst, address):
    return txl.ptx.ld.acquire.sys.global_.s32(dst, address)


# The grid-sync counter is a declared synchronization word: the wait below is
# spelled `txl.cuda.wait_until`, which emits the loop the raw spelling did and
# additionally tells the checker that this address carries a protocol, so the
# accesses that reach it -- and only those -- belong to the barrier.
def atomic_add_rel_u32(dst, address, value):
    return txl.ptx.atom.release.gpu.global_.add.u32(dst, address, value)


def load_acq_u32(dst, address):
    return txl.ptx.ld.acquire.gpu.global_.b32(dst, address)


def wait_acq_u32(dst, address, predicate):
    """``ld.acquire.gpu.global.b32`` in a do-while, as the loop spelled it."""
    return txl.cuda.wait_until(dst, address, predicate, scope="gpu", ptx_type="b32")


def grid_sync_done_u32(new_value, old_value):
    return txl.cast(
        txl.bitwise_and(txl.bitwise_xor(new_value, old_value), txl.uint32(0x80000000))
        != txl.uint32(0),
        "uint32",
    )


def load_f32(dst, address):
    # ptx destinations are declared registers, so the helper writes into
    # one the caller owns rather than returning a value.
    return txl.ptx.ld.global_.f32(dst, address)


def load_shared_u32(dst, address):
    return txl.ptx.ld.shared.u32(dst, address)


def uint32_bits_to_float(bits):
    return txl.cuda.uint_as_float(bits)


def float_bits(x):
    return txl.cuda.float_as_uint(x)


def sync_unaligned(barrier_idx, num_threads):
    return txl.ptx.barrier.sync(txl.uint32(barrier_idx), txl.uint32(num_threads))


def prefetch_tensormap(tensor_map):
    return txl.ptx.prefetch.tensormap(txl.address_of(tensor_map))


def lds128(src_ptr, dst, base=0):
    return txl.ptx.ld.shared.v4.u32(dst[base], dst[base + 1], dst[base + 2], dst[base + 3], src_ptr)


def mbarrier_arrive_and_set_tx(barrier_ptr, num_bytes):
    return txl.ptx.mbarrier.arrive.expect_tx.shared.b64(barrier_ptr, txl.uint32(num_bytes))


def mbarrier_wait_phase(barrier_ptr, phase):
    return txl.cuda.mbarrier_wait(barrier_ptr, phase)


def replace_smem_desc_addr(desc, smem_ptr):
    start_addr = txl.cast(
        txl.bitwise_and(
            txl.shift_right(txl.cuda.cvta_generic_to_shared(smem_ptr), txl.uint32(4)),
            txl.uint32(0x3FFF),
        ),
        "uint64",
    )
    return txl.bitwise_or(txl.bitwise_and(desc, txl.bitwise_not(txl.uint64(0x3FFF))), start_addr)


#: Bulk global -> shared copy, completion signalled on an mbarrier.
_bulk_g2s_chain = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"

#: Bulk shared -> global copy, retired through the bulk commit group.
_bulk_s2g_chain = "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint"

#: `cute::TMA::CacheHintSm90::EVICT_FIRST`. Ring-buffer traffic is streamed
#: through L2 once, so it should be the first thing evicted.
_evict_first_policy = txl.uint64(0x12F0000000000000)


def tma_load_1d(dst_ptr, src_ptr, barrier_ptr, num_bytes):
    return txl.ptx[_bulk_g2s_chain](
        dst_ptr, src_ptr, txl.cast(num_bytes, "uint32"), barrier_ptr, _evict_first_policy
    )


def tma_store_1d(dst_ptr, src_ptr, num_bytes):
    return txl.ptx[_bulk_s2g_chain](
        dst_ptr, src_ptr, txl.cast(num_bytes, "uint32"), _evict_normal_policy
    )


def tma_store_fence():
    return txl.ptx.fence.proxy.async_.shared__cta()


def fence_barrier_init():
    return txl.ptx.fence.mbarrier_init.release.cluster()


def tma_store_arrive():
    return txl.ptx.cp.async_.bulk.commit_group()


def tma_store_wait(num_prior_groups):
    if num_prior_groups == 0:
        return txl.ptx.cp.async_.bulk.wait_group(0)
    if num_prior_groups == 1:
        return txl.ptx.cp.async_.bulk.wait_group(1)
    raise ValueError("Unsupported TMA store wait distance")


def tma_store_2d_addr(src, tensormap_addr, coord0, coord1):
    """2D TMA store taking an already-computed descriptor address, so the
    caller can select between two descriptors without materializing a local."""
    return txl.ptx["cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"](
        tensormap_addr, coord0, coord1, src
    )


#: Unicast (cta_mask=1) at cta_group::2 scope with the evict-normal L2 policy;
#: the mbarrier arrives as a precomputed leader-CTA shared address.
_sm100_2sm_load_chain = (
    "cp.async.bulk.tensor.2d.shared::cluster.global"
    ".mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
)

#: `cute::TMA::CacheHintSm100::EVICT_NORMAL`. Weights and activations are
#: re-read across blocks, so they keep the default L2 residency.
_evict_normal_policy = txl.uint64(1152921504606846976)


def sm100_tma_2sm_load_2d_addr(dst, mbar, tensormap_addr, coord0, coord1):
    mbar_addr = txl.cuda.sm100_2sm_leader_smem_addr(mbar)
    txl.ptx[_sm100_2sm_load_chain](
        dst, tensormap_addr, coord0, coord1, mbar_addr, _evict_normal_policy
    )


def stg128_symm(peer_base, byte_offset, r0, r1, r2, r3):
    return txl.ptx.st.global_.v4.b32(peer_ptr(peer_base, byte_offset), r0, r1, r2, r3)


def ptr_to_u64(ptr):
    return txl.reinterpret(ptr, ty="uint64")


def peer_ptr(peer_base, byte_offset):
    return txl.reinterpret(peer_base + byte_offset, ty="handle")


def peer_store_u32(peer_base, byte_offset, value):
    return txl.ptx.st.global_.u32(peer_ptr(peer_base, byte_offset), value)


def peer_store_u64(peer_base, byte_offset, value):
    return txl.ptx.st.global_.u64(peer_ptr(peer_base, byte_offset), value)


def st_shared_bulk(ptr, num_bytes):
    return txl.ptx.st_bulk.weak.shared__cta(ptr, txl.cast(num_bytes, "uint64"))


def peer_atomic_add_u64(dst, peer_base, byte_offset, value):
    return txl.ptx.atom.sys.global_.add.u64(dst, peer_ptr(peer_base, byte_offset), value)


def peer_red_add_rel_sys_s32(peer_base, byte_offset, value):
    return txl.ptx.red.release.sys.global_.add.s32(peer_ptr(peer_base, byte_offset), value)


def peer_load_u32(dst, peer_base, byte_offset):
    return txl.ptx.ld.global_.u32(dst, peer_ptr(peer_base, byte_offset))


def peer_load_f32(dst, peer_base, byte_offset):
    return txl.ptx.ld.global_.f32(dst, peer_ptr(peer_base, byte_offset))


def tma_load_1d_symm(dst_ptr, peer_base, byte_offset, barrier_ptr, num_bytes):
    return txl.ptx[_bulk_g2s_chain](
        dst_ptr,
        peer_ptr(peer_base, byte_offset),
        txl.cast(num_bytes, "uint32"),
        barrier_ptr,
        _evict_first_policy,
    )


def ballot_sync(dst, mask, pred):
    """``vote.sync.ballot.b32 dst, pred, mask`` -- one result bit per member lane."""
    txl.ptx.vote_sync.ballot.b32(dst, pred, mask)


def ffs_u32(value):
    return txl.cuda.ffs_u32(value)


def reduce_add_sync_u32(dst, mask, value):
    """``redux.sync.add.u32 dst, value, mask`` -- the hardware warp add-reduction."""
    txl.ptx.redux_sync.add.u32(dst, value, mask)


def reduce_min_sync_u32(dst, mask, value):
    """``redux.sync.min.u32 dst, value, mask`` -- the hardware warp min-reduction."""
    txl.ptx.redux_sync.min.u32(dst, value, mask)


def red_add_gpu_u32(address, value):
    return txl.ptx.red.gpu.global_.add.u32(address, value)


def cuda_clock64():
    return txl.cuda.clock64()


def bf16x2_lo(packed):
    return txl.cast(txl.bitwise_and(packed, txl.uint32(0xFFFF)), "uint16")


def bf16x2_hi(packed):
    return txl.cast(
        txl.bitwise_and(txl.shift_right(packed, txl.uint32(16)), txl.uint32(0xFFFF)), "uint16"
    )


def cast_into_bf16_and_pack(v0, v1):
    return txl.cuda.float22bfloat162_rn(v0, v1)


def make_runtime_instr_desc_with_sf_id(desc, sfa_id, sfb_id):
    runtime_desc = txl.bitwise_and(desc, txl.uint32(0x9FFFFFCF))
    runtime_desc = txl.bitwise_or(
        runtime_desc, txl.shift_left(txl.cast(sfa_id, "uint32"), txl.uint32(29))
    )
    runtime_desc = txl.bitwise_or(
        runtime_desc, txl.shift_left(txl.cast(sfb_id, "uint32"), txl.uint32(4))
    )
    return runtime_desc


def st_async_cluster_task_info(dst_ptr, bar_ptr, dst_cta_idx, task_info_regs):
    mapped_bar = txl.local_scalar("uint32")
    mapped_dst = txl.local_scalar("uint32")
    mapped_dst_hi = txl.local_scalar("uint32")
    cta = txl.cast(dst_cta_idx, "uint32")
    txl.ptx.mapa.shared__cluster.u32(mapped_bar, txl.cuda.cvta_generic_to_shared(bar_ptr), cta)
    txl.ptx.mapa.shared__cluster.u32(mapped_dst, txl.cuda.cvta_generic_to_shared(dst_ptr), cta)
    txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v4.u32(
        mapped_dst,
        task_info_regs[0],
        task_info_regs[1],
        task_info_regs[2],
        task_info_regs[3],
        mapped_bar,
    )
    txl.ptx.add.u32(mapped_dst_hi, mapped_dst, txl.uint32(16))
    return txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.v4.u32(
        mapped_dst_hi,
        task_info_regs[4],
        task_info_regs[5],
        task_info_regs[6],
        task_info_regs[7],
        mapped_bar,
    )


def atomic_add_u32(dst, address, value):
    return txl.ptx.atom.global_.add.u32(dst, address, value)


def load_volatile_u32(dst, address):
    return txl.ptx.ld.volatile.global_.u32(dst, address)


def get_kernel(
    *,
    num_processes: int,
    num_max_tokens_per_rank: int,
    num_tokens: int,
    hidden: int,
    intermediate_hidden: int,
    num_experts: int,
    num_topk: int,
    num_shared_experts: int = 0,
    activation_clamp: float = 10.0,
    fast_math: int = 1,
    collect_stats: bool = False,
    emit_nvl_barrier_timeout_printf: bool = True,
    backend_config=None,
):
    # ---- compile-time constants (all Python ints; nothing below is emitted) ----
    runtime_config = MegaMoeConfig(
        num_processes=num_processes,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_tokens=num_tokens,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        num_experts=num_experts,
        num_topk=num_topk,
        num_shared_experts=num_shared_experts,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
    )
    kernel_config = get_deepgemm_launch_config(runtime_config)
    workspace_layout = get_deepgemm_workspace_layout(runtime_config)
    symm_buffer_layout = get_deepgemm_symm_buffer_layout(runtime_config)
    num_experts_per_rank = num_experts // num_processes
    num_experts_per_lane = (num_experts_per_rank + 31) // 32
    num_ranks_per_lane = (num_processes + 31) // 32
    num_warps_per_warpgroup = 4
    num_l1_block_ns = (intermediate_hidden * 2) // kernel_config.block_n
    num_l2_block_ns = hidden // kernel_config.block_n
    # Shared experts (`kNumSharedExperts`): a width multiplier only. One fused
    # rank-local FFN of intermediate width `S * I`, unweighted, whose output
    # lands in an extra combine slot. `has_shared` gates every region below;
    # at S == 0 nothing shared is emitted and the generated CUDA is unchanged
    # apart from the nine always-present tensor-map parameters.
    has_shared = num_shared_experts > 0
    shared_intermediate_hidden = intermediate_hidden * num_shared_experts
    # Scheduler shapes (scheduler/mega_moe.cuh:154-157).
    shared_l1_shape_n = shared_intermediate_hidden * 2
    shared_l1_shape_k = hidden
    shared_l2_shape_n = hidden
    shared_l2_shape_k = shared_intermediate_hidden
    num_shared_l1_block_ns = shared_l1_shape_n // kernel_config.block_n
    num_shared_l2_block_ns = shared_l2_shape_n // kernel_config.block_n
    num_shared_l1_clusters = num_shared_l1_block_ns // 2
    num_shared_l2_clusters = num_shared_l2_block_ns // 2
    # `BlockPhase`: None=0, Linear1=1, Linear2=2, SharedLinear1=3, SharedLinear2=4.
    # `TaskInfo::is_shared()` is `block_phase > Linear2`.
    block_phase_shared_l1 = 3
    block_phase_shared_l2 = 4
    # Shared experts add one combine slot per token, written rank-locally.
    num_combine_slots = num_topk + (1 if has_shared else 0)
    num_max_shared_sf_tokens = symm_buffer_layout.num_max_shared_sf_tokens
    # Dynamic task scheduler constants (scheduler/mega_moe.cuh, upstream 559d79f)
    num_l1_clusters = num_l1_block_ns // 2
    num_l2_clusters = num_l2_block_ns // 2
    num_sched_clusters = kernel_config.num_sms // 2
    num_schedule_stages = 2
    # Every epilogue thread of both CTAs, and the MMA's task-slot return (records/mega_moe/plan.md).
    # Every epilogue thread of both CTAs, the MMA, and CTA 1's two load warps (records/mega_moe/plan.md, "Task-slot ring").
    num_schedule_consumer_threads = 2 * kernel_config.num_epilogue_threads + 1
    task_info_bytes = 32
    sched_l1_waves_done = 0xFFFFFFFF
    # `get_num_l1_warmup_waves`: only the interleave term depends on the runtime
    # total-M-block count; fold the rest to compile-time constants.
    sched_num_first_l2_wave_m_blocks = _ceil_div(num_sched_clusters, num_l2_clusters)
    sched_l1_warmup_first_l2_wave = _ceil_div(
        sched_num_first_l2_wave_m_blocks * num_l1_clusters, num_sched_clusters
    )
    sched_interleave_cluster_diff = (
        num_l1_clusters - num_l2_clusters if num_l1_clusters > num_l2_clusters else 0
    )
    num_ring_tokens = workspace_layout.num_ring_tokens
    if num_ring_tokens % kernel_config.block_m != 0:
        raise ValueError("MegaMoE ring capacity must be divisible by BLOCK_M")
    num_ring_blocks = num_ring_tokens // kernel_config.block_m
    l1_out_block_n = kernel_config.l1_out_block_n
    sf_block_m = kernel_config.sf_block_m
    umma_m = 256
    umma_n = kernel_config.block_m
    umma_block_k = 128
    umma_k = 32
    num_sfa_utccp_chunks = sf_block_m // 128
    num_sfb_utccp_chunks = kernel_config.block_n // 128
    num_epilogue_stages = 2
    num_tma_store_stages = 2
    use_more_epilogue_registers = num_experts_per_rank <= 64
    num_dispatch_registers = 48 if use_more_epilogue_registers else 96
    num_non_epilogue_registers = 40 if use_more_epilogue_registers else 88
    num_epilogue_registers = 208 if use_more_epilogue_registers else 160
    num_accum_tmem_cols = kernel_config.block_m * num_epilogue_stages
    num_sfa_tmem_cols = sf_block_m // 32
    num_sfb_tmem_cols = kernel_config.block_n // 32
    num_tmem_cols = 32
    if num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols > 32:
        num_tmem_cols = 64
    if num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols > 64:
        num_tmem_cols = 128
    if num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols > 128:
        num_tmem_cols = 256
    if num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols > 256:
        num_tmem_cols = 512

    if not 32 <= num_tmem_cols <= 512:
        raise ValueError("Invalid tensor memory columns")

    tcgen05_cta_mask = (1 << 2) - 1

    def scale_pack_fp8x4_e4m3(out, upper, lower, v0, v1, v2, v3, sf_inv_x, sf_inv_y):
        sf_inv_pair = txl.cuda.make_float2(sf_inv_x, sf_inv_y)
        txl.assign(upper[0], txl.cuda.fmul2_rn(txl.cuda.make_float2(v0, v1), sf_inv_pair))
        txl.assign(lower[0], txl.cuda.fmul2_rn(txl.cuda.make_float2(v2, v3), sf_inv_pair))
        txl.assign(
            out[0],
            txl.cuda.fp8x4_e4m3_from_float4(
                txl.cuda.float2_x(upper[0]),
                txl.cuda.float2_y(upper[0]),
                txl.cuda.float2_x(lower[0]),
                txl.cuda.float2_y(lower[0]),
            ),
        )

    def get_e4m3_sf_and_sf_inv(
        sf, sf_inv, scaled_pair, scaled_values, scaled_bits, scale_exponents, amax_x, amax_y
    ):
        txl.assign(
            scaled_pair[0],
            txl.cuda.fmul2_rn(
                txl.cuda.make_float2(amax_x, amax_y),
                txl.cuda.make_float2(txl.float32(1.0 / 448.0), txl.float32(1.0 / 448.0)),
            ),
        )
        txl.ptx.mov.b32(scaled_values[0], txl.cuda.float2_x(scaled_pair[0]))
        txl.ptx.mov.b32(scaled_values[1], txl.cuda.float2_y(scaled_pair[0]))
        with txl.unroll(0, 2) as dim:
            txl.ptx.mov.b32(scaled_bits[dim], float_bits(scaled_values[dim]))
            txl.ptx.mov.b32(
                scale_exponents[dim],
                (
                    txl.cast(txl.shift_right(scaled_bits[dim], txl.uint32(23)), "int32")
                    - txl.int32(127)
                    + txl.Select(
                        txl.bitwise_and(scaled_bits[dim], txl.uint32((1 << 23) - 1))
                        != txl.uint32(0),
                        txl.int32(1),
                        txl.int32(0),
                    )
                ),
            )
            txl.ptx.mov.b32(
                sf[dim],
                uint32_bits_to_float(
                    txl.shift_left(
                        txl.cast(scale_exponents[dim] + txl.int32(127), "uint32"), txl.uint32(23)
                    )
                ),
            )
            txl.ptx.mov.b32(
                sf_inv[dim],
                uint32_bits_to_float(
                    txl.shift_left(
                        txl.cast(txl.int32(127) - scale_exponents[dim], "uint32"), txl.uint32(23)
                    )
                ),
            )

    kernel_activation_clamp = float(activation_clamp)
    kernel_fast_math = bool(fast_math)
    kernel_collect_stats = bool(collect_stats)
    kernel_emit_nvl_barrier_timeout_printf = bool(emit_nvl_barrier_timeout_printf)
    use_activation_clamp = math.isfinite(kernel_activation_clamp)

    def warp_reduce_max_4(values, atom_idx, dim):
        txl.ptx.mov.b32(
            values[atom_idx, dim],
            txl.max(
                values[atom_idx, dim],
                txl.gpu_warp_shuffle_xor(0xFFFFFFFF, values[atom_idx, dim], 4, 32, 32),
            ),
        )
        txl.ptx.mov.b32(
            values[atom_idx, dim],
            txl.max(
                values[atom_idx, dim],
                txl.gpu_warp_shuffle_xor(0xFFFFFFFF, values[atom_idx, dim], 8, 32, 32),
            ),
        )
        txl.ptx.mov.b32(
            values[atom_idx, dim],
            txl.max(
                values[atom_idx, dim],
                txl.gpu_warp_shuffle_xor(0xFFFFFFFF, values[atom_idx, dim], 16, 32, 32),
            ),
        )

    def transform_sf_token_idx(token_idx_in_expert):
        token_idx_u32 = txl.cast(token_idx_in_expert, "uint32")
        idx = token_idx_u32 % txl.uint32(kernel_config.block_m)
        return txl.cast(
            token_idx_u32 // txl.uint32(kernel_config.block_m) * txl.uint32(sf_block_m)
            + txl.bitwise_and(idx, txl.uint32(0xFFFFFF80))
            + txl.shift_left(txl.bitwise_and(idx, txl.uint32(31)), txl.uint32(2))
            + txl.bitwise_and(txl.shift_right(idx, txl.uint32(5)), txl.uint32(3)),
            "int32",
        )

    def sm100_tma_2sm_load_2d_select(
        dst,
        mbar,
        tensor_map_l1,
        tensor_map_l2,
        block_phase_value,
        coord0,
        coord1,
        tensor_map_shared_l1=None,
        tensor_map_shared_l2=None,
    ):
        # Chained descriptor select on `block_phase`, mirroring the source's
        # ternary chain (impls .cuh:676-683). At S == 0 only Linear1/Linear2
        # exist, so this collapses back to the original two-way select. The
        # expression is built in Python and passed inline: binding it to a name
        # would materialize a local buffer instead of an inline ternary.
        sm100_tma_2sm_load_2d_addr(
            dst,
            mbar,
            txl.if_then_else(
                has_shared,
                txl.Select(
                    block_phase_value == 1,
                    txl.address_of(tensor_map_l1),
                    txl.Select(
                        block_phase_value == 2,
                        txl.address_of(tensor_map_l2),
                        txl.Select(
                            block_phase_value == 3,
                            txl.address_of(tensor_map_shared_l1),
                            txl.address_of(tensor_map_shared_l2),
                        ),
                    ),
                ),
                txl.Select(
                    block_phase_value == 1,
                    txl.address_of(tensor_map_l1),
                    txl.address_of(tensor_map_l2),
                ),
            ),
            coord0,
            coord1,
        )

    def activation_pair_store(out, atom_idx, pair_idx, gate0, gate1, up0, up1, weight0, weight1):
        bf16_gate = cast_into_bf16_and_pack(gate0, gate1)
        bf16_up = cast_into_bf16_and_pack(up0, up1)

        with txl.if_(use_activation_clamp), txl.then_():
            activation_clamp_value = txl.float32(kernel_activation_clamp)
            clamp_pos = cast_into_bf16_and_pack(activation_clamp_value, activation_clamp_value)
            clamp_neg = cast_into_bf16_and_pack(-activation_clamp_value, -activation_clamp_value)
            bf16_gate = txl.cuda.hmin2(bf16_gate, clamp_pos)
            bf16_up = txl.cuda.hmax2(bf16_up, clamp_neg)
            bf16_up = txl.cuda.hmin2(bf16_up, clamp_pos)

        gate = txl.cuda.bfloat1622float2(bf16_gate)
        gate_x = txl.cuda.float2_x(gate)
        gate_y = txl.cuda.float2_y(gate)
        neg_gate_exp = txl.cuda.make_float2(txl.exp(-gate_x), txl.exp(-gate_y))
        denom = txl.cuda.fadd2_rn(
            txl.cuda.make_float2(txl.float32(1.0), txl.float32(1.0)), neg_gate_exp
        )
        with txl.if_(kernel_fast_math):
            with txl.then_():
                rcp_x = txl.local_scalar("float32")
                rcp_y = txl.local_scalar("float32")
                txl.ptx.rcp.approx.ftz.f32(rcp_x, txl.cuda.float2_x(denom))
                txl.ptx.rcp.approx.ftz.f32(rcp_y, txl.cuda.float2_y(denom))
                gate = txl.cuda.fmul2_rn(gate, txl.cuda.make_float2(rcp_x, rcp_y))
            with txl.else_():
                gate = txl.cuda.make_float2(
                    gate_x / txl.cuda.float2_x(denom), gate_y / txl.cuda.float2_y(denom)
                )

        up = txl.cuda.bfloat1622float2(bf16_up)
        weights = txl.cuda.make_float2(weight0, weight1)
        result = txl.cuda.fmul2_rn(txl.cuda.fmul2_rn(gate, up), weights)
        txl.ptx.mov.b32(out[atom_idx, pair_idx, 0], txl.cuda.float2_x(result))
        txl.ptx.mov.b32(out[atom_idx, pair_idx, 1], txl.cuda.float2_y(result))

    def advance_umma_desc_lo(desc, base_lo, mn_offset, k_offset):
        return txl.bitwise_or(
            txl.bitwise_and(desc, txl.shift_left(txl.uint64(0xFFFFFFFF), txl.uint64(32))),
            txl.cast(base_lo + txl.cast((mn_offset + k_offset) // f128_bytes, "uint32"), "uint64"),
        )

    def l2_cd_swizzled_elem_offset(half_idx, row_idx, bank_group_idx, swizzle_row):
        """Physical uint16 offset within one epilogue WG's L2 CD plane."""
        return (half_idx * kernel_config.store_block_m + row_idx) * (swizzle_cd_mode // 2) + (
            bank_group_idx ^ swizzle_row
        ) * (num_bank_group_bytes // 2)

    def scheduler_get_num_tokens(
        expert_idx, lane_idx, stored_num_tokens_per_expert, selected_num_tokens
    ):
        txl.assign(selected_num_tokens[0], txl.int32(0))
        for expert_lane_idx in range(num_experts_per_lane):
            txl.assign(
                selected_num_tokens[0],
                txl.Select(
                    expert_idx == expert_lane_idx * 32 + lane_idx,
                    txl.cast(stored_num_tokens_per_expert[expert_lane_idx], "int32"),
                    selected_num_tokens[0],
                ),
            )
        expert_lane_idx_u32 = txl.cast(expert_idx, "uint32") % txl.uint32(32)
        txl.assign(
            selected_num_tokens[0],
            txl.gpu_warp_shuffle(
                txl.uint32(0xFFFFFFFF),
                selected_num_tokens[0],
                txl.cast(expert_lane_idx_u32, "int32"),
                32,
                32,
            ),
        )

    def scheduler_get_pool_block_offset(
        expert_idx, lane_idx, stored_num_tokens_per_expert, pool_block_offset_sum
    ):
        txl.assign(pool_block_offset_sum[0], txl.int32(0))
        for expert_lane_idx in range(num_experts_per_lane):
            expert_num_blocks_u32 = (
                stored_num_tokens_per_expert[expert_lane_idx]
                + txl.uint32(kernel_config.block_m - 1)
            ) // txl.uint32(kernel_config.block_m)
            txl.assign(
                pool_block_offset_sum[0],
                pool_block_offset_sum[0]
                + txl.Select(
                    expert_lane_idx * 32 + lane_idx < expert_idx,
                    txl.cast(expert_num_blocks_u32, "int32"),
                    txl.int32(0),
                ),
            )
        pool_block_offset_total = txl.local_scalar("uint32")
        reduce_add_sync_u32(
            pool_block_offset_total,
            txl.uint32(0xFFFFFFFF),
            txl.cast(pool_block_offset_sum[0], "uint32"),
        )
        txl.assign(pool_block_offset_sum[0], txl.cast(pool_block_offset_total, "int32"))

    def symm_rank_offset_arg_expr(symm_rank_offsets, mapped_rank_idx):
        if num_processes == 1:
            return symm_rank_offsets[0]
        mapped_rank_idx_u32 = txl.cast(mapped_rank_idx, "uint32")
        rank_offset = symm_rank_offsets[0]
        for rank in range(1, num_processes):
            rank_offset = txl.Select(
                mapped_rank_idx_u32 == txl.uint32(rank), symm_rank_offsets[rank], rank_offset
            )
        return rank_offset

    def load_symm_rank_base(dst, smem_symm_rank_bases, mapped_rank_idx):
        if num_processes > 1:
            return txl.ptx.ld.shared.u64(
                dst, smem_symm_rank_bases.ptr_to([txl.cast(mapped_rank_idx, "int32")])
            )

    # ---- shared-memory budget, barrier numbering, and epilogue chunking ----
    sm100_smem_capacity = 232448
    shared_alignment = 1024
    f32_bytes = 4
    f128_bytes = 16
    num_epilogue_wgs = kernel_config.num_epilogue_wgs
    wg_block_m = kernel_config.wg_block_m
    atom_m = kernel_config.atom_m
    num_atoms_per_store = kernel_config.store_block_m // atom_m
    num_rows_per_warp = kernel_config.store_block_m // 8
    num_bank_group_bytes = 16
    num_hidden_bytes = hidden * 2
    num_elems_per_uint4 = 4
    num_chunk_slots = 3
    num_max_registers_for_buffer = 128
    swizzle_cd_mode = 128
    a_desc_sdo = 8 * umma_block_k // f128_bytes
    b_desc_sdo = 8 * umma_block_k // f128_bytes
    sf_desc_sdo = 8 * 4 * f32_bytes // f128_bytes
    smem_expert_count_size = _align_up(num_experts * 4, shared_alignment)
    num_pull_chunks = hidden // kernel_config.num_bytes_per_pull
    if num_pull_chunks * kernel_config.num_bytes_per_pull != hidden:
        raise ValueError("MegaMoE pull chunk size must divide hidden")
    smem_send_buffer_size = _align_up(
        kernel_config.num_bytes_per_pull * kernel_config.num_dispatch_warps, shared_alignment
    )
    smem_dispatch_size = smem_expert_count_size + smem_send_buffer_size
    smem_cd_l1_size = (
        (kernel_config.num_epilogue_warps // 4)
        * kernel_config.store_block_m
        * l1_out_block_n
        * num_tma_store_stages
    )
    smem_cd_l2_size = (
        (kernel_config.num_epilogue_warps // 4)
        * kernel_config.store_block_m
        * kernel_config.block_n
        * 2
    )
    smem_cd_size = _align_up(max(smem_cd_l1_size, smem_cd_l2_size), shared_alignment)
    smem_a_size_per_stage = kernel_config.load_block_m * kernel_config.block_k
    smem_b_size_per_stage = kernel_config.load_block_n * kernel_config.block_k
    sf_smem_outer_dim = kernel_config.block_k // 128
    smem_sfa_size_per_stage = sf_block_m * (kernel_config.block_k // 32)
    smem_sfb_size_per_stage = kernel_config.block_n * (kernel_config.block_k // 32)
    full_a_expect_tx_leader_bytes: int = smem_a_size_per_stage * 2 + (smem_sfa_size_per_stage * 2)
    full_b_expect_tx_leader_bytes: int = smem_b_size_per_stage + (smem_sfb_size_per_stage * 2)
    full_shared_b_expect_tx_leader_bytes: int = (smem_b_size_per_stage * 2) + (
        smem_sfb_size_per_stage * 2
    )
    smem_amax_reduction_size = kernel_config.store_block_m * kernel_config.num_epilogue_warps * 4
    smem_tmem_ptr_size = 4
    smem_per_stage = (
        smem_a_size_per_stage
        + smem_b_size_per_stage
        + smem_sfa_size_per_stage
        + smem_sfb_size_per_stage
        + 16
    )
    smem_task_info_size = num_schedule_stages * task_info_bytes
    smem_fixed = (
        smem_dispatch_size
        + smem_cd_size
        + smem_amax_reduction_size
        + (
            kernel_config.num_dispatch_warps
            + num_epilogue_stages * 2
            + kernel_config.num_epilogue_warps * 2
            + num_schedule_stages * 2
        )
        * 8
        + smem_task_info_size
        + smem_tmem_ptr_size
    )
    num_stages = (sm100_smem_capacity - smem_fixed) // smem_per_stage
    if num_stages < 2:
        raise ValueError("MegaMoE requires at least two pipeline stages")
    if (
        smem_cd_size % shared_alignment != 0
        or smem_a_size_per_stage % shared_alignment != 0
        or smem_b_size_per_stage % shared_alignment != 0
    ):
        raise ValueError("Shared memory of CD/A/B must be aligned to 1024 bytes")
    if num_stages > 32:
        raise ValueError("Too many stages")
    if (
        num_dispatch_registers * kernel_config.num_dispatch_threads
        + num_non_epilogue_registers * kernel_config.num_non_epilogue_threads
        + num_epilogue_registers * kernel_config.num_epilogue_threads
        > 64512
    ):
        raise ValueError("Too many registers")
    dispatch_sync_barrier_idx = 0
    dispatch_with_epilogue_sync_barrier_idx = 1
    epilogue_full_sync_barrier_idx = 2
    epilogue_wg_sync_barrier_start_idx = 3
    dispatch_with_load_a_sync_barrier_idx = epilogue_wg_sync_barrier_start_idx + num_epilogue_wgs
    before_dispatch_pull_barrier_tag = 1
    before_combine_reduce_barrier_tag = 2
    after_workspace_clean_barrier_tag = 3
    nvlink_barrier_timeout_seconds = int(os.environ.get("TIRX_MEGAMOE_NVL_TIMEOUT_SECONDS", "300"))
    if nvlink_barrier_timeout_seconds <= 0:
        raise ValueError("TIRX_MEGAMOE_NVL_TIMEOUT_SECONDS must be positive")
    num_nvlink_barrier_timeout_cycles = nvlink_barrier_timeout_seconds * 2000000000
    dispatch_grid_sync_index = 0
    epilogue_grid_sync_index = 1
    # Combine reuses the prefix of SharedStorage up to the first barrier.
    smem_barrier_offset = (
        _align_up(
            smem_dispatch_size
            + smem_cd_size
            + num_stages
            * (
                smem_a_size_per_stage
                + smem_b_size_per_stage
                + smem_sfa_size_per_stage
                + smem_sfb_size_per_stage
            )
            + smem_amax_reduction_size,
            16,
        )
        + smem_task_info_size
    )
    num_chunks = (
        1
        if num_chunk_slots * kernel_config.num_epilogue_warps * num_hidden_bytes
        <= smem_barrier_offset
        and hidden <= 32 * num_max_registers_for_buffer
        else 2
    )
    num_chunk_bytes = num_hidden_bytes // num_chunks
    num_chunk_uint4 = num_chunk_bytes // 16
    num_uint4_per_lane = num_chunk_uint4 // 32
    if hidden % num_chunks != 0:
        raise ValueError("Hidden must be divisible by number of chunks")
    if num_chunk_slots * kernel_config.num_epilogue_warps * num_chunk_bytes > smem_barrier_offset:
        raise ValueError("Hidden is too large")
    if num_chunk_bytes % 16 != 0:
        raise ValueError("Combine chunk must be TMA-aligned (16 bytes)")
    if num_chunk_uint4 % 32 != 0:
        raise ValueError("Combine chunk must be a multiple of 32 16-byte elements (one per lane)")
    if num_topk > 32:
        raise ValueError("Top-k must fit in a single warp")

    # ---- the kernel body ----
    @txl.kernel()
    def mega_moe(
        y: txl.Tensor((txl.int64(),), "bfloat16"),
        cumulative_local_expert_recv_stats: txl.Tensor((txl.int64(),), "int32"),
        symm_buffer: txl.Tensor((txl.int64(),), "int8"),
        symm_rank_offset_0: "int64",
        symm_rank_offset_1: "int64",
        symm_rank_offset_2: "int64",
        symm_rank_offset_3: "int64",
        symm_rank_offset_4: "int64",
        symm_rank_offset_5: "int64",
        symm_rank_offset_6: "int64",
        symm_rank_offset_7: "int64",
        symm_rank_offset_8: "int64",
        symm_rank_offset_9: "int64",
        symm_rank_offset_10: "int64",
        symm_rank_offset_11: "int64",
        symm_rank_offset_12: "int64",
        symm_rank_offset_13: "int64",
        symm_rank_offset_14: "int64",
        symm_rank_offset_15: "int64",
        symm_rank_offset_16: "int64",
        symm_rank_offset_17: "int64",
        symm_rank_offset_18: "int64",
        symm_rank_offset_19: "int64",
        symm_rank_offset_20: "int64",
        symm_rank_offset_21: "int64",
        symm_rank_offset_22: "int64",
        symm_rank_offset_23: "int64",
        symm_rank_offset_24: "int64",
        symm_rank_offset_25: "int64",
        symm_rank_offset_26: "int64",
        symm_rank_offset_27: "int64",
        symm_rank_offset_28: "int64",
        symm_rank_offset_29: "int64",
        symm_rank_offset_30: "int64",
        symm_rank_offset_31: "int64",
        symm_rank_offset_32: "int64",
        symm_rank_offset_33: "int64",
        symm_rank_offset_34: "int64",
        symm_rank_offset_35: "int64",
        symm_rank_offset_36: "int64",
        symm_rank_offset_37: "int64",
        symm_rank_offset_38: "int64",
        symm_rank_offset_39: "int64",
        symm_rank_offset_40: "int64",
        symm_rank_offset_41: "int64",
        symm_rank_offset_42: "int64",
        symm_rank_offset_43: "int64",
        symm_rank_offset_44: "int64",
        symm_rank_offset_45: "int64",
        symm_rank_offset_46: "int64",
        symm_rank_offset_47: "int64",
        symm_rank_offset_48: "int64",
        symm_rank_offset_49: "int64",
        symm_rank_offset_50: "int64",
        symm_rank_offset_51: "int64",
        symm_rank_offset_52: "int64",
        symm_rank_offset_53: "int64",
        symm_rank_offset_54: "int64",
        symm_rank_offset_55: "int64",
        symm_rank_offset_56: "int64",
        symm_rank_offset_57: "int64",
        symm_rank_offset_58: "int64",
        symm_rank_offset_59: "int64",
        symm_rank_offset_60: "int64",
        symm_rank_offset_61: "int64",
        symm_rank_offset_62: "int64",
        symm_rank_offset_63: "int64",
        symm_rank_offset_64: "int64",
        symm_rank_offset_65: "int64",
        symm_rank_offset_66: "int64",
        symm_rank_offset_67: "int64",
        symm_rank_offset_68: "int64",
        symm_rank_offset_69: "int64",
        symm_rank_offset_70: "int64",
        symm_rank_offset_71: "int64",
        tensor_map_l1_acts: txl.Ptr(txl.TensorMap),
        tensor_map_l1_acts_sf: txl.Ptr(txl.TensorMap),
        tensor_map_l1_weights: txl.Ptr(txl.TensorMap),
        tensor_map_l1_weights_sf: txl.Ptr(txl.TensorMap),
        tensor_map_l1_output: txl.Ptr(txl.TensorMap),
        tensor_map_l2_acts: txl.Ptr(txl.TensorMap),
        tensor_map_l2_acts_sf: txl.Ptr(txl.TensorMap),
        tensor_map_l2_weights: txl.Ptr(txl.TensorMap),
        tensor_map_l2_weights_sf: txl.Ptr(txl.TensorMap),
        # The nine shared-expert descriptors are always in the signature. At
        # `num_shared_experts == 0` the host binds the matching routed descriptor
        # into each slot as a dummy, mirroring the upstream launcher, so the ABI
        # is independent of S.
        tensor_map_shared_l1_acts: txl.Ptr(txl.TensorMap),
        tensor_map_shared_l1_acts_sf: txl.Ptr(txl.TensorMap),
        tensor_map_shared_l1_weights: txl.Ptr(txl.TensorMap),
        tensor_map_shared_l1_weights_sf: txl.Ptr(txl.TensorMap),
        tensor_map_shared_l1_output: txl.Ptr(txl.TensorMap),
        tensor_map_shared_l2_acts: txl.Ptr(txl.TensorMap),
        tensor_map_shared_l2_acts_sf: txl.Ptr(txl.TensorMap),
        tensor_map_shared_l2_weights: txl.Ptr(txl.TensorMap),
        tensor_map_shared_l2_weights_sf: txl.Ptr(txl.TensorMap),
        num_tokens: "int32",
        rank_idx: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=kernel_config.num_sms,
                block=kernel_config.num_total_warps * 32,
                cluster=(kernel_config.num_ctas_per_cluster,),
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        symm_rank_offsets = (
            symm_rank_offset_0,
            symm_rank_offset_1,
            symm_rank_offset_2,
            symm_rank_offset_3,
            symm_rank_offset_4,
            symm_rank_offset_5,
            symm_rank_offset_6,
            symm_rank_offset_7,
            symm_rank_offset_8,
            symm_rank_offset_9,
            symm_rank_offset_10,
            symm_rank_offset_11,
            symm_rank_offset_12,
            symm_rank_offset_13,
            symm_rank_offset_14,
            symm_rank_offset_15,
            symm_rank_offset_16,
            symm_rank_offset_17,
            symm_rank_offset_18,
            symm_rank_offset_19,
            symm_rank_offset_20,
            symm_rank_offset_21,
            symm_rank_offset_22,
            symm_rank_offset_23,
            symm_rank_offset_24,
            symm_rank_offset_25,
            symm_rank_offset_26,
            symm_rank_offset_27,
            symm_rank_offset_28,
            symm_rank_offset_29,
            symm_rank_offset_30,
            symm_rank_offset_31,
            symm_rank_offset_32,
            symm_rank_offset_33,
            symm_rank_offset_34,
            symm_rank_offset_35,
            symm_rank_offset_36,
            symm_rank_offset_37,
            symm_rank_offset_38,
            symm_rank_offset_39,
            symm_rank_offset_40,
            symm_rank_offset_41,
            symm_rank_offset_42,
            symm_rank_offset_43,
            symm_rank_offset_44,
            symm_rank_offset_45,
            symm_rank_offset_46,
            symm_rank_offset_47,
            symm_rank_offset_48,
            symm_rank_offset_49,
            symm_rank_offset_50,
            symm_rank_offset_51,
            symm_rank_offset_52,
            symm_rank_offset_53,
            symm_rank_offset_54,
            symm_rank_offset_55,
            symm_rank_offset_56,
            symm_rank_offset_57,
            symm_rank_offset_58,
            symm_rank_offset_59,
            symm_rank_offset_60,
            symm_rank_offset_61,
            symm_rank_offset_62,
            symm_rank_offset_63,
            symm_rank_offset_64,
            symm_rank_offset_65,
            symm_rank_offset_66,
            symm_rank_offset_67,
            symm_rank_offset_68,
            symm_rank_offset_69,
            symm_rank_offset_70,
            symm_rank_offset_71,
        )

        def prefetch_all_tensormaps(prefetch_warp_idx):
            with txl.if_(prefetch_warp_idx == 0), txl.then_():
                prefetch_tensormap(tensor_map_l1_acts)
                prefetch_tensormap(tensor_map_l1_acts_sf)
                prefetch_tensormap(tensor_map_l1_weights)
                prefetch_tensormap(tensor_map_l1_weights_sf)
                prefetch_tensormap(tensor_map_l1_output)
                prefetch_tensormap(tensor_map_l2_acts)
                prefetch_tensormap(tensor_map_l2_acts_sf)
                prefetch_tensormap(tensor_map_l2_weights)
                prefetch_tensormap(tensor_map_l2_weights_sf)
                # Unconditional in the source for every specialization: at S == 0
                # these alias the routed descriptors above (impls .cuh:106-114).
                prefetch_tensormap(tensor_map_shared_l1_acts)
                prefetch_tensormap(tensor_map_shared_l1_acts_sf)
                prefetch_tensormap(tensor_map_shared_l1_weights)
                prefetch_tensormap(tensor_map_shared_l1_weights_sf)
                prefetch_tensormap(tensor_map_shared_l1_output)
                prefetch_tensormap(tensor_map_shared_l2_acts)
                prefetch_tensormap(tensor_map_shared_l2_acts_sf)
                prefetch_tensormap(tensor_map_shared_l2_weights)
                prefetch_tensormap(tensor_map_shared_l2_weights_sf)

        input_topk_idx = txl.decl_tensor(
            (workspace_layout.num_max_tokens_per_rank, num_topk),
            "int64",
            data=txl.reinterpret(
                symm_buffer.ptr_to([symm_buffer_layout.input_topk_idx_offset]),
                ty=PtrType(PrimType("int64")),
            ),
            scope="global",
            elem_offset=0,
        )
        l1_acts = txl.decl_tensor(
            (num_ring_tokens, hidden),
            "int8",
            data=txl.reinterpret(
                symm_buffer.ptr_to([symm_buffer_layout.l1_token_offset]),
                ty=PtrType(PrimType("int8")),
            ),
            scope="global",
        )
        if symm_buffer_layout.l1_sf_offset % 4:
            raise ValueError("l1_sf_offset must be 4-byte aligned for the int32 SF view")
        l1_acts_sf = txl.decl_tensor(
            (hidden // 128, workspace_layout.num_sf_ring_tokens),
            "int32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([symm_buffer_layout.l1_sf_offset]), ty=PtrType(PrimType("int32"))
            ),
            scope="global",
        )
        workspace_expert_send_count = txl.decl_tensor(
            (num_experts,),
            "uint64",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.expert_send_count_offset]),
                ty=PtrType(PrimType("uint64")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_grid_sync_count = txl.decl_tensor(
            (4,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.barrier_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_nvl_barrier_counter = txl.decl_tensor(
            (1,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.barrier_offset + 16]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_nvl_barrier_signal = txl.decl_tensor(
            (2,),
            "int32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.barrier_offset + 20]),
                ty=PtrType(PrimType("int32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_expert_recv_count = txl.decl_tensor(
            (num_processes, num_experts_per_rank),
            "uint64",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.expert_recv_count_offset]),
                ty=PtrType(PrimType("uint64")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_expert_recv_count_sum = txl.decl_tensor(
            (num_experts_per_rank,),
            "uint64",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.expert_recv_count_sum_offset]),
                ty=PtrType(PrimType("uint64")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_src_token_topk_idx = txl.decl_tensor(
            (num_experts_per_rank, num_processes, workspace_layout.num_max_recv_tokens_per_expert),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.src_token_topk_idx_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_token_src_metadata = txl.decl_tensor(
            (workspace_layout.num_max_pool_tokens, 3),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.token_src_metadata_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_l1_full_count = txl.decl_tensor(
            (workspace_layout.num_ring_blocks,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.l1_full_count_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_l1_empty_count = txl.decl_tensor(
            (workspace_layout.num_ring_blocks,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.l1_empty_count_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_l2_full_count = txl.decl_tensor(
            (workspace_layout.num_ring_blocks,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.l2_full_count_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_l2_empty_count = txl.decl_tensor(
            (workspace_layout.num_ring_blocks,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.l2_empty_count_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_l1_task_count = txl.decl_tensor(
            (1,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.l1_task_count_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_l2_task_count = txl.decl_tensor(
            (1,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.l2_task_count_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_shared_l1_task_count = txl.decl_tensor(
            (1,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.shared_l1_task_count_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_shared_l2_task_count = txl.decl_tensor(
            (1,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.shared_l2_task_count_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        workspace_shared_l2_full_count = txl.decl_tensor(
            (workspace_layout.num_shared_l2_pool_blocks,),
            "uint32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([workspace_layout.shared_l2_full_count_offset]),
                ty=PtrType(PrimType("uint32")),
            ),
            scope="global",
            elem_offset=0,
        )
        l1_topk_weights = txl.decl_tensor(
            (num_ring_tokens,),
            "float32",
            data=txl.reinterpret(
                symm_buffer.ptr_to([symm_buffer_layout.l1_topk_weights_offset]),
                ty=PtrType(PrimType("float32")),
            ),
            scope="global",
            elem_offset=0,
        )
        l2_acts = txl.decl_tensor(
            (num_ring_tokens, intermediate_hidden),
            "int8",
            data=txl.reinterpret(
                symm_buffer.ptr_to([symm_buffer_layout.l2_token_offset]),
                ty=PtrType(PrimType("int8")),
            ),
            scope="global",
        )
        l2_sf_buffer = txl.decl_tensor(
            (intermediate_hidden // 128 * workspace_layout.num_sf_ring_tokens * 4,),
            "int8",
            data=txl.reinterpret(
                symm_buffer.ptr_to([symm_buffer_layout.l2_sf_offset]), ty=PtrType(PrimType("int8"))
            ),
            scope="global",
        )
        # The L2 SF stores address the shared plane, which lies before the routed ring, through
        # l2_sf_buffer with a negative offset. Permissions name both planes in one view from the
        # lower plane; `l2_sf_piece` shifts an l2_sf_buffer offset into it (records/mega_moe/plan.md).
        l2_sf_base = (
            min(symm_buffer_layout.shared_l2_sf_offset, symm_buffer_layout.l2_sf_offset)
            if has_shared
            else symm_buffer_layout.l2_sf_offset
        )
        l2_sf_shift = symm_buffer_layout.l2_sf_offset - l2_sf_base
        l2_sf_planes = txl.decl_tensor(
            (l2_sf_shift + intermediate_hidden // 128 * workspace_layout.num_sf_ring_tokens * 4,),
            "int8",
            data=txl.reinterpret(symm_buffer.ptr_to([l2_sf_base]), ty=PtrType(PrimType("int8"))),
            scope="global",
        )

        def l2_sf_piece(begin, end):
            return l2_sf_planes[begin + l2_sf_shift : end + l2_sf_shift]

        combine_tokens = txl.decl_tensor(
            (num_combine_slots, workspace_layout.num_max_tokens_per_rank, hidden),
            "uint16",
            data=txl.reinterpret(
                symm_buffer.ptr_to([symm_buffer_layout.combine_token_offset]),
                ty=PtrType(PrimType("uint16")),
            ),
            scope="global",
            elem_offset=0,
        )

        smem = txl.smem_pool()
        smem_expert_count = smem.alloc((num_experts,), "int32", align=shared_alignment)
        smem_send_buffers = smem.alloc(
            (kernel_config.num_dispatch_warps, kernel_config.num_bytes_per_pull),
            "int8",
            align=shared_alignment,
        )
        smem_cd_raw = smem.alloc((smem_cd_size,), "uint8", align=shared_alignment)
        smem_a_tile = smem.alloc(
            (num_stages, kernel_config.load_block_m, kernel_config.block_k),
            "int8",
            align=shared_alignment,
            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM,
        )
        smem_a = smem_a_tile.buf
        smem_a_fp8 = smem_a.view("float8_e4m3fn")
        smem_b_tile = smem.alloc(
            (num_stages, kernel_config.load_block_n, kernel_config.block_k),
            "uint8",
            align=shared_alignment,
            swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM,
        )
        smem_b = smem_b_tile.buf
        smem_sfa_i32 = smem.alloc((num_stages, sf_block_m, sf_smem_outer_dim), "int32", align=16)
        smem_sfa_data = txl.reinterpret(
            smem_sfa_i32.ptr_to([0, 0, 0]), ty=PtrType(PrimType("uint32"))
        )
        smem_sfa = txl.decl_tensor(
            (num_stages, sf_block_m * sf_smem_outer_dim),
            "uint32",
            data=smem_sfa_data,
            scope="shared.dyn",
            elem_offset=0,
            align=16,
        )
        smem_sfb_i32 = smem.alloc(
            (num_stages, kernel_config.block_n, sf_smem_outer_dim), "int32", align=16
        )
        smem_sfb_data = txl.reinterpret(
            smem_sfb_i32.ptr_to([0, 0, 0]), ty=PtrType(PrimType("uint32"))
        )
        smem_sfb = txl.decl_tensor(
            (num_stages, kernel_config.block_n * sf_smem_outer_dim),
            "uint32",
            data=smem_sfb_data,
            scope="shared.dyn",
            elem_offset=0,
            align=16,
        )
        smem_amax_reduction = smem.alloc(
            (kernel_config.num_epilogue_warps * kernel_config.store_block_m,), "float32", align=16
        )
        smem_task_infos = smem.alloc((num_schedule_stages, 8), "uint32", align=16)
        dispatch_barriers = txl.TMABar(smem, kernel_config.num_dispatch_warps)
        full_barriers = txl.TMABar(smem, num_stages)
        empty_barriers = txl.TCGen05Bar(smem, num_stages)
        tmem_full_barriers = txl.TCGen05Bar(smem, num_epilogue_stages)
        tmem_empty_barriers = txl.MBarrier(smem, num_epilogue_stages)
        combine_barriers = txl.TMABar(smem, kernel_config.num_epilogue_warps * 2)
        task_info_full_barriers = txl.MBarrier(smem, num_schedule_stages)
        task_info_empty_barriers = txl.MBarrier(smem, num_schedule_stages)
        tmem_ptr_in_smem = smem.alloc((1,), "uint32", align=4)

        launcher = mk.link()
        # The source's sense-reversing grid barrier on each workspace word (impl-contracts §8).
        grid_sync = mk.link(mk.contracts.Counter, workspace_grid_sync_count, sense=True)

        def combine_share():
            """The combine-token buffer of every rank, as the epilogue's scatter writes it: one APPEND share per
            CTA, taken before the epilogue's first scatter and published to every CTA's combine by the
            pre-combine round (records/mega_moe/plan.md)."""
            share = []
            for r in range(num_processes):
                peer = txl.decl_tensor(
                    (symm_buffer_layout.total_bytes,),
                    "uint8",
                    data=txl.reinterpret(
                        peer_ptr(
                            sym_buffer_base + txl.cast(symm_rank_offsets[r], "uint64"),
                            txl.uint64(0),
                        ),
                        ty=PtrType(PrimType("uint8")),
                    ),
                    scope="global",
                )
                begin = symm_buffer_layout.combine_token_offset
                share.append(
                    APPEND(
                        peer[
                            begin : begin
                            + num_combine_slots
                            * workspace_layout.num_max_tokens_per_rank
                            * hidden
                            * 2
                        ]
                    )
                )
            return tuple(share)

        def dispatch_routes():
            """Every rank's source-token table, as dispatch's slot claims write it: one APPEND share per CTA,
            published to every CTA's pulls by the grid round after the claims (records/mega_moe/plan.md)."""
            share = []
            for r in range(num_processes):
                peer = txl.decl_tensor(
                    (symm_buffer_layout.total_bytes,),
                    "uint8",
                    data=txl.reinterpret(
                        peer_ptr(
                            sym_buffer_base + txl.cast(symm_rank_offsets[r], "uint64"),
                            txl.uint64(0),
                        ),
                        ty=PtrType(PrimType("uint8")),
                    ),
                    scope="global",
                )
                begin = workspace_layout.src_token_topk_idx_offset
                share.append(
                    APPEND(
                        peer[
                            begin : begin
                            + num_experts_per_rank
                            * num_processes
                            * workspace_layout.num_max_recv_tokens_per_expert
                            * 4
                        ]
                    )
                )
            return tuple(share)

        def route_reads():
            """This rank's source-token table, as its pulls read it."""
            return (R(workspace_src_token_topk_idx[:, :, :]),)

        # A warpgroup's store turn: the barrier that ends one store item's reads and begins the next one's
        # writes hands the stage and amax slots to the next item (records/mega_moe/plan.md, Launcher use).
        store_turn = mk.link(mk.contracts.NamedBarrier, count=128, rendezvous=True)
        # A store item's TMA store, completed at the wait of a later item.
        cd_stored = mk.link(mk.contracts.BulkGroup)

        def wg_amax_slots(wg):
            # The warpgroup's amax slots: store_block_m floats per warp.
            per_wg = (
                kernel_config.num_epilogue_warps // num_epilogue_wgs
            ) * kernel_config.store_block_m
            return W(smem_amax_reduction[wg * per_wg : (wg + 1) * per_wg])

        def all_amax_slots():
            return tuple(wg_amax_slots(wg) for wg in range(num_epilogue_wgs))

        def counter_words(kind=None, on=True):
            """The ring Counters' words (records/mega_moe/plan.md, "Counter resets"): each role that gives or takes them holds an
            ADD share, and the cleanup round hands CTA 0 the W that its resets need."""
            kind = kind or ADD
            ring = txl.Select(on, workspace_layout.num_ring_blocks, 0)
            words = [
                kind(workspace_l1_full_count[0:ring]),
                kind(workspace_l1_empty_count[0:ring]),
                kind(workspace_l2_full_count[0:ring]),
                kind(workspace_l2_empty_count[0:ring]),
            ]
            if has_shared:
                words.append(
                    kind(
                        workspace_shared_l2_full_count[
                            0 : txl.Select(on, workspace_layout.num_shared_l2_pool_blocks, 0)
                        ]
                    )
                )
            return tuple(words)

        # The CD region between tasks (records/mega_moe/plan.md, "CD region between tasks"): the CTA's epilogue holds it in one
        # `epilogue_cd` item per task. The full epilogue barrier hands it the whole region; once the task's kind
        # is known it returns what each warpgroup's store items take this task to the Launcher, from which they
        # take it (same threads), and holds the rest until the next barrier.
        cd_l1_bytes = num_tma_store_stages * num_epilogue_wgs * kernel_config.store_block_m * l1_out_block_n
        cd_l2_bytes = num_epilogue_wgs * kernel_config.store_block_m * kernel_config.block_n * 2

        def cd_region():
            return (W(smem_cd_raw[0:smem_cd_size]),)

        def wg_store_count(wg):
            rows = txl.max(txl.min(valid_m - wg * wg_block_m, wg_block_m), txl.int32(0))
            return txl.min(
                wg_block_m // kernel_config.store_block_m,
                (rows + kernel_config.store_block_m - 1) // kernel_config.store_block_m,
            )

        def cd_split(l1, used):
            """The CD pieces the warpgroups' store items take this task (used) or not (not used)."""
            pieces = []
            for wg in range(num_epilogue_wgs):
                n = wg_store_count(wg)
                for stage in range(num_tma_store_stages):
                    taken = stage < n
                    on = txl.And(l1, taken if used else txl.Not(taken))
                    rows = txl.Select(on, kernel_config.store_block_m, 0)
                    pieces.append(W(smem_cd_l1[stage, wg, 0:rows, 0:l1_out_block_n]))
                on = txl.And(txl.Not(l1), (n > 0) if used else (n == 0))
                pieces.append(W(smem_cd_l2[wg, 0 : txl.Select(on, kernel_config.store_block_m * kernel_config.block_n, 0)]))
            if not used:
                pieces.append(W(smem_cd_raw[cd_l1_bytes : txl.Select(l1, smem_cd_size, cd_l1_bytes)]))
                pieces.append(W(smem_cd_raw[cd_l2_bytes : txl.Select(l1, cd_l2_bytes, smem_cd_size)]))
            return tuple(pieces)

        dispatch_loaded = mk.link(mk.contracts.Mbarrier, dispatch_barriers)
        # The dispatch threads' barrier between the expert-count phases.
        dispatch_turn = mk.link(
            mk.contracts.NamedBarrier, count=kernel_config.num_dispatch_threads, rendezvous=True
        )
        # A pulled chunk's store, completed at the warp's next wait.
        dispatch_stored = mk.link(mk.contracts.BulkGroup)
        # This candidate retains the source's ordinary end-of-launch zero
        # stores. The default reset obligation is intentionally unresolved;
        # it is never represented as host clearing or a release reset.
        # The full epilogue barrier: what each warp hands on at the end of a task (records/mega_moe/plan.md, Launcher use).
        epilogue_joined = mk.link(
            mk.contracts.NamedBarrier, count=kernel_config.num_epilogue_threads, rendezvous=True
        )
        # The dispatch-and-epilogue barrier before combine (the source's unaligned barrier.sync): combine's
        # chunk buffer starts at shared offset 0 and covers the expert counts, the dispatch staging, the CD
        # region and operand stages, whose last holders hand them to each combine warp here (records/mega_moe/plan.md).
        combine_reuse = mk.link(
            mk.contracts.NamedBarrier,
            count=kernel_config.num_dispatch_threads + kernel_config.num_epilogue_threads,
            rendezvous=True,
        )
        reuse_at = (dispatch_with_epilogue_sync_barrier_idx,)
        # The cleanup round's leading barrier (dispatch and load-A threads): each hands thread 0 its share of the
        # ring Counters' words (records/mega_moe/plan.md, "Counter resets").
        cleanup_join = mk.link(
            mk.contracts.NamedBarrier,
            count=kernel_config.num_dispatch_threads + 32,
            rendezvous=True,
        )
        cleanup_at = (dispatch_with_load_a_sync_barrier_idx,)
        dispatched_l1 = mk.link(mk.contracts.Counter, workspace_l1_full_count)
        # The source's L1- and L2-empty words; the source's increments are relaxed (records/mega_moe/plan.md, Launcher use).
        l1_freed = mk.link(mk.contracts.Counter, workspace_l1_empty_count)
        l2_freed = mk.link(mk.contracts.Counter, workspace_l2_empty_count)

        routed_l2_ready = mk.link(mk.contracts.Counter, workspace_l2_full_count)
        if has_shared:
            shared_l2_ready = mk.link(mk.contracts.Counter, workspace_shared_l2_full_count)

        def l2_sf_byte_at(sf_row, k_byte):
            stride = (
                txl.Select(
                    block_phase > 2,
                    num_max_shared_sf_tokens * 4,
                    workspace_layout.num_sf_ring_tokens * 4,
                )
                if has_shared
                else workspace_layout.num_sf_ring_tokens * 4
            )
            delta = (
                txl.Select(
                    block_phase > 2,
                    symm_buffer_layout.shared_l2_sf_offset - symm_buffer_layout.l2_sf_offset,
                    0,
                )
                if has_shared
                else 0
            )
            return (
                (k_byte // 4) * stride + (block_idx * sf_block_m + sf_row) * 4 + k_byte % 4 + delta
            )

        def l2_sf_byte(row, k_byte):
            return l2_sf_byte_at(transform_sf_token_idx(row), k_byte)

        def l1_output_rows(wg, on=True):
            # A warpgroup's rows of this task's L1 output columns, and an APPEND share of the block's SF words
            # that hold the task's two SF bytes: the two tasks of a word, and both warpgroups, write disjoint
            # bytes of it, which the checker compares by the actual writes.
            out_map = (
                txl.Select(
                    block_phase > 2,
                    txl.address_of(tensor_map_shared_l1_output),
                    txl.address_of(tensor_map_l1_output),
                )
                if has_shared
                else txl.address_of(tensor_map_l1_output)
            )
            row = block_idx * kernel_config.block_m + wg * wg_block_m
            cd = W(
                tensor_map(
                    out_map,
                    (n_block_idx * l1_out_block_n, (n_block_idx + 1) * l1_out_block_n),
                    (row, row + txl.Select(on, wg_block_m, 0)),
                )
            )
            word = l2_sf_byte_at(0, n_block_idx * 2 // 4 * 4)
            sf = APPEND(l2_sf_piece(word, word + txl.Select(on, sf_block_m * 4, 0)))
            return (cd, sf)

        def l2_block_inputs(active=True):
            # The L2 block a task reads: every row of the block over all its columns, and its SF rows, as one
            # rectangle each in the TMA descriptors' coordinates (the load's boxes are parts of them).
            in_map = (
                txl.Select(
                    block_phase > 2,
                    txl.address_of(tensor_map_shared_l2_acts),
                    txl.address_of(tensor_map_l2_acts),
                )
                if has_shared
                else txl.address_of(tensor_map_l2_acts)
            )
            sf_map = (
                txl.Select(
                    block_phase > 2,
                    txl.address_of(tensor_map_shared_l2_acts_sf),
                    txl.address_of(tensor_map_l2_acts_sf),
                )
                if has_shared
                else txl.address_of(tensor_map_l2_acts_sf)
            )
            on = (
                txl.And(txl.Or(block_phase == 2, block_phase == 4), active)
                if has_shared
                else txl.And(block_phase == 2, active)
            )
            # The block from the bound task arguments, as every role computes it (activation_task_source).
            ring = pool_block_idx % num_ring_blocks
            block = (
                txl.Select(block_phase > txl.int32(2), pool_block_idx, ring) if has_shared else ring
            )
            row = block * kernel_config.block_m
            return (
                R(
                    tensor_map(
                        in_map, (0, txl.Select(on, shape_k, 0)), (row, row + kernel_config.block_m)
                    )
                ),
                R(
                    tensor_map(
                        sf_map,
                        (block * sf_block_m, block * sf_block_m + sf_block_m),
                        (0, txl.Select(on, shape_k // 128, 0)),
                    )
                ),
            )

        def l2_ring_block(ring):
            # A routed L2 ring block: its rows over all columns and its SF rows.
            cd = W(
                tensor_map(
                    txl.address_of(tensor_map_l2_acts),
                    (0, intermediate_hidden),
                    (ring * kernel_config.block_m, (ring + 1) * kernel_config.block_m),
                )
            )
            stride = workspace_layout.num_sf_ring_tokens * 4
            sf = tuple(
                W(
                    l2_sf_piece(
                        kb * stride + ring * sf_block_m * 4,
                        kb * stride + (ring + 1) * sf_block_m * 4,
                    )
                )
                for kb in range(intermediate_hidden // 128)
            )
            return (cd,) + sf

        def l2_full_target(shared=False):
            if shared:
                return shared_intermediate_hidden // kernel_config.block_n * 2
            return (pool_block_idx // num_ring_blocks + 1) * (
                intermediate_hidden // kernel_config.block_n * 2
            )

        def all_l1_output_rows(on=True):
            # Every warpgroup's output rows: the task's whole block over its columns.
            return sum((l1_output_rows(wg, on) for wg in range(num_epilogue_wgs)), ())

        def l1_publication(on=True):
            # What warp 0's elected thread holds after the full epilogue barrier of an L1 task: both
            # warpgroups' output rows, every warp's top-k weights, warp 0's ring block and route metadata.
            return (
                all_l1_output_rows(on)
                + l1_topk_weights_block(on) * kernel_config.num_epilogue_warps
                + route_metadata(on)
                + ring_inputs(on)
            )

        def publish_l2_columns(task_key, shared=False):
            with mk.task(*task_key):
                mk.give(
                    shared_l2_ready if shared else routed_l2_ready,
                    pool_block_idx,
                    at=(pool_block_idx if shared else ring_block_idx, l2_full_target(shared)),
                    owns=all_l1_output_rows() + route_metadata(),
                )

        def ring_token():
            # A token's share of its ring block: APPEND of the block's rows, SF rows and top-k weights. Each
            # token writes its own row of each, which the checker compares by the actual writes; the TMA loads
            # read the whole block, padding included, once every token's share has returned (records/mega_moe/plan.md).
            ring = pull_ring_block_idx
            return (
                APPEND(
                    l1_acts[
                        ring * kernel_config.block_m : (ring + 1) * kernel_config.block_m, 0:hidden
                    ]
                ),
                APPEND(l1_acts_sf[0 : hidden // 128, ring * sf_block_m : (ring + 1) * sf_block_m]),
                APPEND(
                    l1_topk_weights[
                        ring * kernel_config.block_m : (ring + 1) * kernel_config.block_m
                    ]
                ),
            )

        def dispatched_token():
            return ring_token() + (W(workspace_token_src_metadata[pull_pool_token_idx, 0:3]),)

        def token_inputs():
            # The host-written inputs of the token being pulled: its row, SF row and top-k weight on its rank.
            held = []
            for r in range(num_processes):
                peer = txl.decl_tensor(
                    (symm_buffer_layout.total_bytes,),
                    "uint8",
                    data=txl.reinterpret(
                        peer_ptr(
                            sym_buffer_base + txl.cast(symm_rank_offsets[r], "uint64"),
                            txl.uint64(0),
                        ),
                        ty=PtrType(PrimType("uint8")),
                    ),
                    scope="global",
                )
                on = current_rank_in_expert_idx == r
                row = symm_buffer_layout.input_token_offset + pull_src_token_idx * hidden
                sf = symm_buffer_layout.input_sf_offset + pull_src_token_idx * (hidden // 128) * 4
                weight = symm_buffer_layout.input_topk_weights_offset + pull_src_token_topk_idx * 4
                held += [
                    R(peer[row : row + txl.Select(on, hidden, 0)]),
                    R(peer[sf : sf + txl.Select(on, hidden // 128 * 4, 0)]),
                    R(peer[weight : weight + txl.Select(on, 4, 0)]),
                ]
            return tuple(held)

        def l1_block_inputs(active=True):
            # The routed L1 ring block a task reads: every token row and SF row of the block, padding
            # included, as the TMA boxes cover them (records/mega_moe/plan.md, Launcher use).
            ring = pool_block_idx % num_ring_blocks
            on = txl.And(block_phase == 1, active)
            return (
                R(
                    l1_acts[
                        ring * kernel_config.block_m : ring * kernel_config.block_m
                        + txl.Select(on, kernel_config.block_m, 0),
                        0:hidden,
                    ]
                ),
                R(
                    l1_acts_sf[
                        0 : hidden // 128,
                        ring * sf_block_m : ring * sf_block_m + txl.Select(on, sf_block_m, 0),
                    ]
                ),
            )

        def ring_inputs(active=True):
            return l1_block_inputs(active) + l2_block_inputs(active)

        def l1_topk_weights_block(active=True):
            # The block's top-k weights; the epilogue's weight loads cover the padding rows too.
            begin = (pool_block_idx % num_ring_blocks) * kernel_config.block_m
            count = txl.Select(txl.And(block_phase == 1, active), kernel_config.block_m, 0)
            return (R(l1_topk_weights[begin : begin + count]),)

        def l1_topk_task(active=True):
            return l1_topk_weights_block(active) + route_metadata(active)

        def route_metadata(active=True):
            begin = pool_block_idx * kernel_config.block_m
            count = txl.Select(
                txl.And(txl.Or(block_phase == 1, block_phase == 2), active), valid_m, 0
            )
            return (R(workspace_token_src_metadata[begin : begin + count, 0:3]),)

        def dispatch_warp_holdings(warp):
            held = [dispatch_staging(warp)]
            if num_processes > 1:
                held.append(R(smem_symm_rank_bases[:]))
            return tuple(held)

        def dispatch_chunk(chunk, warp):
            # What a chunk's store item uses: the warp's staging, the chunk's source and its destination.
            return (dispatch_staging(warp), dispatch_source(chunk), dispatch_destination(chunk))

        def dispatch_staging(warp):
            return W(smem_send_buffers[warp, 0 : kernel_config.num_bytes_per_pull])

        def dispatch_source(chunk):
            # The release computes this exact peer pointer for its 1D TMA.
            # A metadata-only alias preserves the source address arithmetic.
            source = txl.decl_tensor(
                (kernel_config.num_bytes_per_pull,),
                "int8",
                data=txl.reinterpret(
                    peer_ptr(
                        symm_rank_base,
                        txl.uint64(
                            symm_buffer_layout.input_token_offset
                            + pull_src_token_idx * hidden
                            + chunk * kernel_config.num_bytes_per_pull
                        ),
                    ),
                    ty=PtrType(PrimType("int8")),
                ),
                scope="global",
            )
            return R(source[:])

        def dispatch_destination(chunk):
            return APPEND(
                l1_acts[
                    pull_ring_token_idx,
                    chunk * kernel_config.num_bytes_per_pull : (chunk + 1)
                    * kernel_config.num_bytes_per_pull,
                ]
            )

        # The MMA's tcgen05.commit is the CTA pair's (cta_group::2), as the source's.
        operand_free = mk.link(
            mk.contracts.Mbarrier,
            empty_barriers,
            cta_group=kernel_config.num_ctas_per_cluster,
            cta_mask=tcgen05_cta_mask,
        )
        operand_ready = mk.link(mk.contracts.Mbarrier, full_barriers, remote=0)
        combine_loaded = mk.link(mk.contracts.Mbarrier, combine_barriers)
        # A combine warp's read load stage goes back to its loading Tile at the warp's __syncwarp.
        combine_stage_free = mk.link(mk.contracts.WarpSync)
        combine_stored = mk.link(mk.contracts.BulkGroup)
        # The task-slot ring (records/mega_moe/plan.md, "Task-slot ring"): scheduler lane r publishes CTA r's slot.
        task_published = mk.link(
            mk.contracts.Mbarrier, task_info_full_barriers, remote=txl.lane_id()
        )
        task_free = mk.link(mk.contracts.Mbarrier, task_info_empty_barriers, remote=0)
        # Both CTAs' epilogues return TMEM to the leader's MMA, between tcgen05 fences (records/mega_moe/plan.md).
        accumulator_free = mk.link(mk.contracts.Mbarrier, tmem_empty_barriers, remote=0)
        accumulator_ready = mk.link(
            mk.contracts.Mbarrier,
            tmem_full_barriers,
            cta_group=kernel_config.num_ctas_per_cluster,
            cta_mask=tcgen05_cta_mask,
        )

        def accumulator(stage):
            return W((tmem_ptr_in_smem, 0, 128, stage * umma_n, (stage + 1) * umma_n), ctas=(0, 2))

        def task_share(stage, on=True, cta=None):
            """This CTA's task slot (CTA ``cta``'s), as one reader's share."""
            if cta is None:
                return (R(smem_task_infos[stage, 0 : txl.Select(on, 8, 0)]),)
            return (R(smem_task_infos[stage, 0 : txl.Select(on, 8, 0)], ctas=(cta, cta + 1)),)

        def task_slots(stage):
            """Both CTAs' task slots, as the scheduler writes them."""
            return (W(smem_task_infos[stage, 0:8], ctas=(0, 2)),)

        def accumulator_warp(stage, wg, warp_in_wg, first=0, count=None):
            # The union of the warp's lanes' 16x256b.x1 fragments: its 32 TMEM rows and the
            # atoms' columns. One warp owns it; its lanes read disjoint parts (records/mega_moe/plan.md).
            if count is None:
                count = wg_block_m // atom_m
            return (
                W(
                    (
                        tmem_ptr_in_smem,
                        warp_in_wg * 32,
                        warp_in_wg * 32 + 32,
                        stage * umma_n + wg * wg_block_m + first * atom_m,
                        stage * umma_n + wg * wg_block_m + (first + count) * atom_m,
                    )
                ),
            )

        def scale_columns():
            return W(
                (
                    tmem_ptr_in_smem,
                    0,
                    128,
                    num_accum_tmem_cols,
                    num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols,
                ),
                ctas=(0, 2),
            )

        def activation_stage(stage, group=False):
            return (
                W(
                    smem_a[stage, 0 : kernel_config.load_block_m, 0 : kernel_config.block_k],
                    ctas=(0, 2) if group else None,
                ),
                W(
                    smem_sfa_i32[stage, 0:sf_block_m, 0:sf_smem_outer_dim],
                    ctas=(0, 2) if group else None,
                ),
            )

        def weight_stage(stage, group=False):
            # The whole stage, one contiguous piece. CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B writes eight
            # payload bytes per sixteen-byte unit and shared-expert FP8 all sixteen; the padding is accessed
            # by no one, so holding it costs no check, while one piece per unit and row would be ~1k pieces
            # per handoff (records/mega_moe/plan.md).
            return (
                W(
                    smem_b[stage, 0 : kernel_config.load_block_n, 0 : kernel_config.block_k],
                    ctas=(0, 2) if group else None,
                ),
                W(
                    smem_sfb_i32[stage, 0 : kernel_config.block_n, 0:sf_smem_outer_dim],
                    ctas=(0, 2) if group else None,
                ),
            )

        def selected_map(l1, l2, shared1, shared2):
            routed = txl.Select(block_phase == 1, txl.address_of(l1), txl.address_of(l2))
            if has_shared:
                shared = txl.Select(
                    block_phase == 3, txl.address_of(shared1), txl.address_of(shared2)
                )
                return txl.Select(block_phase > 2, shared, routed)
            return routed

        # The descriptor boxes a task's load item of cluster CTA `rank` reads over all its k blocks, from the
        # bound task arguments: the leader MMA names both CTAs' boxes when it has observed their copies (records/mega_moe/plan.md).
        assert kernel_config.num_ctas_per_cluster == 2

        def activation_task_source(rank, on=True):
            ring = pool_block_idx % num_ring_blocks
            block = (
                txl.Select(block_phase > txl.int32(2), pool_block_idx, ring) if has_shared else ring
            )
            m = block * kernel_config.block_m + (get_valid_m_true_half if rank else 0)
            sfa_m = block * sf_block_m
            return (
                R(
                    tensor_map(
                        selected_map(
                            tensor_map_l1_acts,
                            tensor_map_l2_acts,
                            tensor_map_shared_l1_acts,
                            tensor_map_shared_l2_acts,
                        ),
                        (0, txl.Select(on, num_k_blocks * kernel_config.block_k, 0)),
                        (m, m + kernel_config.load_block_m),
                    )
                ),
                R(
                    tensor_map(
                        selected_map(
                            tensor_map_l1_acts_sf,
                            tensor_map_l2_acts_sf,
                            tensor_map_shared_l1_acts_sf,
                            tensor_map_shared_l2_acts_sf,
                        ),
                        (sfa_m, sfa_m + sf_block_m),
                        (0, txl.Select(on, num_k_blocks * sf_smem_outer_dim, 0)),
                    )
                ),
            )

        def weight_maps():
            # The weights are host-written and never written by the launch: a load warp takes read shares of
            # the whole maps once per task and keeps them, as no writer reclaims them (records/mega_moe/plan.md).
            maps = (
                tensor_map_l1_weights,
                tensor_map_l1_weights_sf,
                tensor_map_l2_weights,
                tensor_map_l2_weights_sf,
            )
            if has_shared:
                maps += (
                    tensor_map_shared_l1_weights,
                    tensor_map_shared_l1_weights_sf,
                    tensor_map_shared_l2_weights,
                    tensor_map_shared_l2_weights_sf,
                )
            return tuple(R(m) for m in maps)

        if num_processes > 1:
            smem_symm_rank_bases = smem.alloc((num_processes,), "uint64", align=8)
        else:
            # The single-rank specialization never reads this view. Keep the
            # original zero-byte ABI instead of reserving an unreachable slot.
            smem_symm_rank_bases_data = txl.reinterpret(
                tmem_ptr_in_smem.ptr_to([0]), ty=PtrType(PrimType("uint64"))
            )
            smem_symm_rank_bases = txl.decl_tensor(
                (1,),
                "uint64",
                data=smem_symm_rank_bases_data,
                scope="shared.dyn",
                elem_offset=0,
                align=8,
            )
        if smem.bytes > sm100_smem_capacity:
            raise ValueError(
                f"MegaMoE K SMEM layout uses {smem.bytes} bytes, capacity is {sm100_smem_capacity}"
            )
        smem.commit()

        # `data` already carries the pool allocation offset, so these alias smem_cd_raw itself.
        smem_cd_l1 = txl.decl_tensor(
            (num_tma_store_stages, num_epilogue_wgs, kernel_config.store_block_m, l1_out_block_n),
            "int8",
            data=smem_cd_raw.data,
            scope="shared.dyn",
            align=16,
        )
        smem_cd_l2 = txl.decl_tensor(
            (num_epilogue_wgs, kernel_config.store_block_m * kernel_config.block_n),
            "uint16",
            data=smem_cd_raw.data,
            scope="shared.dyn",
            align=16,
        )
        combine_chunks = txl.decl_tensor(
            (num_chunk_slots, kernel_config.num_epilogue_warps, num_chunk_uint4, 4),
            "uint32",
            data=smem_expert_count.data,
            scope="shared.dyn",
            elem_offset=0,
            align=16,
        )
        # The pool's bytes, for the alignment padding after the expert counts that only combine uses.
        smem_bytes = txl.decl_tensor(
            (smem_expert_count_size,), "uint8", data=smem_expert_count.data, scope="shared.dyn", elem_offset=0
        )
        # TMEM is addressed by the fixed column map.  The allocator below
        # asserts base zero; scale factors occupy the columns after D.
        tmem_col = 0
        sfa_tmem_col = num_accum_tmem_cols
        sfb_tmem_col = num_accum_tmem_cols + num_sfa_tmem_cols

        roles = txl.specialize(chain_dispatch=True)
        dispatch_role = roles.role(
            "dispatch", warps=range(kernel_config.num_dispatch_warps), regs=num_dispatch_registers
        )
        load_a_role = roles.role(
            "load_a", warps=[kernel_config.load_a_warp_idx], regs=num_non_epilogue_registers
        )
        load_b_role = roles.role(
            "load_b", warps=[kernel_config.load_b_warp_idx], regs=num_non_epilogue_registers
        )
        mma_role = roles.role(
            "mma", warps=[kernel_config.mma_issue_warp_idx], regs=num_non_epilogue_registers
        )
        reserved_role = roles.role(
            "reserved",
            warps=[kernel_config.reserved_non_epilogue_warp_idx],
            regs=num_non_epilogue_registers,
        )
        epilogue_role = roles.role(
            "epilogue",
            warps=range(kernel_config.epilogue_warp_start_idx, kernel_config.num_total_warps),
            regs=num_epilogue_registers,
        )

        # `symm_buffer` is a kernel parameter, so its base address is a pure
        # reinterpret of an argument rather than a cvta of an allocation, and
        # `txl.warp_id()` is the cached warp-uniform scope id, so splitting and
        # recombining it folds straight back to that id.  Re-emitting either
        # per use costs nothing.
        sym_buffer_base = ptr_to_u64(symm_buffer.ptr_to([0]))
        cta_idx_in_cluster = txl.cuda.cluster_cta_id("x")
        sm_idx = txl.cta_id()
        wg_id = txl.warp_id() // 4
        warp_id = txl.warp_id() % 4
        lane_idx = txl.lane_id()
        flat_warp_idx = wg_id * 4 + warp_id
        prefetch_all_tensormaps(flat_warp_idx)

        desc_a = txl.local_scalar("uint64")
        desc_b = txl.local_scalar("uint64")
        desc_sf = txl.local_scalar("uint64")
        desc_i = txl.local_scalar("uint32")
        desc_i_shared = txl.local_scalar("uint32")
        desc_i_active = txl.local_scalar("uint32")
        runtime_desc_i = txl.local_scalar("uint32")
        a_desc_lo = txl.local_scalar("uint32")
        b_desc_lo = txl.local_scalar("uint32")
        a_desc_base_lo = txl.local_scalar("uint32")
        b_desc_base_lo = txl.local_scalar("uint32")
        dispatch_token_iter = txl.local_scalar("int32")
        dispatch_token_topk_idx = txl.local_scalar("int32")
        dispatch_expert_idx = txl.local_scalar("int32")
        dispatch_dst_rank_idx = txl.local_scalar("int32")
        dispatch_dst_local_expert_idx = txl.local_scalar("int32")
        dispatch_dst_slot_idx = txl.local_scalar("int32")
        pull_local_expert_idx = txl.local_scalar("int32")
        pull_num_tokens = txl.local_scalar("int32")
        pull_pool_block_offset = txl.local_scalar("int32")
        pull_src_token_topk_idx = txl.local_scalar("int32")
        pull_src_token_idx = txl.local_scalar("int32")
        pull_src_topk_idx = txl.local_scalar("int32")
        pull_pool_token_idx = txl.local_scalar("int32")
        pull_pool_block_idx = txl.local_scalar("int32")
        pull_ring_block_idx = txl.local_scalar("int32")
        pull_ring_token_idx = txl.local_scalar("int32")
        token_idx_in_block = txl.local_scalar("int32")
        l1_empty_count_target = txl.local_scalar("int32")
        epilogue_value = txl.local_scalar("float32")
        combine_accum = txl.local_scalar("float32")
        gate_accum = txl.local_scalar("float32")
        up_accum = txl.local_scalar("float32")
        current_ring_count = txl.local_scalar("uint32")
        barrier_status_printf = txl.local_scalar("int32")
        atom_prev_unused = txl.local_scalar("uint32")
        expected_ring_count = txl.local_scalar("int32")
        scheduler_num_m_blocks = txl.local_scalar("int32")
        scheduler_cached_status = txl.local_scalar("uint64")
        ordinary_global_u64 = txl.local_scalar("uint64")
        ordinary_global_u32 = txl.local_scalar("uint32")
        ordinary_global_s64 = txl.local_scalar("int64")
        symm_rank_base = txl.local_scalar("uint64")
        nvl_counter_value = txl.local_scalar("uint32")
        smem_expert_count_value = txl.local_scalar("uint32")
        tmem_allocated = txl.local_scalar("uint32")
        dst_rank_idx_u32 = txl.local_scalar("uint32")
        dst_token_idx_u32 = txl.local_scalar("uint32")
        dst_topk_idx_u32 = txl.local_scalar("uint32")
        sched_num_total_m_blocks = txl.local_scalar("int32")
        sched_num_l1_waves = txl.local_scalar("uint32")
        sched_task_idx = txl.local_scalar("uint32")
        sched_task_valid = txl.local_scalar("int32")
        sched_block_offset = txl.local_scalar("uint32")
        sched_expert_num_m_blocks = txl.local_scalar("uint32")
        sched_inclusive_sum = txl.local_scalar("uint32")
        sched_lane_pool_block_offset = txl.local_scalar("uint32")
        sched_owner_mask = txl.local_scalar("uint32")
        sched_owner_m_block_idx = txl.local_scalar("uint32")
        sched_owner_valid_m = txl.local_scalar("uint32")
        sched_required_l1_tasks = txl.local_scalar("uint32")
        sched_shared_num_tasks = txl.local_scalar("uint32")
        sched_shared_m_block_idx = txl.local_scalar("uint32")
        sched_shared_valid_m = txl.local_scalar("uint32")
        sched_shared_running = txl.local_scalar("int32")
        current_expert_idx = txl.local_scalar("int32")
        old_expert_idx = txl.local_scalar("int32")
        expert_start_idx = txl.local_scalar("int32")
        expert_end_idx = txl.local_scalar("int32")
        token_idx_in_rank = txl.local_scalar("int32")
        token_idx_in_expert = txl.local_scalar("int32")
        current_rank_in_expert_idx = txl.local_scalar("int32")
        rank_count_mask = txl.local_scalar("uint32")
        num_active_ranks = txl.local_scalar("int32")
        active_lane_count = txl.local_scalar("int32")
        num_actives_in_lane = txl.local_scalar("int32")
        min_in_lane = txl.local_scalar("uint32")
        min_active_count = txl.local_scalar("int32")
        round_token_count = txl.local_scalar("int32")
        slot_idx_in_round = txl.local_scalar("int32")
        round_offset = txl.local_scalar("int32")
        barrier_status = txl.local_scalar("int32")
        barrier_signal_phase = txl.local_scalar("int32")
        barrier_signal_sign = txl.local_scalar("int32")
        barrier_target = txl.local_scalar("int32")
        epilogue_thread_idx = txl.local_scalar("int32")
        sf_row_idx = txl.local_scalar("int32")
        epilogue_wg_idx = txl.local_scalar("int32")
        grid_sync_new_value = txl.local_scalar("uint32")
        nvl_barrier_start_clock = txl.local_scalar("uint64")
        k_idx_packed = txl.local_scalar("int32")
        m_idx = txl.local_scalar("int32")
        n_idx = txl.local_scalar("int32")
        pool_block_idx = txl.local_scalar("int32")
        ring_block_idx = txl.local_scalar("int32")
        block_idx = txl.local_scalar("int32")
        ring_m_idx = txl.local_scalar("int32")
        pool_m_idx = txl.local_scalar("int32")
        valid_m = txl.local_scalar("int32")
        sfa_m_idx = txl.local_scalar("int32")
        stored_num_tokens_per_expert = txl.alloc_local((num_experts_per_lane,), "uint32")
        selected_num_tokens = txl.alloc_local((1,), "int32")
        pool_block_offset_sum = txl.alloc_local((1,), "int32")
        task_info_regs = txl.alloc_local((8,), "uint32")
        sched_inclusive_vals = txl.local_scalar("uint32")
        stored_rank_counts = txl.alloc_local((num_ranks_per_lane,), "uint32")
        remaining_rank_counts = txl.alloc_local((num_ranks_per_lane,), "uint32")
        combine_stored_topk_slot_idx = txl.local_scalar("int32")
        combine_total_mask = txl.local_scalar("uint32")
        combine_slot_mask = txl.local_scalar("uint32")
        combine_slot_idx = txl.local_scalar("int32")
        # A consumer role's task count and the slot stage of its current task; the scheduler's publications.
        consumer_task_seq = txl.local_scalar("int32")
        task_slot_stage = txl.local_scalar("int32")
        sched_publish_seq = txl.local_scalar("int32")
        sched_slot_held = txl.local_scalar("int32")
        combine_token_idx = txl.local_scalar("int32")
        combine_chunk_offset_elems = txl.local_scalar("int32")
        combine_do_reduce = txl.local_scalar("int32")
        combine_next_do_reduce = txl.local_scalar("int32")
        has_accum_task = txl.local_scalar("int32")
        accum_stage_idx = txl.local_scalar("int32")
        accum_phase = txl.local_scalar("int32")
        block_phase = txl.local_scalar("int32")
        local_expert_idx = txl.local_scalar("int32")
        num_k_blocks = txl.local_scalar("int32")
        m_block_idx = txl.local_scalar("int32")
        n_block_idx = txl.local_scalar("int32")
        n_cluster_idx = txl.local_scalar("int32")
        get_valid_m_true = txl.local_scalar("int32")
        get_valid_m_true_half = txl.local_scalar("int32")
        get_valid_m_true_eighth = txl.local_scalar("int32")
        shape_k = txl.local_scalar("int32")
        shape_n = txl.local_scalar("int32")
        shape_sfa_k = txl.local_scalar("int32")
        shape_sfb_k = txl.local_scalar("int32")
        pull_state = txl.PipelineState(1)
        sched_state = txl.PipelineState(num_schedule_stages)
        pipeline_state = txl.PipelineState(num_stages)
        accum_state = txl.PipelineState(num_epilogue_stages)
        combine_state = txl.PipelineState(2)

        # Each call site is one round of its word, numbered in program order at trace time: the giving
        # thread runs the sites in that order, and a branch not taken leaves an unused number.
        grid_rounds = {}

        def workspace_grid_sync(
            counter_idx,
            sync_num_threads,
            sync_barrier_idx,
            sync_thread_idx,
            give=(),
            take=(),
            tile=None,
            join=None,
            lead=None,
        ):
            """One round of the grid barrier. A round that publishes runs in `tile`, the occurrence that holds
            `give`: the barrier joins its participants' accesses before thread 0 releases them (records/mega_moe/plan.md).
            Thread 0's take, and what follows it, run in the round's acquire Tile: the give and its take are
            in different occurrences. With `join` = (give, take), thread 0 hands what it took to every
            participant through the closing barrier: give(taken) in the acquire Tile, then each participant's
            take() executes the barrier."""
            round_ = grid_rounds.get(counter_idx, 0)
            grid_rounds[counter_idx] = round_ + 1
            acquire = (tile[0] + "_acquire", tile[1]) if tile is not None else ("grid_sync_acquire", (counter_idx, round_))
            if tile is None:
                txl.ptx.barrier.sync(txl.uint32(sync_barrier_idx), txl.uint32(sync_num_threads))
            else:
                # The join is the Tile's: it orders every participant's accesses before thread 0's give. With
                # `lead`, the barrier is a rendezvous take that brings thread 0 what the participants gave.
                with mk.task(*tile):
                    if lead is None:
                        txl.ptx.barrier.sync(txl.uint32(sync_barrier_idx), txl.uint32(sync_num_threads))
                    else:
                        lead()
            with txl.if_(sync_thread_idx == 0), txl.then_():
                with mk.task(*(tile or ("grid_sync", (counter_idx, round_)))):
                    # The contract keeps what the add read for the round's take (spec decisions #90).
                    mk.give(
                        grid_sync,
                        round_,
                        at=(counter_idx, kernel_config.num_sms),
                        flip=sm_idx == 0,
                        owns=give,
                    )
                with mk.task(*acquire):
                    # `take` may name pieces collected here, in the acquire Tile.
                    taken = take() if callable(take) else take
                    mk.take(
                        grid_sync,
                        round_,
                        at=(counter_idx, kernel_config.num_sms),
                        owns=taken,
                    )
                    if join is not None:
                        join[0](taken)
                    elif taken and tile is None:
                        mk.give(launcher, 7001, owns=taken)
                    # A round with a continuation (the cleanup's resets) keeps what it took in its acquire Tile: the
                    # resets are the launch's last accesses to those words.
            if join is not None:
                join[1]()
            elif tile is not None:
                # The acquire Tile continues past its closing barrier (the cleanup's resets).
                with mk.task(*acquire):
                    txl.ptx.barrier.sync(txl.uint32(sync_barrier_idx), txl.uint32(sync_num_threads))
            else:
                txl.ptx.barrier.sync(txl.uint32(sync_barrier_idx), txl.uint32(sync_num_threads))

        def nvlink_barrier(
            counter_idx,
            barrier_tag,
            sync_num_threads,
            sync_barrier_idx,
            sync_thread_idx,
            sync_prologue,
            sync_epilogue,
            give=(),
            take=(),
            tile=None,
            join=None,
        ):
            with txl.if_(num_processes == 1):
                with txl.then_():
                    workspace_grid_sync(
                        counter_idx,
                        sync_num_threads,
                        sync_barrier_idx,
                        sync_thread_idx,
                        give,
                        take,
                        tile,
                        join,
                    )
                with txl.else_():
                    with txl.if_(sync_prologue != 0), txl.then_():
                        workspace_grid_sync(
                            counter_idx, sync_num_threads, sync_barrier_idx, sync_thread_idx
                        )
                    with txl.if_(sm_idx == 0), txl.then_():
                        load_global_u32(
                            nvl_counter_value, workspace_nvl_barrier_counter.ptr_to([0])
                        )
                        txl.assign(
                            barrier_status,
                            txl.cast(txl.bitwise_and(nvl_counter_value, txl.uint32(3)), "int32"),
                        )
                        txl.assign(
                            barrier_signal_phase, txl.bitwise_and(barrier_status, txl.int32(1))
                        )
                        txl.assign(
                            barrier_signal_sign, txl.shift_right(barrier_status, txl.int32(1))
                        )
                        with txl.if_(sync_thread_idx < txl.int32(num_processes)), txl.then_():
                            txl.assign(barrier_target, txl.int32(1))
                            with txl.if_(barrier_signal_sign != 0), txl.then_():
                                txl.assign(barrier_target, txl.int32(-1))
                            txl.assign(
                                symm_rank_base,
                                sym_buffer_base + txl.cast(symm_rank_offsets[0], "uint64"),
                            )
                            load_symm_rank_base(
                                symm_rank_base, smem_symm_rank_bases, sync_thread_idx
                            )
                            peer_red_add_rel_sys_s32(
                                symm_rank_base,
                                txl.uint64(workspace_layout.barrier_offset + 20)
                                + txl.cast(barrier_signal_phase * 4, "uint64"),
                                barrier_target,
                            )
                        txl.ptx.bar.sync(txl.uint32(sync_barrier_idx), txl.uint32(sync_num_threads))
                        with txl.if_(sync_thread_idx == 0), txl.then_():
                            red_add_gpu_u32(
                                workspace_nvl_barrier_counter.ptr_to([0]), txl.uint32(1)
                            )
                            txl.assign(barrier_target, txl.int32(num_processes))
                            with txl.if_(barrier_signal_sign != 0), txl.then_():
                                txl.assign(barrier_target, txl.int32(0))
                            load_acq_sys_s32(
                                barrier_status,
                                workspace_nvl_barrier_signal.ptr_to([barrier_signal_phase]),
                            )
                            txl.assign(nvl_barrier_start_clock, cuda_clock64())
                            with txl.while_(barrier_status != barrier_target):
                                with (
                                    txl.if_(
                                        cuda_clock64() - nvl_barrier_start_clock
                                        >= txl.uint64(num_nvlink_barrier_timeout_cycles)
                                    ),
                                    txl.then_(),
                                ):
                                    with (
                                        txl.if_(kernel_emit_nvl_barrier_timeout_printf),
                                        txl.then_(),
                                    ):
                                        load_acq_sys_s32(
                                            barrier_status_printf,
                                            workspace_nvl_barrier_signal.ptr_to(
                                                [barrier_signal_phase]
                                            ),
                                        )
                                        load_global_u32(
                                            nvl_counter_value,
                                            workspace_nvl_barrier_counter.ptr_to([0]),
                                        )
                                        txl.cuda.printf(
                                            f"DeepGEMM NVLink barrier timeout "
                                            f"({nvlink_barrier_timeout_seconds}s): "
                                            "rank=%d, counter=%d, signal=%d, target=%d, "
                                            "phase=%d, sign=%d, tag=%d\n",
                                            rank_idx,
                                            txl.cast(nvl_counter_value, "int32"),
                                            barrier_status_printf,
                                            barrier_target,
                                            barrier_signal_phase,
                                            barrier_signal_sign,
                                            barrier_tag,
                                        )
                                    txl.cuda.trap_when_assert_failed(False)
                                load_acq_sys_s32(
                                    barrier_status,
                                    workspace_nvl_barrier_signal.ptr_to([barrier_signal_phase]),
                                )
                    with txl.if_(sync_epilogue != 0), txl.then_():
                        workspace_grid_sync(
                            counter_idx,
                            sync_num_threads,
                            sync_barrier_idx,
                            sync_thread_idx,
                            give,
                            take,
                            tile,
                            join,
                        )

        def dispatch_nvlink_barrier_before_pull(thread_idx_in_scope):
            nvlink_barrier(
                dispatch_grid_sync_index,
                before_dispatch_pull_barrier_tag,
                kernel_config.num_dispatch_threads,
                dispatch_sync_barrier_idx,
                thread_idx_in_scope,
                0,
                1,
            )

        def dispatch_nvlink_barrier_after_workspace_clean(thread_idx_in_scope):
            nvlink_barrier(
                dispatch_grid_sync_index,
                after_workspace_clean_barrier_tag,
                kernel_config.num_dispatch_threads,
                dispatch_sync_barrier_idx,
                thread_idx_in_scope,
                1,
                0,
            )

        def combine_reads(warps=None):
            """What this CTA's combine reads: each epilogue warp's tokens, the hidden row of every slot its
            routing selects (combine_token_chunk). Markers only; the routing is read as launch metadata."""
            reads = mk.permission.collection()
            stride = kernel_config.num_sms * kernel_config.num_epilogue_warps
            for w in range(kernel_config.num_epilogue_warps) if warps is None else warps:
                with txl.serial(0, (num_tokens + stride - 1) // stride) as k:
                    token = sm_idx * kernel_config.num_epilogue_warps + w + k * stride
                    row = txl.min(token, workspace_layout.num_max_tokens_per_rank - 1)
                    for slot in range(num_combine_slots):
                        selected = (
                            (input_topk_idx[row, slot] >= txl.int64(0))
                            if slot < num_topk
                            else txl.bool(True)
                        )
                        mk.permission.collect(
                            reads,
                            R(
                                combine_tokens[
                                    slot,
                                    row : row
                                    + txl.Select(txl.And(token < num_tokens, selected), 1, 0),
                                    0:hidden,
                                ]
                            ),
                        )
            return reads

        def combine_slots(w):
            """Epilogue warp w's combine staging: two load stages and the store slot (over the operand stages)."""
            return (W(combine_chunks[0:3, w : w + 1, 0:num_chunk_uint4, 0:4]),)

        def epilogue_nvlink_barrier_before_combine_reduce(thread_idx_in_scope, epilogue_warp_idx):
            joined_at = (epilogue_full_sync_barrier_idx,)

            def join_give(taken):
                # Thread 0 hands what the round acquired for combine to every epilogue warp through the barrier
                # that closes the round (records/mega_moe/plan.md, Launcher use).
                mk.give(epilogue_joined, 0, at=joined_at, owns=(taken,))

            def join_take():
                # Each warp takes its routes' reads and returns them to the Launcher; its combine items retake
                # them (same threads).
                with mk.task("combine_warp", (sm_idx, epilogue_warp_idx)):
                    share = combine_reads((epilogue_warp_idx,))
                    mk.take(epilogue_joined, 0, at=joined_at, owns=(share,))
                    mk.give(launcher, 9001, owns=(share,))

            nvlink_barrier(
                epilogue_grid_sync_index,
                before_combine_reduce_barrier_tag,
                kernel_config.num_epilogue_threads,
                epilogue_full_sync_barrier_idx,
                thread_idx_in_scope,
                1,
                1,
                give=combine_share(),
                take=combine_reads,
                # The scatter occurrence holds the combine share; the round publishes from it.
                tile=("epilogue_scatter_bf16", sm_idx),
                join=(join_give, join_take),
            )

        def scheduler_fetch_expert_recv_count():
            with txl.serial(0, num_experts_per_lane) as expert_lane_idx:
                txl.assign(dispatch_expert_idx, expert_lane_idx * 32 + lane_idx)
                txl.assign(scheduler_cached_status, txl.uint64(0))
                with txl.if_(dispatch_expert_idx < num_experts_per_rank), txl.then_():
                    txl.cuda.wait_until(
                        scheduler_cached_status,
                        workspace_expert_recv_count_sum.ptr_to([dispatch_expert_idx]),
                        txl.cast(txl.shift_right(scheduler_cached_status, 32), "int32")
                        == kernel_config.num_sms * num_processes,
                        scope="sys",
                        ptx_type="u64",
                    )
                txl.ptx.mov.b32(
                    stored_num_tokens_per_expert[expert_lane_idx],
                    txl.cast(
                        txl.bitwise_and(scheduler_cached_status, txl.uint64(0xFFFFFFFF)), "uint32"
                    ),
                )
            txl.cuda.warp_sync()
            # `num_total_m_blocks = get_num_total_pool_blocks()` plus the L1 warmup
            # wave seed (scheduler/mega_moe.cuh `fetch_expert_recv_count`).
            scheduler_get_pool_block_offset(
                txl.int32(num_experts_per_rank),
                lane_idx,
                stored_num_tokens_per_expert,
                pool_block_offset_sum,
            )
            txl.assign(sched_num_total_m_blocks, pool_block_offset_sum[0])
            sched_num_total_m_blocks_u32 = txl.cast(sched_num_total_m_blocks, "uint32")
            sched_num_total_l1_tasks = sched_num_total_m_blocks_u32 * txl.uint32(num_l1_clusters)
            sched_num_total_l1_waves = (
                sched_num_total_l1_tasks + txl.uint32(num_sched_clusters - 1)
            ) // txl.uint32(num_sched_clusters)
            sched_warmup_interleave = (
                txl.uint32(num_l1_clusters)
                + (sched_num_total_m_blocks_u32 - txl.uint32(1))
                * txl.uint32(sched_interleave_cluster_diff)
                + txl.uint32(num_sched_clusters - 1)
            ) // txl.uint32(num_sched_clusters) + txl.uint32(1)
            sched_min_l1_warmup_waves = txl.max(
                txl.uint32(sched_l1_warmup_first_l2_wave), sched_warmup_interleave
            )
            txl.assign(
                sched_num_l1_waves, txl.min(sched_min_l1_warmup_waves, sched_num_total_l1_waves)
            )

        def sched_advance_pipeline():
            sched_state.advance()

        def consumer_get_next_task(tile_name, item):
            # `get_next_task`: wait for the published TaskInfo, copy it into
            # registers (2x LDS.128 of the alignas(16) 32-byte struct), advance.
            # The role's task Tile holds its share of the slot (records/mega_moe/plan.md).
            txl.assign(task_slot_stage, sched_state.stage)
            with mk.task(tile_name, item):
                mk.take(
                    task_published,
                    sched_state.stage,
                    at=(sched_state.stage, sched_state.phase),
                    owns=task_share(sched_state.stage),
                )
                lds128(smem_task_infos.ptr_to([sched_state.stage, 0]), task_info_regs, 0)
                lds128(smem_task_infos.ptr_to([sched_state.stage, 4]), task_info_regs, 4)
            sched_advance_pipeline()

        def consumer_bind_task_args():
            txl.assign(block_phase, txl.cast(task_info_regs[0], "int32"))
            txl.assign(local_expert_idx, txl.cast(task_info_regs[1], "int32"))
            txl.assign(m_block_idx, txl.cast(task_info_regs[2], "int32"))
            txl.assign(n_cluster_idx, txl.cast(task_info_regs[3], "int32"))
            txl.assign(pool_block_idx, txl.cast(task_info_regs[4], "int32"))
            txl.assign(valid_m, txl.cast(task_info_regs[5], "int32"))
            txl.assign(shape_n, txl.cast(task_info_regs[6], "int32"))
            txl.assign(shape_k, txl.cast(task_info_regs[7], "int32"))

        def scheduler_release_task_info(item):
            # `release_task_info`: all epilogue threads (both CTAs) arrive at the
            # leader CTA's empty barrier of the just-consumed stage, returning the slot.
            with mk.task("epilogue_accumulator", item):
                mk.give(
                    task_free,
                    task_slot_stage,
                    at=(task_slot_stage,),
                    owns=task_share(task_slot_stage),
                )

        def sched_wait_free():
            # The scheduler takes a stage's slots once per publication; a repeated wait on a stage it
            # still holds (after a claim found no task) stays Scheduler code (records/mega_moe/plan.md).
            with txl.if_(sched_slot_held == txl.int32(0)):
                with txl.then_():
                    with mk.task("schedule_task", sched_publish_seq):
                        mk.take(
                            task_free,
                            sched_state.stage,
                            at=(sched_state.stage, sched_state.phase ^ txl.int32(1)),
                            owns=task_slots(sched_state.stage),
                        )
                    txl.assign(sched_slot_held, txl.int32(1))
                with txl.else_():
                    mbarrier_wait_phase(
                        task_info_empty_barriers.ptr_to([sched_state.stage]),
                        sched_state.phase ^ txl.int32(1),
                    )

        def producer_create_task(task_block_phase, task_num_clusters, task_shape_n, task_shape_k):
            # `create_task`: resolve the owning expert / m-block / valid_m of the
            # pool block via a per-lane token-count scan + warp ballot.
            txl.ptx.mov.b32(task_info_regs[0], txl.uint32(task_block_phase))
            txl.ptx.mov.b32(task_info_regs[1], txl.uint32(0))
            txl.ptx.mov.b32(task_info_regs[2], txl.uint32(0))
            txl.ptx.mov.b32(task_info_regs[3], sched_task_idx % txl.uint32(task_num_clusters))
            txl.ptx.mov.b32(task_info_regs[4], sched_task_idx // txl.uint32(task_num_clusters))
            txl.ptx.mov.b32(task_info_regs[5], txl.uint32(0))
            txl.ptx.mov.b32(task_info_regs[6], txl.uint32(task_shape_n))
            txl.ptx.mov.b32(task_info_regs[7], txl.uint32(task_shape_k))
            txl.assign(sched_block_offset, txl.uint32(0))
            with txl.unroll(0, num_experts_per_lane) as expert_lane_idx:
                txl.assign(
                    sched_expert_num_m_blocks,
                    (
                        stored_num_tokens_per_expert[expert_lane_idx]
                        + txl.uint32(kernel_config.block_m - 1)
                    )
                    // txl.uint32(kernel_config.block_m),
                )
                # `math::warp_inclusive_sum`
                txl.assign(sched_inclusive_vals, sched_expert_num_m_blocks)
                with txl.unroll(0, 5) as shuffle_offset:
                    txl.assign(
                        sched_inclusive_sum,
                        txl.gpu_warp_shuffle_up(
                            txl.uint32(0xFFFFFFFF),
                            sched_inclusive_vals,
                            1 << shuffle_offset,
                            32,
                            32,
                        ),
                    )
                    with txl.if_(lane_idx >= (1 << shuffle_offset)), txl.then_():
                        txl.assign(
                            sched_inclusive_vals, (sched_inclusive_vals + sched_inclusive_sum)
                        )
                txl.assign(
                    sched_lane_pool_block_offset,
                    (sched_block_offset + sched_inclusive_vals - sched_expert_num_m_blocks),
                )
                ballot_sync(
                    sched_owner_mask,
                    txl.uint32(0xFFFFFFFF),
                    (
                        txl.cast(expert_lane_idx * 32 + lane_idx, "uint32")
                        < txl.uint32(num_experts_per_rank)
                    )
                    & (task_info_regs[4] >= sched_lane_pool_block_offset)
                    & (
                        task_info_regs[4] < sched_lane_pool_block_offset + sched_expert_num_m_blocks
                    ),
                )
                with txl.if_(sched_owner_mask != txl.uint32(0)), txl.then_():
                    sched_owner_lane_idx = ffs_u32(sched_owner_mask) - txl.int32(1)
                    txl.assign(
                        sched_owner_m_block_idx, (task_info_regs[4] - sched_lane_pool_block_offset)
                    )
                    txl.assign(
                        sched_owner_valid_m,
                        txl.min(
                            stored_num_tokens_per_expert[expert_lane_idx]
                            - sched_owner_m_block_idx * txl.uint32(kernel_config.block_m),
                            txl.uint32(kernel_config.block_m),
                        ),
                    )
                    txl.ptx.mov.b32(
                        task_info_regs[1],
                        txl.gpu_warp_shuffle(
                            txl.uint32(0xFFFFFFFF),
                            txl.cast(expert_lane_idx * 32 + lane_idx, "uint32"),
                            sched_owner_lane_idx,
                            32,
                            32,
                        ),
                    )
                    txl.ptx.mov.b32(
                        task_info_regs[2],
                        txl.gpu_warp_shuffle(
                            txl.uint32(0xFFFFFFFF),
                            sched_owner_m_block_idx,
                            sched_owner_lane_idx,
                            32,
                            32,
                        ),
                    )
                    txl.ptx.mov.b32(
                        task_info_regs[5],
                        txl.gpu_warp_shuffle(
                            txl.uint32(0xFFFFFFFF),
                            sched_owner_valid_m,
                            sched_owner_lane_idx,
                            32,
                            32,
                        ),
                    )
                txl.assign(
                    sched_block_offset,
                    sched_block_offset
                    + txl.gpu_warp_shuffle(
                        txl.uint32(0xFFFFFFFF), sched_inclusive_vals, txl.int32(31), 32, 32
                    ),
                )

        def producer_get_next_task():
            # Producer-side `get_next_task`: interleave L1/L2 task pulls from the
            # global atomic counters with the L1 warmup-wave ordering.
            txl.ptx.mov.b32(task_info_regs[0], txl.uint32(0))
            txl.assign(sched_task_valid, txl.int32(0))
            with txl.while_(sched_task_valid == txl.int32(0)):
                with txl.if_(
                    txl.And(
                        sched_num_l1_waves != txl.uint32(sched_l1_waves_done),
                        sched_num_l1_waves != txl.uint32(0),
                    )
                ):
                    with txl.then_():
                        txl.assign(sched_num_l1_waves, sched_num_l1_waves - txl.uint32(1))
                        txl.assign(sched_task_idx, txl.uint32(0))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            atomic_add_u32(
                                sched_task_idx, workspace_l1_task_count.ptr_to([0]), txl.uint32(1)
                            )
                        txl.assign(
                            sched_task_idx,
                            txl.gpu_warp_shuffle(
                                txl.uint32(0xFFFFFFFF), sched_task_idx, txl.int32(0), 32, 32
                            ),
                        )
                        with txl.if_(
                            sched_task_idx
                            >= txl.cast(sched_num_total_m_blocks, "uint32")
                            * txl.uint32(num_l1_clusters)
                        ):
                            with txl.then_():
                                txl.assign(sched_num_l1_waves, txl.uint32(sched_l1_waves_done))
                            with txl.else_():
                                producer_create_task(
                                    1, num_l1_clusters, intermediate_hidden * 2, hidden
                                )
                                txl.assign(sched_task_valid, txl.int32(1))
                    with txl.else_():
                        txl.assign(sched_task_idx, txl.uint32(0))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            atomic_add_u32(
                                sched_task_idx, workspace_l2_task_count.ptr_to([0]), txl.uint32(1)
                            )
                        txl.assign(
                            sched_task_idx,
                            txl.gpu_warp_shuffle(
                                txl.uint32(0xFFFFFFFF), sched_task_idx, txl.int32(0), 32, 32
                            ),
                        )
                        with (
                            txl.if_(
                                sched_task_idx
                                >= txl.cast(sched_num_total_m_blocks, "uint32")
                                * txl.uint32(num_l2_clusters)
                            ),
                            txl.then_(),
                        ):
                            txl.break_()
                        with (
                            txl.if_(sched_num_l1_waves != txl.uint32(sched_l1_waves_done)),
                            txl.then_(),
                        ):
                            txl.assign(sched_num_l1_waves, txl.uint32(1))
                        producer_create_task(2, num_l2_clusters, hidden, intermediate_hidden)
                        # Wait until all required L1 tasks are fetched
                        txl.assign(
                            sched_required_l1_tasks,
                            (task_info_regs[4] + txl.uint32(1)) * txl.uint32(num_l1_clusters),
                        )
                        sched_l1_count = txl.local_scalar("uint32", init=txl.uint32(0))
                        txl.cuda.wait_until(
                            sched_l1_count,
                            workspace_l1_task_count.ptr_to([0]),
                            sched_l1_count >= sched_required_l1_tasks,
                            scope="sys",
                            ptx_type="u32",
                        )
                        txl.assign(sched_task_valid, txl.int32(1))

        def producer_publish_task():
            # `publish_task`: lanes 0/1 arrive-and-expect-tx at each CTA's full
            # barrier, then st.async the 32-byte TaskInfo into that CTA's smem.
            with (
                txl.if_(lane_idx < txl.int32(2)),
                txl.then_(),
                mk.task("schedule_task", sched_publish_seq),
            ):
                mk.give(
                    task_published,
                    sched_state.stage,
                    at=(sched_state.stage,),
                    owns=(),
                    completion="target",
                    tx=task_info_bytes,
                )
                st_async_cluster_task_info(
                    smem_task_infos.ptr_to([sched_state.stage, 0]),
                    task_info_full_barriers.ptr_to([sched_state.stage]),
                    lane_idx,
                    task_info_regs,
                )
                mk.give(
                    task_published,
                    sched_state.stage,
                    at=(sched_state.stage,),
                    owns=(
                        W(smem_task_infos[sched_state.stage, 0:8], ctas=(lane_idx, lane_idx + 1)),
                    ),
                    completion="target",
                )
            txl.cuda.warp_sync()
            txl.assign(sched_slot_held, txl.int32(0))
            txl.assign(sched_publish_seq, sched_publish_seq + 1)
            sched_advance_pipeline()

        def producer_shared_mainloop(
            task_phase, task_count_ptr, task_num_clusters, task_shape_n, task_shape_k
        ):
            # `shared_mainloop` (scheduler/mega_moe.cuh:364-381). Dynamic
            # scheduling over `ceil_div(num_tokens, BLOCK_M) * kNumNClusters`
            # tasks: the shared FFN is rank-local, so the m-block index is the
            # token block directly and doubles as the (non-ring) pool block.
            txl.assign(
                sched_shared_num_tasks,
                (
                    (txl.cast(num_tokens, "uint32") + txl.uint32(kernel_config.block_m - 1))
                    // txl.uint32(kernel_config.block_m)
                )
                * txl.uint32(task_num_clusters),
            )
            txl.assign(sched_shared_running, txl.int32(1))
            with txl.while_(sched_shared_running != txl.int32(0)):
                sched_wait_free()
                txl.assign(sched_task_idx, txl.uint32(0))
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    atomic_add_u32(sched_task_idx, task_count_ptr, txl.uint32(1))
                txl.assign(
                    sched_task_idx,
                    txl.gpu_warp_shuffle(
                        txl.uint32(0xFFFFFFFF), sched_task_idx, txl.int32(0), 32, 32
                    ),
                )
                with txl.if_(sched_task_idx >= sched_shared_num_tasks):
                    with txl.then_():
                        txl.assign(sched_shared_running, txl.int32(0))
                    with txl.else_():
                        txl.assign(
                            sched_shared_m_block_idx,
                            sched_task_idx // txl.uint32(task_num_clusters),
                        )
                        txl.assign(
                            sched_shared_valid_m,
                            txl.min(
                                txl.cast(num_tokens, "uint32")
                                - sched_shared_m_block_idx * txl.uint32(kernel_config.block_m),
                                txl.uint32(kernel_config.block_m),
                            ),
                        )
                        txl.ptx.mov.b32(task_info_regs[0], txl.uint32(task_phase))
                        txl.ptx.mov.b32(task_info_regs[1], txl.uint32(0))
                        txl.ptx.mov.b32(task_info_regs[2], sched_shared_m_block_idx)
                        txl.ptx.mov.b32(
                            task_info_regs[3], sched_task_idx % txl.uint32(task_num_clusters)
                        )
                        txl.ptx.mov.b32(task_info_regs[4], sched_shared_m_block_idx)
                        txl.ptx.mov.b32(task_info_regs[5], sched_shared_valid_m)
                        txl.ptx.mov.b32(task_info_regs[6], txl.uint32(task_shape_n))
                        txl.ptx.mov.b32(task_info_regs[7], txl.uint32(task_shape_k))
                        producer_publish_task()

        def update_get_valid_m_true():
            valid_m_u32 = txl.cast(valid_m, "uint32")
            get_valid_m_true_u32 = (valid_m_u32 + txl.uint32(15)) // txl.uint32(16) * txl.uint32(16)
            txl.assign(get_valid_m_true, txl.cast(get_valid_m_true_u32, "int32"))
            txl.assign(
                get_valid_m_true_half, txl.cast(get_valid_m_true_u32 // txl.uint32(2), "int32")
            )
            txl.assign(
                get_valid_m_true_eighth, txl.cast(get_valid_m_true_u32 // txl.uint32(8), "int32")
            )

        def advance_pipeline():
            pipeline_state.advance()

        def barrier_wait(barrier_ptr, phase):
            txl.cuda.mbarrier_wait(barrier_ptr, phase)

        def tmem_empty_barrier_arrive_cta0(tmem_empty_barrier_ptr):
            _rem2 = txl.local_scalar("uint64")
            txl.ptx.mapa.shared__cluster.u64(_rem2, tmem_empty_barrier_ptr, txl.uint32(0))
            txl.ptx.mbarrier.arrive.b64(_rem2, txl.uint32(1), pred=txl.bool(True))

        def umma_arrive_multicast_2x1sm(barrier_ptr):
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                txl.ptx[
                    f"tcgen05.commit.cta_group::{kernel_config.num_ctas_per_cluster}"
                    ".mbarrier::arrive::one.shared::cluster.multicast::cluster.b64"
                ](barrier_ptr, txl.uint16(tcgen05_cta_mask))

        def umma_arrive(barrier_ptr):
            umma_arrive_multicast_2x1sm(barrier_ptr)

        def empty_barrier_arrive(do_tmem_full_arrive, empty_barrier_ptr, tmem_full_barrier_ptr):
            umma_arrive(empty_barrier_ptr)
            with txl.if_(do_tmem_full_arrive), txl.then_():
                umma_arrive(tmem_full_barrier_ptr)
            txl.cuda.warp_sync()

        def empty_barrier_arrive_current(do_tmem_full_arrive):
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                mk.give(
                    operand_free,
                    pipeline_state.stage,
                    at=(pipeline_state.stage,),
                    owns=activation_stage(pipeline_state.stage, True)
                    + weight_stage(pipeline_state.stage, True),
                    completion="tcgen05",
                )
            with txl.if_(do_tmem_full_arrive), txl.then_():
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    mk.give(
                        accumulator_ready,
                        accum_stage_idx,
                        at=(accum_stage_idx,),
                        owns=(accumulator(accum_stage_idx),)
                        + l1_topk_task()
                        + ring_inputs()
                        + ring_inputs(),
                        completion="tcgen05",
                    )
            txl.cuda.warp_sync()

        def fence_view_async_tmem_load():
            txl.ptx.tcgen05.wait__ld.sync.aligned()

        def tma_copy_2d_multicast_select(
            dst_ptr,
            barrier_ptr,
            tensor_map_l1_ptr,
            tensor_map_l2_ptr,
            block_phase_value,
            coord0,
            coord1,
            tensor_map_shared_l1_ptr=None,
            tensor_map_shared_l2_ptr=None,
        ):
            sm100_tma_2sm_load_2d_select(
                dst_ptr,
                barrier_ptr,
                tensor_map_l1_ptr,
                tensor_map_l2_ptr,
                block_phase_value,
                coord0,
                coord1,
                tensor_map_shared_l1_ptr,
                tensor_map_shared_l2_ptr,
            )

        def epilogue_signal_routed_l1_done(task_key):
            publish_l2_columns(task_key)
            # The source's relaxed increment releases nothing; the Counter's is a release (records/mega_moe/plan.md).
            with mk.task(*task_key):
                mk.give(
                    l1_freed,
                    pool_block_idx,
                    at=(ring_block_idx, (pool_block_idx // num_ring_blocks + 1) * num_l1_block_ns),
                    owns=l1_block_inputs()
                    + l1_topk_weights_block() * kernel_config.num_epilogue_warps,
                )

        def cd_item_rows():
            """What the `epilogue_cd` item takes for the warpgroups' first store items: each thread names its
            warpgroup's rows and every warpgroup's share of the SF words (one piece, a share per warpgroup)."""
            rows = l1_output_rows(epilogue_wg_idx)
            return rows + (rows[1],) * (num_epilogue_wgs - 1)

        def epilogue_wait_l2_empty():
            # The source tests `==`; the Counter take tests `>=`, which observes the same value (records/mega_moe/plan.md).
            mk.take(
                l2_freed,
                pool_block_idx - num_ring_blocks,
                at=(
                    ring_block_idx,
                    hidden // kernel_config.block_n * (pool_block_idx // num_ring_blocks),
                ),
                owns=cd_item_rows(),
            )

        def load_a_wait_l1_full():
            mk.take(
                dispatched_l1,
                pool_block_idx,
                at=(block_idx, (pool_block_idx // num_ring_blocks + 1) * kernel_config.block_m),
                owns=l1_block_inputs() + l1_topk_task(cta_idx_in_cluster == 0),
            )

        def load_a_wait_l2_full():
            mk.take(
                routed_l2_ready,
                pool_block_idx,
                at=(block_idx, l2_full_target()),
                owns=l2_block_inputs() + route_metadata(),
            )

        def sm90_tma_store_2d_copy_select(
            src_ptr, tensor_map, tensor_map_shared, block_phase_value, coord0, coord1
        ):
            # `task_info.is_shared() ? &tensor_map_shared_l1_output
            #                        : &tensor_map_l1_output` (impls .cuh:1162)
            tma_store_2d_addr(
                src_ptr,
                txl.if_then_else(
                    has_shared,
                    txl.Select(
                        block_phase_value > txl.int32(2),
                        txl.address_of(tensor_map_shared),
                        txl.address_of(tensor_map),
                    ),
                    txl.address_of(tensor_map),
                ),
                coord0,
                coord1,
            )

        def full_barrier_arrive_and_expect_tx(full_barrier_ptr, transaction_bytes):
            txl.ptx.mbarrier.arrive.expect_tx.shared.b64(
                full_barrier_ptr, txl.uint32(transaction_bytes)
            )

        def full_barrier_arrive_cta0(full_barrier_ptr):
            _rem3 = txl.local_scalar("uint64")
            txl.ptx.mapa.shared__cluster.u64(_rem3, full_barrier_ptr, txl.uint32(0))
            txl.ptx.mbarrier.arrive.b64(_rem3, txl.uint32(1), pred=txl.bool(True))

        def make_instr_desc_block_scaled():
            txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
                txl.address_of(desc_i),
                d_dtype="float32",
                a_dtype="float4_e2m1fn",
                b_dtype="float8_e4m3fn",
                sfa_dtype="float8_e8m0fnu",
                sfb_dtype="float8_e8m0fnu",
                M=umma_m,
                N=umma_n,
                K=umma_k,
                trans_a=False,
                trans_b=False,
                n_cta_groups=kernel_config.num_ctas_per_cluster,
            )

        def make_instr_desc_block_scaled_shared():
            txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
                txl.address_of(desc_i_shared),
                d_dtype="float32",
                a_dtype="float8_e4m3fn",
                b_dtype="float8_e4m3fn",
                sfa_dtype="float8_e8m0fnu",
                sfb_dtype="float8_e8m0fnu",
                M=umma_m,
                N=umma_n,
                K=umma_k,
                trans_a=False,
                trans_b=False,
                n_cta_groups=kernel_config.num_ctas_per_cluster,
            )

        def make_sf_desc():
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(desc_sf), smem_sfa.ptr_to([0, 0]), ldo=0, sdo=sf_desc_sdo, swizzle=0
            )

        def make_umma_desc_a():
            # Intentional raw boundary: descriptor LBO is correctness-sensitive, and
            # typed generic construction has a documented physical-LBO mismatch. This
            # kernel also forwards per-stage low halves across lanes to preserve the
            # exact encoder/update instruction sequence.
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(desc_a),
                smem_a_fp8.ptr_to([0, 0, 0]),
                ldo=0,
                sdo=a_desc_sdo,
                swizzle=3,
            )

        def make_umma_desc_b():
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(desc_b), smem_b.ptr_to([0, 0, 0]), ldo=0, sdo=b_desc_sdo, swizzle=3
            )

        def utccp_copy(tmem_addr, sf_desc):
            txl.ptx[f"tcgen05.cp.cta_group::{kernel_config.num_ctas_per_cluster}.32x128b.warpx4"](
                txl.cast(tmem_addr, "uint32"), sf_desc
            )

        def sm100_u8x4_stsm_t_copy(fp8x4_word, smem_ptr):
            txl.ptx.stmatrix.sync.aligned.m16n8.x1.trans.shared.b8(smem_ptr, fp8x4_word)

        def sm90_u32x4_stsm_t_copy(packed_values_buf, smem_ptr):
            txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                smem_ptr,
                packed_values_buf[0],
                packed_values_buf[1],
                packed_values_buf[2],
                packed_values_buf[3],
            )

        def store_token_src_metadata(pool_token_idx, src_rank_idx, src_token_idx, src_topk_idx):
            store_global_u32(
                workspace_token_src_metadata.ptr_to([pool_token_idx, 0]),
                txl.cast(src_rank_idx, "uint32"),
            )
            store_global_u32(
                workspace_token_src_metadata.ptr_to([pool_token_idx, 1]),
                txl.cast(src_token_idx, "uint32"),
            )
            store_global_u32(
                workspace_token_src_metadata.ptr_to([pool_token_idx, 2]),
                txl.cast(src_topk_idx, "uint32"),
            )

        def init_gemm_context():
            txl.assign(has_accum_task, 0)
            txl.assign(accum_stage_idx, 0)
            txl.assign(accum_phase, 0)
            txl.assign(block_phase, 0)
            txl.assign(local_expert_idx, 0)
            txl.assign(num_k_blocks, 0)
            txl.assign(m_block_idx, 0)
            txl.assign(n_block_idx, 0)
            txl.assign(n_cluster_idx, 0)
            txl.assign(get_valid_m_true, 0)
            txl.assign(get_valid_m_true_half, 0)
            txl.assign(get_valid_m_true_eighth, 0)
            txl.assign(shape_k, 0)
            txl.assign(shape_n, 0)
            txl.assign(shape_sfa_k, 0)
            txl.assign(shape_sfb_k, 0)

        def prologue():
            # Relaxed arrive — no prior memory effect needs to be released to peers
            # before TMEM alloc + mbarrier init below. Wait still .acquire (default).
            txl.ptx.barrier.cluster.arrive.relaxed.aligned()
            txl.ptx.barrier.cluster.wait.acquire.aligned()
            full_barrier_init_count = 2 * 2
            tmem_empty_barrier_init_count = 2 * kernel_config.num_epilogue_threads
            with txl.if_(flat_warp_idx == 0):
                with txl.then_():
                    with txl.if_(num_processes > 1), txl.then_():
                        with txl.if_(lane_idx < num_processes), txl.then_():
                            txl.ptx.st.shared.u64(
                                smem_symm_rank_bases.ptr_to([lane_idx]),
                                sym_buffer_base
                                + txl.cast(
                                    symm_rank_offset_arg_expr(symm_rank_offsets, lane_idx), "uint64"
                                ),
                            )
                    with (
                        txl.if_(txl.cuda.elect_sync()),
                        txl.then_(),
                        mk.task("prologue_handoffs", sm_idx),
                    ):
                        # Kept by this Tile until the prologue's last cluster barrier orders the zeroing
                        # before the dispatch warps' counting.
                        mk.take(launcher, 8000, owns=W(smem_expert_count[0:num_experts]))
                        st_shared_bulk(smem_expert_count.ptr_to([0]), txl.uint32(num_experts * 4))
                with txl.else_():
                    with txl.if_(flat_warp_idx == 1):
                        with txl.then_():
                            txl.assign(dispatch_expert_idx, lane_idx)
                            with txl.while_(dispatch_expert_idx < kernel_config.num_dispatch_warps):
                                txl.ptx.mbarrier.init.shared.b64(
                                    dispatch_barriers.ptr_to([dispatch_expert_idx]), txl.uint32(1)
                                )
                                txl.assign(dispatch_expert_idx, dispatch_expert_idx + 32)
                            fence_barrier_init()
                        with txl.else_():
                            with txl.if_(flat_warp_idx == 2):
                                with txl.then_():
                                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                        txl.assign(dispatch_expert_idx, txl.int32(0))
                                        with txl.while_(dispatch_expert_idx < num_stages):
                                            txl.ptx.mbarrier.init.shared.b64(
                                                full_barriers.ptr_to([dispatch_expert_idx]),
                                                txl.uint32(full_barrier_init_count),
                                            )
                                            txl.ptx.mbarrier.init.shared.b64(
                                                empty_barriers.ptr_to([dispatch_expert_idx]),
                                                txl.uint32(1),
                                            )
                                            txl.assign(
                                                dispatch_expert_idx, (dispatch_expert_idx + 1)
                                            )
                                        txl.assign(dispatch_expert_idx, txl.int32(0))
                                        with txl.while_(dispatch_expert_idx < num_epilogue_stages):
                                            txl.ptx.mbarrier.init.shared.b64(
                                                tmem_full_barriers.ptr_to([dispatch_expert_idx]),
                                                txl.uint32(1),
                                            )
                                            txl.ptx.mbarrier.init.shared.b64(
                                                tmem_empty_barriers.ptr_to([dispatch_expert_idx]),
                                                txl.uint32(tmem_empty_barrier_init_count),
                                            )
                                            txl.assign(
                                                dispatch_expert_idx, (dispatch_expert_idx + 1)
                                            )
                                        txl.assign(dispatch_expert_idx, txl.int32(0))
                                        with txl.while_(
                                            dispatch_expert_idx
                                            < kernel_config.num_epilogue_warps * 2
                                        ):
                                            txl.ptx.mbarrier.init.shared.b64(
                                                combine_barriers.ptr_to([dispatch_expert_idx]),
                                                txl.uint32(1),
                                            )
                                            txl.assign(
                                                dispatch_expert_idx, (dispatch_expert_idx + 1)
                                            )
                                        txl.assign(dispatch_expert_idx, txl.int32(0))
                                        with txl.while_(dispatch_expert_idx < num_schedule_stages):
                                            txl.ptx.mbarrier.init.shared.b64(
                                                task_info_full_barriers.ptr_to(
                                                    [dispatch_expert_idx]
                                                ),
                                                txl.uint32(1),
                                            )
                                            txl.ptx.mbarrier.init.shared.b64(
                                                task_info_empty_barriers.ptr_to(
                                                    [dispatch_expert_idx]
                                                ),
                                                txl.uint32(num_schedule_consumer_threads),
                                            )
                                            txl.assign(
                                                dispatch_expert_idx, (dispatch_expert_idx + 1)
                                            )
                                    fence_barrier_init()
                                with txl.else_():
                                    with (
                                        txl.if_(
                                            flat_warp_idx == kernel_config.num_dispatch_warps - 1
                                        ),
                                        txl.then_(),
                                    ):
                                        # The TMEM base word: written here, read by the epilogue (records/mega_moe/plan.md).
                                        with mk.task("prologue_handoffs", sm_idx):
                                            mk.take(launcher, 9100, owns=W(tmem_ptr_in_smem[0:1]))
                                            txl.ptx[
                                                f"tcgen05.alloc.cta_group::{kernel_config.num_ctas_per_cluster}.sync.aligned.shared::cta.b32"
                                            ](
                                                txl.address_of(tmem_ptr_in_smem[0]),
                                                txl.uint32(num_tmem_cols),
                                            )
            # `fence_barrier_init` publishes the earlier mbarrier initialization,
            # but the tcgen05.alloc above performs a later weak shared-memory store
            # of the TMEM base.  Publish that store before epilogue warps read it.
            # The same barrier hands the zeroed counts and the TMEM base word to every thread, which
            # returns them to the Launcher for its own later Tiles (same threads).
            with mk.task("prologue_handoffs", sm_idx):
                txl.ptx.barrier.cluster.arrive.release.aligned()
                txl.ptx.barrier.cluster.wait.acquire.aligned()
                mk.give(launcher, 8000, owns=(W(smem_expert_count[0:num_experts]), W(tmem_ptr_in_smem[0:1])))

        def dispatch(role_warp_idx, role_thread_idx):
            txl.assign(
                dispatch_token_iter,
                (sm_idx * kernel_config.num_dispatch_warps + role_warp_idx)
                * kernel_config.num_tokens_per_warp,
            )
            # The counting shared atomics: one ADD share per warp for the whole loop. The counts were zeroed
            # before the prologue's cluster barrier, which no boundary expresses (records/mega_moe/plan.md, Launcher use).
            with mk.task("count_expert_tokens", (sm_idx, role_warp_idx)):
                mk.take(launcher, 8000, owns=ADD(smem_expert_count[0:num_experts]))
            with txl.while_(
                txl.cast(dispatch_token_iter, "uint32") < txl.cast(num_tokens, "uint32")
            ):
                with txl.if_(lane_idx < kernel_config.num_activate_lanes), txl.then_():
                    lane_idx_u32 = txl.cast(lane_idx, "uint32")
                    token_idx = dispatch_token_iter + txl.cast(
                        lane_idx_u32 // txl.uint32(num_topk), "int32"
                    )
                    with (
                        txl.if_(txl.cast(token_idx, "uint32") < txl.cast(num_tokens, "uint32")),
                        txl.then_(),
                    ):
                        topk_idx = txl.cast(lane_idx_u32 % txl.uint32(num_topk), "int32")
                        load_global_s64(
                            ordinary_global_s64, input_topk_idx.ptr_to([token_idx, topk_idx])
                        )
                        txl.assign(dispatch_expert_idx, txl.cast(ordinary_global_s64, "int32"))
                        with (
                            txl.if_(dispatch_expert_idx >= 0),
                            txl.then_(),
                            mk.task("count_expert_tokens", (sm_idx, role_warp_idx)),
                        ):
                            txl.ptx.red.shared.add.u32(
                                smem_expert_count.ptr_to([dispatch_expert_idx]), 1
                            )
                txl.cuda.warp_sync()
                txl.assign(
                    dispatch_token_iter,
                    (
                        dispatch_token_iter
                        + kernel_config.num_sms
                        * kernel_config.num_dispatch_warps
                        * kernel_config.num_tokens_per_warp
                    ),
                )

            # Each warp's counts: thread t reads and stores experts t + k * num_dispatch_threads, so a warp's
            # lanes cover 32 adjacent experts for each k.
            def own_counts():
                return tuple(
                    W(
                        smem_expert_count[
                            txl.min(
                                role_warp_idx * 32 + k * kernel_config.num_dispatch_threads,
                                num_experts,
                            ) : txl.min(
                                role_warp_idx * 32 + k * kernel_config.num_dispatch_threads + 32,
                                num_experts,
                            )
                        ]
                    )
                    for k in range(-(-num_experts // kernel_config.num_dispatch_threads))
                )

            # The barrier ends the counting: every warp's ADD share returns, and each warp takes its lanes'
            # experts' counts.
            with mk.task("count_expert_tokens", (sm_idx, role_warp_idx)):
                mk.give(
                    dispatch_turn,
                    0,
                    at=(dispatch_sync_barrier_idx,),
                    owns=ADD(smem_expert_count[0:num_experts]),
                )
            with mk.task("expert_counts", (sm_idx, role_warp_idx)):
                mk.take(dispatch_turn, 0, at=(dispatch_sync_barrier_idx,), owns=own_counts())
            txl.assign(dispatch_expert_idx, role_thread_idx)
            with txl.while_(txl.cast(dispatch_expert_idx, "uint32") < txl.uint32(num_experts)):
                with mk.task("expert_counts", (sm_idx, role_warp_idx)):
                    load_shared_u32(
                        smem_expert_count_value, smem_expert_count.ptr_to([dispatch_expert_idx])
                    )
                send_value = txl.bitwise_or(
                    txl.uint64(1 << 32), txl.cast(smem_expert_count_value, "uint64")
                )
                prev_send_count = txl.local_scalar("uint64")
                txl.ptx.atom.global_.add.u64(
                    prev_send_count,
                    workspace_expert_send_count.ptr_to([dispatch_expert_idx]),
                    send_value,
                )
                with mk.task("expert_counts", (sm_idx, role_warp_idx)):
                    txl.ptx.st.shared.u32(
                        smem_expert_count.ptr_to([dispatch_expert_idx]),
                        txl.cast(prev_send_count, "uint32"),
                    )
                txl.assign(
                    dispatch_expert_idx, (dispatch_expert_idx + kernel_config.num_dispatch_threads)
                )
            # The barrier ends the read-and-store pass; the slot claims follow, one ADD share per warp.
            with mk.task("expert_counts", (sm_idx, role_warp_idx)):
                mk.give(dispatch_turn, 1, at=(dispatch_sync_barrier_idx,), owns=own_counts())
            with mk.task("claim_expert_slot", (sm_idx, role_warp_idx)):
                mk.take(
                    dispatch_turn,
                    1,
                    at=(dispatch_sync_barrier_idx,),
                    owns=ADD(smem_expert_count[0:num_experts]),
                )
            with mk.task("dispatch_routes", sm_idx):
                mk.take(launcher, 8100, owns=dispatch_routes())
            txl.assign(
                dispatch_token_iter,
                (sm_idx * kernel_config.num_dispatch_warps + role_warp_idx)
                * kernel_config.num_tokens_per_warp,
            )
            with txl.while_(
                txl.cast(dispatch_token_iter, "uint32") < txl.cast(num_tokens, "uint32")
            ):
                with txl.if_(lane_idx < kernel_config.num_activate_lanes), txl.then_():
                    lane_idx_u32 = txl.cast(lane_idx, "uint32")
                    token_idx = dispatch_token_iter + txl.cast(
                        lane_idx_u32 // txl.uint32(num_topk), "int32"
                    )
                    with (
                        txl.if_(txl.cast(token_idx, "uint32") < txl.cast(num_tokens, "uint32")),
                        txl.then_(),
                    ):
                        topk_idx = txl.cast(lane_idx_u32 % txl.uint32(num_topk), "int32")
                        txl.assign(dispatch_token_topk_idx, token_idx * num_topk + topk_idx)
                        load_global_s64(
                            ordinary_global_s64, input_topk_idx.ptr_to([token_idx, topk_idx])
                        )
                        txl.assign(dispatch_expert_idx, txl.cast(ordinary_global_s64, "int32"))
                        with txl.if_(dispatch_expert_idx >= 0), txl.then_():
                            dispatch_expert_idx_u32 = txl.cast(dispatch_expert_idx, "uint32")
                            txl.assign(
                                dispatch_dst_rank_idx,
                                txl.cast(
                                    dispatch_expert_idx_u32 // txl.uint32(num_experts_per_rank),
                                    "int32",
                                ),
                            )
                            txl.assign(
                                dispatch_dst_local_expert_idx,
                                txl.cast(
                                    dispatch_expert_idx_u32 % txl.uint32(num_experts_per_rank),
                                    "int32",
                                ),
                            )
                            # `atomicAdd(int*, 1)` lowers to the .u32 line; the
                            # signed spelling would assemble as ATOMS.ADD.S32.
                            dispatch_slot_u32 = txl.local_scalar("uint32")
                            with mk.task("claim_expert_slot", (sm_idx, role_warp_idx)):
                                txl.ptx.atom.shared.add.u32(
                                    dispatch_slot_u32,
                                    smem_expert_count.ptr_to([dispatch_expert_idx]),
                                    txl.uint32(1),
                                )
                            txl.assign(dispatch_dst_slot_idx, txl.cast(dispatch_slot_u32, "int32"))
                            txl.assign(
                                symm_rank_base,
                                sym_buffer_base + txl.cast(symm_rank_offsets[0], "uint64"),
                            )
                            load_symm_rank_base(
                                symm_rank_base, smem_symm_rank_bases, dispatch_dst_rank_idx
                            )
                            with mk.task("dispatch_routes", sm_idx):
                                peer_store_u32(
                                    symm_rank_base,
                                    txl.uint64(
                                        workspace_layout.src_token_topk_idx_offset
                                        + (
                                            dispatch_dst_local_expert_idx
                                            * num_processes
                                            * workspace_layout.num_max_recv_tokens_per_expert
                                            + rank_idx * workspace_layout.num_max_recv_tokens_per_expert
                                            + dispatch_dst_slot_idx
                                        )
                                        * 4
                                    ),
                                    txl.cast(dispatch_token_topk_idx, "uint32"),
                                )
                # The warp join orders every lane's claims before the warp's return of the share.
                with mk.task("claim_expert_slot", (sm_idx, role_warp_idx)):
                    txl.cuda.warp_sync()
                txl.assign(
                    dispatch_token_iter,
                    (
                        dispatch_token_iter
                        + kernel_config.num_sms
                        * kernel_config.num_dispatch_warps
                        * kernel_config.num_tokens_per_warp
                    ),
                )
            # Combine reuses the counts' storage after the dispatch-and-epilogue barrier, the source's unaligned
            # barrier.sync, which no boundary expresses (records/mega_moe/plan.md, Launcher use).
            with mk.task("claim_expert_slot", (sm_idx, role_warp_idx)):
                mk.give(launcher, 8000, owns=ADD(smem_expert_count[0:num_experts]))

            def routes_give(taken):
                # Thread 0 hands the published table to every dispatch warp at the round's closing barrier.
                mk.give(dispatch_turn, 2, at=(dispatch_sync_barrier_idx,), owns=taken)

            def routes_take():
                with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                    mk.take(dispatch_turn, 2, at=(dispatch_sync_barrier_idx,), owns=route_reads())

            workspace_grid_sync(
                0,
                kernel_config.num_dispatch_threads,
                dispatch_sync_barrier_idx,
                role_thread_idx,
                give=dispatch_routes(),
                take=route_reads(),
                tile=("dispatch_routes", sm_idx),
                join=(routes_give, routes_take),
            )
            with txl.if_(sm_idx == 0), txl.then_():
                txl.assign(dispatch_expert_idx, role_thread_idx)
                with txl.while_(txl.cast(dispatch_expert_idx, "uint32") < txl.uint32(num_experts)):
                    dispatch_expert_idx_u32 = txl.cast(dispatch_expert_idx, "uint32")
                    txl.assign(
                        dispatch_dst_rank_idx,
                        txl.cast(
                            dispatch_expert_idx_u32 // txl.uint32(num_experts_per_rank), "int32"
                        ),
                    )
                    txl.assign(
                        dispatch_dst_local_expert_idx,
                        txl.cast(
                            dispatch_expert_idx_u32 % txl.uint32(num_experts_per_rank), "int32"
                        ),
                    )
                    load_relaxed_u64(
                        scheduler_cached_status,
                        workspace_expert_send_count.ptr_to([dispatch_expert_idx]),
                    )
                    txl.assign(
                        symm_rank_base, sym_buffer_base + txl.cast(symm_rank_offsets[0], "uint64")
                    )
                    load_symm_rank_base(symm_rank_base, smem_symm_rank_bases, dispatch_dst_rank_idx)
                    peer_store_relaxed_u64(
                        symm_rank_base,
                        txl.uint64(
                            workspace_layout.expert_recv_count_offset
                            + (rank_idx * num_experts_per_rank + dispatch_dst_local_expert_idx) * 8
                        ),
                        txl.bitwise_and(scheduler_cached_status, txl.uint64(0xFFFFFFFF)),
                    )
                    peer_recv_count_sum_prev = txl.local_scalar(
                        "uint64"
                    )  # atom returns the old value; unused here
                    txl.assign(
                        symm_rank_base, sym_buffer_base + txl.cast(symm_rank_offsets[0], "uint64")
                    )
                    load_symm_rank_base(symm_rank_base, smem_symm_rank_bases, dispatch_dst_rank_idx)
                    peer_atomic_add_u64(
                        peer_recv_count_sum_prev,
                        symm_rank_base,
                        txl.uint64(
                            workspace_layout.expert_recv_count_sum_offset
                            + dispatch_dst_local_expert_idx * 8
                        ),
                        scheduler_cached_status,
                    )
                    txl.assign(
                        dispatch_expert_idx,
                        (dispatch_expert_idx + kernel_config.num_dispatch_threads),
                    )
            txl.ptx.bar.sync(
                txl.uint32(dispatch_sync_barrier_idx),
                txl.uint32(kernel_config.num_dispatch_threads),
            )
            dispatch_nvlink_barrier_before_pull(role_thread_idx)
            sync_unaligned(
                dispatch_with_epilogue_sync_barrier_idx,
                kernel_config.num_dispatch_threads + kernel_config.num_epilogue_threads,
            )
            pull_state.init(0)
            txl.assign(current_expert_idx, txl.int32(-1))
            txl.assign(old_expert_idx, txl.int32(-1))
            txl.assign(expert_start_idx, txl.int32(0))
            txl.assign(expert_end_idx, txl.int32(0))
            txl.assign(pull_pool_block_offset, txl.int32(0))
            # Wait token data arrival
            scheduler_fetch_expert_recv_count()
            txl.assign(
                dispatch_token_iter, sm_idx * kernel_config.num_dispatch_warps + role_warp_idx
            )
            # The warp's staging buffer and the host-written inputs it reads, held for its whole loop: its
            # own pulls and stores are Tile-internal (records/mega_moe/plan.md, Launcher use).
            with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                mk.take(launcher, 4000, owns=dispatch_warp_holdings(role_warp_idx))
                # The warp's share of the ring Counters' words; its elected lane gives and takes them.
                with txl.if_(lane_idx == 0), txl.then_():
                    mk.take(launcher, 4400 + role_warp_idx, owns=counter_words())
            with txl.while_(True):
                txl.assign(old_expert_idx, current_expert_idx)
                with txl.while_(
                    txl.cast(dispatch_token_iter, "uint32") >= txl.cast(expert_end_idx, "uint32")
                ):
                    txl.assign(current_expert_idx, current_expert_idx + txl.int32(1))
                    with (
                        txl.if_(
                            txl.cast(current_expert_idx, "uint32")
                            >= txl.uint32(num_experts_per_rank)
                        ),
                        txl.then_(),
                    ):
                        txl.break_()
                    expert_token_count_u32 = txl.cast(expert_end_idx - expert_start_idx, "uint32")
                    expert_num_blocks_u32 = (
                        expert_token_count_u32 + txl.uint32(kernel_config.block_m - 1)
                    ) // txl.uint32(kernel_config.block_m)
                    txl.assign(
                        pull_pool_block_offset,
                        pull_pool_block_offset + txl.cast(expert_num_blocks_u32, "int32"),
                    )
                    txl.assign(expert_start_idx, expert_end_idx)
                    scheduler_get_num_tokens(
                        current_expert_idx,
                        lane_idx,
                        stored_num_tokens_per_expert,
                        selected_num_tokens,
                    )
                    txl.assign(expert_end_idx, expert_end_idx + selected_num_tokens[0])
                with (
                    txl.if_(
                        txl.cast(current_expert_idx, "uint32") >= txl.uint32(num_experts_per_rank)
                    ),
                    txl.then_(),
                ):
                    txl.break_()
                with txl.if_(old_expert_idx != current_expert_idx), txl.then_():
                    txl.assign(old_expert_idx, current_expert_idx)
                    with txl.unroll(0, num_ranks_per_lane) as rank_lane_idx:
                        txl.assign(dispatch_dst_rank_idx, rank_lane_idx * 32 + lane_idx)
                        txl.ptx.mov.b32(stored_rank_counts[rank_lane_idx], txl.uint32(0))
                        with (
                            txl.if_(
                                txl.cast(dispatch_dst_rank_idx, "uint32")
                                < txl.uint32(num_processes)
                            ),
                            txl.then_(),
                        ):
                            load_relaxed_u64(
                                ordinary_global_u64,
                                workspace_expert_recv_count.ptr_to(
                                    [dispatch_dst_rank_idx, current_expert_idx]
                                ),
                            )
                            txl.ptx.mov.b32(
                                stored_rank_counts[rank_lane_idx],
                                txl.cast(ordinary_global_u64, "uint32"),
                            )
                txl.assign(token_idx_in_expert, dispatch_token_iter - expert_start_idx)
                txl.assign(dispatch_dst_slot_idx, token_idx_in_expert)
                txl.assign(round_offset, txl.int32(0))
                with txl.unroll(0, num_ranks_per_lane) as rank_lane_idx:
                    txl.ptx.mov.b32(
                        remaining_rank_counts[rank_lane_idx], stored_rank_counts[rank_lane_idx]
                    )
                with txl.while_(True):
                    txl.assign(min_in_lane, txl.uint32(0xFFFFFFFF))
                    txl.assign(num_actives_in_lane, txl.int32(0))
                    with txl.unroll(0, num_ranks_per_lane) as rank_lane_idx:
                        with (
                            txl.if_(remaining_rank_counts[rank_lane_idx] > txl.uint32(0)),
                            txl.then_(),
                        ):
                            txl.assign(num_actives_in_lane, num_actives_in_lane + txl.int32(1))
                            txl.assign(
                                min_in_lane,
                                txl.min(min_in_lane, remaining_rank_counts[rank_lane_idx]),
                            )
                    num_active_ranks_red = txl.local_scalar("uint32")
                    reduce_add_sync_u32(
                        num_active_ranks_red,
                        txl.uint32(0xFFFFFFFF),
                        txl.cast(num_actives_in_lane, "uint32"),
                    )
                    txl.assign(num_active_ranks, txl.cast(num_active_ranks_red, "int32"))
                    min_active_count_red = txl.local_scalar("uint32")
                    reduce_min_sync_u32(min_active_count_red, txl.uint32(0xFFFFFFFF), min_in_lane)
                    txl.assign(min_active_count, txl.cast(min_active_count_red, "int32"))
                    txl.assign(round_token_count, min_active_count * num_active_ranks)
                    with (
                        txl.if_(
                            txl.cast(dispatch_dst_slot_idx, "uint32")
                            < txl.cast(round_token_count, "uint32")
                        ),
                        txl.then_(),
                    ):
                        dispatch_dst_slot_idx_u32 = txl.cast(dispatch_dst_slot_idx, "uint32")
                        num_active_ranks_u32 = txl.cast(num_active_ranks, "uint32")
                        txl.assign(
                            slot_idx_in_round,
                            txl.cast(dispatch_dst_slot_idx_u32 % num_active_ranks_u32, "int32"),
                        )
                        num_seen_ranks = txl.int32(0)
                        txl.assign(current_rank_in_expert_idx, txl.int32(0))
                        with txl.unroll(0, num_ranks_per_lane) as rank_lane_idx:
                            ballot_sync(
                                rank_count_mask,
                                txl.uint32(0xFFFFFFFF),
                                remaining_rank_counts[rank_lane_idx] > txl.uint32(0),
                            )
                            txl.assign(
                                active_lane_count, txl.cast(txl.popcount(rank_count_mask), "int32")
                            )
                            with (
                                txl.if_(
                                    txl.And(
                                        txl.cast(slot_idx_in_round, "uint32")
                                        >= txl.cast(num_seen_ranks, "uint32"),
                                        txl.cast(slot_idx_in_round, "uint32")
                                        < txl.cast(num_seen_ranks + active_lane_count, "uint32"),
                                    )
                                ),
                                txl.then_(),
                            ):
                                rank_slot_bit = txl.local_scalar("uint32")
                                txl.ptx.fns.b32(
                                    rank_slot_bit,
                                    rank_count_mask,
                                    txl.uint32(0),
                                    slot_idx_in_round - num_seen_ranks + txl.int32(1),
                                )
                                txl.assign(
                                    current_rank_in_expert_idx,
                                    (rank_lane_idx * 32 + txl.cast(rank_slot_bit, "int32")),
                                )
                            num_seen_ranks = num_seen_ranks + active_lane_count
                        txl.assign(
                            token_idx_in_rank,
                            round_offset
                            + txl.cast(dispatch_dst_slot_idx_u32 // num_active_ranks_u32, "int32"),
                        )
                        txl.break_()
                    txl.assign(dispatch_dst_slot_idx, (dispatch_dst_slot_idx - round_token_count))
                    txl.assign(round_offset, round_offset + min_active_count)
                    with txl.unroll(0, num_ranks_per_lane) as rank_lane_idx:
                        txl.ptx.mov.b32(
                            remaining_rank_counts[rank_lane_idx],
                            remaining_rank_counts[rank_lane_idx]
                            - txl.min(
                                remaining_rank_counts[rank_lane_idx],
                                txl.cast(min_active_count, "uint32"),
                            ),
                        )
                with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                    load_global_u32(
                        ordinary_global_u32,
                        workspace_src_token_topk_idx.ptr_to(
                            [current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank]
                        ),
                    )
                txl.assign(pull_src_token_topk_idx, txl.cast(ordinary_global_u32, "int32"))
                pull_src_token_topk_idx_u32 = txl.cast(pull_src_token_topk_idx, "uint32")
                txl.assign(
                    pull_src_token_idx,
                    txl.cast(pull_src_token_topk_idx_u32 // txl.uint32(num_topk), "int32"),
                )
                txl.assign(
                    pull_src_topk_idx,
                    txl.cast(pull_src_token_topk_idx_u32 % txl.uint32(num_topk), "int32"),
                )
                txl.assign(
                    pull_pool_token_idx,
                    (pull_pool_block_offset * kernel_config.block_m + token_idx_in_expert),
                )
                txl.assign(pull_pool_block_idx, pull_pool_token_idx // kernel_config.block_m)
                txl.assign(pull_ring_block_idx, pull_pool_block_idx % num_ring_blocks)
                txl.assign(pull_ring_token_idx, pull_pool_token_idx % num_ring_tokens)
                txl.assign(
                    l1_empty_count_target,
                    (pull_pool_block_idx // num_ring_blocks * num_l1_block_ns),
                )
                txl.assign(token_idx_in_block, token_idx_in_expert % kernel_config.block_m)
                txl.assign(
                    sf_row_idx,
                    (pull_ring_block_idx * sf_block_m + transform_sf_token_idx(token_idx_in_block)),
                )
                with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                    # The token's ring rows: the previous wave's readers return them through the L1-empty
                    # word; the first wave's were never written (records/mega_moe/plan.md, Launcher use).
                    with txl.if_(l1_empty_count_target > 0):
                        with txl.then_():
                            mk.take(
                                l1_freed,
                                pull_pool_block_idx - num_ring_blocks,
                                at=(pull_ring_block_idx, l1_empty_count_target),
                                owns=ring_token(),
                            )
                        with txl.else_():
                            mk.take(launcher, 4100, owns=ring_token())
                    mk.take(
                        launcher,
                        4110,
                        owns=(W(workspace_token_src_metadata[pull_pool_token_idx, 0:3]),)
                        + token_inputs(),
                    )
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    with txl.unroll(0, num_pull_chunks) as pull_chunk_idx:
                        txl.assign(
                            symm_rank_base,
                            sym_buffer_base + txl.cast(symm_rank_offsets[0], "uint64"),
                        )
                        load_symm_rank_base(
                            symm_rank_base, smem_symm_rank_bases, current_rank_in_expert_idx
                        )
                        with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                            tma_load_1d_symm(
                                smem_send_buffers.ptr_to([role_warp_idx, 0]),
                                symm_rank_base,
                                txl.uint64(
                                    symm_buffer_layout.input_token_offset
                                    + pull_src_token_idx * hidden
                                    + pull_chunk_idx * kernel_config.num_bytes_per_pull
                                ),
                                dispatch_barriers.ptr_to([role_warp_idx]),
                                kernel_config.num_bytes_per_pull,
                            )
                            mk.give(
                                dispatch_loaded,
                                role_warp_idx,
                                at=(role_warp_idx,),
                                owns=dispatch_chunk(pull_chunk_idx, role_warp_idx),
                                completion="target",
                                tx=kernel_config.num_bytes_per_pull,
                            )
                        with txl.if_(pull_chunk_idx != num_pull_chunks - 1), txl.then_():
                            with mk.task(
                                "dispatch_store_chunk", (dispatch_token_iter, pull_chunk_idx)
                            ):
                                mk.take(
                                    dispatch_loaded,
                                    role_warp_idx,
                                    at=(role_warp_idx, pull_state.phase),
                                    owns=dispatch_chunk(pull_chunk_idx, role_warp_idx),
                                )
                                pull_state.advance()
                                tma_store_1d(
                                    txl.address_of(
                                        l1_acts[
                                            pull_ring_token_idx,
                                            pull_chunk_idx * kernel_config.num_bytes_per_pull,
                                        ]
                                    ),
                                    smem_send_buffers.ptr_to([role_warp_idx, 0]),
                                    kernel_config.num_bytes_per_pull,
                                )
                                mk.give(
                                    dispatch_stored,
                                    0,
                                    owns=dispatch_chunk(pull_chunk_idx, role_warp_idx),
                                )
                            with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                                mk.take(
                                    dispatch_stored,
                                    0,
                                    at=(0,),
                                    owns=dispatch_chunk(pull_chunk_idx, role_warp_idx),
                                )
                with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                    # The warp join orders the elected lane's pulls before every lane's later use.
                    txl.cuda.warp_sync()
                    txl.assign(dispatch_dst_rank_idx, lane_idx)
                    with txl.while_(dispatch_dst_rank_idx < hidden // 128):
                        pulled_sf = txl.local_scalar("uint32")
                        txl.assign(
                            symm_rank_base,
                            sym_buffer_base + txl.cast(symm_rank_offsets[0], "uint64"),
                        )
                        load_symm_rank_base(
                            symm_rank_base, smem_symm_rank_bases, current_rank_in_expert_idx
                        )
                        peer_load_u32(
                            pulled_sf,
                            symm_rank_base,
                            txl.uint64(
                                symm_buffer_layout.input_sf_offset
                                + (pull_src_token_idx * (hidden // 128) + dispatch_dst_rank_idx) * 4
                            ),
                        )
                        store_global_u32(
                            l1_acts_sf.ptr_to([dispatch_dst_rank_idx, sf_row_idx]), pulled_sf
                        )
                        txl.assign(dispatch_dst_rank_idx, dispatch_dst_rank_idx + 32)
                    txl.cuda.warp_sync()
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                        pulled_weight = txl.local_scalar("float32")
                        txl.assign(
                            symm_rank_base,
                            sym_buffer_base + txl.cast(symm_rank_offsets[0], "uint64"),
                        )
                        load_symm_rank_base(
                            symm_rank_base, smem_symm_rank_bases, current_rank_in_expert_idx
                        )
                        peer_load_f32(
                            pulled_weight,
                            symm_rank_base,
                            txl.uint64(
                                symm_buffer_layout.input_topk_weights_offset
                                + pull_src_token_topk_idx * 4
                            ),
                        )
                        txl.ptx.st.global_.f32(
                            l1_topk_weights.ptr_to([pull_ring_token_idx]), pulled_weight
                        )
                        store_token_src_metadata(
                            pull_pool_token_idx,
                            current_rank_in_expert_idx,
                            pull_src_token_idx,
                            pull_src_topk_idx,
                        )
                    with mk.task(
                        "dispatch_store_chunk", (dispatch_token_iter, num_pull_chunks - 1)
                    ):
                        mk.take(
                            dispatch_loaded,
                            role_warp_idx,
                            at=(role_warp_idx, pull_state.phase),
                            owns=dispatch_chunk(num_pull_chunks - 1, role_warp_idx),
                        )
                        pull_state.advance()
                        tma_store_1d(
                            txl.address_of(
                                l1_acts[
                                    pull_ring_token_idx,
                                    (num_pull_chunks - 1) * kernel_config.num_bytes_per_pull,
                                ]
                            ),
                            smem_send_buffers.ptr_to([role_warp_idx, 0]),
                            kernel_config.num_bytes_per_pull,
                        )
                        mk.give(
                            dispatch_stored,
                            0,
                            owns=dispatch_chunk(num_pull_chunks - 1, role_warp_idx),
                        )
                    with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                        mk.take(
                            dispatch_stored,
                            0,
                            at=(0,),
                            owns=dispatch_chunk(num_pull_chunks - 1, role_warp_idx),
                        )
                        mk.give(
                            dispatched_l1,
                            pull_pool_block_idx,
                            at=(
                                pull_ring_block_idx,
                                (pull_pool_block_idx // num_ring_blocks + 1)
                                * kernel_config.block_m,
                            ),
                            owns=dispatched_token(),
                            weight=txl.Select(
                                dispatch_token_iter == expert_end_idx - txl.int32(1),
                                txl.uint32(kernel_config.block_m)
                                - txl.cast(token_idx_in_block, "uint32"),
                                txl.uint32(1),
                            ),
                        )
                        mk.give(launcher, 4110, owns=token_inputs())
                # The warp join orders the elected lane's last take before every lane's later return.
                with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                    txl.cuda.warp_sync()
                txl.assign(
                    dispatch_token_iter,
                    (
                        dispatch_token_iter
                        + kernel_config.num_sms * kernel_config.num_dispatch_warps
                    ),
                )
            with mk.task("dispatch_pull", (sm_idx, role_warp_idx)):
                # The staging and the warp's share of the expert counts (returned after its slot claims) go to
                # combine through the dispatch-and-epilogue barrier.
                mk.take(launcher, 8000, owns=ADD(smem_expert_count[0:num_experts]))
                # The elected lane's ring-Counter shares go back to the launch here; the cleanup round retakes them.
                mk.give(launcher, 4400 + role_warp_idx, owns=counter_words(on=lane_idx == 0))
                mk.give(
                    combine_reuse,
                    0,
                    at=reuse_at,
                    owns=dispatch_warp_holdings(role_warp_idx)
                    + (ADD(smem_expert_count[0:num_experts]),),
                )
            # The barrier's take in the next occurrence, as the epilogue's (a give and its take belong to different
            # Tile occurrences).
            with mk.task("dispatch_reuse", (sm_idx, role_warp_idx)):
                epilogue_words = txl.And(role_warp_idx == 0, lane_idx == 0)
                mk.take(combine_reuse, 0, at=reuse_at, owns=counter_words(on=epilogue_words))
                with txl.if_(lane_idx == 0), txl.then_():
                    mk.give(launcher, 4400 + role_warp_idx, owns=counter_words(on=epilogue_words))
            # Dispatch and load-A read reusable global workspace after the
            # preceding grid rendezvous. The epilogue grid rendezvous cannot
            # publish those reads because it precedes this CTA-local join.
            # The cleanup round: every CTA's shares of the ring Counters' words (each dispatch warp's, the
            # load-A warp's, the epilogue's) meet in the round, and CTA 0, which resets them, takes W.
            with mk.task("dispatch_pull", (sm_idx, role_warp_idx)), txl.if_(lane_idx == 0), txl.then_():
                held = counter_words() + counter_words(on=role_warp_idx == 0)
                mk.take(launcher, 4400 + role_warp_idx, owns=held)
                mk.give(cleanup_join, 0, at=cleanup_at, owns=held)
            shares = kernel_config.num_dispatch_warps + 2

            def cleanup_lead():
                mk.take(
                    cleanup_join, 0, at=cleanup_at, owns=counter_words(on=role_thread_idx == 0) * shares
                )

            workspace_grid_sync(
                dispatch_grid_sync_index,
                kernel_config.num_dispatch_threads + 32,
                dispatch_with_load_a_sync_barrier_idx,
                role_thread_idx,
                give=counter_words() * shares,
                take=counter_words(W, on=sm_idx == 0),
                tile=("cleanup_round", sm_idx),
                lead=cleanup_lead,
            )
            with txl.if_(sm_idx == 0):
                with txl.then_():
                    # SM 0: clear expert send count and schedule task counters
                    txl.assign(dispatch_expert_idx, role_thread_idx)
                    with txl.while_(dispatch_expert_idx < num_experts):
                        store_relaxed_u64(
                            workspace_expert_send_count.ptr_to([dispatch_expert_idx]), txl.uint64(0)
                        )
                        txl.assign(
                            dispatch_expert_idx,
                            (dispatch_expert_idx + kernel_config.num_dispatch_threads),
                        )
                    with txl.if_((role_warp_idx == 0) & txl.cuda.elect_sync() != 0), txl.then_():
                        store_relaxed_u32(workspace_l1_task_count.ptr_to([0]), txl.uint32(0))
                        store_relaxed_u32(workspace_l2_task_count.ptr_to([0]), txl.uint32(0))
                        store_relaxed_u32(workspace_shared_l1_task_count.ptr_to([0]), txl.uint32(0))
                        store_relaxed_u32(workspace_shared_l2_task_count.ptr_to([0]), txl.uint32(0))
                    txl.cuda.warp_sync()
                    txl.assign(dispatch_expert_idx, role_thread_idx)
                    with txl.while_(
                        dispatch_expert_idx < workspace_layout.num_shared_l2_pool_blocks
                    ):
                        if has_shared:
                            with mk.task("cleanup_round_acquire", sm_idx):
                                mk.init(shared_l2_ready, at=dispatch_expert_idx)
                        else:
                            store_global_u32(
                                workspace_shared_l2_full_count.ptr_to([dispatch_expert_idx]),
                                txl.uint32(0),
                            )
                        txl.assign(
                            dispatch_expert_idx,
                            (dispatch_expert_idx + kernel_config.num_dispatch_threads),
                        )
                    # Every ring block's Counter words, reset once by this CTA, which holds their W from the
                    # cleanup round's acquire Tile. The source resets each used block's words from the CTA of its expert,
                    # twice when the ring wraps (records/mega_moe/plan.md, "Counter resets").
                    txl.assign(dispatch_expert_idx, role_thread_idx)
                    with txl.while_(dispatch_expert_idx < workspace_layout.num_ring_blocks):
                        with mk.task("cleanup_round_acquire", sm_idx):
                            mk.init(dispatched_l1, at=dispatch_expert_idx)
                            mk.init(l1_freed, at=dispatch_expert_idx)
                            mk.init(routed_l2_ready, at=dispatch_expert_idx)
                            mk.init(l2_freed, at=dispatch_expert_idx)
                        txl.assign(
                            dispatch_expert_idx,
                            (dispatch_expert_idx + kernel_config.num_dispatch_threads),
                        )
                    txl.cuda.warp_sync()
                with txl.else_():
                    txl.assign(pull_local_expert_idx, sm_idx - 1)
                    with txl.while_(pull_local_expert_idx < num_experts_per_rank):
                        scheduler_get_num_tokens(
                            pull_local_expert_idx,
                            lane_idx,
                            stored_num_tokens_per_expert,
                            selected_num_tokens,
                        )
                        txl.assign(pull_num_tokens, selected_num_tokens[0])
                        pull_num_tokens_u32 = txl.cast(pull_num_tokens, "uint32")
                        txl.assign(
                            scheduler_num_m_blocks,
                            txl.cast(
                                (pull_num_tokens_u32 + txl.uint32(kernel_config.block_m - 1))
                                // txl.uint32(kernel_config.block_m),
                                "int32",
                            ),
                        )
                        scheduler_get_pool_block_offset(
                            pull_local_expert_idx,
                            lane_idx,
                            stored_num_tokens_per_expert,
                            pool_block_offset_sum,
                        )
                        txl.assign(pull_pool_block_offset, pool_block_offset_sum[0])
                        txl.ptx.bar.sync(
                            txl.uint32(dispatch_sync_barrier_idx),
                            txl.uint32(kernel_config.num_dispatch_threads),
                        )
                        with txl.if_(role_thread_idx == 0), txl.then_():
                            store_relaxed_u64(
                                workspace_expert_recv_count_sum.ptr_to([pull_local_expert_idx]),
                                txl.uint64(0),
                                "sys",
                            )
                        with (
                            txl.if_(
                                txl.And(
                                    txl.And(kernel_collect_stats, role_warp_idx == 1), lane_idx == 0
                                )
                            ),
                            txl.then_(),
                        ):
                            txl.ptx.red.gpu.global_.add.s32(
                                cumulative_local_expert_recv_stats.ptr_to([pull_local_expert_idx]),
                                pull_num_tokens,
                            )
                        txl.assign(dispatch_dst_rank_idx, role_thread_idx)
                        with txl.while_(dispatch_dst_rank_idx < txl.int32(num_processes)):
                            store_relaxed_u64(
                                workspace_expert_recv_count.ptr_to(
                                    [dispatch_dst_rank_idx, pull_local_expert_idx]
                                ),
                                txl.uint64(0),
                                "sys",
                            )
                            txl.assign(
                                dispatch_dst_rank_idx,
                                (dispatch_dst_rank_idx + kernel_config.num_dispatch_threads),
                            )
                        txl.assign(
                            pull_local_expert_idx,
                            pull_local_expert_idx + (kernel_config.num_sms - 1),
                        )
            dispatch_nvlink_barrier_after_workspace_clean(role_thread_idx)

        def load_a():
            init_gemm_context()
            sched_state.init(0)
            pipeline_state.init(0)
            txl.assign(consumer_task_seq, txl.int32(-1))
            with txl.while_(True):
                txl.assign(consumer_task_seq, consumer_task_seq + 1)
                consumer_get_next_task("load_activation_task", consumer_task_seq)
                consumer_bind_task_args()
                with txl.if_(block_phase == txl.int32(0)), txl.then_():
                    txl.break_()
                shape_k_u32 = txl.cast(shape_k, "uint32")
                txl.assign(
                    num_k_blocks,
                    txl.cast(
                        (shape_k_u32 + txl.uint32(kernel_config.block_k - 1))
                        // txl.uint32(kernel_config.block_k),
                        "int32",
                    ),
                )
                txl.assign(ring_block_idx, pool_block_idx % num_ring_blocks)
                if has_shared:
                    txl.assign(
                        block_idx,
                        txl.Select(block_phase > txl.int32(2), pool_block_idx, ring_block_idx),
                    )
                else:
                    txl.assign(block_idx, ring_block_idx)
                with mk.task("load_activation_task", consumer_task_seq):
                    with txl.if_(lane_idx == 0), txl.then_():
                        mk.take(launcher, 4500, owns=counter_words())
                    if has_shared:
                        with txl.if_(block_phase == txl.int32(1)):
                            with txl.then_():
                                load_a_wait_l1_full()
                            with txl.else_():
                                with txl.if_(block_phase == txl.int32(2)):
                                    with txl.then_():
                                        load_a_wait_l2_full()
                                    with txl.else_():
                                        with (
                                            txl.if_(
                                                block_phase == txl.int32(block_phase_shared_l2)
                                            ),
                                            txl.then_(),
                                        ):
                                            # SharedLinear2 waits for its full-size (non-ring) block,
                                            # so there is no wave multiplier. SharedLinear1 reads the
                                            # host-written input tokens and waits for nothing.
                                            txl.assign(
                                                expected_ring_count,
                                                (shared_l2_shape_k // kernel_config.block_n * 2),
                                            )
                                            mk.take(
                                                shared_l2_ready,
                                                pool_block_idx,
                                                at=(block_idx, l2_full_target(shared=True)),
                                                owns=l2_block_inputs(),
                                            )
                    else:
                        with txl.if_(block_phase == txl.int32(1)):
                            with txl.then_():
                                load_a_wait_l1_full()
                            with txl.else_():
                                load_a_wait_l2_full()
                    with txl.if_(lane_idx == 0), txl.then_():
                        mk.give(launcher, 4500, owns=counter_words())
                    # The release/acquire counters publish generic global stores
                    # from dispatch (L1) or the preceding epilogue's scale-factor
                    # writes (L2).  TMA reads through the async proxy, so bridge the
                    # acquired frontier before loading either ring.
                    txl.ptx.fence.proxy.async_.global_()
                    with txl.serial(0, num_k_blocks) as k_block_idx:
                        mk.take(
                            operand_free,
                            pipeline_state.stage,
                            at=(pipeline_state.stage, pipeline_state.phase ^ 1),
                            owns=activation_stage(pipeline_state.stage),
                        )
                        txl.assign(m_idx, block_idx * kernel_config.block_m)
                        k_idx = k_block_idx * kernel_config.block_k
                        txl.assign(sfa_m_idx, block_idx * sf_block_m)
                        sfa_k_idx = k_block_idx * sf_smem_outer_dim
                        with txl.if_(cta_idx_in_cluster != 0), txl.then_():
                            update_get_valid_m_true()
                            txl.assign(m_idx, m_idx + get_valid_m_true_half)
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():

                            def task_boxes(on):
                                # The task's boxes over every k block: one rectangle each.
                                return (
                                    R(
                                        tensor_map(
                                            selected_map(
                                                tensor_map_l1_acts,
                                                tensor_map_l2_acts,
                                                tensor_map_shared_l1_acts,
                                                tensor_map_shared_l2_acts,
                                            ),
                                            (
                                                0,
                                                txl.Select(
                                                    on, num_k_blocks * kernel_config.block_k, 0
                                                ),
                                            ),
                                            (m_idx, m_idx + kernel_config.load_block_m),
                                        )
                                    ),
                                    R(
                                        tensor_map(
                                            selected_map(
                                                tensor_map_l1_acts_sf,
                                                tensor_map_l2_acts_sf,
                                                tensor_map_shared_l1_acts_sf,
                                                tensor_map_shared_l2_acts_sf,
                                            ),
                                            (sfa_m_idx, sfa_m_idx + sf_block_m),
                                            (
                                                0,
                                                txl.Select(on, num_k_blocks * sf_smem_outer_dim, 0),
                                            ),
                                        )
                                    ),
                                )

                            # Taken once; they travel to the MMA with the last k block's stage, after which the
                            # MMA has observed every k block's copies (records/mega_moe/plan.md).
                            # Ring blocks come with their publication; only shared L1 reads host tokens, from
                            # the Launcher.
                            if has_shared:
                                with (
                                    txl.if_(txl.And(k_block_idx == 0, block_phase == txl.int32(3))),
                                    txl.then_(),
                                ):
                                    mk.take(launcher, 6000, owns=task_boxes(True))
                            full_barrier_ptr = full_barriers.ptr_to([pipeline_state.stage])
                            with txl.unroll(
                                0, kernel_config.block_k // umma_block_k
                            ) as tma_k_atom_idx:
                                tma_copy_2d_multicast_select(
                                    smem_a.ptr_to(
                                        [pipeline_state.stage, 0, tma_k_atom_idx * umma_block_k]
                                    ),
                                    full_barrier_ptr,
                                    tensor_map_l1_acts,
                                    tensor_map_l2_acts,
                                    block_phase,
                                    k_idx + tma_k_atom_idx * umma_block_k,
                                    m_idx,
                                    tensor_map_shared_l1_acts,
                                    tensor_map_shared_l2_acts,
                                )
                            tma_copy_2d_multicast_select(
                                smem_sfa_i32.ptr_to([pipeline_state.stage, 0, 0]),
                                full_barrier_ptr,
                                tensor_map_l1_acts_sf,
                                tensor_map_l2_acts_sf,
                                block_phase,
                                sfa_m_idx,
                                sfa_k_idx,
                                tensor_map_shared_l1_acts_sf,
                                tensor_map_shared_l2_acts_sf,
                            )
                            with txl.if_(cta_idx_in_cluster == 0):
                                with txl.then_():
                                    mk.give(
                                        operand_ready,
                                        pipeline_state.stage,
                                        at=(pipeline_state.stage,),
                                        owns=(),
                                        completion="target",
                                        tx=full_a_expect_tx_leader_bytes,
                                    )
                                with txl.else_():
                                    # CTA 1's arrive (the source's .cta scope across CTAs, W-scope) carries the
                                    # warp's reads of its slot to the MMA with the last k block (records/mega_moe/plan.md).
                                    mk.give(
                                        operand_ready,
                                        pipeline_state.stage,
                                        at=(pipeline_state.stage,),
                                        owns=task_share(task_slot_stage, k_block_idx == num_k_blocks - 1),
                                    )
                            mk.give(
                                operand_ready,
                                pipeline_state.stage,
                                at=(pipeline_state.stage,),
                                owns=activation_stage(pipeline_state.stage)
                                + l1_topk_task(
                                    txl.And(
                                        cta_idx_in_cluster == 0, k_block_idx == num_k_blocks - 1
                                    )
                                )
                                + task_share(
                                    task_slot_stage,
                                    txl.And(
                                        cta_idx_in_cluster == 0, k_block_idx == num_k_blocks - 1
                                    ),
                                )
                                + task_boxes(
                                    txl.And(
                                        k_block_idx == num_k_blocks - 1, block_phase == txl.int32(3)
                                    )
                                )
                                + ring_inputs(k_block_idx == num_k_blocks - 1),
                                completion="target",
                            )
                        txl.cuda.warp_sync()
                        advance_pipeline()
            with mk.task("load_a_cleanup", sm_idx), txl.if_(lane_idx == 0), txl.then_():
                mk.take(launcher, 4500, owns=counter_words())
                mk.give(cleanup_join, 0, at=cleanup_at, owns=counter_words())

            def cleanup_lead():
                mk.take(cleanup_join, 0, at=cleanup_at, owns=())

            workspace_grid_sync(
                dispatch_grid_sync_index,
                kernel_config.num_dispatch_threads + 32,
                dispatch_with_load_a_sync_barrier_idx,
                kernel_config.num_dispatch_threads + lane_idx,
                tile=("cleanup_round", sm_idx),
                lead=cleanup_lead,
            )

        def load_b():
            init_gemm_context()
            sched_state.init(0)
            pipeline_state.init(0)
            txl.assign(consumer_task_seq, txl.int32(-1))
            with txl.while_(True):
                txl.assign(consumer_task_seq, consumer_task_seq + 1)
                consumer_get_next_task("load_b_operand", consumer_task_seq)
                consumer_bind_task_args()
                with txl.if_(block_phase == txl.int32(0)), txl.then_():
                    txl.break_()
                shape_k_u32 = txl.cast(shape_k, "uint32")
                txl.assign(
                    shape_sfb_k,
                    txl.cast((shape_k_u32 + txl.uint32(127)) // txl.uint32(128), "int32"),
                )
                txl.assign(
                    n_block_idx,
                    n_cluster_idx * 2
                    + txl.Select(cta_idx_in_cluster == 0, txl.int32(0), txl.int32(1)),
                )
                txl.assign(
                    num_k_blocks,
                    txl.cast(
                        (shape_k_u32 + txl.uint32(kernel_config.block_k - 1))
                        // txl.uint32(kernel_config.block_k),
                        "int32",
                    ),
                )
                with txl.serial(0, num_k_blocks) as k_block_idx:
                    with mk.task("load_b_operand", consumer_task_seq):
                        mk.take(
                            operand_free,
                            pipeline_state.stage,
                            at=(pipeline_state.stage, pipeline_state.phase ^ 1),
                            owns=weight_stage(pipeline_state.stage),
                        )
                        # Shared tasks have no expert-group dimension, so they drop
                        # the `local_expert_idx` group offset (impls .cuh:762, :765).
                        if has_shared:
                            txl.assign(
                                n_idx,
                                txl.Select(
                                    block_phase > txl.int32(2),
                                    n_block_idx * kernel_config.block_n,
                                    local_expert_idx * shape_n
                                    + n_block_idx * kernel_config.block_n,
                                ),
                            )
                        else:
                            txl.assign(
                                n_idx,
                                (local_expert_idx * shape_n + n_block_idx * kernel_config.block_n),
                            )
                        k_idx = k_block_idx * kernel_config.block_k
                        sfb_n_idx = n_block_idx * kernel_config.block_n
                        if has_shared:
                            sfb_k_idx = txl.Select(
                                block_phase > txl.int32(2),
                                k_block_idx * sf_smem_outer_dim,
                                local_expert_idx * shape_sfb_k + k_block_idx * sf_smem_outer_dim,
                            )
                        else:
                            sfb_k_idx = (
                                local_expert_idx * shape_sfb_k + k_block_idx * sf_smem_outer_dim
                            )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            with txl.if_(k_block_idx == 0), txl.then_():
                                mk.take(launcher, 6100, owns=weight_maps())
                            full_barrier_ptr = full_barriers.ptr_to([pipeline_state.stage])
                            with txl.unroll(
                                0, kernel_config.block_k // umma_block_k
                            ) as tma_k_atom_idx:
                                tma_copy_2d_multicast_select(
                                    smem_b.ptr_to(
                                        [pipeline_state.stage, 0, tma_k_atom_idx * umma_block_k]
                                    ),
                                    full_barrier_ptr,
                                    tensor_map_l1_weights,
                                    tensor_map_l2_weights,
                                    block_phase,
                                    k_idx + tma_k_atom_idx * umma_block_k,
                                    n_idx,
                                    tensor_map_shared_l1_weights,
                                    tensor_map_shared_l2_weights,
                                )
                            tma_copy_2d_multicast_select(
                                smem_sfb_i32.ptr_to([pipeline_state.stage, 0, 0]),
                                full_barrier_ptr,
                                tensor_map_l1_weights_sf,
                                tensor_map_l2_weights_sf,
                                block_phase,
                                sfb_n_idx,
                                sfb_k_idx,
                                tensor_map_shared_l1_weights_sf,
                                tensor_map_shared_l2_weights_sf,
                            )
                            with txl.if_(cta_idx_in_cluster == 0):
                                with txl.then_():
                                    # Routed weights are FP4-packed in gmem, so a 2-CTA
                                    # multicast moves exactly `smem_b` bytes; the shared
                                    # weights are plain e4m3 and move twice that
                                    # (impls .cuh:775 vs :785).
                                    if has_shared:
                                        mk.give(
                                            operand_ready,
                                            pipeline_state.stage,
                                            at=(pipeline_state.stage,),
                                            owns=(),
                                            completion="target",
                                            tx=txl.Select(
                                                block_phase > txl.int32(2),
                                                txl.uint32(full_shared_b_expect_tx_leader_bytes),
                                                txl.uint32(full_b_expect_tx_leader_bytes),
                                            ),
                                        )
                                    else:
                                        mk.give(
                                            operand_ready,
                                            pipeline_state.stage,
                                            at=(pipeline_state.stage,),
                                            owns=(),
                                            completion="target",
                                            tx=full_b_expect_tx_leader_bytes,
                                        )
                                with txl.else_():
                                    # CTA 1's arrive (the source's .cta scope across CTAs, W-scope) carries the
                                    # warp's reads of its slot to the MMA with the last k block (records/mega_moe/plan.md).
                                    mk.give(
                                        operand_ready,
                                        pipeline_state.stage,
                                        at=(pipeline_state.stage,),
                                        owns=task_share(task_slot_stage, k_block_idx == num_k_blocks - 1),
                                    )
                            mk.give(
                                operand_ready,
                                pipeline_state.stage,
                                at=(pipeline_state.stage,),
                                owns=weight_stage(pipeline_state.stage)
                                + task_share(
                                    task_slot_stage,
                                    txl.And(
                                        cta_idx_in_cluster == 0, k_block_idx == num_k_blocks - 1
                                    ),
                                ),
                                completion="target",
                            )
                        txl.cuda.warp_sync()
                        advance_pipeline()

        def mma():
            init_gemm_context()
            with txl.if_(cta_idx_in_cluster == 0), txl.then_():
                make_instr_desc_block_scaled()
                if has_shared:
                    make_instr_desc_block_scaled_shared()
                make_sf_desc()
                make_umma_desc_a()
                make_umma_desc_b()
                txl.assign(
                    a_desc_lo,
                    txl.Select(
                        lane_idx < txl.int32(num_stages),
                        txl.cast(txl.bitwise_and(desc_a, txl.uint64(0xFFFFFFFF)), "uint32")
                        + txl.cast(lane_idx * (smem_a_size_per_stage // f128_bytes), "uint32"),
                        txl.uint32(0),
                    ),
                )
                txl.assign(
                    b_desc_lo,
                    txl.Select(
                        lane_idx < txl.int32(num_stages),
                        txl.cast(txl.bitwise_and(desc_b, txl.uint64(0xFFFFFFFF)), "uint32")
                        + txl.cast(lane_idx * (smem_b_size_per_stage // f128_bytes), "uint32"),
                        txl.uint32(0),
                    ),
                )
                sched_state.init(0)
                pipeline_state.init(0)
                accum_state.init(0)
                with mk.task("mma_projection", 0):
                    mk.take(launcher, 2000, owns=scale_columns())
                with txl.while_(True):
                    consumer_get_next_task("mma_projection", 0)
                    consumer_bind_task_args()
                    with txl.if_(block_phase == txl.int32(0)), txl.then_():
                        txl.break_()
                    txl.assign(
                        num_k_blocks,
                        txl.cast(
                            txl.cast(shape_k, "uint32") // txl.uint32(kernel_config.block_k),
                            "int32",
                        ),
                    )
                    txl.assign(accum_stage_idx, accum_state.stage)
                    txl.assign(accum_phase, accum_state.phase)
                    accum_state.advance()
                    txl.assign(has_accum_task, txl.int32(1))
                    update_get_valid_m_true()
                    # Dynamic UMMA-N update on the descriptor for this task kind
                    # (impls .cuh:835-836).
                    if has_shared:
                        txl.assign(
                            desc_i_active,
                            txl.bitwise_or(
                                txl.bitwise_and(
                                    txl.Select(block_phase > txl.int32(2), desc_i_shared, desc_i),
                                    txl.uint32(0xFF81FFFF),
                                ),
                                txl.shift_left(
                                    txl.cast(get_valid_m_true_eighth, "uint32"), txl.uint32(17)
                                ),
                            ),
                        )
                    else:
                        txl.assign(
                            desc_i,
                            txl.bitwise_or(
                                txl.bitwise_and(desc_i, txl.uint32(0xFF81FFFF)),
                                txl.shift_left(
                                    txl.cast(get_valid_m_true_eighth, "uint32"), txl.uint32(17)
                                ),
                            ),
                        )
                    with mk.task("mma_projection", 0):
                        # The TMEM take emits the source's tcgen05.fence::after_thread_sync.
                        mk.take(
                            accumulator_free,
                            accum_stage_idx,
                            at=(accum_stage_idx, accum_phase ^ 1),
                            owns=accumulator(accum_stage_idx),
                        )
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.serial(0, num_k_blocks) as k_block_idx:
                            full_wait_phase = pipeline_state.phase
                            last_k_block = k_block_idx == num_k_blocks - 1
                            boxes_last = txl.And(last_k_block, block_phase == txl.int32(3))
                            sources = activation_task_source(
                                0, boxes_last
                            ) + activation_task_source(1, boxes_last)
                            # Each CTA's load-A share of its ring block travels on to the epilogue.
                            l1_sources = ring_inputs(last_k_block) + ring_inputs(last_k_block)
                            mk.take(
                                operand_ready,
                                pipeline_state.stage,
                                at=(pipeline_state.stage, full_wait_phase),
                                owns=activation_stage(pipeline_state.stage, True)
                                + weight_stage(pipeline_state.stage, True)
                                + l1_topk_task(k_block_idx == num_k_blocks - 1)
                                + sources
                                + l1_sources
                                # Each CTA's load-A and load-B reads of its slot: one share each.
                                + task_share(task_slot_stage, k_block_idx == num_k_blocks - 1) * 2
                                + task_share(task_slot_stage, k_block_idx == num_k_blocks - 1, cta=1) * 2,
                            )
                            mk.give(launcher, 6000, owns=sources)
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            txl.assign(
                                a_desc_base_lo,
                                txl.gpu_warp_shuffle(
                                    txl.uint32(0xFFFFFFFF), a_desc_lo, pipeline_state.stage, 32, 32
                                ),
                            )
                            txl.assign(
                                b_desc_base_lo,
                                txl.gpu_warp_shuffle(
                                    txl.uint32(0xFFFFFFFF), b_desc_lo, pipeline_state.stage, 32, 32
                                ),
                            )
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                with txl.unroll(
                                    0, kernel_config.block_k // umma_block_k
                                ) as umma_k_block_idx:
                                    with txl.unroll(0, num_sfa_utccp_chunks) as sfa_chunk_idx, txl.if_(
                                        sfa_chunk_idx * 128 < get_valid_m_true
                                    ), txl.then_():
                                        # A chunk past the task's N is read by no MMA: the source copies it every
                                        # k block, and two copies of the same columns are not pipelined (PTX ISA
                                        # 9.7.18.6.2), so the port copies only the chunks the MMA reads (records/mega_moe/plan.md).
                                        txl.assign(
                                            desc_sf,
                                            replace_smem_desc_addr(
                                                desc_sf,
                                                smem_sfa.ptr_to(
                                                    [
                                                        pipeline_state.stage,
                                                        umma_k_block_idx * sf_block_m
                                                        + sfa_chunk_idx * 128,
                                                    ]
                                                ),
                                            ),
                                        )
                                        utccp_copy(sfa_tmem_col + sfa_chunk_idx * 4, desc_sf)
                                    with txl.unroll(0, num_sfb_utccp_chunks) as sfb_chunk_idx:
                                        txl.assign(
                                            desc_sf,
                                            replace_smem_desc_addr(
                                                desc_sf,
                                                smem_sfb.ptr_to(
                                                    [
                                                        pipeline_state.stage,
                                                        umma_k_block_idx * kernel_config.block_n
                                                        + sfb_chunk_idx * 128,
                                                    ]
                                                ),
                                            ),
                                        )
                                        utccp_copy(sfb_tmem_col + sfb_chunk_idx * 4, desc_sf)
                                    with txl.unroll(0, umma_block_k // umma_k) as k_idx:
                                        txl.assign(
                                            runtime_desc_i,
                                            (
                                                make_runtime_instr_desc_with_sf_id(
                                                    txl.if_then_else(
                                                        has_shared, desc_i_active, desc_i
                                                    ),
                                                    k_idx,
                                                    k_idx,
                                                )
                                            ),
                                        )
                                        txl.assign(
                                            desc_a,
                                            advance_umma_desc_lo(
                                                desc_a,
                                                a_desc_base_lo,
                                                umma_k_block_idx
                                                * umma_block_k
                                                * kernel_config.load_block_m,
                                                k_idx * umma_k,
                                            ),
                                        )
                                        txl.assign(
                                            desc_b,
                                            advance_umma_desc_lo(
                                                desc_b,
                                                b_desc_base_lo,
                                                umma_k_block_idx
                                                * umma_block_k
                                                * kernel_config.load_block_n,
                                                k_idx * umma_k,
                                            ),
                                        )
                                        # kind::mxf8f6f4/scale_vec::1X from the
                                        # (f32, e2m1, e4m3, e8m0, e8m0) dtypes; the
                                        # instruction A slot carries desc_b (B^T*A).
                                        txl.ptx[
                                            f"tcgen05.mma.cta_group::{kernel_config.num_ctas_per_cluster}.kind::mxf8f6f4.block_scale.scale_vec::1X"
                                        ](
                                            txl.cast(accum_stage_idx * umma_n, "uint32"),
                                            desc_b,
                                            desc_a,
                                            runtime_desc_i,
                                            txl.cast(sfb_tmem_col, "uint32"),
                                            txl.cast(sfa_tmem_col, "uint32"),
                                            txl.Or(
                                                k_block_idx > txl.int32(0),
                                                txl.Or(umma_k_block_idx > 0, k_idx > 0),
                                            ),
                                        )
                                    # The next UMMA sub-block overwrites these fixed
                                    # scale-factor columns. MMA -> CP is not an
                                    # implicit TCGEN pipeline, so order that reuse
                                    # without draining the outer K-block pipeline.
                                    with (
                                        txl.if_(
                                            umma_k_block_idx + 1
                                            < (kernel_config.block_k // umma_block_k)
                                        ),
                                        txl.then_(),
                                    ):
                                        txl.ptx.tcgen05.fence__before_thread_sync()
                            txl.cuda.warp_sync()
                            empty_barrier_arrive_current(k_block_idx == num_k_blocks - txl.int32(1))
                            advance_pipeline()
                        # The MMA returns its read of the task slot, and both CTAs' load reads it took with the
                        # last operand_ready, with one release arrive; a commit releases no thread access.
                        # Its own read and CTA 0's two loads' reads are three shares, CTA 1's loads' two.
                        # The source has no such arrival (records/mega_moe/plan.md).
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(
                                task_free,
                                task_slot_stage,
                                at=(task_slot_stage,),
                                owns=task_share(task_slot_stage) * 3 + task_share(task_slot_stage, cta=1) * 2,
                            )
                        txl.cuda.warp_sync()
                with mk.task("mma_projection", 0):
                    # The source's last tmem_empty wait: the last task's epilogue returns its accumulator.
                    with txl.if_(has_accum_task != txl.int32(0)), txl.then_():
                        mk.take(
                            accumulator_free,
                            accum_stage_idx,
                            at=(accum_stage_idx, accum_phase),
                            owns=accumulator(accum_stage_idx),
                        )
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        mk.give(launcher, 2010, owns=accumulator(accum_stage_idx))
                    # The scale-factor columns stay with the MMA to the end: no later item takes them, and the
                    # warp never waits for its last MMAs' reads of them (the deallocation's M-life check does).

        def reserved():
            init_gemm_context()
            with txl.if_(cta_idx_in_cluster == 0), txl.then_():
                sched_state.init(0)
                txl.assign(sched_publish_seq, txl.int32(0))
                txl.assign(sched_slot_held, txl.int32(0))
                if has_shared:
                    # Shared expert L1 tasks do not depend on dispatch, so they
                    # are enumerated first and fill the EP-dispatch bubble.
                    producer_shared_mainloop(
                        block_phase_shared_l1,
                        workspace_shared_l1_task_count.ptr_to([0]),
                        num_shared_l1_clusters,
                        shared_l1_shape_n,
                        shared_l1_shape_k,
                    )
                # Wait dispatch's results
                scheduler_fetch_expert_recv_count()
                # Generate routed tasks. Keep the original wait -> claim -> publish
                # ordering: `get_next_task()` advances global task counters and must
                # not run before the schedule slot is released by consumers.
                txl.assign(sched_task_valid, txl.int32(1))
                with txl.while_(sched_task_valid != txl.int32(0)):
                    sched_wait_free()
                    producer_get_next_task()
                    with txl.if_(sched_task_valid != txl.int32(0)), txl.then_():
                        producer_publish_task()
                if has_shared:
                    # Shared expert L2 tasks depend on SharedLinear1 completion.
                    producer_shared_mainloop(
                        block_phase_shared_l2,
                        workspace_shared_l2_task_count.ptr_to([0]),
                        num_shared_l2_clusters,
                        shared_l2_shape_n,
                        shared_l2_shape_k,
                    )
                # Sentinel
                sched_wait_free()
                with txl.unroll(0, 8) as task_reg_idx:
                    txl.ptx.mov.b32(task_info_regs[task_reg_idx], txl.uint32(0))
                producer_publish_task()

        def epilogue(role_warp_idx, role_thread_idx):
            init_gemm_context()
            activation_values = txl.alloc_local((num_atoms_per_store, 2, 2), "float32")
            amax_values = txl.alloc_local((num_atoms_per_store, 2), "float32")
            thread_local_amax = txl.alloc_local((2,), "float32")
            values = txl.alloc_local((8,), "uint32")
            epilogue_fp8_packed = txl.alloc_local((1,), "uint32")
            weights = txl.alloc_local((2,), "float32")
            wp_amax = txl.alloc_local((2,), "float32")
            sf = txl.alloc_local((2,), "float32")
            sf_inv = txl.alloc_local((2,), "float32")
            scaled_pair = txl.alloc_local((1,), "uint64")
            scaled_values = txl.alloc_local((2,), "float32")
            scaled_bits = txl.alloc_local((2,), "uint32")
            scale_exponents = txl.alloc_local((2,), "int32")
            scaled_upper = txl.alloc_local((1,), "uint64")
            scaled_lower = txl.alloc_local((1,), "uint64")
            epilogue_bf16_packed = txl.alloc_local((4,), "uint32")
            tmem_addr = txl.local_scalar("uint32")
            reduced = txl.alloc_local((num_uint4_per_lane * num_elems_per_uint4, 2), "float32")
            # The route slot each combine load stage holds; read only by markers.
            combine_stage_slot = txl.alloc_local((2,), "int32")
            with mk.task("tmem_base_read", role_warp_idx):
                mk.take(launcher, 9101, owns=R(tmem_ptr_in_smem[0:1]))
                load_shared_u32(tmem_allocated, tmem_ptr_in_smem.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(tmem_allocated == txl.uint32(0))
            epilogue_warp_idx = role_warp_idx
            epilogue_warp_idx_u32 = txl.cast(epilogue_warp_idx, "uint32")
            txl.assign(epilogue_wg_idx, txl.cast(epilogue_warp_idx_u32 // txl.uint32(4), "int32"))
            warp_idx_in_wg = txl.cast(epilogue_warp_idx_u32 % txl.uint32(4), "int32")
            # The CTA's scatter share, before the barrier that every epilogue thread passes before its first
            # scatter store.
            with txl.if_(role_thread_idx == 0), txl.then_():
                with mk.task("epilogue_scatter_bf16", sm_idx):
                    mk.take(launcher, 5620, owns=combine_share())
            # The barrier joins every lane's read of the TMEM base before any lane returns it.
            with mk.task("tmem_base_read", role_warp_idx):
                sync_unaligned(
                    dispatch_with_epilogue_sync_barrier_idx,
                    kernel_config.num_dispatch_threads + kernel_config.num_epilogue_threads,
                )
                mk.give(launcher, 9101, owns=R(tmem_ptr_in_smem[0:1]))
            sched_state.init(0)
            accum_state.init(0)
            # The operand pipeline's position, for the stage reclaim after the loop.
            epilogue_k_blocks = txl.local_scalar("int32", init=txl.int32(0))
            # The amax slots and the CD region go from each task's end to the next task's `epilogue_cd` item.
            with mk.task("epilogue_cd", 0):
                mk.take(launcher, 5900, owns=all_amax_slots() + cd_region() + counter_words())
            txl.assign(consumer_task_seq, txl.int32(-1))
            with txl.while_(True):
                txl.assign(consumer_task_seq, consumer_task_seq + 1)
                consumer_get_next_task(
                    "epilogue_accumulator", (consumer_task_seq, epilogue_warp_idx)
                )
                consumer_bind_task_args()
                with txl.if_(block_phase == txl.int32(0)), txl.then_():
                    txl.break_()
                txl.assign(accum_stage_idx, accum_state.stage)
                txl.assign(accum_phase, accum_state.phase)
                accum_state.advance()
                txl.assign(
                    epilogue_k_blocks,
                    epilogue_k_blocks
                    + txl.cast(
                        txl.cast(shape_k, "uint32") // txl.uint32(kernel_config.block_k), "int32"
                    ),
                )
                with mk.task("epilogue_accumulator", (consumer_task_seq, epilogue_warp_idx)):
                    reader_region = accumulator_warp(
                        accum_stage_idx, epilogue_wg_idx, warp_idx_in_wg
                    )
                    # Every warp reads the block's top-k weights; warp 0 also keeps its CTA's share of the
                    # routed L1 block and the route metadata, which its elected thread hands on (records/mega_moe/plan.md).
                    lead_warp = epilogue_warp_idx == 0
                    mk.take(
                        accumulator_ready,
                        accum_stage_idx,
                        at=(accum_stage_idx, accum_phase),
                        owns=reader_region
                        + l1_topk_weights_block()
                        + route_metadata(txl.Or(lead_warp, block_phase != txl.int32(1)))
                        + ring_inputs(lead_warp),
                    )
                    txl.ptx.tcgen05.fence__after_thread_sync()
                # Now we can release the task
                scheduler_release_task_info((consumer_task_seq, epilogue_warp_idx))
                # Match DeepGEMM's `ptx::exchange(..., 0)`: all lanes have the same
                # scheduler result, but broadcasting it lets the CUDA compiler treat
                # the valid-row early exit as warp-uniform instead of divergent.
                txl.assign(
                    valid_m,
                    txl.gpu_warp_shuffle(txl.uint32(0xFFFFFFFF), valid_m, txl.int32(0), 32, 32),
                )
                txl.assign(ring_block_idx, pool_block_idx % num_ring_blocks)
                if has_shared:
                    txl.assign(
                        block_idx,
                        txl.Select(block_phase > txl.int32(2), pool_block_idx, ring_block_idx),
                    )
                else:
                    txl.assign(block_idx, ring_block_idx)
                # `ring_m_idx` addresses the reusable ring buffers; the L1 store
                # destination row uses `block_idx`, which for shared tasks is the
                # absolute (non-ring) pool block (impls .cuh:981-982).
                txl.assign(ring_m_idx, ring_block_idx * kernel_config.block_m)
                txl.assign(pool_m_idx, pool_block_idx * kernel_config.block_m)
                txl.assign(
                    n_block_idx,
                    n_cluster_idx * 2
                    + txl.Select(cta_idx_in_cluster == 0, txl.int32(0), txl.int32(1)),
                )
                valid_rows_in_wg = txl.max(
                    txl.min(valid_m - epilogue_wg_idx * wg_block_m, wg_block_m), txl.int32(0)
                )
                if has_shared:
                    l1_task = txl.Or(
                        block_phase == txl.int32(1), block_phase == txl.int32(block_phase_shared_l1)
                    )
                else:
                    l1_task = block_phase == txl.int32(1)
                joined_at = (epilogue_full_sync_barrier_idx,)
                with mk.task("epilogue_cd", consumer_task_seq):
                    mk.give(launcher, 5200, owns=all_amax_slots() + cd_split(l1_task, True))

                with txl.if_(
                    txl.if_then_else(
                        has_shared,
                        txl.Or(
                            (block_phase == txl.int32(1)),
                            (block_phase == txl.int32(block_phase_shared_l1)),
                        ),
                        (block_phase == txl.int32(1)),
                    )
                ):
                    with txl.then_():
                        # Shared L1 writes a full-size (non-ring) buffer, so it has
                        # no ring handshake to wait on (impls .cuh:988-993).
                        # The warpgroup's rows of the task's output columns: the previous wave's L2 readers
                        # return them through the L2-empty word, whose launch value roots the first wave; shared
                        # L1 writes a full-size buffer once (records/mega_moe/plan.md, Launcher use).
                        # The L2-empty wait is a Counter take: it runs in the `epilogue_cd` item, which holds the
                        # words' share; each warpgroup's first item takes its rows from there (same threads).
                        with mk.task("epilogue_cd", consumer_task_seq):
                            if has_shared:
                                with txl.if_(block_phase <= txl.int32(2)):
                                    with txl.then_():
                                        epilogue_wait_l2_empty()
                                    with txl.else_():
                                        mk.take(launcher, 6300, owns=cd_item_rows())
                            else:
                                epilogue_wait_l2_empty()
                            mk.give(launcher, 5310, owns=l1_output_rows(epilogue_wg_idx))
                        with mk.task("epilogue_store", (consumer_task_seq, 0, epilogue_wg_idx)):
                            mk.take(launcher, 5900, owns=(wg_amax_slots(epilogue_wg_idx),))
                            mk.take(launcher, 5310, owns=l1_output_rows(epilogue_wg_idx))
                        txl.assign(n_idx, n_block_idx * l1_out_block_n)
                        # Declared outside the `for s` loop so the per-32-rows weight cache persists
                        # across store iters. When wg_block_m is not a multiple of 32 (e.g., 48 for
                        # block_m=96) the load gate `(j*atom_m) % 32 == 0` fires at a different
                        # rhythm than the s loop, so resetting per-s would leave the cache zero on
                        # iterations between loads. Upstream 559d79f defaults the weight
                        # to 1.0f (weightless shared-expert path multiplies by 1).
                        stored_cached_weight = txl.local_scalar("float32", init=txl.float32(1.0))

                        def l1_store_pieces(k, on=True):
                            """Store k's stage and output rows; empty when k < 0. The issuing lane's bulk group
                            carries them from the store to the wait that completes it (records/mega_moe/plan.md)."""
                            live = (k >= 0) if not isinstance(k, int) else txl.bool(k >= 0)
                            if isinstance(on, bool):
                                on = txl.bool(on)
                            rows = txl.Select(txl.And(live, on), kernel_config.store_block_m, 0)
                            cd_map = txl.if_then_else(
                                has_shared,
                                txl.Select(
                                    block_phase > txl.int32(2),
                                    txl.address_of(tensor_map_shared_l1_output),
                                    txl.address_of(tensor_map_l1_output),
                                ),
                                txl.address_of(tensor_map_l1_output),
                            )
                            cd_row = txl.if_then_else(
                                has_shared, block_idx * kernel_config.block_m, ring_m_idx
                            )
                            cd_row = (
                                cd_row
                                + epilogue_wg_idx * wg_block_m
                                + txl.max(k, 0) * kernel_config.store_block_m
                            )
                            stage = (k + num_tma_store_stages) % num_tma_store_stages
                            return (
                                W(smem_cd_l1[stage, epilogue_wg_idx, 0:rows, 0:l1_out_block_n]),
                                W(
                                    tensor_map(
                                        cd_map,
                                        (n_idx, n_idx + l1_out_block_n),
                                        (cd_row, cd_row + rows),
                                    )
                                ),
                            )

                        num_l1_stores = wg_block_m // kernel_config.store_block_m

                        def store_chain(s):
                            """What store item s hands the next item at its turn: the amax slots, the SF bytes,
                            every output row but the store in flight, and the stage it wrote."""
                            return (
                                (wg_amax_slots(epilogue_wg_idx), l1_output_rows(epilogue_wg_idx)[1])
                                + tuple(
                                    l1_store_pieces(k, s - 1 != k)[1] for k in range(num_l1_stores)
                                )
                                + (l1_store_pieces(s)[0],)
                            )

                        l1_store_count = txl.min(
                            wg_block_m // kernel_config.store_block_m,
                            (valid_rows_in_wg + kernel_config.store_block_m - 1)
                            // kernel_config.store_block_m,
                        )
                        with txl.serial(
                            0, wg_block_m // kernel_config.store_block_m, unroll=True
                        ) as s:
                            with (
                                txl.if_(s * kernel_config.store_block_m >= valid_rows_in_wg),
                                txl.then_(),
                            ):
                                with mk.task(
                                    "epilogue_accumulator", (consumer_task_seq, epilogue_warp_idx)
                                ):
                                    reader_region = accumulator_warp(
                                        accum_stage_idx, epilogue_wg_idx, warp_idx_in_wg
                                    )
                                    # Orders this lane's TMEM loads before its arrival; the original has no fence (records/mega_moe/plan.md).
                                    txl.ptx.tcgen05.fence__before_thread_sync()
                                    mk.give(
                                        accumulator_free,
                                        accum_stage_idx,
                                        at=(accum_stage_idx,),
                                        owns=reader_region,
                                    )
                                txl.break_()
                            with txl.unroll(0, num_atoms_per_store) as i:
                                j = s * num_atoms_per_store + i
                                # Shared experts are unweighted: the gather is skipped
                                # and `stored_cached_weight` stays 1.0 (impls .cuh:1017).
                                with (
                                    txl.if_(
                                        txl.And(
                                            (j * atom_m) % 32 == 0,
                                            txl.if_then_else(
                                                has_shared, block_phase <= txl.int32(2), True
                                            ),
                                        )
                                    ),
                                    txl.then_(),
                                ):
                                    # Lanes whose row falls past wg_block_m must skip the load — the
                                    # warp-shuffle source lanes below are always < wg_block_m, so leaving
                                    # OOB lanes' stored_cached_weight stale is fine. (Matches upstream's
                                    # runtime guard for non-32-aligned wg_block_m.)
                                    with txl.if_(wg_block_m % 32 == 0):
                                        with txl.then_():
                                            with mk.task(
                                                "epilogue_accumulator",
                                                (consumer_task_seq, epilogue_warp_idx),
                                            ):
                                                l1_topk_weight_ptr = l1_topk_weights.ptr_to(
                                                    [
                                                        ring_m_idx
                                                        + epilogue_wg_idx * wg_block_m
                                                        + j * atom_m
                                                        + lane_idx
                                                    ]
                                                )
                                                load_f32(stored_cached_weight, l1_topk_weight_ptr)
                                        with txl.else_():
                                            with (
                                                txl.if_(
                                                    txl.cast(j * atom_m + lane_idx, "uint32")
                                                    < txl.uint32(wg_block_m)
                                                ),
                                                txl.then_(),
                                            ):
                                                with mk.task(
                                                    "epilogue_accumulator",
                                                    (consumer_task_seq, epilogue_warp_idx),
                                                ):
                                                    l1_topk_weight_ptr = l1_topk_weights.ptr_to(
                                                        [
                                                            ring_m_idx
                                                            + epilogue_wg_idx * wg_block_m
                                                            + j * atom_m
                                                            + lane_idx
                                                        ]
                                                    )
                                                    load_f32(
                                                        stored_cached_weight, l1_topk_weight_ptr
                                                    )
                                txl.ptx.mov.b32(
                                    weights[0],
                                    txl.gpu_warp_shuffle(
                                        txl.uint32(0xFFFFFFFF),
                                        stored_cached_weight,
                                        (j * atom_m) % 32 + (lane_idx % 4) * 2,
                                        32,
                                        32,
                                    ),
                                )
                                txl.ptx.mov.b32(
                                    weights[1],
                                    txl.gpu_warp_shuffle(
                                        txl.uint32(0xFFFFFFFF),
                                        stored_cached_weight,
                                        (j * atom_m) % 32 + (lane_idx % 4) * 2 + 1,
                                        32,
                                        32,
                                    ),
                                )
                                with mk.task(
                                    "epilogue_accumulator", (consumer_task_seq, epilogue_warp_idx)
                                ):
                                    txl.assign(
                                        tmem_addr,
                                        txl.cast(
                                            accum_stage_idx * umma_n
                                            + epilogue_wg_idx * wg_block_m
                                            + j * atom_m,
                                            "uint32",
                                        ),
                                    )
                                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x1.b32"](
                                        values[0],
                                        values[1],
                                        values[2],
                                        values[3],
                                        txl.uint32(tmem_addr),
                                    )
                                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x1.b32"](
                                        values[4],
                                        values[5],
                                        values[6],
                                        values[7],
                                        txl.uint32(
                                            txl.bitwise_or(tmem_addr, txl.uint32(0x00100000))
                                        ),
                                    )
                                    fence_view_async_tmem_load()
                                with txl.if_(j == wg_block_m // atom_m - 1), txl.then_():
                                    with mk.task(
                                        "epilogue_accumulator",
                                        (consumer_task_seq, epilogue_warp_idx),
                                    ):
                                        reader_region = accumulator_warp(
                                            accum_stage_idx, epilogue_wg_idx, warp_idx_in_wg
                                        )
                                        # Orders this lane's TMEM loads before its arrival; the original has no fence (records/mega_moe/plan.md).
                                        txl.ptx.tcgen05.fence__before_thread_sync()
                                        mk.give(
                                            accumulator_free,
                                            accum_stage_idx,
                                            at=(accum_stage_idx,),
                                            owns=reader_region,
                                        )
                                with txl.unroll(0, 2) as k:
                                    activation_pair_store(
                                        activation_values,
                                        i,
                                        k,
                                        uint32_bits_to_float(values[k * 4]),
                                        uint32_bits_to_float(values[k * 4 + 1]),
                                        uint32_bits_to_float(values[k * 4 + 2]),
                                        uint32_bits_to_float(values[k * 4 + 3]),
                                        weights[0],
                                        weights[1],
                                    )
                                txl.ptx.mov.b32(thread_local_amax[0], txl.float32(0.0))
                                txl.ptx.mov.b32(thread_local_amax[1], txl.float32(0.0))
                                with txl.unroll(0, 2) as k:
                                    txl.ptx.mov.b32(
                                        thread_local_amax[0],
                                        txl.max(
                                            thread_local_amax[0],
                                            txl.fabs(activation_values[i, k, 0]),
                                        ),
                                    )
                                    txl.ptx.mov.b32(
                                        thread_local_amax[1],
                                        txl.max(
                                            thread_local_amax[1],
                                            txl.fabs(activation_values[i, k, 1]),
                                        ),
                                    )
                                txl.ptx.mov.b32(amax_values[i, 0], thread_local_amax[0])
                                txl.ptx.mov.b32(amax_values[i, 1], thread_local_amax[1])
                                warp_reduce_max_4(amax_values, i, 0)
                                warp_reduce_max_4(amax_values, i, 1)
                                with txl.if_(lane_idx < 4), txl.then_():
                                    amax_reduction_idx = (
                                        epilogue_warp_idx * (kernel_config.store_block_m // 2)
                                        + i * (atom_m // 2)
                                        + lane_idx
                                    ) * 2
                                    with mk.task(
                                        "epilogue_store", (consumer_task_seq, s, epilogue_wg_idx)
                                    ):
                                        # Lanes 0..3 write the warp's eight adjacent floats.
                                        txl.ptx.st.shared.v2.f32(
                                            smem_amax_reduction.ptr_to([amax_reduction_idx]),
                                            amax_values[i, 0],
                                            amax_values[i, 1],
                                        )
                                txl.cuda.warp_sync()
                            tma_stage_idx = s % num_tma_store_stages
                            store_issuer = txl.And(warp_idx_in_wg == 0, lane_idx == 0)
                            with mk.task("epilogue_store", (consumer_task_seq, s, epilogue_wg_idx)):
                                # The wait completes store s - 2, which used this stage; the task's first two
                                # stores take theirs from the Launcher (records/mega_moe/plan.md, Launcher use).
                                # Only the issuing warp has bulk groups; the others' waits complete nothing.
                                with txl.if_(
                                    txl.And(warp_idx_in_wg == 0, s >= num_tma_store_stages)
                                ):
                                    with txl.then_():
                                        mk.take(
                                            cd_stored,
                                            0,
                                            at=(1,),
                                            owns=l1_store_pieces(s - 2, store_issuer),
                                        )
                                    with txl.else_():
                                        tma_store_wait(1)
                                with txl.if_(s < num_tma_store_stages), txl.then_():
                                    mk.take(launcher, 5200, owns=l1_store_pieces(s)[0])
                            with mk.task("epilogue_store", (consumer_task_seq, s, epilogue_wg_idx)):
                                # Each warp's amax writes before its partner's reads: Tile-internal, one use
                                # per item.
                                txl.ptx.bar.sync(
                                    txl.uint32(epilogue_wg_sync_barrier_start_idx + epilogue_wg_idx),
                                    txl.uint32(128),
                                )
                                with txl.unroll(0, num_atoms_per_store) as i:
                                    j = s * num_atoms_per_store + i
                                    amax_reduction_idx = (
                                        (epilogue_warp_idx ^ 1) * (kernel_config.store_block_m // 2)
                                        + i * (atom_m // 2)
                                        + (lane_idx % 4)
                                    ) * 2
                                    txl.ptx.ld.shared.v2.f32(
                                        wp_amax[0],
                                        wp_amax[1],
                                        smem_amax_reduction.ptr_to([amax_reduction_idx]),
                                    )
                                    txl.ptx.mov.b32(
                                        amax_values[i, 0], txl.max(amax_values[i, 0], wp_amax[0])
                                    )
                                    txl.ptx.mov.b32(
                                        amax_values[i, 1], txl.max(amax_values[i, 1], wp_amax[1])
                                    )
                                    get_e4m3_sf_and_sf_inv(
                                        sf,
                                        sf_inv,
                                        scaled_pair,
                                        scaled_values,
                                        scaled_bits,
                                        scale_exponents,
                                        amax_values[i, 0],
                                        amax_values[i, 1],
                                    )
                                    scale_pack_fp8x4_e4m3(
                                        epilogue_fp8_packed,
                                        scaled_upper,
                                        scaled_lower,
                                        activation_values[i, 0, 0],
                                        activation_values[i, 0, 1],
                                        activation_values[i, 1, 0],
                                        activation_values[i, 1, 1],
                                        sf_inv[0],
                                        sf_inv[1],
                                    )
                                    row = lane_idx
                                    col = warp_idx_in_wg
                                    smem_ptr = smem_cd_l1.ptr_to(
                                        [
                                            tma_stage_idx,
                                            epilogue_wg_idx,
                                            i * atom_m + row,
                                            (col ^ (row // 2)) * num_bank_group_bytes,
                                        ]
                                    )
                                    sm100_u8x4_stsm_t_copy(epilogue_fp8_packed[0], smem_ptr)
                                    with (
                                        txl.if_(txl.And(warp_idx_in_wg % 2 == 0, lane_idx < 4)),
                                        txl.then_(),
                                    ):
                                        # Factored form of upstream 891d57b: token_base_idx is < BLOCK_M so
                                        # `m_block_idx * BLOCK_M` factors out as `m_block_idx * SF_BLOCK_M`
                                        # past `transform_sf_token_idx` (which is bitwise-independent in
                                        # that range). `lane_idx * 2` only touches bits 0..2 of the input
                                        # (token_base_idx is a multiple of atom_m=8), so its contribution
                                        # collapses to a constant `lane_idx * 8` (= `(lane_idx*2) << 2`).
                                        # Eliminates one mul + the residual modulo work in the original
                                        # composed form.
                                        token_base_idx = (
                                            epilogue_wg_idx * wg_block_m
                                            + s * kernel_config.store_block_m
                                            + i * atom_m
                                        )
                                        sf_pool_token_idx = (
                                            txl.cast(block_idx, "uint64") * txl.uint64(sf_block_m)
                                            + txl.cast(
                                                transform_sf_token_idx(token_base_idx), "uint64"
                                            )
                                            + txl.cast(lane_idx, "uint64") * txl.uint64(8)
                                        )
                                        # Shared tasks write the full-size shared L2 SF
                                        # plane, which has its own MN stride and base
                                        # (impls .cuh:1134-1136). Selecting the base as a
                                        # byte delta keeps this a single address select
                                        # feeding one pair of stores, as in the source.
                                        if has_shared:
                                            mn_stride = txl.Select(
                                                block_phase > txl.int32(2),
                                                txl.uint64(num_max_shared_sf_tokens * 4),
                                                txl.uint64(workspace_layout.num_sf_ring_tokens * 4),
                                            )
                                        else:
                                            mn_stride = txl.uint64(
                                                workspace_layout.num_sf_ring_tokens * 4
                                            )
                                        k_idx = n_block_idx * 2 + warp_idx_in_wg // 2
                                        k_uint_idx = k_idx // 4
                                        byte_idx = k_idx % 4
                                        sf_addr = (
                                            txl.cast(k_uint_idx, "uint64") * mn_stride
                                            + sf_pool_token_idx * txl.uint64(4)
                                            + txl.cast(byte_idx, "uint64")
                                        )
                                        if has_shared:
                                            # Signed byte delta to the shared L2 SF plane,
                                            # which sits *before* the routed ring in the
                                            # symm buffer. Keeps the destination a single
                                            # address select feeding one pair of stores.
                                            sf_addr = txl.cast(sf_addr, "int64") + txl.Select(
                                                block_phase > txl.int32(2),
                                                txl.int64(
                                                    symm_buffer_layout.shared_l2_sf_offset
                                                    - symm_buffer_layout.l2_sf_offset
                                                ),
                                                txl.int64(0),
                                            )
                                        sf_bits = float_bits(sf[0])
                                        sf_bits_hi = float_bits(sf[1])
                                        store_global_u8(
                                            l2_sf_buffer.ptr_to([sf_addr]),
                                            txl.cast(
                                                txl.shift_right(sf_bits, txl.uint32(23)), "uint8"
                                            ),
                                        )
                                        store_global_u8(
                                            l2_sf_buffer.ptr_to(
                                                [
                                                    sf_addr
                                                    + txl.if_then_else(
                                                        has_shared, txl.int64(16), txl.uint64(16)
                                                    )
                                                ]
                                            ),
                                            txl.cast(
                                                txl.shift_right(sf_bits_hi, txl.uint32(23)), "uint8"
                                            ),
                                        )
                                txl.cuda.warp_sync()
                                mk.give(
                                    store_turn,
                                    s,
                                    at=(epilogue_wg_sync_barrier_start_idx + epilogue_wg_idx,),
                                    owns=store_chain(s),
                                )
                            with mk.task(
                                "epilogue_store", (consumer_task_seq, s + 1, epilogue_wg_idx)
                            ):
                                mk.take(
                                    store_turn,
                                    s,
                                    at=(epilogue_wg_sync_barrier_start_idx + epilogue_wg_idx,),
                                    owns=store_chain(s),
                                )
                            with (
                                txl.if_((warp_idx_in_wg == 0) & txl.cuda.elect_sync() != 0),
                                txl.then_(),
                            ):
                                with mk.task(
                                    "epilogue_store", (consumer_task_seq, s + 1, epilogue_wg_idx)
                                ):
                                    tma_store_fence()
                                    sm90_tma_store_2d_copy_select(
                                        smem_cd_l1.ptr_to([tma_stage_idx, epilogue_wg_idx, 0, 0]),
                                        tensor_map_l1_output,
                                        tensor_map_shared_l1_output,
                                        block_phase,
                                        n_idx,
                                        txl.if_then_else(
                                            has_shared,
                                            block_idx * kernel_config.block_m,
                                            ring_m_idx,
                                        )
                                        + epilogue_wg_idx * wg_block_m
                                        + s * kernel_config.store_block_m,
                                    )
                                    mk.give(cd_stored, 0, owns=l1_store_pieces(s))
                            txl.cuda.warp_sync()
                        store_issuer = txl.And(warp_idx_in_wg == 0, lane_idx == 0)
                        last_stores = l1_store_pieces(
                            l1_store_count - 1, store_issuer
                        ) + l1_store_pieces(l1_store_count - 2, store_issuer)
                        with mk.task("epilogue_store_drain", (consumer_task_seq, epilogue_wg_idx)):
                            # The last two stores; the loop stops at the warpgroup's valid rows. Each wait
                            # completes one store's group: the source's single `wait_group 0` completes both,
                            # and one take binds one group (records/mega_moe/plan.md).
                            with txl.if_(txl.And(warp_idx_in_wg == 0, l1_store_count > 0)):
                                with txl.then_():
                                    with txl.if_(l1_store_count > 1), txl.then_():
                                        mk.take(
                                            cd_stored,
                                            0,
                                            at=(1,),
                                            owns=l1_store_pieces(l1_store_count - 2, store_issuer),
                                        )
                                    mk.take(
                                        cd_stored,
                                        0,
                                        at=(0,),
                                        owns=l1_store_pieces(l1_store_count - 1, store_issuer),
                                    )
                                with txl.else_():
                                    tma_store_wait(0)
                        # The full epilogue barrier ends the task. Every warp hands warp 0 its top-k weights (warp
                        # 0's own: the ring block and route metadata too) and each warpgroup its output rows; warp
                        # 0's elected thread publishes and frees. Each warpgroup's next item takes its amax slots.
                        with mk.task(
                            "epilogue_accumulator", (consumer_task_seq, epilogue_warp_idx)
                        ):
                            mk.give(
                                epilogue_joined,
                                0,
                                at=joined_at,
                                owns=l1_topk_weights_block()
                                + route_metadata(epilogue_warp_idx == 0)
                                + ring_inputs(epilogue_warp_idx == 0),
                            )
                        with mk.task(
                            "epilogue_store", (consumer_task_seq, l1_store_count, epilogue_wg_idx)
                        ):
                            mk.give(
                                epilogue_joined,
                                0,
                                at=joined_at,
                                owns=(
                                    wg_amax_slots(epilogue_wg_idx),
                                    l1_output_rows(epilogue_wg_idx)[1],
                                )
                                + tuple(
                                    l1_store_pieces(
                                        k, txl.And(k != l1_store_count - 1, k != l1_store_count - 2)
                                    )[1]
                                    for k in range(num_l1_stores)
                                ),
                            )
                        with mk.task("epilogue_store_drain", (consumer_task_seq, epilogue_wg_idx)):
                            # The last two stores' stages go with the rows to the next `epilogue_cd` item.
                            mk.give(
                                epilogue_joined,
                                0,
                                at=joined_at,
                                owns=(last_stores[1], last_stores[3], last_stores[0], last_stores[2]),
                            )
                        publisher = epilogue_wg_idx == 0
                        next_item = ("epilogue_cd", consumer_task_seq + 1)
                        with mk.task("epilogue_cd", consumer_task_seq):
                            mk.give(
                                epilogue_joined,
                                0,
                                at=joined_at,
                                owns=cd_split(l1_task, False) + counter_words(),
                            )
                        with mk.task(*next_item):
                            mk.take(
                                epilogue_joined,
                                0,
                                at=joined_at,
                                owns=all_amax_slots()
                                + cd_region()
                                + counter_words()
                                + l1_publication(publisher),
                            )
                        with (
                            txl.if_((epilogue_warp_idx == 0) & txl.cuda.elect_sync() != 0),
                            txl.then_(),
                        ):
                            # Shared L1 only signals its own full-size consumer; it has
                            # no L1 ring slot to release (impls .cuh:1179-1189).
                            if has_shared:
                                with txl.if_(block_phase > txl.int32(2)):
                                    with txl.then_():
                                        publish_l2_columns(next_item, shared=True)
                                    with txl.else_():
                                        epilogue_signal_routed_l1_done(next_item)
                            else:
                                epilogue_signal_routed_l1_done(next_item)
                        txl.cuda.warp_sync()
                    with txl.else_():
                        # Shared L2 has no ring slot to release (impls .cuh:1194): its block returns to the
                        # Launcher, which nobody takes it from again. The source's relaxed increment releases
                        # nothing; the Counter's is a release (records/mega_moe/plan.md, Launcher use).
                        def free_l2_block():
                            # The block goes to the `epilogue_cd` item (same thread), which holds the words' share.
                            with mk.task(
                                "epilogue_accumulator", (consumer_task_seq, epilogue_warp_idx)
                            ):
                                mk.give(launcher, 6210, owns=l2_block_inputs())
                            with mk.task("epilogue_cd", consumer_task_seq):
                                mk.take(launcher, 6210, owns=l2_block_inputs())
                                mk.give(
                                    l2_freed,
                                    pool_block_idx,
                                    at=(
                                        ring_block_idx,
                                        (pool_block_idx // num_ring_blocks + 1)
                                        * (hidden // kernel_config.block_n),
                                    ),
                                    owns=l2_block_inputs(),
                                )

                        if has_shared:
                            with txl.if_(block_phase <= txl.int32(2)):
                                with txl.then_():
                                    with (
                                        txl.if_(
                                            (epilogue_warp_idx == 0) & txl.cuda.elect_sync() != 0
                                        ),
                                        txl.then_(),
                                    ):
                                        free_l2_block()
                                    txl.cuda.warp_sync()
                                with txl.else_():
                                    with (
                                        txl.if_(
                                            (epilogue_warp_idx == 0) & txl.cuda.elect_sync() != 0
                                        ),
                                        txl.then_(),
                                        mk.task(
                                            "epilogue_accumulator",
                                            (consumer_task_seq, epilogue_warp_idx),
                                        ),
                                    ):
                                        mk.give(launcher, 6200, owns=l2_block_inputs())
                        else:
                            with (
                                txl.if_((epilogue_warp_idx == 0) & txl.cuda.elect_sync() != 0),
                                txl.then_(),
                            ):
                                free_l2_block()
                            txl.cuda.warp_sync()
                        with mk.task("epilogue_store", (consumer_task_seq, 0, epilogue_wg_idx)):
                            mk.take(launcher, 5900, owns=(wg_amax_slots(epilogue_wg_idx),))
                        txl.assign(n_idx, n_block_idx * kernel_config.block_n)
                        with txl.serial(
                            0, wg_block_m // kernel_config.store_block_m, unroll=True
                        ) as s:
                            with (
                                txl.if_(s * kernel_config.store_block_m >= valid_rows_in_wg),
                                txl.then_(),
                            ):
                                with mk.task(
                                    "epilogue_accumulator", (consumer_task_seq, epilogue_warp_idx)
                                ):
                                    reader_region = accumulator_warp(
                                        accum_stage_idx, epilogue_wg_idx, warp_idx_in_wg
                                    )
                                    # Orders this lane's TMEM loads before its arrival; the original has no fence (records/mega_moe/plan.md).
                                    txl.ptx.tcgen05.fence__before_thread_sync()
                                    mk.give(
                                        accumulator_free,
                                        accum_stage_idx,
                                        at=(accum_stage_idx,),
                                        owns=reader_region,
                                    )
                                txl.break_()
                            with txl.unroll(0, num_atoms_per_store) as i:
                                j = s * num_atoms_per_store + i
                                with mk.task(
                                    "epilogue_accumulator", (consumer_task_seq, epilogue_warp_idx)
                                ):
                                    txl.assign(
                                        tmem_addr,
                                        txl.cast(
                                            accum_stage_idx * umma_n
                                            + epilogue_wg_idx * wg_block_m
                                            + j * atom_m,
                                            "uint32",
                                        ),
                                    )
                                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x1.b32"](
                                        values[0],
                                        values[1],
                                        values[2],
                                        values[3],
                                        txl.uint32(tmem_addr),
                                    )
                                    txl.ptx["tcgen05.ld.sync.aligned.16x256b.x1.b32"](
                                        values[4],
                                        values[5],
                                        values[6],
                                        values[7],
                                        txl.uint32(
                                            txl.bitwise_or(tmem_addr, txl.uint32(0x00100000))
                                        ),
                                    )
                                    fence_view_async_tmem_load()
                                with txl.if_(txl.And(i == 0, s > 0)), txl.then_():
                                    # The store turn: item s - 1's reads of the stage end before item s writes it.
                                    l2_turn_at = (
                                        epilogue_wg_sync_barrier_start_idx + epilogue_wg_idx,
                                    )
                                    l2_chain = (
                                        wg_amax_slots(epilogue_wg_idx),
                                        W(smem_cd_l2[epilogue_wg_idx, :]),
                                    )
                                    with mk.task(
                                        "epilogue_store",
                                        (consumer_task_seq, s - 1, epilogue_wg_idx),
                                    ):
                                        mk.give(store_turn, s, at=l2_turn_at, owns=l2_chain)
                                    with mk.task(
                                        "epilogue_store", (consumer_task_seq, s, epilogue_wg_idx)
                                    ):
                                        mk.take(store_turn, s, at=l2_turn_at, owns=l2_chain)
                                with (
                                    txl.if_(
                                        txl.And(
                                            s == wg_block_m // kernel_config.store_block_m - 1,
                                            i == kernel_config.store_block_m // atom_m - 1,
                                        )
                                    ),
                                    txl.then_(),
                                ):
                                    with mk.task(
                                        "epilogue_accumulator",
                                        (consumer_task_seq, epilogue_warp_idx),
                                    ):
                                        reader_region = accumulator_warp(
                                            accum_stage_idx, epilogue_wg_idx, warp_idx_in_wg
                                        )
                                        # Orders this lane's TMEM loads before its arrival; the original has no fence (records/mega_moe/plan.md).
                                        txl.ptx.tcgen05.fence__before_thread_sync()
                                        mk.give(
                                            accumulator_free,
                                            accum_stage_idx,
                                            at=(accum_stage_idx,),
                                            owns=reader_region,
                                        )
                                txl.ptx.mov.b32(
                                    epilogue_bf16_packed[0],
                                    cast_into_bf16_and_pack(
                                        uint32_bits_to_float(values[0]),
                                        uint32_bits_to_float(values[1]),
                                    ),
                                )
                                txl.ptx.mov.b32(
                                    epilogue_bf16_packed[1],
                                    cast_into_bf16_and_pack(
                                        uint32_bits_to_float(values[2]),
                                        uint32_bits_to_float(values[3]),
                                    ),
                                )
                                txl.ptx.mov.b32(
                                    epilogue_bf16_packed[2],
                                    cast_into_bf16_and_pack(
                                        uint32_bits_to_float(values[4]),
                                        uint32_bits_to_float(values[5]),
                                    ),
                                )
                                txl.ptx.mov.b32(
                                    epilogue_bf16_packed[3],
                                    cast_into_bf16_and_pack(
                                        uint32_bits_to_float(values[6]),
                                        uint32_bits_to_float(values[7]),
                                    ),
                                )
                                row = lane_idx % 8
                                col = (epilogue_warp_idx % 2) * 4 + lane_idx // 8
                                l2_cd_elem_offset = l2_cd_swizzled_elem_offset(
                                    warp_idx_in_wg // 2, i * atom_m + row, col, row
                                )
                                smem_ptr = smem_cd_l2.ptr_to([epilogue_wg_idx, l2_cd_elem_offset])
                                with mk.task(
                                    "epilogue_store", (consumer_task_seq, s, epilogue_wg_idx)
                                ):
                                    # The task's first store takes the stage from the Launcher (records/mega_moe/plan.md, Launcher use).
                                    with txl.if_(txl.And(s == 0, i == 0)), txl.then_():
                                        mk.take(
                                            launcher, 5200, owns=W(smem_cd_l2[epilogue_wg_idx, :])
                                        )
                                    sm90_u32x4_stsm_t_copy(epilogue_bf16_packed, smem_ptr)
                            with mk.task("epilogue_store", (consumer_task_seq, s, epilogue_wg_idx)):
                                # The warps' stage writes before their partners' reads: Tile-internal.
                                txl.ptx.bar.sync(
                                    txl.uint32(epilogue_wg_sync_barrier_start_idx + epilogue_wg_idx),
                                    128,
                                )
                            row_in_atom = (warp_idx_in_wg * 2 + lane_idx // 16) % atom_m
                            bank_group_idx = lane_idx % 8
                            with txl.unroll(0, num_rows_per_warp) as j:
                                row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx // 16
                                m_idx_in_block = (
                                    epilogue_wg_idx * wg_block_m
                                    + s * kernel_config.store_block_m
                                    + row_in_store
                                )
                                with (
                                    txl.if_(
                                        txl.cast(m_idx_in_block, "uint32")
                                        < txl.cast(valid_m, "uint32")
                                    ),
                                    txl.then_(),
                                ):
                                    src_metadata_idx = pool_m_idx + m_idx_in_block
                                    # Shared output is rank-local: it goes straight to
                                    # this rank's slot `kNumTopk` at the local token
                                    # index, with no dispatch metadata lookup and no
                                    # NVLink hop (impls .cuh:1275-1284).
                                    with txl.if_(txl.And(has_shared, block_phase > txl.int32(2))):
                                        with txl.then_():
                                            txl.assign(
                                                dst_rank_idx_u32, txl.cast(rank_idx, "uint32")
                                            )
                                            txl.assign(
                                                dst_token_idx_u32,
                                                txl.cast(src_metadata_idx, "uint32"),
                                            )
                                            txl.assign(dst_topk_idx_u32, txl.uint32(num_topk))
                                        with txl.else_():
                                            # The warp's route rows came with its accumulator.
                                            with mk.task(
                                                "epilogue_accumulator",
                                                (consumer_task_seq, epilogue_warp_idx),
                                            ):
                                                load_global_u32(
                                                    dst_rank_idx_u32,
                                                    workspace_token_src_metadata.ptr_to(
                                                        [src_metadata_idx, 0]
                                                    ),
                                                )
                                                load_global_u32(
                                                    dst_token_idx_u32,
                                                    workspace_token_src_metadata.ptr_to(
                                                        [src_metadata_idx, 1]
                                                    ),
                                                )
                                                load_global_u32(
                                                    dst_topk_idx_u32,
                                                    workspace_token_src_metadata.ptr_to(
                                                        [src_metadata_idx, 2]
                                                    ),
                                                )
                                    dst_rank_idx = txl.cast(dst_rank_idx_u32, "int32")
                                    dst_token_base_offset = txl.cast(
                                        dst_topk_idx_u32, "uint64"
                                    ) * txl.uint64(
                                        workspace_layout.num_max_tokens_per_rank * hidden * 2
                                    ) + txl.cast(dst_token_idx_u32, "uint64") * txl.uint64(
                                        hidden * 2
                                    )
                                    dst_col_byte_offset = txl.cast(n_idx * 2, "uint64")
                                    lane_byte_offset = txl.cast((lane_idx % 16) * 16, "uint64")
                                    dst_ptr = (
                                        dst_token_base_offset
                                        + dst_col_byte_offset
                                        + lane_byte_offset
                                    )
                                    l2_cd_elem_offset = l2_cd_swizzled_elem_offset(
                                        (lane_idx % 16) // 8,
                                        row_in_store,
                                        bank_group_idx,
                                        row_in_atom,
                                    )
                                    smem_ptr = smem_cd_l2.ptr_to(
                                        [epilogue_wg_idx, l2_cd_elem_offset]
                                    )
                                    with mk.task(
                                        "epilogue_store", (consumer_task_seq, s, epilogue_wg_idx)
                                    ):
                                        lds128(smem_ptr, epilogue_bf16_packed)
                                    txl.assign(
                                        symm_rank_base,
                                        sym_buffer_base + txl.cast(symm_rank_offsets[0], "uint64"),
                                    )
                                    load_symm_rank_base(
                                        symm_rank_base, smem_symm_rank_bases, dst_rank_idx
                                    )
                                    dst_ptr = (
                                        txl.cast(symm_buffer_layout.combine_token_offset, "uint64")
                                        + dst_ptr
                                    )
                                    with mk.task("epilogue_scatter_bf16", sm_idx):
                                        stg128_symm(
                                            symm_rank_base,
                                            dst_ptr,
                                            epilogue_bf16_packed[0],
                                            epilogue_bf16_packed[1],
                                            epilogue_bf16_packed[2],
                                            epilogue_bf16_packed[3],
                                        )
                        returned = txl.Select(
                            valid_rows_in_wg > 0,
                            kernel_config.store_block_m * kernel_config.block_n,
                            0,
                        )
                        # The stage goes to the next `epilogue_cd` item at the full epilogue barrier.
                        stage_region = W(smem_cd_l2[epilogue_wg_idx, 0:returned])
                        l2_store_count = txl.min(
                            wg_block_m // kernel_config.store_block_m,
                            (valid_rows_in_wg + kernel_config.store_block_m - 1)
                            // kernel_config.store_block_m,
                        )
                        l2_last_item = (
                            consumer_task_seq,
                            txl.max(l2_store_count - 1, 0),
                            epilogue_wg_idx,
                        )
                        joined_at = (epilogue_full_sync_barrier_idx,)
                        with mk.task("epilogue_store", l2_last_item):
                            mk.give(
                                epilogue_joined,
                                0,
                                at=joined_at,
                                owns=(wg_amax_slots(epilogue_wg_idx), stage_region),
                            )
                        with mk.task(
                            "epilogue_accumulator", (consumer_task_seq, epilogue_warp_idx)
                        ):
                            # The last readers of the route metadata: the warp's lanes read their rows under
                            # divergent row guards and return them together, so they join first.
                            txl.cuda.warp_sync()
                            mk.give(launcher, 5610, owns=route_metadata())
                        with mk.task("epilogue_cd", consumer_task_seq):
                            mk.give(
                                epilogue_joined,
                                0,
                                at=joined_at,
                                owns=cd_split(l1_task, False) + counter_words(),
                            )
                        with mk.task("epilogue_cd", consumer_task_seq + 1):
                            mk.take(
                                epilogue_joined,
                                0,
                                at=joined_at,
                                owns=all_amax_slots() + cd_region() + counter_words(),
                            )
            # The last `epilogue_cd` item keeps the CD region for combine.
            # Combine reuses the operand stages' shared memory, whose last releases to operand_free no producer
            # takes. Thread 0 of each CTA's epilogue waits for each stage's last release, at the phase the next
            # producer round would, and returns its stage to the launcher before the grid barrier (records/mega_moe/plan.md).
            # The MMA read the stages through the async proxy and combine writes them generically: the observed
            # completions are bridged by one proxy fence before the return.
            with txl.if_(role_thread_idx == 0), txl.then_():
                with mk.task("epilogue_reclaim_stages", 0):
                    for stage in range(num_stages):
                        uses = txl.Select(
                            epilogue_k_blocks > stage,
                            (epilogue_k_blocks - stage + (num_stages - 1)) // num_stages,
                            0,
                        )
                        mk.take(
                            operand_free,
                            stage,
                            at=(stage, txl.bitwise_xor(txl.bitwise_and(uses, 1), 1)),
                            owns=activation_stage(stage) + weight_stage(stage),
                        )
                    tma_store_fence()
                    for stage in range(num_stages):
                        mk.give(
                            launcher,
                            7100 + stage,
                            owns=activation_stage(stage) + weight_stage(stage),
                        )
            txl.assign(epilogue_thread_idx, role_thread_idx)
            # Each thread's TMEM loads are fenced before the barrier that orders them before the deallocation;
            # the original has no fence here (records/mega_moe/plan.md).
            txl.ptx.tcgen05.fence__before_thread_sync()
            epilogue_nvlink_barrier_before_combine_reduce(epilogue_thread_idx, epilogue_warp_idx)
            # The grid barrier above includes every epilogue thread in both CTAs,
            # so no peer can still be accessing TMEM when warp 0 deallocates it.
            with txl.if_(epilogue_warp_idx == 0), txl.then_():
                txl.ptx[
                    f"tcgen05.dealloc.cta_group::{kernel_config.num_ctas_per_cluster}.sync.aligned.b32"
                ](txl.uint32(0), txl.uint32(num_tmem_cols))
            with mk.task("epilogue_cd", consumer_task_seq):
                counts_padding = W(smem_bytes[num_experts * 4 : smem_expert_count_size])
                mk.take(launcher, 5901, owns=(counts_padding,))
                mk.give(
                    combine_reuse, 0, at=reuse_at, owns=cd_region() + (counts_padding,) + counter_words()
                )
            with txl.if_(role_thread_idx == 0), txl.then_():
                with mk.task("epilogue_reclaim_stages", 0):
                    for stage in range(num_stages):
                        mk.take(launcher, 7100 + stage, owns=activation_stage(stage) + weight_stage(stage))
                        mk.give(combine_reuse, 0, at=reuse_at, owns=activation_stage(stage) + weight_stage(stage))
            with mk.task("combine_warp", (sm_idx, epilogue_warp_idx)):
                mk.take(combine_reuse, 0, at=reuse_at, owns=combine_slots(epilogue_warp_idx))
                mk.give(launcher, 9001, owns=combine_slots(epilogue_warp_idx))
            # The preceding grid barrier publishes every epilogue's generic
            # stores into the symmetric combine-token buffer.  Combine reads
            # those stores through TMA's async global proxy.
            txl.ptx.fence.proxy.async_.global_()
            # Combine also reuses the shared pool previously read by MMA and
            # written by dispatch, crossing the async/generic proxy boundary.
            tma_store_fence()
            txl.assign(
                combine_token_idx, sm_idx * kernel_config.num_epilogue_warps + epilogue_warp_idx
            )
            combine_state.init(0)
            combine_token_stride = kernel_config.num_sms * kernel_config.num_epilogue_warps

            def combine_store(token, store_chunk, on):
                """A chunk's output store: the staging slot it reads and the output it writes."""
                elems = txl.Select(on, num_chunk_bytes // 2, 0)
                start = txl.max(token, 0) * hidden + store_chunk * (num_chunk_bytes // 2)
                return (
                    W(
                        combine_chunks[
                            2:3,
                            epilogue_warp_idx : epilogue_warp_idx + 1,
                            0 : txl.Select(on, num_chunk_uint4, 0),
                            0:4,
                        ]
                    ),
                    W(y[start : start + elems]),
                )

            with txl.while_(txl.cast(combine_token_idx, "uint32") < txl.cast(num_tokens, "uint32")):
                txl.assign(combine_stored_topk_slot_idx, txl.int32(-1))
                with txl.if_(lane_idx < num_topk), txl.then_():
                    with mk.task("combine_route_metadata", (combine_token_idx, lane_idx)):
                        region = R(
                            input_topk_idx[
                                combine_token_idx : combine_token_idx + 1, lane_idx : lane_idx + 1
                            ]
                        )
                        mk.take(launcher, 9000, owns=region)
                        load_global_s64(
                            ordinary_global_s64,
                            input_topk_idx.ptr_to([combine_token_idx, lane_idx]),
                        )
                        mk.give(launcher, 9000, owns=region)
                    txl.assign(combine_stored_topk_slot_idx, txl.cast(ordinary_global_s64, "int32"))
                if has_shared:
                    # Lane `kNumTopk` synthesizes the shared expert's slot, so the
                    # shared output is folded into every token's sum without any
                    # routing metadata (impls .cuh:1370).
                    with txl.if_(lane_idx == num_topk), txl.then_():
                        txl.assign(combine_stored_topk_slot_idx, txl.int32(num_topk))
                ballot_sync(
                    combine_total_mask,
                    txl.uint32(0xFFFFFFFF),
                    combine_stored_topk_slot_idx >= txl.int32(0),
                )
                with txl.unroll(0, num_chunks) as chunk:

                    # The chunk's loads are issued in combine_token_chunk and read, once landed, in combine_token_reduce;
                    # a read stage goes back at the warp's __syncwarp before it is loaded again (records/mega_moe/plan.md).
                    chunk_item = (combine_token_idx, chunk, epilogue_warp_idx)

                    def load_stage(stage):
                        return W(combine_chunks[stage : stage + 1, epilogue_warp_idx : epilogue_warp_idx + 1, 0:num_chunk_uint4, 0:4])

                    def loaded(stage, slot):
                        """A load stage and the route slot's chunk its TMA read."""
                        return (load_stage(stage), R(combine_tokens[slot, combine_token_idx : combine_token_idx + 1,
                                                                    chunk * (num_chunk_bytes // 2) : (chunk + 1) * (num_chunk_bytes // 2)]))

                    with mk.task("combine_token_chunk", chunk_item):
                        # Slots 0 and 1 are the load stages; slot 2 stages the output store and comes back
                        # from the previous chunk's store at its wait.
                        shared_region = W(
                            combine_chunks[
                                0:2,
                                epilogue_warp_idx : epilogue_warp_idx + 1,
                                0:num_chunk_uint4,
                                0:4,
                            ]
                        )
                        store_slot = W(
                            combine_chunks[
                                2:3,
                                epilogue_warp_idx : epilogue_warp_idx + 1,
                                0:num_chunk_uint4,
                                0:4,
                            ]
                        )
                        # The warp's first chunk has no earlier store, and the source's wait completes nothing.
                        has_previous_store = txl.Or(
                            chunk > 0, combine_token_idx >= combine_token_stride
                        )
                        previous_store = combine_store(
                            txl.Select(
                                chunk > 0,
                                combine_token_idx,
                                combine_token_idx - combine_token_stride,
                            ),
                            txl.Select(chunk > 0, chunk - 1, num_chunks - 1),
                            txl.And(lane_idx == 0, has_previous_store),
                        )
                        source_regions = tuple(
                            R(
                                combine_tokens[
                                    slot,
                                    combine_token_idx : combine_token_idx
                                    + txl.Select(
                                        txl.bitwise_and(combine_total_mask, txl.uint32(1 << slot))
                                        != txl.uint32(0),
                                        1,
                                        0,
                                    ),
                                    chunk * (num_chunk_bytes // 2) : (chunk + 1)
                                    * (num_chunk_bytes // 2),
                                ]
                            )
                            for slot in range(num_combine_slots)
                        )
                        output_region = combine_store(combine_token_idx, chunk, lane_idx == 0)[1]
                        mk.take(
                            launcher, 9001, owns=source_regions + (shared_region, output_region)
                        )
                        txl.assign(combine_slot_mask, combine_total_mask)
                        chunk_byte_offset = chunk * num_chunk_bytes
                        chunk_offset_elems = chunk_byte_offset // 2
                        with txl.unroll(0, num_uint4_per_lane * num_elems_per_uint4) as reduced_idx:
                            txl.ptx.mov.b32(reduced[reduced_idx, 0], txl.float32(0.0))
                            txl.ptx.mov.b32(reduced[reduced_idx, 1], txl.float32(0.0))
                        txl.assign(combine_do_reduce, txl.int32(0))
                        with txl.if_(combine_slot_mask != txl.uint32(0)), txl.then_():
                            txl.assign(combine_slot_idx, ffs_u32(combine_slot_mask) - txl.int32(1))
                            txl.assign(
                                combine_slot_mask,
                                txl.bitwise_xor(
                                    combine_slot_mask,
                                    txl.shift_left(
                                        txl.uint32(1), txl.cast(combine_slot_idx, "uint32")
                                    ),
                                ),
                            )
                            txl.assign(combine_stage_slot[combine_state.stage], combine_slot_idx)
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                src_ptr = combine_tokens.ptr_to(
                                    [combine_slot_idx, combine_token_idx, chunk_offset_elems]
                                )
                                load_barrier_ptr = combine_barriers.ptr_to(
                                    [epilogue_warp_idx * 2 + combine_state.stage]
                                )
                                load_buffer_ptr = combine_chunks.ptr_to(
                                    [combine_state.stage, epilogue_warp_idx, 0, 0]
                                )
                                tma_load_1d(
                                    load_buffer_ptr, src_ptr, load_barrier_ptr, num_chunk_bytes
                                )
                                mk.give(combine_loaded, epilogue_warp_idx * 2 + combine_state.stage,
                                        at=(epilogue_warp_idx * 2 + combine_state.stage,), completion="target",
                                        tx=num_chunk_bytes, owns=loaded(combine_state.stage, combine_slot_idx))
                            txl.assign(combine_do_reduce, txl.int32(1))
                        txl.cuda.warp_sync()
                    with txl.while_(combine_do_reduce != txl.int32(0)):
                        with mk.task("combine_token_chunk", chunk_item):
                            txl.assign(combine_next_do_reduce, txl.int32(0))
                            with txl.if_(combine_slot_mask != txl.uint32(0)), txl.then_():
                                txl.assign(
                                    combine_slot_idx, ffs_u32(combine_slot_mask) - txl.int32(1)
                                )
                                txl.assign(
                                    combine_slot_mask,
                                    txl.bitwise_xor(
                                        combine_slot_mask,
                                        txl.shift_left(
                                            txl.uint32(1), txl.cast(combine_slot_idx, "uint32")
                                        ),
                                    ),
                                )
                                txl.assign(
                                    combine_stage_slot[combine_state.stage ^ txl.int32(1)],
                                    combine_slot_idx,
                                )
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    src_ptr = combine_tokens.ptr_to(
                                        [combine_slot_idx, combine_token_idx, chunk_offset_elems]
                                    )
                                    load_barrier_ptr = combine_barriers.ptr_to(
                                        [
                                            epilogue_warp_idx * 2
                                            + (combine_state.stage ^ txl.int32(1))
                                        ]
                                    )
                                    prefetch_buffer_ptr = combine_chunks.ptr_to(
                                        [
                                            combine_state.stage ^ txl.int32(1),
                                            epilogue_warp_idx,
                                            0,
                                            0,
                                        ]
                                    )
                                    tma_load_1d(
                                        prefetch_buffer_ptr,
                                        src_ptr,
                                        load_barrier_ptr,
                                        num_chunk_bytes,
                                    )
                                    next_stage = combine_state.stage ^ txl.int32(1)
                                    mk.give(combine_loaded, epilogue_warp_idx * 2 + next_stage,
                                            at=(epilogue_warp_idx * 2 + next_stage,), completion="target",
                                            tx=num_chunk_bytes, owns=loaded(next_stage, combine_slot_idx))
                                txl.assign(combine_next_do_reduce, txl.int32(1))
                            txl.cuda.warp_sync()
                        with mk.task("combine_token_reduce", chunk_item):
                            mk.take(combine_loaded, epilogue_warp_idx * 2 + combine_state.stage, at=(
                                    epilogue_warp_idx * 2 + combine_state.stage,
                                    combine_state.phase,
                                ), owns=loaded(combine_state.stage, combine_stage_slot[combine_state.stage]))
                            with txl.unroll(0, num_uint4_per_lane) as j:
                                load_ptr = combine_chunks.ptr_to(
                                    [combine_state.stage, epilogue_warp_idx, j * 32 + lane_idx, 0]
                                )
                                lds128(load_ptr, epilogue_bf16_packed)
                                with txl.unroll(0, num_elems_per_uint4) as elem_idx:
                                    # d = convert(a) + c, accumulating in place.
                                    txl.ptx.add.rn.f32.bf16(
                                        reduced[j * num_elems_per_uint4 + elem_idx, 0],
                                        bf16x2_lo(epilogue_bf16_packed[elem_idx]),
                                        reduced[j * num_elems_per_uint4 + elem_idx, 0],
                                    )
                                    txl.ptx.add.rn.f32.bf16(
                                        reduced[j * num_elems_per_uint4 + elem_idx, 1],
                                        bf16x2_hi(epilogue_bf16_packed[elem_idx]),
                                        reduced[j * num_elems_per_uint4 + elem_idx, 1],
                                    )
                        # A later selection reuses this load stage through TMA's
                        # async proxy. Publish every lane's completed generic
                        # loads before the elected lane can issue that overwrite.
                        with txl.if_(combine_slot_mask != txl.uint32(0)), txl.then_():
                            with mk.task("combine_token_reduce", chunk_item):
                                tma_store_fence()
                                mk.give(combine_stage_free, epilogue_warp_idx * 2 + combine_state.stage,
                                        owns=load_stage(combine_state.stage))
                            txl.cuda.warp_sync()
                            with mk.task("combine_token_chunk", chunk_item):
                                mk.take(combine_stage_free, epilogue_warp_idx * 2 + combine_state.stage,
                                        owns=load_stage(combine_state.stage))
                        combine_state.advance()
                        txl.assign(combine_do_reduce, combine_next_do_reduce)
                    with mk.task("combine_token_chunk", chunk_item):
                        with txl.unroll(0, num_uint4_per_lane) as j:
                            with txl.unroll(0, num_elems_per_uint4) as elem_idx:
                                txl.ptx.mov.b32(
                                    epilogue_bf16_packed[elem_idx],
                                    cast_into_bf16_and_pack(
                                        reduced[j * num_elems_per_uint4 + elem_idx, 0],
                                        reduced[j * num_elems_per_uint4 + elem_idx, 1],
                                    ),
                                )
                            with txl.if_(j == 0), txl.then_():
                                # The previous chunk's store returns the staging slot to this chunk, and its
                                # output is final; the warp's first chunk takes the slot from the Launcher.
                                with txl.if_(has_previous_store):
                                    with txl.then_():
                                        mk.take(combine_stored, 0, at=(0,), owns=previous_store)
                                        mk.give(launcher, 9002, owns=previous_store[1])
                                    with txl.else_():
                                        mk.take(launcher, 9002, owns=store_slot)
                                txl.cuda.warp_sync()
                            combine_store_ptr = combine_chunks.ptr_to(
                                [2, epilogue_warp_idx, j * 32 + lane_idx, 0]
                            )
                            txl.ptx.st.shared.v4.b32(
                                combine_store_ptr,
                                epilogue_bf16_packed[0],
                                epilogue_bf16_packed[1],
                                epilogue_bf16_packed[2],
                                epilogue_bf16_packed[3],
                            )
                    # The last two stages read (no load follows them) and every route slot's chunk read stay with
                    # combine_token_reduce; with fewer than two slots read, combine_token_chunk holds the stages no load
                    # used.
                    read_any = combine_total_mask != txl.uint32(0)
                    read_two = txl.bitwise_and(combine_total_mask, combine_total_mask - txl.uint32(1)) != txl.uint32(0)
                    unread = combine_state.stage
                    read = unread ^ txl.int32(1)

                    def stages(lo, hi):
                        return W(combine_chunks[lo:hi, epilogue_warp_idx : epilogue_warp_idx + 1, 0:num_chunk_uint4, 0:4])

                    with mk.task("combine_token_reduce", chunk_item):
                        mk.give(launcher, 9001, owns=source_regions + (stages(
                            txl.Select(read_two, 0, read), txl.Select(read_two, 2, txl.Select(read_any, read + 1, read))),))
                    with mk.task("combine_token_chunk", chunk_item):
                        mk.give(launcher, 9001, owns=stages(
                            txl.Select(read_any, unread, 0), txl.Select(read_two, unread, txl.Select(read_any, unread + 1, 2))))
                        txl.cuda.warp_sync()
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            this_store = combine_store(combine_token_idx, chunk, True)
                            tma_store_fence()
                            dst_ptr = y.ptr_to([combine_token_idx * hidden + chunk_offset_elems])
                            combine_store_ptr = combine_chunks.ptr_to([2, epilogue_warp_idx, 0, 0])
                            tma_store_1d(dst_ptr, combine_store_ptr, num_chunk_bytes)
                            mk.give(combine_stored, 0, owns=this_store)
                txl.cuda.warp_sync()
                txl.assign(
                    combine_token_idx,
                    combine_token_idx + kernel_config.num_sms * kernel_config.num_epilogue_warps,
                )
            # The original exits with its last output store in flight; its staging slot must stay valid until
            # the store reads it, so the port completes it here (records/mega_moe/plan.md).
            first_combine_token = sm_idx * kernel_config.num_epilogue_warps + epilogue_warp_idx
            last_combine_token = (
                first_combine_token
                + ((num_tokens - 1 - first_combine_token) // combine_token_stride)
                * combine_token_stride
            )
            with txl.if_(first_combine_token < num_tokens), txl.then_():
                with mk.task("combine_last_store", (sm_idx, epilogue_warp_idx)):
                    last_store = combine_store(last_combine_token, num_chunks - 1, lane_idx == 0)
                    mk.take(combine_stored, 0, at=(0,), owns=last_store)
                    mk.give(launcher, 9002, owns=last_store)

        prologue()
        for initial_accumulator in range(num_epilogue_stages):
            mk.give(
                accumulator_free,
                initial_accumulator,
                at=(initial_accumulator, 1),
                owns=accumulator(initial_accumulator),
                completion="init",
            )
        # The L2 ring's first wave: each L2-empty word's launch value 0 roots its block, once per launch
        # (records/mega_moe/plan.md, Launcher use).
        with txl.if_(sm_idx == 0), txl.then_():
            with txl.serial(0, num_ring_blocks) as ring:
                mk.give(
                    l2_freed,
                    ring - num_ring_blocks,
                    at=(ring, 0),
                    owns=l2_ring_block(ring),
                    completion="init",
                )
        for initial_task_stage in range(num_schedule_stages):
            mk.give(
                task_free,
                initial_task_stage,
                at=(initial_task_stage, 1),
                owns=task_slots(initial_task_stage),
                completion="init",
            )
        for initial_stage in range(num_stages):
            # Exactly what a producer takes.
            mk.give(
                operand_free,
                initial_stage,
                at=(initial_stage, 1),
                completion="init",
                owns=activation_stage(initial_stage, True) + weight_stage(initial_stage, True),
            )
        with dispatch_role:
            dispatch(txl.warp_id_in_role(), txl.tid_in_role())
        with load_a_role:
            load_a()
        with load_b_role:
            load_b()
        with mma_role:
            mma()
        with reserved_role:
            reserved()
        with epilogue_role:
            epilogue(txl.warp_id_in_role(), txl.tid_in_role())

    return mega_moe.func
