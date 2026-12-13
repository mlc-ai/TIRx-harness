# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DeepGEMM SM100 FP8 paged MQA logits decomposed into Tasks; see records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.deepgemm.paged_mqa_logits_fp8 import _align_up, _make_config

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    config = _make_config(**kwargs)

    num_heads = config.num_heads
    head_dim = config.head_dim
    page_size = config.page_size
    k_pad_odd_n = (not config.varlen) and (config.next_n % 2 == 1) and (config.next_n >= 3)
    next_n_atom = 2 if (config.varlen or config.next_n >= 2) else 1
    num_next_n_atoms = _align_up(config.next_n, next_n_atom) // next_n_atom
    num_q_stages = 3
    num_umma_stages = 1
    split_kv = config.split_kv
    umma_m = 128
    umma_k = 32
    umma_n = next_n_atom * num_heads
    num_math_warpgroups = split_kv // umma_m
    num_tiles_per_split = split_kv // umma_m
    num_pages_per_tile = umma_m // page_size
    num_specialized_threads = 128
    num_specialized_registers = 24
    num_math_registers = 240
    num_math_threads = num_math_warpgroups * 128
    num_threads = num_specialized_threads + num_math_threads
    num_warps = num_threads // 32
    spec_warp_start = num_math_warpgroups * 4
    tma_warp_0 = spec_warp_start
    tma_warp_1 = spec_warp_start + 1
    umma_warp_0 = spec_warp_start + 2
    smem_alignment = head_dim * 8
    desc_sdo = 8 * head_dim // 16
    desc_swizzle = {32: 1, 64: 2, 128: 3}[head_dim]
    smem_q_size_per_stage = next_n_atom * num_heads * head_dim
    smem_kv_size_per_stage = umma_m * head_dim
    smem_kv_scale_size_per_stage = umma_m * 4
    smem_weight_size_per_stage = next_n_atom * num_heads * 4
    num_kv_stages = 3
    num_umma_barriers = num_math_warpgroups * num_umma_stages
    num_tmem_cols = next_n_atom * num_heads * num_math_warpgroups * num_umma_stages
    if num_tmem_cols > 512:
        raise ValueError("tensor memory columns exceed SM100 single-CTA limit")
    logits_tir_dtype = "float32" if config.logits_dtype == "float32" else "bfloat16"

    # Block-table L2 warm-up coverage (trace-time ints): the whole table, capped
    # at 512 lines (64 KB).
    num_block_table_bytes = config.batch_size * config.max_num_pages * 4
    num_prefetch_lines = min((num_block_table_bytes + 127) // 128, 512)

    TMA_G2S_2D = (
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
    )
    TMA_G2S_3D = (
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
    )
    MMA = "tcgen05.mma.cta_group::1.kind::f8f6f4"
    TC_LD = f"tcgen05.ld.sync.aligned.32x32b.x{num_heads}.b32"

    @txl.kernel()
    def sm100_fp8_paged_mqa_logits(
        batch_size: "uint32",
        logits_stride: "uint32",
        block_table_stride: "uint32",
        context_lens_flat: txl.Tensor((txl.int64(),), "int32"),
        logits_flat: txl.Tensor((txl.int64(),), logits_tir_dtype),
        block_table_flat: txl.Tensor((txl.int64(),), "int32"),
        indices: txl.Tensor((txl.int64(),), "int32"),
        schedule_meta_flat: txl.Tensor((txl.int64(),), "int32"),
        tensor_map_q: txl.Ptr(txl.TensorMap),
        tensor_map_kv: txl.Ptr(txl.TensorMap),
        tensor_map_kv_scales: txl.Ptr(txl.TensorMap),
        tensor_map_weights: txl.Ptr(txl.TensorMap),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=config.num_sms, block=num_warps * 32, programmatic_stream_serialization=True
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        cache_policy_evict_normal = txl.uint64(1152921504606846976)
        sm_idx_u32 = txl.cast(txl.cta_id(), "uint32")
        warp_idx = txl.warp_id()
        warp_idx_u32 = txl.cast(warp_idx, "uint32")
        warpgroup_idx = txl.cuda.warpgroup_id()
        lane_idx = txl.lane_id()
        # The original reads laneid through mov_sreg for its u32 uses and keeps
        # txl.lane_id() for the `lane_idx == 0` guards. Two spellings, both kept.
        # A plain binding re-emits the sreg read at every use site (16 laneid
        # reads in the CUDA where the original has 5), but ptxas CSEs them back:
        # measured SASS byte-identical to the retired txl.Bind on 5 specializations,
        # while materializing into a local scalar cost +16 instructions. So the
        # duplication is a source-level artefact only -- do not "fix" it.
        lane_idx_u32 = txl.cast(txl.cuda.mov_sreg(32, "laneid"), "uint32")

        with txl.if_(warp_idx == spec_warp_start), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(tensor_map_q))
            txl.ptx.prefetch.tensormap(txl.address_of(tensor_map_kv))
            txl.ptx.prefetch.tensormap(txl.address_of(tensor_map_kv_scales))
            txl.ptx.prefetch.tensormap(txl.address_of(tensor_map_weights))

        # ---------------- SMEM ------------------------------------------
        # Every buffer is a RAW alloc (swizzle=None). The original declares all
        # of these without a layout: the 128 B swizzle lives in the TMA
        # descriptor (host side) and in the MMA descriptor's swizzle field, not
        # in the SMEM buffer's index map. Asking K for a swizzled tile here
        # would impose an index map the original does not have -- and would also
        # hit the 2-D/3-D-only restriction on smem_kv's 4-D shape.
        smem = txl.smem_pool()
        smem_q = smem.alloc(
            (num_q_stages, next_n_atom * num_heads, head_dim), "float8_e4m3fn", align=smem_alignment
        )
        smem_kv = smem.alloc(
            (num_math_warpgroups, num_kv_stages, umma_m, head_dim),
            "float8_e4m3fn",
            align=smem_alignment,
        )
        smem_kv_scales = smem.alloc((num_math_warpgroups, num_kv_stages, umma_m), "float32", align=16)
        smem_weights = smem.alloc((num_q_stages, next_n_atom, num_heads), "float32", align=16)
        # Six typed families preserve the original allocation order.  Init is
        # still issued explicitly below because its per-warp interleaving is a
        # kernel-specific ordering boundary.
        full_q_barriers = txl.TMABar(smem, num_q_stages)
        empty_q_barriers = txl.MBarrier(smem, num_q_stages)
        full_kv_barriers = txl.TMABar(smem, num_kv_stages * num_math_warpgroups)
        empty_kv_barriers = txl.MBarrier(smem, num_kv_stages * num_math_warpgroups)
        full_umma_barriers = txl.TCGen05Bar(smem, num_umma_barriers)
        empty_umma_barriers = txl.MBarrier(smem, num_umma_barriers)
        tmem_ptr_in_smem = smem.alloc((1,), "uint32", align=4)
        # TMEM D is a fixed column map rooted at allocation base zero; keep it
        # as raw columns and addresses rather than a TIR tmem buffer.
        tmem_col = 0

        launcher = mk.link()
        q_full = mk.link(mk.contracts.Mbarrier, full_q_barriers)
        q_empty = mk.link(mk.contracts.Mbarrier, empty_q_barriers)
        kv_full = mk.link(mk.contracts.Mbarrier, full_kv_barriers)
        kv_empty = mk.link(mk.contracts.Mbarrier, empty_kv_barriers)
        accum_full = mk.link(mk.contracts.Mbarrier, full_umma_barriers)
        accum_empty = mk.link(mk.contracts.Mbarrier, empty_umma_barriers)

        def q_data(stage):
            return (W(smem_q[stage:stage + 1, :, :]), W(smem_weights[stage:stage + 1, :, :]))

        def q_read(stage, present=True):
            """The stage's Q rows as an MMA operand, or none."""
            count = int(present) if isinstance(present, bool) else txl.if_then_else(present, 1, 0)
            return R(smem_q[stage:stage + count, :, :])

        def weight_read(stage, present=True):
            count = int(present) if isinstance(present, bool) else txl.if_then_else(present, 1, 0)
            return R(smem_weights[stage:stage + count, :, :])

        def kv_operand(group, stage):
            return W(smem_kv[group:group + 1, stage:stage + 1, :, :])

        def kv_scale(group, stage, thread):
            return W(smem_kv_scales[group:group + 1, stage:stage + 1, thread:thread + 1])

        def kv_data(group, stage):
            return (kv_operand(group, stage), W(smem_kv_scales[group:group + 1, stage:stage + 1, :]))

        def accum_data(group, stage):
            column = (group * num_umma_stages + stage) * umma_n
            return W((tmem_ptr_in_smem, column, column + umma_n))

        def last_query_task(state):
            """This task is the query's last on this CTA: the next differs, or the schedule ends."""
            return txl.Or(state["cur_q"][0] != state["next_q"][0],
                          txl.And(state["cur_q"][0] == end_q_atom_idx, state["cur_kv"][0] == end_kv_idx))

        def page_end(pages, index):
            """One past the page, or the page itself when an earlier box of the tile already names it."""
            unique = txl.bool(True)
            for prior in range(index):
                unique = txl.And(unique, pages[index] != pages[prior])
            return pages[index] + txl.cast(unique, "uint32")

        scheduler_result = txl.alloc_local([7], "uint32")
        num_kv_result = txl.local_scalar("uint32")
        atom_advance_result = txl.local_scalar("uint32")

        # ---------------- trace-time helpers ----------------------------

        def atom_to_token_idx_expr(q_atom_idx):
            if config.varlen:
                return q_atom_idx
            if k_pad_odd_n:
                return q_atom_idx // txl.uint32(num_next_n_atoms) * txl.uint32(
                    config.next_n
                ) + q_atom_idx % txl.uint32(num_next_n_atoms) * txl.uint32(next_n_atom)
            return q_atom_idx * txl.uint32(next_n_atom)

        def atom_to_block_table_row_expr(q_atom_idx):
            if config.varlen:
                return q_atom_idx
            return q_atom_idx // txl.uint32(num_next_n_atoms)

        def should_refresh_num_kv_expr(q_atom_idx):
            if config.varlen:
                return txl.bool(True)
            return q_atom_idx % txl.uint32(num_next_n_atoms) == txl.uint32(0)

        def exist_q_atom_idx_expr(q_atom_idx, end_q_atom_idx, end_kv_idx):
            return txl.Or(
                q_atom_idx < end_q_atom_idx,
                txl.And(q_atom_idx == end_q_atom_idx, txl.uint32(0) < end_kv_idx),
            )

        def load_num_kv(q_atom_idx_arg, runtime_batch_size_arg):
            context_len = txl.local_scalar("uint32")
            if config.varlen:
                context_idx = txl.local_scalar("uint32", init=q_atom_idx_arg)
                with txl.if_(q_atom_idx_arg + txl.uint32(1) < runtime_batch_size_arg), txl.then_():
                    index_pair = txl.alloc_local([2], "int32")
                    txl.ptx.ld.global_.s32(
                        index_pair[0], indices.ptr_to([txl.cast(q_atom_idx_arg, "int32")])
                    )
                    txl.ptx.ld.global_.s32(
                        index_pair[1],
                        indices.ptr_to([txl.cast(q_atom_idx_arg + txl.uint32(1), "int32")]),
                    )
                    with txl.if_(index_pair[0] == index_pair[1]), txl.then_():
                        txl.assign(context_idx, q_atom_idx_arg + txl.uint32(1))
                txl.ptx.ld.global_.u32(
                    context_len, context_lens_flat.ptr_to([txl.cast(context_idx, "int32")])
                )
            else:
                q_idx = q_atom_idx_arg // txl.uint32(num_next_n_atoms)
                lens_idx = q_idx * txl.uint32(config.next_n) + txl.uint32(config.next_n - 1)
                txl.ptx.ld.global_.u32(
                    context_len, context_lens_flat.ptr_to([txl.cast(lens_idx, "int32")])
                )
            txl.assign(num_kv_result, (context_len + txl.uint32(umma_m - 1)) // txl.uint32(umma_m))

        def load_atom_advance(q_atom_idx_arg, bound_arg):
            txl.assign(atom_advance_result, txl.uint32(1))
            if config.varlen:
                with txl.if_(q_atom_idx_arg + txl.uint32(1) < bound_arg), txl.then_():
                    index_pair = txl.alloc_local([2], "int32")
                    txl.ptx.ld.global_.s32(
                        index_pair[0], indices.ptr_to([txl.cast(q_atom_idx_arg, "int32")])
                    )
                    txl.ptx.ld.global_.s32(
                        index_pair[1],
                        indices.ptr_to([txl.cast(q_atom_idx_arg + txl.uint32(1), "int32")]),
                    )
                    with txl.if_(index_pair[0] == index_pair[1]), txl.then_():
                        txl.assign(atom_advance_result, txl.uint32(2))

        # Epilogue arithmetic, transcribed from the PAGED original's own
        # helpers (relu2_fma_f32x2 / fadd2 / fadd / fmul). The non-paged
        # sibling spells the same maths as one flat `wrelu_reduce` over
        # ptx.mov.b64 pack/unpack pairs; copying that here produced a
        # structurally different instruction stream (98 packs where the
        # original has 32, and zero make_float2 where it has 98), which is
        # exactly the normalise-one-kernel-to-the-other error the bit-identity
        # standard exists to catch.
        def relu2_fma_f32x2(a, w, c):
            a_lo = txl.local_scalar("float32")
            a_hi = txl.local_scalar("float32")
            abs_lo = txl.local_scalar("float32")
            abs_hi = txl.local_scalar("float32")
            abs_pair = txl.local_scalar("uint64")
            relu_pair = txl.local_scalar("uint64")
            out = txl.local_scalar("uint64")
            txl.ptx.mov.b64(a_lo, a_hi, a)
            txl.ptx.abs.f32(abs_lo, a_lo)
            txl.ptx.abs.f32(abs_hi, a_hi)
            txl.ptx.mov.b64(abs_pair, abs_lo, abs_hi)
            txl.ptx.add.rn.f32x2(relu_pair, a, abs_pair)
            txl.ptx.fma.rn.f32x2(out, relu_pair, w, c)
            return out

        def make_smem_desc(desc, smem_ptr):
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(desc), smem_ptr, ldo=0, sdo=desc_sdo, swizzle=desc_swizzle
            )

        def issue_tma_q(stage_idx, tma_q_atom_idx, phase, reuse=True):
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                if reuse:
                    # Port: the math threads' generic weight reads before the TMA overwrite (records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md).
                    txl.ptx.fence.proxy.async_.shared__cta()
                q_token_idx = atom_to_token_idx_expr(tma_q_atom_idx)
                tokens = config.batch_size * config.next_n
                mk.take(launcher, tma_q_atom_idx, owns=(
                    R((tensor_map_q, (0, head_dim),
                       (q_token_idx * num_heads, txl.min(q_token_idx + next_n_atom, tokens) * num_heads))),
                    R((tensor_map_weights, (0, num_heads), (q_token_idx, txl.min(q_token_idx + next_n_atom, tokens))))))
                txl.ptx[TMA_G2S_2D](
                    smem_q.ptr_to([stage_idx, 0, 0]),
                    txl.address_of(tensor_map_q),
                    txl.int32(0),
                    txl.cast(q_token_idx * txl.uint32(num_heads), "int32"),
                    full_q_barriers.ptr_to([stage_idx]),
                    cache_policy_evict_normal,
                )
                txl.ptx[TMA_G2S_2D](
                    smem_weights.ptr_to([stage_idx, 0, 0]),
                    txl.address_of(tensor_map_weights),
                    txl.int32(0),
                    txl.cast(q_token_idx, "int32"),
                    full_q_barriers.ptr_to([stage_idx]),
                    cache_policy_evict_normal,
                )
                mk.give(q_full, stage_idx + num_q_stages * (phase), at=(stage_idx, phase), owns=q_data(stage_idx), completion="target",
                        tx=smem_q_size_per_stage + smem_weight_size_per_stage)

        def fetch_next_task(cur_q_atom, cur_kv_idx, cur_num_kv, end_q_atom, end_kv):
            txl.ptx.mov.b32(scheduler_result[0], cur_q_atom)
            txl.ptx.mov.b32(scheduler_result[1], cur_kv_idx)
            txl.ptx.mov.b32(scheduler_result[2], cur_num_kv)
            txl.ptx.mov.b32(scheduler_result[4], cur_q_atom)
            txl.ptx.mov.b32(scheduler_result[5], cur_kv_idx)
            txl.ptx.mov.b32(scheduler_result[6], cur_num_kv)
            with txl.if_(txl.And(cur_q_atom == end_q_atom, cur_kv_idx == end_kv)):
                with txl.then_():
                    txl.ptx.mov.b32(scheduler_result[3], txl.uint32(0))
                with txl.else_():
                    txl.ptx.mov.b32(
                        scheduler_result[5], cur_kv_idx + txl.uint32(num_tiles_per_split)
                    )
                    with txl.if_(scheduler_result[5] >= cur_num_kv), txl.then_():
                        txl.ptx.mov.b32(scheduler_result[5], txl.uint32(0))
                        load_atom_advance(cur_q_atom, end_q_atom)
                        txl.ptx.mov.b32(scheduler_result[4], cur_q_atom + atom_advance_result)
                        with (
                            txl.if_(
                                txl.And(
                                    should_refresh_num_kv_expr(scheduler_result[4]),
                                    exist_q_atom_idx_expr(scheduler_result[4], end_q_atom, end_kv),
                                )
                            ),
                            txl.then_(),
                        ):
                            load_num_kv(scheduler_result[4], batch_size)
                            txl.ptx.mov.b32(scheduler_result[6], num_kv_result)
                    txl.ptx.mov.b32(scheduler_result[3], txl.uint32(1))

        # ---------------- CTA-scope prologue ----------------------------
        # Read before griddepcontrol.wait: the schedule, the context lengths and the varlen pairing.
        mk.launch_available(R(schedule_meta_flat[:]), R(context_lens_flat[:]),
                            *((R(indices[:]),) if config.varlen else ()))
        # Early schedule-metadata load: issue the global loads before the
        # pipeline/barrier prologue so the ~200-cycle L2 latency overlaps setup.
        start_q_atom_idx = txl.local_scalar("uint32")
        start_kv_tile_idx = txl.local_scalar("uint32")
        end_q_atom_idx = txl.local_scalar("uint32")
        end_kv_tile_idx = txl.local_scalar("uint32")
        txl.ptx.ld.global_.u32(
            start_q_atom_idx,
            schedule_meta_flat.ptr_to([txl.cast(sm_idx_u32 * txl.uint32(2), "int32")]),
        )
        txl.ptx.ld.global_.u32(
            start_kv_tile_idx,
            schedule_meta_flat.ptr_to(
                [txl.cast(sm_idx_u32 * txl.uint32(2) + txl.uint32(1), "int32")]
            ),
        )
        txl.ptx.ld.global_.u32(
            end_q_atom_idx,
            schedule_meta_flat.ptr_to(
                [txl.cast((sm_idx_u32 + txl.uint32(1)) * txl.uint32(2), "int32")]
            ),
        )
        txl.ptx.ld.global_.u32(
            end_kv_tile_idx,
            schedule_meta_flat.ptr_to(
                [txl.cast((sm_idx_u32 + txl.uint32(1)) * txl.uint32(2) + txl.uint32(1), "int32")]
            ),
        )
        start_kv_idx = txl.local_scalar("uint32")
        end_kv_idx = txl.local_scalar("uint32")
        txl.assign(start_kv_idx, start_kv_tile_idx * txl.uint32(num_tiles_per_split))
        txl.assign(end_kv_idx, end_kv_tile_idx * txl.uint32(num_tiles_per_split))
        # Clamp for zero-work CTAs (start == total q atoms); the value is stale
        # but never used, because has_work is false.
        load_num_kv(
            txl.min(start_q_atom_idx, batch_size * txl.uint32(num_next_n_atoms) - txl.uint32(1)),
            batch_size,
        )
        start_num_kv = txl.local_scalar("uint32", init=num_kv_result)

        # Warm the block table into L2 as early as possible. Race-safe: a stale
        # prefetched line is invalidated by any later producer write.
        with txl.if_(txl.Or(warp_idx == tma_warp_0, warp_idx == tma_warp_1)), txl.then_():
            for pf_i in range((num_prefetch_lines + 63) // 64):
                # A local, not a Python expression: the original declares this
                # `txl.uint32` and the generated CUDA shows `line_idx_ptr[0]`.
                # Left as an expression it is re-substituted at every use, which
                # re-reads laneid each time (17 sreg reads vs the original's 5).
                line_idx = txl.local_scalar(
                    "uint32",
                    init=(warp_idx_u32 - txl.uint32(tma_warp_0)) * txl.uint32(32)
                    + lane_idx_u32
                    + txl.uint32(pf_i * 64),
                )
                with txl.if_(line_idx < txl.uint32(num_prefetch_lines)), txl.then_():
                    txl.ptx.prefetch.global_.L2(
                        block_table_flat.ptr_to([txl.cast(line_idx * txl.uint32(32), "int64")])
                    )

        with txl.if_(warp_idx == tma_warp_0), txl.then_():
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                for init_i in range(num_q_stages):
                    txl.ptx.mbarrier.init.shared.b64(
                        full_q_barriers.ptr_to([init_i]), txl.uint32(1)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        empty_q_barriers.ptr_to([init_i]), txl.uint32(8)
                    )
                txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp_idx == tma_warp_1), txl.then_():
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                for init_i in range(num_kv_stages):
                    txl.ptx.mbarrier.init.shared.b64(
                        full_kv_barriers.ptr_to([init_i]), txl.uint32(1)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        empty_kv_barriers.ptr_to([init_i]), txl.uint32(4)
                    )
                txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp_idx == umma_warp_0), txl.then_():
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                for init_i in range(num_kv_stages):
                    txl.ptx.mbarrier.init.shared.b64(
                        full_kv_barriers.ptr_to([num_kv_stages + init_i]), txl.uint32(1)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        empty_kv_barriers.ptr_to([num_kv_stages + init_i]), txl.uint32(4)
                    )
                txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp_idx == umma_warp_0 + 1), txl.then_():
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                for init_i in range(num_umma_barriers):
                    txl.ptx.mbarrier.init.shared.b64(
                        full_umma_barriers.ptr_to([init_i]), txl.uint32(1)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        empty_umma_barriers.ptr_to([init_i]), txl.uint32(4)
                    )
                txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()
        txl.ptx.griddepcontrol.wait()

        for stage in range(1, num_q_stages):
            mk.give(q_empty, stage + num_q_stages * (1), at=(stage, 1), completion="init", owns=q_data(stage))
        for group in range(num_math_warpgroups):
            for stage in range(num_kv_stages):
                mk.give(kv_empty, group * num_kv_stages + stage + num_math_warpgroups * num_kv_stages * (1), at=(group * num_kv_stages + stage, 1), completion="init",
                        owns=kv_data(group, stage))
            for stage in range(num_umma_stages):
                mk.give(accum_empty, group * num_umma_stages + stage + num_math_warpgroups * num_umma_stages * (1), at=(group * num_umma_stages + stage, 1), completion="init",
                        owns=accum_data(group, stage))

        # ---------------- roles -----------------------------------------
        # The original writes this partition as a genuine if/elif chain, so
        sp = txl.specialize()
        tma0 = sp.role("tma0", warps=[tma_warp_0], regs=num_specialized_registers)
        tma1 = sp.role("tma1", warps=[tma_warp_1], regs=num_specialized_registers)
        umma = sp.role("umma", warps=[umma_warp_0, umma_warp_0 + 1], regs=num_specialized_registers)
        math = sp.role("math", warps=list(range(spec_warp_start)), regs=num_math_registers)

        def scheduler_state():
            """Task scheduling state; pipeline cursors stay role-local."""
            state = {
                name: txl.alloc_local([1], "uint32")
                for name in (
                    "cur_q",
                    "cur_kv",
                    "cur_num_kv",
                    "next_q",
                    "next_kv",
                    "next_num_kv",
                    "q_atom",
                    "kv_idx",
                    "num_kv",
                )
            }
            state["fetched"] = txl.alloc_local([1], "uint32")
            txl.assign(state["cur_q"][0], start_q_atom_idx)
            txl.assign(state["cur_kv"][0], start_kv_idx)
            txl.assign(state["cur_num_kv"][0], start_num_kv)
            for name in ("kv_idx", "num_kv"):
                txl.assign(state[name][0], txl.uint32(0))
            txl.assign(state["q_atom"][0], batch_size * txl.uint32(num_next_n_atoms))
            txl.assign(state["next_q"][0], state["cur_q"][0])
            txl.assign(state["next_kv"][0], state["cur_kv"][0])
            txl.assign(state["next_num_kv"][0], state["cur_num_kv"][0])
            return state

        def pump(state):
            """One `fetch_next_task` + write-back, exactly as the original does."""
            txl.assign(state["next_q"][0], state["cur_q"][0])
            txl.assign(state["next_kv"][0], state["cur_kv"][0])
            txl.assign(state["next_num_kv"][0], state["cur_num_kv"][0])
            fetch_next_task(
                state["cur_q"][0],
                state["cur_kv"][0],
                state["cur_num_kv"][0],
                end_q_atom_idx,
                end_kv_idx,
            )
            txl.assign(state["next_q"][0], scheduler_result[0])
            txl.assign(state["next_kv"][0], scheduler_result[1])
            txl.assign(state["next_num_kv"][0], scheduler_result[2])
            txl.assign(state["fetched"][0], scheduler_result[3])
            txl.assign(state["cur_q"][0], scheduler_result[4])
            txl.assign(state["cur_kv"][0], scheduler_result[5])
            txl.assign(state["cur_num_kv"][0], scheduler_result[6])

        def load_block_table(state, kv_ptr, cached, lane_offset_tiles):
            """Block-table gather + the warp broadcast, at the original's
            position inside the task loop. The __shfl_sync is a value-returning
            warp collective in a loop: G3 forbids moving it."""
            with txl.if_(kv_ptr[0] == txl.uint32(32)), txl.then_():
                txl.assign(kv_ptr[0], txl.uint32(0))
                block_table_offset = txl.local_scalar(
                    "uint64",
                    init=txl.cast(atom_to_block_table_row_expr(state["q_atom"][0]), "uint64")
                    * txl.cast(block_table_stride, "uint64"),
                )
                prefetch_tile_idx = txl.local_scalar(
                    "uint32",
                    init=state["kv_idx"][0]
                    + txl.uint32(lane_offset_tiles)
                    + lane_idx_u32 * txl.uint32(num_tiles_per_split),
                )
                block_table_index = txl.local_scalar(
                    "uint64",
                    init=block_table_offset
                    + txl.cast(prefetch_tile_idx * txl.uint32(num_pages_per_tile), "uint64"),
                )
                for block_i in range(num_pages_per_tile):
                    # Guard the trailing partial tile: a valid compute tile may
                    # still exceed the block table's row length, and a garbage
                    # page id would send TMA out of bounds (page 0 is the
                    # masked-dumpster tile).
                    with txl.if_(
                        txl.And(
                            prefetch_tile_idx < state["num_kv"][0],
                            prefetch_tile_idx * txl.uint32(num_pages_per_tile) + txl.uint32(block_i)
                            < txl.uint32(config.max_num_pages),
                        )
                    ):
                        with txl.then_():
                            txl.ptx.ld.global_.u32(
                                cached[block_i],
                                block_table_flat.ptr_to(
                                    [txl.cast(block_table_index + txl.uint64(block_i), "int64")]
                                ),
                            )
                        with txl.else_():
                            txl.ptx.mov.b32(cached[block_i], txl.uint32(0))
            txl.cuda.warp_sync()
            kv_block_idx = txl.alloc_local([num_pages_per_tile], "uint32")
            for block_i in range(num_pages_per_tile):
                txl.ptx.shfl_sync.idx.b32(
                    kv_block_idx[block_i],
                    cached[block_i],
                    kv_ptr[0],
                    txl.uint32(0x1F),
                    txl.uint32(0xFFFFFFFF),
                )
            txl.assign(kv_ptr[0], kv_ptr[0] + txl.uint32(1))
            return kv_block_idx

        def issue_kv_tma(group, kv_state, kv_block_idx):
            base = group * num_kv_stages
            mk.take(kv_empty, txl.uint32(base) + kv_state.stage + num_math_warpgroups * num_kv_stages * (kv_state.phase ^ txl.uint32(1)), at=(txl.uint32(base) + kv_state.stage, kv_state.phase ^ txl.uint32(1)),
                    owns=kv_data(group, kv_state.stage))
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                # Port: the math threads' generic scale reads before the TMA overwrite (records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md).
                txl.ptx.fence.proxy.async_.shared__cta()
                mk.take(launcher, 0, owns=tuple(
                    own for page in range(num_pages_per_tile) for own in (
                        R((tensor_map_kv, (0, head_dim), (0, page_size), (kv_block_idx[page], page_end(kv_block_idx, page)))),
                        R((tensor_map_kv_scales, (0, page_size), (kv_block_idx[page], page_end(kv_block_idx, page)))))))
                for block_i in range(num_pages_per_tile):
                    txl.ptx[TMA_G2S_3D](
                        smem_kv.ptr_to([group, kv_state.stage, block_i * page_size, 0]),
                        txl.address_of(tensor_map_kv),
                        txl.int32(0),
                        txl.int32(0),
                        txl.cast(kv_block_idx[block_i], "int32"),
                        full_kv_barriers.ptr_to([txl.uint32(base) + kv_state.stage]),
                        cache_policy_evict_normal,
                    )
                    txl.ptx[TMA_G2S_2D](
                        smem_kv_scales.ptr_to([group, kv_state.stage, block_i * page_size]),
                        txl.address_of(tensor_map_kv_scales),
                        txl.int32(0),
                        txl.cast(kv_block_idx[block_i], "int32"),
                        full_kv_barriers.ptr_to([txl.uint32(base) + kv_state.stage]),
                        cache_policy_evict_normal,
                    )
                mk.give(kv_full, txl.uint32(base) + kv_state.stage + num_math_warpgroups * num_kv_stages * (kv_state.phase), at=(txl.uint32(base) + kv_state.stage, kv_state.phase),
                        owns=kv_data(group, kv_state.stage), completion="target",
                        tx=smem_kv_size_per_stage + smem_kv_scale_size_per_stage)
            kv_state.advance()

        # ---------------- warp 8: Q + weights, and KV for group 0 --------
        with tma0:
            state = scheduler_state()
            # Stage 0 is issued unconditionally before the steady-state ring;
            # start the owned cursor at its exact successor instead of emitting
            # a runtime advance solely for that prologue issue.
            q_state = txl.RingState(num_q_stages, stage=1)
            kv_state = txl.RingState(num_kv_stages)
            pump(state)
            with txl.if_(state["fetched"][0] != txl.uint32(0)), txl.then_():
                with mk.task("load_query", state["next_q"][0]):
                    mk.take(launcher, 0, owns=q_data(0))
                    issue_tma_q(txl.uint32(0), state["next_q"][0], txl.uint32(0), reuse=False)
            kv_ptr = txl.alloc_local([1], "uint32")
            cached = txl.alloc_local([num_pages_per_tile], "uint32")
            txl.assign(kv_ptr[0], txl.uint32(32))
            with txl.while_(state["fetched"][0] != txl.uint32(0)):
                load_atom_advance(state["next_q"][0], batch_size)
                next_advance = txl.local_scalar("uint32", init=atom_advance_result)
                prefetch_q = txl.local_scalar("uint32", init=txl.uint32(0))
                with (
                    txl.if_(
                        txl.And(
                            state["q_atom"][0] != state["next_q"][0],
                            exist_q_atom_idx_expr(
                                state["next_q"][0] + next_advance, end_q_atom_idx, end_kv_idx
                            ),
                        )
                    ),
                    txl.then_(),
                ):
                    txl.assign(prefetch_q, txl.uint32(1))
                with txl.if_(state["q_atom"][0] != state["next_q"][0]), txl.then_():
                    txl.assign(kv_ptr[0], txl.uint32(32))
                txl.assign(state["q_atom"][0], state["next_q"][0])
                txl.assign(state["kv_idx"][0], state["next_kv"][0])
                txl.assign(state["num_kv"][0], state["next_num_kv"][0])

                # Prefetch the next Q atom as soon as the batch changes so the Q
                # TMA overlaps the block-table load below (the original's order).
                with txl.if_(prefetch_q != txl.uint32(0)), txl.then_():
                    with mk.task("load_query", state["q_atom"][0] + next_advance):
                        mk.take(q_empty, q_state.stage + num_q_stages * (q_state.phase ^ txl.uint32(1)), at=(q_state.stage, q_state.phase ^ txl.uint32(1)),
                                owns=q_data(q_state.stage))
                        issue_tma_q(q_state.stage, state["q_atom"][0] + next_advance, q_state.phase)
                    q_state.advance()

                kv_block_idx = load_block_table(state, kv_ptr, cached, 0)
                with mk.task("load_key_value", (state["q_atom"][0], state["kv_idx"][0], 0)):
                    issue_kv_tma(0, kv_state, kv_block_idx)
                pump(state)

        # ---------------- warp 9: KV for group 1 -------------------------
        with tma1:
            state = scheduler_state()
            kv_state = txl.RingState(num_kv_stages)
            pump(state)
            kv_ptr = txl.alloc_local([1], "uint32")
            cached = txl.alloc_local([num_pages_per_tile], "uint32")
            txl.assign(kv_ptr[0], txl.uint32(32))
            with txl.while_(state["fetched"][0] != txl.uint32(0)):
                with txl.if_(state["q_atom"][0] != state["next_q"][0]), txl.then_():
                    txl.assign(kv_ptr[0], txl.uint32(32))
                txl.assign(state["q_atom"][0], state["next_q"][0])
                txl.assign(state["kv_idx"][0], state["next_kv"][0])
                txl.assign(state["num_kv"][0], state["next_num_kv"][0])
                kv_block_idx = load_block_table(state, kv_ptr, cached, 1)
                with mk.task("load_key_value", (state["q_atom"][0], state["kv_idx"][0], 1)):
                    issue_kv_tma(1, kv_state, kv_block_idx)
                pump(state)

        # ---------------- warps 10-11: UMMA issuers ----------------------
        with umma:
            umma_group_idx = txl.cast(txl.warp_id_in_role(), "uint32")
            # TMEM allocation happens off the full-CTA sync path (the ~300-cycle
            # tcgen05.alloc would otherwise hold back the TMA warps' first
            # issue). Only UMMA and Math wait for it, on named barrier 9.
            # Keep the raw collective here so allocation stays on this
            # kernel-specific issue boundary.
            with txl.if_(umma_group_idx == txl.uint32(1)), txl.then_():
                txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                    txl.address_of(tmem_ptr_in_smem[0]), txl.uint32(num_tmem_cols)
                )
            txl.ptx.bar.sync(9, txl.uint32(num_math_threads + 2 * 32))
            tmem_allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tmem_allocated, tmem_ptr_in_smem.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(tmem_allocated == txl.uint32(0))
            desc_i = txl.local_scalar("uint32")
            desc_a = txl.local_scalar("uint64")
            desc_b = txl.local_scalar("uint64")
            txl.cuda.tcgen05.encode_instr_descriptor(
                txl.address_of(desc_i),
                d_dtype="float32",
                a_dtype="float8_e4m3fn",
                b_dtype="float8_e4m3fn",
                M=umma_m,
                N=umma_n,
                K=umma_k,
                trans_a=False,
                trans_b=False,
                n_cta_groups=1,
            )
            # The dead shift round trip is the original's; ptxas folds the whole
            # thing to one UMOV immediate, so it costs nothing and removing it
            # would be a deviation with nothing to win.
            runtime_instr_desc = txl.local_scalar("uint64")
            runtime_instr_desc_hi = txl.local_scalar("uint32")
            txl.assign(
                runtime_instr_desc, txl.shift_left(txl.cast(desc_i, "uint64"), txl.uint64(32))
            )
            txl.assign(
                runtime_instr_desc_hi,
                txl.cast(txl.shift_right(runtime_instr_desc, txl.uint64(32)), "uint32"),
            )
            state = scheduler_state()
            q_state = txl.RingState(num_q_stages)
            kv_state = txl.RingState(num_kv_stages)
            umma_state = txl.RingState(num_umma_stages)
            q_stage = txl.local_scalar("uint32", init=txl.uint32(0))
            pump(state)
            with txl.while_(state["fetched"][0] != txl.uint32(0)):
                with mk.task("mma_query", (state["next_q"][0], umma_group_idx)):
                    with txl.if_(state["q_atom"][0] != state["next_q"][0]), txl.then_():
                        txl.assign(q_stage, q_state.stage)
                        mk.take(q_full, q_stage + num_q_stages * (q_state.phase), at=(q_stage, q_state.phase), owns=q_read(q_stage))
                        q_state.advance()
                    txl.assign(state["q_atom"][0], state["next_q"][0])
                    txl.assign(state["kv_idx"][0], state["next_kv"][0])

                    kv_stage = kv_state.stage
                    kv_phase = kv_state.phase
                    mk.take(kv_full, umma_group_idx * txl.uint32(num_kv_stages) + kv_stage + num_math_warpgroups * num_kv_stages * (kv_phase), at=(umma_group_idx * txl.uint32(num_kv_stages) + kv_stage, kv_phase),
                            owns=kv_operand(umma_group_idx, kv_stage))
                    umma_stage = umma_state.stage
                    umma_phase = umma_state.phase
                    mk.take(accum_empty, umma_group_idx * txl.uint32(num_umma_stages) + umma_stage + num_math_warpgroups * num_umma_stages * (umma_phase ^ txl.uint32(1)), at=(umma_group_idx * txl.uint32(num_umma_stages) + umma_stage, umma_phase ^ txl.uint32(1)),
                            owns=accum_data(umma_group_idx, umma_stage))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    # G3, LAW: elect_sync wraps EACH MMA individually, inside the
                    # unrolled k loop, with the descriptor recompute OUTSIDE the
                    # elect. This is the original's placement and it is preserved
                    # verbatim -- never normalised to the non-paged kernel's
                    # whole-loop elect form. Hoisting a collective out of a loop
                    # produced a deterministic launch failure elsewhere.
                    for k_phase in range(head_dim // umma_k):
                        make_smem_desc(
                            desc_a, smem_kv.ptr_to([umma_group_idx, kv_stage, 0, k_phase * umma_k])
                        )
                        make_smem_desc(desc_b, smem_q.ptr_to([q_stage, 0, k_phase * umma_k]))
                        with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                            txl.ptx[MMA](
                                txl.uint32(tmem_col)
                                + umma_group_idx * txl.uint32(umma_n * num_umma_stages)
                                + umma_stage * txl.uint32(umma_n),
                                desc_a,
                                desc_b,
                                runtime_instr_desc_hi,
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.uint32(0),
                                txl.ptx.pred(txl.uint32(k_phase)),
                            )
                    with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                        # The accumulator, the KV stage it read, and Q with the query's last task on this CTA.
                        mk.give(accum_full, umma_group_idx * txl.uint32(num_umma_stages) + umma_stage + num_math_warpgroups * num_umma_stages * (umma_phase), at=(umma_group_idx * txl.uint32(num_umma_stages) + umma_stage, umma_phase),
                                owns=(accum_data(umma_group_idx, umma_stage), kv_operand(umma_group_idx, kv_stage),
                                      q_read(q_stage, last_query_task(state))),
                                completion="tcgen05")
                    kv_state.advance()
                    umma_state.advance()
                pump(state)

        # ---------------- warps 0-7: math + epilogue ---------------------
        with math:
            # Math warps consume TMEM: wait on named barrier 9 for the UMMA
            # warp's tcgen05.alloc (see the UMMA role).
            txl.ptx.bar.sync(9, txl.uint32(num_math_threads + 2 * 32))
            math_wg_u32 = txl.cast(warpgroup_idx, "uint32")
            tmem_start_base = txl.uint32(tmem_col) + math_wg_u32 * txl.uint32(
                umma_n * num_umma_stages
            )
            math_thread_idx = txl.local_scalar(
                "uint32",
                init=(txl.cast(txl.warp_id_in_role(), "uint32") % txl.uint32(4)) * txl.uint32(32)
                + lane_idx_u32,
            )
            cached_weights = txl.alloc_local([next_n_atom, num_heads], "float32")
            is_paired_atom = txl.local_scalar("uint32", init=txl.uint32(0))
            state = scheduler_state()
            q_state = txl.RingState(num_q_stages)
            kv_state = txl.RingState(num_kv_stages)
            umma_state = txl.RingState(num_umma_stages)
            q_stage = txl.local_scalar("uint32", init=txl.uint32(0))
            has_q_stage = txl.local_scalar("uint32", init=txl.uint32(0))
            pump(state)

            def reduce_and_store(num_iters_c, kv_offset, scale_kv, umma_stage_idx_arg):
                accum = txl.alloc_local([num_heads], "float32")
                # relu(x) = (x + |x|) * 0.5; the epilogue accumulates 2*relu and
                # folds the 0.5 into the output scale so the ReLU runs on the
                # FMA pipe through the packed f32x2 add with abs source
                # modifiers, instead of scalar FMNMX on the ALU pipe.
                scale_kv_half = txl.local_scalar("float32")
                txl.ptx.mul.rn.f32(scale_kv_half, scale_kv, txl.float32(0.5))
                # The 32 columns of each row of this KV tile's logits this warp stores.
                warp0 = kv_offset + txl.cast(math_thread_idx - lane_idx_u32, "uint64")
                mk.take(launcher, txl.cast(kv_offset, "int64"), owns=tuple(
                    W(logits_flat[warp0 + txl.cast(txl.uint32(row), "uint64") * txl.cast(logits_stride, "uint64"):
                                  warp0 + txl.cast(txl.uint32(row), "uint64") * txl.cast(logits_stride, "uint64") + 32])
                    for row in range(num_iters_c)))
                for q_inner_i in range(num_iters_c):
                    tmem_addr = (
                        tmem_start_base
                        + umma_stage_idx_arg * txl.uint32(umma_n)
                        + txl.uint32(q_inner_i * num_heads)
                    )
                    txl.ptx[TC_LD](*[accum[h] for h in range(num_heads)], tmem_addr)
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    if q_inner_i == num_iters_c - 1:
                        # Release the UMMA stage right after the last TMEM load
                        # so the next MMA can start while the FMA chain and the
                        # store are still running (the original's order).
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        # Port: every lane's fence is ordered before lane 0's arrive (records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md).
                        txl.cuda.warp_sync()
                        with txl.if_(lane_idx == 0), txl.then_():
                            mk.give(accum_empty, math_wg_u32 * txl.uint32(num_umma_stages) + umma_stage_idx_arg + num_math_warpgroups * num_umma_stages * (umma_state.phase), at=(math_wg_u32 * txl.uint32(num_umma_stages) + umma_stage_idx_arg, umma_state.phase),
                                    owns=accum_data(math_wg_u32, umma_stage_idx_arg))
                    sum_0 = txl.cuda.make_float2(txl.float32(0), txl.float32(0))
                    sum_1 = txl.cuda.make_float2(txl.float32(0), txl.float32(0))
                    for head_j_group in range(num_heads // 4):
                        head_j = head_j_group * 4
                        sum_0 = relu2_fma_f32x2(
                            txl.cuda.make_float2(accum[head_j], accum[head_j + 1]),
                            txl.cuda.make_float2(
                                cached_weights[q_inner_i, head_j],
                                cached_weights[q_inner_i, head_j + 1],
                            ),
                            sum_0,
                        )
                        sum_1 = relu2_fma_f32x2(
                            txl.cuda.make_float2(accum[head_j + 2], accum[head_j + 3]),
                            txl.cuda.make_float2(
                                cached_weights[q_inner_i, head_j + 2],
                                cached_weights[q_inner_i, head_j + 3],
                            ),
                            sum_1,
                        )
                    sum_v = txl.local_scalar("uint64")
                    txl.ptx.add.rn.f32x2(sum_v, sum_0, sum_1)
                    _add = txl.local_scalar("float32")
                    txl.ptx.add.rn.f32(_add, txl.cuda.float2_x(sum_v), txl.cuda.float2_y(sum_v))
                    result_f32 = txl.local_scalar("float32")
                    txl.ptx.mul.rn.f32(result_f32, scale_kv_half, _add)
                    result = txl.cast(result_f32, logits_tir_dtype)
                    logits_offset = (
                        txl.cast(kv_offset, "uint64")
                        + txl.cast(txl.uint32(q_inner_i), "uint64")
                        * txl.cast(logits_stride, "uint64")
                        + txl.cast(math_thread_idx, "uint64")
                    )
                    if config.logits_dtype == "float32":
                        txl.ptx.st.global_.f32(logits_flat.ptr_to([logits_offset]), result)
                    else:
                        txl.ptx.st.global_.b16(logits_flat.ptr_to([logits_offset]), result)

            with txl.while_(state["fetched"][0] != txl.uint32(0)):
                with txl.if_(state["q_atom"][0] != state["next_q"][0]), txl.then_():
                    with txl.if_(has_q_stage != txl.uint32(0)), txl.then_():
                      with mk.task("reduce_query", (state["q_atom"][0], math_wg_u32)):
                        with txl.if_(lane_idx == 0), txl.then_():
                            # The previous query's weights, and its Q from the last task's accumulator.
                            mk.give(q_empty, q_stage + num_q_stages * (txl.Select(q_state.stage == txl.uint32(0), q_state.phase ^ txl.uint32(1), q_state.phase)), at=(q_stage, txl.Select(q_state.stage == txl.uint32(0), q_state.phase ^ txl.uint32(1), q_state.phase)),
                                    owns=(weight_read(q_stage), q_read(q_stage)))
                    txl.assign(q_stage, q_state.stage)
                    with mk.task("reduce_query", (state["next_q"][0], math_wg_u32)):
                      mk.take(q_full, q_stage + num_q_stages * (q_state.phase), at=(q_stage, q_state.phase), owns=weight_read(q_stage))
                      q_state.advance()
                      txl.assign(has_q_stage, txl.uint32(1))
                      for weight_i in range(next_n_atom):
                          for weight_j in range(num_heads // 4):
                              wc = weight_j * 4
                              txl.ptx.ld.shared.v4.f32(
                                  cached_weights[weight_i, wc],
                                  cached_weights[weight_i, wc + 1],
                                  cached_weights[weight_i, wc + 2],
                                  cached_weights[weight_i, wc + 3],
                                  smem_weights.ptr_to([q_stage, weight_i, wc]),
                              )
                    if config.varlen:
                        load_atom_advance(state["next_q"][0], batch_size)
                        txl.assign(
                            is_paired_atom, txl.cast(atom_advance_result == txl.uint32(2), "uint32")
                        )
                txl.assign(state["q_atom"][0], state["next_q"][0])
                txl.assign(state["kv_idx"][0], state["next_kv"][0])
                kv_offset = txl.local_scalar(
                    "uint64",
                    init=txl.cast(atom_to_token_idx_expr(state["q_atom"][0]), "uint64")
                    * txl.cast(logits_stride, "uint64")
                    + txl.cast((state["kv_idx"][0] + math_wg_u32) * txl.uint32(umma_m), "uint64"),
                )
                with mk.task("reduce_query", (state["q_atom"][0], math_wg_u32)):
                    kv_stage = kv_state.stage
                    kv_phase = kv_state.phase
                    mk.take(kv_full, math_wg_u32 * txl.uint32(num_kv_stages) + kv_stage + num_math_warpgroups * num_kv_stages * (kv_phase), at=(math_wg_u32 * txl.uint32(num_kv_stages) + kv_stage, kv_phase),
                            owns=kv_scale(math_wg_u32, kv_stage, math_thread_idx))
                    scale_kv = txl.local_scalar("float32")
                    txl.ptx.ld.shared.f32(
                        scale_kv, smem_kv_scales.ptr_to([math_wg_u32, kv_stage, math_thread_idx])
                    )
                    umma_stage = umma_state.stage
                    umma_phase = umma_state.phase
                    mk.take(accum_full, math_wg_u32 * txl.uint32(num_umma_stages) + umma_stage + num_math_warpgroups * num_umma_stages * (umma_phase), at=(math_wg_u32 * txl.uint32(num_umma_stages) + umma_stage, umma_phase),
                            owns=(accum_data(math_wg_u32, umma_stage), kv_operand(math_wg_u32, kv_stage),
                                  q_read(q_stage, last_query_task(state))))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    # Port: the warp's scale reads are ordered before lane 0's arrive (records/deepgemm_sm100_fp8_paged_mqa_logits/plan.md).
                    txl.cuda.warp_sync()
                    with txl.if_(lane_idx == 0), txl.then_():
                        mk.give(kv_empty, math_wg_u32 * txl.uint32(num_kv_stages) + kv_stage + num_math_warpgroups * num_kv_stages * (kv_phase), at=(math_wg_u32 * txl.uint32(num_kv_stages) + kv_stage, kv_phase),
                                owns=(kv_operand(math_wg_u32, kv_stage),
                                      # The scales of this warp's 32 threads.
                                      W(smem_kv_scales[math_wg_u32:math_wg_u32 + 1, kv_stage:kv_stage + 1,
                                                       math_thread_idx - lane_idx_u32:math_thread_idx - lane_idx_u32 + 32])))
                    if config.varlen:
                        with txl.if_(is_paired_atom != txl.uint32(0)):
                            with txl.then_():
                                reduce_and_store(next_n_atom, kv_offset, scale_kv, umma_stage)
                            with txl.else_():
                                reduce_and_store(1, kv_offset, scale_kv, umma_stage)
                    elif k_pad_odd_n:
                        with txl.if_(
                            state["q_atom"][0] % txl.uint32(num_next_n_atoms)
                            == txl.uint32(num_next_n_atoms - 1)
                        ):
                            with txl.then_():
                                reduce_and_store(1, kv_offset, scale_kv, umma_stage)
                            with txl.else_():
                                reduce_and_store(next_n_atom, kv_offset, scale_kv, umma_stage)
                    else:
                        reduce_and_store(next_n_atom, kv_offset, scale_kv, umma_stage)
                    kv_state.advance()
                    umma_state.advance()
                pump(state)
            txl.ptx.griddepcontrol.launch_dependents()
            with mk.task("reduce_query", (state["q_atom"][0], math_wg_u32)):
                txl.ptx.bar.sync(8, txl.uint32(num_math_threads))
                mk.give(launcher, 0, owns=(weight_read(q_stage, has_q_stage != txl.uint32(0)),
                                           q_read(q_stage, has_q_stage != txl.uint32(0))))
            with txl.if_(txl.warp_id_in_role() == 0), txl.then_():
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                    txl.uint32(tmem_col), txl.uint32(num_tmem_cols)
                )

    return sm100_fp8_paged_mqa_logits.func
