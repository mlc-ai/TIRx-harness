# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DeepGEMM SM100 FP8 MQA logits decomposed into Tasks; see records/deepgemm_sm100_fp8_mqa_logits/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.deepgemm.mqa_logits_fp8 import (
    Any,
    _make_config,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    config = _make_config(**kwargs)
    num_heads = config.num_heads
    head_dim = config.head_dim
    block_q = config.block_q
    block_kv = config.block_kv
    num_q_stages = 3
    num_kv_stages = 5
    num_tmem_stages = 3
    num_specialized_threads = 128
    num_math_threads = 256
    num_math_warpgroups = num_math_threads // 128
    num_threads = num_specialized_threads + num_math_threads
    num_warps = num_threads // 32
    spec_warp_start = num_math_warpgroups * 4
    umma_m = 128
    umma_k = 32
    umma_n = block_q * num_heads
    smem_q_size_per_stage = block_q * num_heads * head_dim
    smem_weight_size_per_stage = block_q * num_heads * 4
    smem_kv_size_per_stage = block_kv * head_dim
    smem_kv_scale_size_per_stage = block_kv * 4
    _SWZ = {32: txl.SwizzleMode.SWIZZLE_32B_ATOM, 64: txl.SwizzleMode.SWIZZLE_64B_ATOM, 128: txl.SwizzleMode.SWIZZLE_128B_ATOM}[head_dim]
    swizzle_alignment = 8 * head_dim

    num_accum_tmem_cols = block_q * num_heads * num_tmem_stages
    num_tmem_cols = 32
    for bound in (32, 64, 128, 256):
        if num_accum_tmem_cols > bound:
            num_tmem_cols = bound * 2
    if num_tmem_cols > 512:
        raise ValueError(f"tensor memory columns {num_tmem_cols} exceeds SM100 single-CTA limit")
    logits_tir_dtype = "float32" if config.logits_dtype == "float32" else "bfloat16"

    TMA_G2S_1D = (
        "cp.async.bulk.tensor.1d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
    )
    TMA_G2S_2D = (
        "cp.async.bulk.tensor.2d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::1.L2::cache_hint"
    )
    MMA = "tcgen05.mma.cta_group::1.kind::f8f6f4"
    TC_LD = f"tcgen05.ld.sync.aligned.32x32b.x{num_heads // 2}.b32"
    desc_sdo = head_dim // 2
    desc_swizzle = {32: 1, 64: 2, 128: 3}[head_dim]

    @txl.kernel()
    def sm100_fp8_mqa_logits(
        seq_len: "uint32",
        seq_len_kv: "uint32",
        max_seqlen_k: "uint32",
        num_q_blocks: "uint32",
        logits_stride: "uint32",
        cu_seq_len_k_start: txl.Tensor((txl.int64(),), "int32"),
        cu_seq_len_k_end: txl.Tensor((txl.int64(),), "int32"),
        logits_flat: txl.Tensor((txl.int64(),), logits_tir_dtype),
        kv_scales_map: txl.Ptr(txl.TensorMap),
        kv_map: txl.Ptr(txl.TensorMap),
        weights_map: txl.Ptr(txl.TensorMap),
        q_map: txl.Ptr(txl.TensorMap),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=config.num_sms, block=num_warps * 32, programmatic_stream_serialization=True
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        cache_policy_evict_normal = txl.uint64(0x1000000000000000)
        sm_idx_u32 = txl.cast(txl.cta_id(), "uint32")
        warp_idx = txl.warp_id()
        warpgroup_idx = txl.cuda.warpgroup_id()
        lane_idx_u32 = txl.cast(txl.lane_id(), "uint32")

        # One elected lane of warp 0 prefetches every descriptor before any
        # pipeline traffic (the former dispatcher's placement).
        for m in (q_map, weights_map, kv_map, kv_scales_map):
            with txl.if_(warp_idx == 0), txl.then_():
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    txl.ptx.prefetch.tensormap(txl.address_of(m))

        smem = txl.smem_pool()
        smem_q = smem.alloc(
            (num_q_stages, block_q * num_heads, head_dim),
            "uint8",
            swizzle=_SWZ,
            align=swizzle_alignment,
        )
        smem_weights = smem.alloc((num_q_stages, block_q, num_heads), "float32", align=16)
        smem_kv = smem.alloc(
            (num_kv_stages, block_kv, head_dim), "uint8", swizzle=_SWZ, align=swizzle_alignment
        )
        smem_kv_scales = smem.alloc((num_kv_stages, block_kv), "float32", align=16)
        q_pipe = txl.Pipeline(
            smem,
            num_q_stages,
            full="tma",
            empty="mbar",
            init_full=1,
            init_empty=num_math_threads + 1,
        )
        kv_pipe = txl.Pipeline(
            smem, num_kv_stages, full="tma", empty="mbar", init_full=1, init_empty=num_math_threads
        )
        tmem_pipe = txl.Pipeline(
            smem, num_tmem_stages, full="tcgen05", empty="mbar", init_full=1, init_empty=128
        )
        tmem_ptr_in_smem = smem.alloc((1,), "uint32", align=4)
        # TMEM D is addressed by its fixed column base.  The allocator is
        # asserted to return base zero below, so no TIR tmem buffer is needed.
        tmem_col = 0

        launcher = mk.link()
        q_full = mk.link(mk.contracts.Mbarrier, q_pipe.full)
        q_empty = mk.link(mk.contracts.Mbarrier, q_pipe.empty)
        kv_full = mk.link(mk.contracts.Mbarrier, kv_pipe.full)
        kv_empty = mk.link(mk.contracts.Mbarrier, kv_pipe.empty)
        tm_full = mk.link(mk.contracts.Mbarrier, tmem_pipe.full)
        tm_empty = mk.link(mk.contracts.Mbarrier, tmem_pipe.empty)

        def q_operand(stage, present):
            """The Q stage's bytes as an MMA operand, or none."""
            count = int(present) if isinstance(present, bool) else txl.if_then_else(present, 1, 0)
            return R(smem_q.buf[stage : stage + count, :, :])

        def q_data(stage):
            return (W(smem_q[stage]), W(smem_weights[stage:stage + 1, :, :]))

        def kv_data(stage):
            return (W(smem_kv[stage]), W(smem_kv_scales[stage:stage + 1, :]))

        def kv_half(stage, group):
            return W(smem_kv.buf[stage:stage + 1, group * umma_m:(group + 1) * umma_m, :])

        def accum_data(stage):
            return W((tmem_ptr_in_smem, stage * umma_n, (stage + 1) * umma_n))

        for stage in range(num_q_stages):
            mk.give(q_empty, stage + num_q_stages * (1), at=(stage, 1), completion="init", owns=q_data(stage))
        for stage in range(num_kv_stages):
            mk.give(kv_empty, stage + num_kv_stages * (1), at=(stage, 1), completion="init", owns=kv_data(stage))
        for stage in range(num_tmem_stages):
            mk.give(tm_empty, stage + num_tmem_stages * (1), at=(stage, 1), completion="init", owns=accum_data(stage))

        seq_k_start = txl.alloc_local([block_q], "uint32")
        seq_k_end = txl.alloc_local([block_q], "uint32")
        schedule_result = txl.alloc_local([2], "uint32")

        def store_logits(flat_offset, value):
            # Scalar predicated store: per-thread non-contiguous output.
            if config.logits_dtype == "float32":
                txl.ptx.st.global_.f32(logits_flat.ptr_to([flat_offset]), value)
            else:
                txl.ptx.st.global_.b16(logits_flat.ptr_to([flat_offset]), value)

        def load_schedule(q_idx):
            schedule_start = txl.local_scalar("uint32")
            schedule_end = txl.local_scalar("uint32")
            txl.assign(schedule_start, txl.uint32(0xFFFFFFFF))
            txl.assign(schedule_end, txl.uint32(0))
            for schedule_i in range(block_q):
                row_idx = txl.min(
                    q_idx * txl.uint32(block_q) + txl.uint32(schedule_i), seq_len - txl.uint32(1)
                )
                row = txl.alloc_local([2], "int32")
                txl.ptx.ld.global_.s32(
                    row[0], cu_seq_len_k_start.ptr_to([txl.cast(row_idx, "int32")])
                )
                txl.ptx.mov.b32(
                    seq_k_start[schedule_i], txl.min(txl.cast(row[0], "uint32"), seq_len_kv)
                )
                txl.ptx.ld.global_.s32(
                    row[1], cu_seq_len_k_end.ptr_to([txl.cast(row_idx, "int32")])
                )
                txl.ptx.mov.b32(
                    seq_k_end[schedule_i], txl.min(txl.cast(row[1], "uint32"), seq_len_kv)
                )
                txl.assign(schedule_start, txl.min(schedule_start, seq_k_start[schedule_i]))
                txl.assign(schedule_end, txl.max(schedule_end, seq_k_end[schedule_i]))
            txl.assign(schedule_start, schedule_start // txl.uint32(4) * txl.uint32(4))
            txl.ptx.mov.b32(schedule_result[0], schedule_start)
            txl.ptx.mov.b32(
                schedule_result[1],
                (schedule_end - schedule_start + txl.uint32(block_kv - 1)) // txl.uint32(block_kv),
            )

        def wrelu_reduce(accum, weights, row):
            """0.5 * sum_h w[row,h] * (a[h] + |a[h]|) — orig:L346-383.

            Packed f32x2 throughout: one uint64 carries each pair, and the
            two running sums are only unpacked at the end. Kernel-specific
            math, so a local closure (design doc principle 4).
            """
            sum_0 = txl.alloc_local([1], "uint64")
            sum_1 = txl.alloc_local([1], "uint64")
            accum_pair = txl.local_scalar("uint64")
            abs_pair = txl.local_scalar("uint64")
            relu_pair = txl.local_scalar("uint64")
            weight_pair = txl.local_scalar("uint64")
            abs_lo = txl.local_scalar("float32")
            abs_hi = txl.local_scalar("float32")
            total = txl.local_scalar("uint64")
            total_lo = txl.local_scalar("float32")
            total_hi = txl.local_scalar("float32")
            result = txl.local_scalar("float32")
            txl.ptx.mov.b64(sum_0[0], txl.float32(0), txl.float32(0))
            txl.ptx.mov.b64(sum_1[0], txl.float32(0), txl.float32(0))
            for head in range(0, num_heads, 4):
                for pair, acc_sum in ((head, sum_0), (head + 2, sum_1)):
                    txl.ptx.mov.b64(accum_pair, accum[pair], accum[pair + 1])
                    txl.ptx.abs.f32(abs_lo, accum[pair])
                    txl.ptx.abs.f32(abs_hi, accum[pair + 1])
                    txl.ptx.mov.b64(abs_pair, abs_lo, abs_hi)
                    txl.ptx.add.rn.f32x2(relu_pair, accum_pair, abs_pair)
                    txl.ptx.mov.b64(weight_pair, weights[row, pair], weights[row, pair + 1])
                    txl.ptx.fma.rn.f32x2(acc_sum[0], relu_pair, weight_pair, acc_sum[0])
            txl.ptx.add.rn.f32x2(total, sum_0[0], sum_1[0])
            txl.ptx.mov.b64(total_lo, total_hi, total)
            txl.ptx.add.rn.f32(result, total_lo, total_hi)
            txl.ptx.mul.rn.f32(result, result, txl.float32(0.5))
            return result

        txl.ptx.fence.mbarrier_init.release.cluster()
        # Keep the collective under the entry-owned warp-uniform id.  The
        # generic pool guard declares a second warp scope, which is not a safe
        # lowering boundary for this persistent kernel.
        with txl.if_(warp_idx == spec_warp_start + 2), txl.then_():
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_ptr_in_smem[0]), txl.uint32(num_tmem_cols)
            )
        txl.cuda.cta_sync()
        txl.ptx.griddepcontrol.wait()

        # ---------------- roles ----------------------------------------
        sp = txl.specialize()
        math = sp.role("math", warps=list(range(spec_warp_start)), regs=224)
        q_tma = sp.role("q_tma", warps=[spec_warp_start], regs=56)
        kv_tma = sp.role("kv_tma", warps=[spec_warp_start + 1], regs=56)
        mma = sp.role("mma", warps=[spec_warp_start + 2], regs=56)
        idle = sp.role("idle", warps=[spec_warp_start + 3], regs=56)

        # ---------------- warp 8: Q + weights ---------------------------
        with q_tma:
            # elect_sync wraps the WHOLE loop, as the original does: the ring
            # cursors stay elect-lane locals on the uniform datapath. G3's
            # loop-level rule means this placement is preserved exactly.
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                q_state = txl.RingState(num_q_stages)
                q_idx = txl.local_scalar("uint32", init=sm_idx_u32)
                with txl.while_(q_idx < num_q_blocks):
                    with mk.task('load_query', q_idx):
                        mk.take(q_empty, q_state.stage + num_q_stages * (q_state.phase ^ txl.uint32(1)), at=(q_state.stage, q_state.phase ^ txl.uint32(1)), owns=q_data(q_state.stage))
                        q_inputs = (R((q_map, (0, head_dim), (q_idx * block_q * num_heads, (q_idx + 1) * block_q * num_heads))), R((weights_map, (0, num_heads), (q_idx * block_q, (q_idx + 1) * block_q))))
                        mk.take(launcher, q_idx, owns=q_inputs)
                        txl.ptx[TMA_G2S_2D](
                            smem_q[q_state.stage].ptr_to(0, 0),
                            txl.address_of(q_map),
                            txl.int32(0),
                            txl.cast(q_idx * txl.uint32(block_q * num_heads), "int32"),
                            q_pipe.full.ptr_to([q_state.stage]),
                            cache_policy_evict_normal,
                        )
                        txl.ptx[TMA_G2S_2D](
                            smem_weights.ptr_to([q_state.stage, 0, 0]),
                            txl.address_of(weights_map),
                            txl.int32(0),
                            txl.cast(q_idx * txl.uint32(block_q), "int32"),
                            q_pipe.full.ptr_to([q_state.stage]),
                            cache_policy_evict_normal,
                        )
                        mk.give(q_full, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase), owns=q_data(q_state.stage), completion="target", tx=smem_q_size_per_stage + smem_weight_size_per_stage)
                    txl.assign(q_idx, q_idx + txl.uint32(config.num_sms))
                    q_state.advance()
            txl.cuda.warp_sync()

        # ---------------- warp 9: KV + KV scales ------------------------
        with kv_tma:
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                kv_state = txl.RingState(num_kv_stages)
                q_idx = txl.local_scalar("uint32")
                kv_idx = txl.local_scalar("uint32")
                txl.assign(q_idx, sm_idx_u32)
                with txl.while_(q_idx < num_q_blocks):
                    load_schedule(q_idx)
                    kv_start = schedule_result[0]
                    txl.assign(kv_idx, txl.uint32(0))
                    with txl.while_(kv_idx < schedule_result[1]):
                        with mk.task('load_key_value', (q_idx, kv_idx)):
                            mk.take(kv_empty, kv_state.stage + num_kv_stages * (kv_state.phase ^ txl.uint32(1)), at=(kv_state.stage, kv_state.phase ^ txl.uint32(1)), owns=kv_data(kv_state.stage))
                            kv_row0 = kv_start + kv_idx * txl.uint32(block_kv)
                            kv_inputs = (R((kv_map, (0, head_dim), (kv_row0, kv_row0 + block_kv))), R((kv_scales_map, (kv_row0, kv_row0 + block_kv))))
                            mk.take(launcher, kv_idx, owns=kv_inputs)
                            txl.ptx[TMA_G2S_2D](
                                smem_kv[kv_state.stage].ptr_to(0, 0),
                                txl.address_of(kv_map),
                                txl.int32(0),
                                txl.cast(kv_row0, "int32"),
                                kv_pipe.full.ptr_to([kv_state.stage]),
                                cache_policy_evict_normal,
                            )
                            txl.ptx[TMA_G2S_1D](
                                smem_kv_scales.ptr_to([kv_state.stage, 0]),
                                txl.address_of(kv_scales_map),
                                txl.cast(kv_row0, "int32"),
                                kv_pipe.full.ptr_to([kv_state.stage]),
                                cache_policy_evict_normal,
                            )
                            mk.give(kv_full, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=kv_data(kv_state.stage), completion="target", tx=smem_kv_size_per_stage + smem_kv_scale_size_per_stage)
                        txl.assign(kv_idx, kv_idx + txl.uint32(1))
                        kv_state.advance()
                    txl.assign(q_idx, q_idx + txl.uint32(config.num_sms))

        # ---------------- warp 10: MMA issuer ---------------------------
        with mma:
            tmem_allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tmem_allocated, tmem_ptr_in_smem.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(tmem_allocated == txl.uint32(0))
            desc_i = txl.local_scalar("uint32")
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
            desc_a = txl.local_scalar("uint64")
            desc_b = txl.local_scalar("uint64")
            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                q_state = txl.RingState(num_q_stages)
                kv_state = txl.RingState(num_kv_stages)
                tmem_state = txl.RingState(num_tmem_stages)
                q_idx = txl.local_scalar("uint32")
                kv_idx = txl.local_scalar("uint32")
                txl.assign(q_idx, sm_idx_u32)
                with txl.while_(q_idx < num_q_blocks):
                    load_schedule(q_idx)
                    with mk.task('mma_query', q_idx):
                        mk.take(q_full, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase), owns=q_operand(q_state.stage, True))
                        txl.assign(kv_idx, txl.uint32(0))
                        with txl.while_(kv_idx < schedule_result[1]):
                            mk.take(kv_full, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=W(smem_kv[kv_state.stage]))
                            for math_wg_i in range(num_math_warpgroups):
                                mk.take(tm_empty, tmem_state.stage + num_tmem_stages * (tmem_state.phase ^ txl.uint32(1)), at=(tmem_state.stage, tmem_state.phase ^ txl.uint32(1)), owns=accum_data(tmem_state.stage))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                txl.cuda.tcgen05.encode_matrix_descriptor(
                                    txl.address_of(desc_a),
                                    smem_kv[kv_state.stage].ptr_to(math_wg_i * umma_m, 0),
                                    ldo=0,
                                    sdo=desc_sdo,
                                    swizzle=desc_swizzle,
                                )
                                txl.cuda.tcgen05.encode_matrix_descriptor(
                                    txl.address_of(desc_b),
                                    smem_q[q_state.stage].ptr_to(0, 0),
                                    ldo=0,
                                    sdo=desc_sdo,
                                    swizzle=desc_swizzle,
                                )
                                for ki in range(head_dim // umma_k):
                                    offset = ki * umma_k // 16
                                    txl.ptx[MMA](
                                        txl.uint32(tmem_col)
                                        + txl.cast(tmem_state.stage, "uint32") * txl.uint32(umma_n),
                                        txl.smem_desc_add_16B_offset(desc_a, offset),
                                        txl.smem_desc_add_16B_offset(desc_b, offset),
                                        desc_i,
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.ptx.pred(txl.uint32(ki)),
                                    )
                                mk.give(tm_full, tmem_state.stage + num_tmem_stages * (tmem_state.phase), at=(tmem_state.stage, tmem_state.phase), owns=(accum_data(tmem_state.stage), kv_half(kv_state.stage, math_wg_i),
                                               q_operand(q_state.stage, math_wg_i == num_math_warpgroups - 1
                                                         and kv_idx + txl.uint32(1) == schedule_result[1])),
                                        completion="tcgen05")
                                tmem_state.advance()
                            txl.assign(kv_idx, kv_idx + txl.uint32(1))
                            kv_state.advance()
                        mk.give(q_empty, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase),
                                owns=q_operand(q_state.stage, schedule_result[1] == txl.uint32(0)))
                    txl.assign(q_idx, q_idx + txl.uint32(config.num_sms))
                    q_state.advance()
            txl.cuda.warp_sync()

        with idle:
            pass

        # ---------------- warps 0-7: math + epilogue --------------------
        with math:
            math_thread_idx = txl.cast(txl.tid_in_role(), "uint32")
            accum = txl.alloc_local([num_heads], "float32")
            cached_weights = txl.alloc_local([block_q, num_heads], "float32")
            q_row_off_base = txl.local_scalar("uint64")
            q_state = txl.RingState(num_q_stages)
            kv_state = txl.RingState(num_kv_stages)
            tmem_state = txl.RingState(
                num_tmem_stages, stage=warpgroup_idx, stride=num_math_warpgroups
            )
            q_idx = txl.local_scalar("uint32")
            kv_idx = txl.local_scalar("uint32")
            kv_offset = txl.local_scalar("uint32")
            txl.assign(q_idx, sm_idx_u32)
            with txl.while_(q_idx < num_q_blocks):
                load_schedule(q_idx)
                with mk.task('reduce_query', q_idx):
                    # The query block's logits rows (both warpgroups store into them).
                    mk.take(launcher, q_idx, owns=W(logits_flat[
                        q_idx * block_q * logits_stride : (q_idx + 1) * block_q * logits_stride]))
                    mk.take(q_full, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase), owns=R(smem_weights[q_state.stage:q_state.stage + 1, :, :]))
                    with txl.if_(schedule_result[1] > txl.uint32(0)), txl.then_():
                        for weight_i in range(block_q):
                            for weight_j in range(num_heads // 4):
                                wc = weight_j * 4
                                txl.ptx.ld.shared.v4.f32(
                                    cached_weights[weight_i, wc],
                                    cached_weights[weight_i, wc + 1],
                                    cached_weights[weight_i, wc + 2],
                                    cached_weights[weight_i, wc + 3],
                                    smem_weights.ptr_to([q_state.stage, weight_i, wc]),
                                )
                        txl.assign(
                            q_row_off_base,
                            txl.cast(q_idx * txl.uint32(block_q), "uint64")
                            * txl.cast(logits_stride, "uint64"),
                        )
                        # Publish the generic-proxy weight reads before this
                        # consumer releases the Q stage for a later TMA overwrite.
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.assign(kv_offset, schedule_result[0] + math_thread_idx)
                        txl.assign(kv_idx, txl.uint32(0))
                        with txl.while_(kv_idx < schedule_result[1]):
                            mk.take(kv_full, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=W(smem_kv_scales[kv_state.stage:kv_state.stage + 1, math_thread_idx:math_thread_idx + 1]))
                            scale_kv = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(
                                scale_kv, smem_kv_scales.ptr_to([kv_state.stage, math_thread_idx])
                            )
                            mk.take(tm_full, tmem_state.stage + num_tmem_stages * (tmem_state.phase), at=(tmem_state.stage, tmem_state.phase),
                                    owns=(accum_data(tmem_state.stage), kv_half(kv_state.stage, warpgroup_idx),
                                          q_operand(q_state.stage, (kv_idx + txl.uint32(1) == schedule_result[1])
                                                    & (warpgroup_idx == num_math_warpgroups - 1))))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            txl.ptx.fence.proxy.async_.shared__cta()
                            mk.give(kv_empty, kv_state.stage + num_kv_stages * (kv_state.phase), at=(kv_state.stage, kv_state.phase), owns=(kv_half(kv_state.stage, warpgroup_idx), W(smem_kv_scales[kv_state.stage:kv_state.stage + 1, math_thread_idx:math_thread_idx + 1])))
                            tmem_stage_base = txl.uint32(tmem_col) + txl.cast(tmem_state.stage, "uint32") * txl.uint32(umma_n)
                            for q_inner_i in range(block_q):
                                tmem_addr = tmem_stage_base + txl.uint32(q_inner_i * num_heads)
                                txl.ptx[TC_LD](
                                    *[accum[h] for h in range(num_heads // 2)],
                                    txl.cuda.get_tmem_addr(txl.uint32(0), 0, tmem_addr),
                                )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                txl.ptx[TC_LD](
                                    *[accum[num_heads // 2 + h] for h in range(num_heads // 2)],
                                    txl.cuda.get_tmem_addr(
                                        txl.uint32(0), 0, tmem_addr + txl.uint32(num_heads // 2)
                                    ),
                                )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                reduced = wrelu_reduce(accum, cached_weights, q_inner_i)
                                result = txl.cast(scale_kv * reduced, logits_tir_dtype)
                                q_offset = q_row_off_base + txl.cast(txl.uint32(q_inner_i), "uint64") * txl.cast(logits_stride, "uint64")
                                if config.compressed_logits:
                                    # Unconditional store with the column clamped
                                    # into the row's stride padding; a range guard
                                    # would become a BSSY/BRA region.
                                    col = txl.min(
                                        kv_offset - seq_k_start[q_inner_i], logits_stride - txl.uint32(1)
                                    )
                                    store_logits(q_offset + txl.cast(col, "uint64"), result)
                                else:
                                    store_logits(q_offset + txl.cast(kv_offset, "uint64"), result)
                            # Release the tmem stage once per kv block AFTER the
                            # token loop; inside the last token ptxas fuses it with
                            # the compressed guard branch.
                            # Port: the accumulator's loads are ordered before the arrive (records/deepgemm_sm100_fp8_mqa_logits/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(tm_empty, tmem_state.stage + num_tmem_stages * (tmem_state.phase), at=(tmem_state.stage, tmem_state.phase), owns=accum_data(tmem_state.stage))
                            txl.assign(kv_idx, kv_idx + txl.uint32(1))
                            txl.assign(kv_offset, kv_offset + txl.uint32(block_kv))
                            kv_state.advance()
                            tmem_state.advance()
                    mk.give(q_empty, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase),
                            owns=(R(smem_weights[q_state.stage:q_state.stage + 1, :, :]),
                                  q_operand(q_state.stage, (schedule_result[1] > txl.uint32(0))
                                            & (warpgroup_idx == num_math_warpgroups - 1))))
                txl.assign(q_idx, q_idx + txl.uint32(config.num_sms))
                q_state.advance()
            txl.ptx.bar.sync(8, txl.uint32(num_math_threads))
            with txl.if_(warp_idx == 0), txl.then_():
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                    txl.uint32(tmem_col), txl.uint32(num_tmem_cols)
                )

    # `@txl.kernel` has no `attrs=`, so the launch metadata the original sets on
    # its PrimFunc is applied to the traced one here. `Kernel.func` is a plain
    # attribute (entry.py), and `Kernel.mod` reads it, so this reaches compile.
    sm100_fp8_mqa_logits.func = sm100_fp8_mqa_logits.func.with_attr("tirx.persistent_kernel", True)
    return sm100_fp8_mqa_logits.func
