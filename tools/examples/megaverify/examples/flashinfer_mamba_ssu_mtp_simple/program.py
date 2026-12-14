# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer selective-state-update MTP simple kernel decomposed into Tasks; see records/flashinfer_mamba_ssu_mtp_simple/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.mamba.selective_state_update_mtp_simple import (
    _FLT_LOWEST,
    _LN_2,
    _LOG2_E,
    _bf16_word_to_f32x2,
    _cvt_rs_f16x2_f32,
    _extract_u16,
    _global_load_index_s64,
    _load_weight,
    _shfl_down_f32,
    _shfl_idx_f32,
    _specialization,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    """Build the K entry for one MTP simple specialization."""
    spec = _specialization(kwargs)
    schedule_heads_first = bool(kwargs.get("_schedule_heads_first", False))
    min_blocks_per_sm = int(kwargs.get("_min_blocks_per_sm", 0))

    ACCEPTED_DTYPE = spec["ACCEPTED_DTYPE"]
    ASSUME_NO_PAD = spec["ASSUME_NO_PAD"]
    CU_SEQLENS_DTYPE = spec["CU_SEQLENS_DTYPE"]
    DIM = spec["DIM"]
    DIM_PER_CTA = spec["DIM_PER_CTA"]
    DSTATE = spec["DSTATE"]
    DSTATE_PAD = spec["DSTATE_PAD"]
    DT_SOFTPLUS = spec["DT_SOFTPLUS"]
    ELEMS_PER_TILE = spec["ELEMS_PER_TILE"]
    ELEMS_PER_TILE_MEMBER = spec["ELEMS_PER_TILE_MEMBER"]
    HAS_CU_SEQLENS = spec["HAS_CU_SEQLENS"]
    HAS_D = spec["HAS_D"]
    HAS_DST_INDICES = spec["HAS_DST_INDICES"]
    HAS_DT_BIAS = spec["HAS_DT_BIAS"]
    HAS_INTERMEDIATE_INDICES = spec["HAS_INTERMEDIATE_INDICES"]
    HAS_INTERMEDIATE_STATES = spec["HAS_INTERMEDIATE_STATES"]
    HAS_NUM_ACCEPTED_TOKENS = spec["HAS_NUM_ACCEPTED_TOKENS"]
    HAS_STATE_INDICES = spec["HAS_STATE_INDICES"]
    HAS_Z = spec["HAS_Z"]
    HEADS_PER_GROUP = spec["HEADS_PER_GROUP"]
    INDEX_DTYPE = spec["INDEX_DTYPE"]
    NHEADS = spec["NHEADS"]
    NTOKENS = spec["NTOKENS"]
    NUM_PASSES = spec["NUM_PASSES"]
    NUM_TILES = spec["NUM_TILES"]
    OUT_ALIGNED = spec["OUT_ALIGNED"]
    OUT_ALIGNED_16 = NTOKENS % 4 == 0  # s_out follows the 128-byte-aligned x tile and NTOKENS dt words
    PAIRS_PER_TILE_MEMBER = spec["PAIRS_PER_TILE_MEMBER"]
    PHILOX_ROUNDS = spec["PHILOX_ROUNDS"]
    SCALE_STATE = spec["SCALE_STATE"]
    STATE_BYTES = spec["STATE_BYTES"]
    STATE_DTYPE = spec["STATE_DTYPE"]
    STATE_STAGES = spec["STATE_STAGES"]
    UPDATE_STATE = spec["UPDATE_STATE"]
    WEIGHT_DTYPE = spec["WEIGHT_DTYPE"]

    @txl.kernel()
    def selective_state_update_mtp_simple(
        state: txl.Tensor((txl.int64(),), spec["STATE_DTYPE"]),
        state_scale: txl.Tensor((txl.int64(),), "float32"),
        x: txl.Tensor((txl.int64(),), "bfloat16"),
        dt: txl.Tensor((txl.int64(),), spec["WEIGHT_DTYPE"]),
        matrix_a: txl.Tensor((txl.int64(),), "float32"),
        matrix_b: txl.Tensor((txl.int64(),), "bfloat16"),
        matrix_c: txl.Tensor((txl.int64(),), "bfloat16"),
        d_weight: txl.Tensor((txl.int64(),), spec["WEIGHT_DTYPE"]),
        z: txl.Tensor((txl.int64(),), "bfloat16"),
        dt_bias: txl.Tensor((txl.int64(),), spec["WEIGHT_DTYPE"]),
        state_indices: txl.Tensor((txl.int64(),), spec["INDEX_DTYPE"]),
        dst_indices: txl.Tensor((txl.int64(),), spec["INDEX_DTYPE"]),
        intermediate_states: txl.Tensor((txl.int64(),), spec["STATE_DTYPE"]),
        intermediate_indices: txl.Tensor((txl.int64(),), spec["INDEX_DTYPE"]),
        intermediate_scales: txl.Tensor((txl.int64(),), "float32"),
        cu_seqlens: txl.Tensor((txl.int64(),), spec["CU_SEQLENS_DTYPE"]),
        num_accepted_tokens: txl.Tensor((txl.int64(),), spec["ACCEPTED_DTYPE"]),
        rand_seed: txl.Tensor((txl.int64(),), "int64"),
        output: txl.Tensor((txl.int64(),), "bfloat16"),
        state_stride_batch: "int64",
        state_scale_stride_batch: "int64",
        x_stride_batch: "int64",
        x_stride_mtp: "int64",
        dt_stride_batch: "int64",
        dt_stride_mtp: "int64",
        b_stride_batch: "int64",
        b_stride_mtp: "int64",
        c_stride_batch: "int64",
        c_stride_mtp: "int64",
        z_stride_batch: "int64",
        z_stride_mtp: "int64",
        out_stride_batch: "int64",
        out_stride_mtp: "int64",
        state_indices_stride_batch: "int64",
        state_indices_stride_t: "int64",
        dst_indices_stride_batch: "int64",
        dst_indices_stride_t: "int64",
        cache_steps: "int32",
        nheads_runtime: "int32",
        ngroups_runtime: "int32",
        dt_softplus: "int32",
        update_state: "int32",
        pad_slot_id: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(spec["NHEADS"], spec["BATCH"], spec["CTAS_PER_HEAD"])
                if schedule_heads_first
                else (spec["BATCH"], spec["NHEADS"], spec["CTAS_PER_HEAD"]),
                block=128,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=min_blocks_per_sm or None),
            backend_config=resolve_backend_config(backend_config),
        )

        launcher = mk.link()

        cta_x, cta_y, cta_z = txl.cta_id()
        if schedule_heads_first:
            head, seq_idx = cta_x, cta_y
        else:
            seq_idx, head = cta_x, cta_y
        smem = txl.smem_pool()
        s_b = smem.alloc((spec["NTOKENS"] * spec["DSTATE_PAD"],), "bfloat16", align=128)
        s_c = smem.alloc((spec["NTOKENS"] * spec["DSTATE_PAD"],), "bfloat16", align=128)
        s_x = smem.alloc((spec["NTOKENS"] * spec["DIM_PER_CTA"],), "bfloat16", align=128)
        s_dt = smem.alloc((spec["NTOKENS"],), "float32", align=4)
        s_out = smem.alloc((spec["NTOKENS"] * spec["DIM_PER_CTA"],), "float32", align=4)
        s_dst_slots = smem.alloc((spec["NTOKENS"],), "int64", align=8)
        s_state = smem.alloc(
            (spec["STATE_STAGES"] * 16 * spec["DSTATE_PAD"],), spec["STATE_DTYPE"], align=128
        )
        roles = txl.specialize()
        load_b = roles.role("load_b", warps=[0])
        load_c = roles.role("load_c", warps=[1])
        roles.role("common_only", warps=[2, 3])

        lane = txl.lane_id()
        warp = txl.warp_id()
        flat_tid = txl.thread_id()
        dim_offset = cta_z * DIM_PER_CTA
        kv_group = head // HEADS_PER_GROUP
        bos = txl.local_scalar("int32")
        seq_len = txl.local_scalar("int32")
        active_seq_len = seq_len if HAS_CU_SEQLENS else NTOKENS
        is_pad = txl.local_scalar("int32")
        state_ptr_offset_i32 = txl.local_scalar("int32")
        state_batch = txl.local_scalar("int64")
        state_head_offset = txl.local_scalar("int64")
        b_base = txl.local_scalar("int64")
        b_tstride = txl.local_scalar("int64")
        c_base = txl.local_scalar("int64")
        c_tstride = txl.local_scalar("int64")
        x_base = txl.local_scalar("int64")
        x_tstride = txl.local_scalar("int64")
        dt_base = txl.local_scalar("int64")
        dt_tstride = txl.local_scalar("int64")
        a_value = txl.local_scalar("float32")
        d_value = txl.local_scalar("float32")

        def _span(lo, n, present=True):
            """[lo, lo + n), or [0, 0) when not ``present``."""
            lo = txl.if_then_else(present, txl.cast(lo, "int64"), txl.int64(0))
            return slice(lo, lo + txl.if_then_else(present, txl.cast(n, "int64"), txl.int64(0)))

        def index_row(base, stride_t):
            """The NTOKENS entries of this sequence's row of a token-index tensor."""
            return _span(txl.cast(seq_idx, "int64") * base, txl.int64(NTOKENS - 1) * stride_t + 1)

        def prepare_owns():
            """What every thread reads before the sequence's slot is known."""
            owns = (R(matrix_a[head : head + 1]),)
            if HAS_CU_SEQLENS:
                owns += (R(cu_seqlens[seq_idx : seq_idx + 2]),)
            if HAS_NUM_ACCEPTED_TOKENS:
                owns += (R(num_accepted_tokens[seq_idx : seq_idx + 1]),)
            if HAS_STATE_INDICES:
                owns += (R(state_indices[index_row(state_indices_stride_batch, state_indices_stride_t)]),)
            if HAS_DST_INDICES:
                owns += (R(dst_indices[index_row(dst_indices_stride_batch, dst_indices_stride_t)]),)
            if HAS_INTERMEDIATE_INDICES:
                owns += (R(intermediate_indices[seq_idx : seq_idx + 1]),)
            if HAS_D:
                owns += (R(d_weight[head : head + 1]),)
            if HAS_DT_BIAS:
                owns += (R(dt_bias[head : head + 1]),)
            if PHILOX_ROUNDS > 0:
                owns += (R(rand_seed[0:1]),)
            return owns

        def destination(step, live):
            """Token ``step``'s destination slot and whether it writes one (the rule of ``s_dst_slots``)."""
            present = txl.And(live, step < active_seq_len)
            if HAS_DST_INDICES:
                slot = txl.cast(
                    dst_indices[
                        txl.cast(seq_idx, "int64") * dst_indices_stride_batch
                        + txl.int64(step) * dst_indices_stride_t
                    ],
                    "int64",
                )
                return slot, txl.And(present, slot != txl.cast(pad_slot_id, "int64"))
            if HAS_INTERMEDIATE_STATES:
                index = state_batch
                if HAS_INTERMEDIATE_INDICES:
                    index = txl.cast(intermediate_indices[seq_idx], "int64")
                return index * txl.cast(cache_steps, "int64") + step, present
            if UPDATE_STATE:
                return state_batch, txl.And(present, step == active_seq_len - 1)
            return state_batch, txl.Not(txl.int32(1) == txl.int32(1))

        def sequence_owns():
            """The sequence's tokens of x, dt, B, C, z and the output, the shared buffers, R the source slot's state
            rows (none for a padding slot, or when a token rewrites them), W each token's destination rows."""
            live = is_pad == 0
            rows = txl.cast(head * DIM + dim_offset, "int64")
            owns = (W(s_b[:]), W(s_c[:]), W(s_x[:]), W(s_dt[:]), W(s_out[:]), W(s_dst_slots[:]), W(s_state[:]))
            rewrites_source = txl.Not(txl.int32(1) == txl.int32(1))
            earlier = []  # (slot, writes) of the tokens before: a slot several tokens rewrite is held once
            for step in range(NTOKENS):
                present = step < active_seq_len
                if HAS_CU_SEQLENS:
                    out_row = txl.cast(bos + step, "int64") * out_stride_batch
                    z_row = txl.cast(bos + step, "int64") * z_stride_batch
                else:
                    out_row = txl.cast(seq_idx, "int64") * out_stride_batch + txl.int64(step) * out_stride_mtp
                    z_row = txl.cast(seq_idx, "int64") * z_stride_batch + txl.int64(step) * z_stride_mtp
                owns += (
                    R(x[_span(x_base + txl.int64(step) * x_tstride + rows, DIM_PER_CTA, present)]),
                    R(dt[_span(dt_base + txl.int64(step) * dt_tstride + head, 1, present)]),
                    R(matrix_b[_span(b_base + txl.int64(step) * b_tstride + kv_group * DSTATE, DSTATE, present)]),
                    R(matrix_c[_span(c_base + txl.int64(step) * c_tstride + kv_group * DSTATE, DSTATE, present)]),
                    W(output[_span(out_row + rows, DIM_PER_CTA, present)]),
                )
                if HAS_Z:
                    owns += (R(z[_span(z_row + rows, DIM_PER_CTA, present)]),)
                slot, writes = destination(step, live)
                first = writes
                for prior_slot, prior_writes in earlier:
                    first = txl.And(first, txl.Not(txl.And(prior_writes, prior_slot == slot)))
                earlier.append((slot, writes))
                writes = first
                if HAS_INTERMEDIATE_STATES:
                    owns += (
                        W(intermediate_states[_span(
                            slot * (NHEADS * DIM * DSTATE) + rows * DSTATE, DIM_PER_CTA * DSTATE, writes)]),
                    )
                    if SCALE_STATE:
                        owns += (W(intermediate_scales[_span(slot * (NHEADS * DIM) + rows, DIM_PER_CTA, writes)]),)
                else:
                    owns += (W(state[_span(slot * state_stride_batch + rows * DSTATE, DIM_PER_CTA * DSTATE, writes)]),)
                    if SCALE_STATE:
                        owns += (
                            W(state_scale[_span(slot * state_scale_stride_batch + rows, DIM_PER_CTA, writes)]),
                        )
                    rewrites_source = txl.Or(rewrites_source, txl.And(writes, slot == state_batch))
            reads = txl.And(live, txl.Not(rewrites_source))
            owns += (R(state[_span(state_head_offset + dim_offset * DSTATE, DIM_PER_CTA * DSTATE, reads)]),)
            if SCALE_STATE:
                owns += (
                    R(state_scale[_span(
                        state_batch * state_scale_stride_batch + rows, DIM_PER_CTA, reads)]),
                )
            return owns

        def prepare_sequence():
            # TIRX_TRANSCRIBE_START selective_state_update_mtp_simple

            txl.assign(bos, 0)
            txl.assign(seq_len, NTOKENS)
            if HAS_CU_SEQLENS:
                txl.assign(
                    bos,
                    txl.cast(
                        _global_load_index_s64(cu_seqlens, seq_idx, CU_SEQLENS_DTYPE), "int32"
                    ),
                )
                eos: txl.int32 = txl.cast(
                    _global_load_index_s64(cu_seqlens, seq_idx + 1, CU_SEQLENS_DTYPE), "int32"
                )
                txl.assign(seq_len, eos - bos)

        def prepare_active_sequence():
            init_token_idx = txl.local_scalar("int32", init=0)
            if HAS_NUM_ACCEPTED_TOKENS:
                accepted: txl.int32 = txl.cast(
                    _global_load_index_s64(num_accepted_tokens, seq_idx, ACCEPTED_DTYPE), "int32"
                )
                txl.assign(init_token_idx, txl.if_then_else(accepted > 1, accepted - 1, 0))

            if HAS_STATE_INDICES:
                txl.assign(
                    state_batch,
                    _global_load_index_s64(
                        state_indices,
                        txl.cast(seq_idx, "int64") * state_indices_stride_batch
                        + txl.cast(init_token_idx, "int64") * state_indices_stride_t,
                        INDEX_DTYPE,
                    ),
                )
            else:
                txl.assign(state_batch, txl.cast(seq_idx, "int64"))
            if ASSUME_NO_PAD:
                txl.assign(is_pad, 0)
            else:
                txl.assign(
                    is_pad, txl.if_then_else(state_batch != txl.cast(pad_slot_id, "int64"), 0, 1)
                )
            txl.assign(
                state_head_offset,
                state_batch * state_stride_batch + txl.cast(head * DIM * DSTATE, "int64"),
            )
            txl.assign(state_ptr_offset_i32, txl.cast(state_head_offset, "int32"))

            gload_4 = txl.local_scalar("uint32")
            txl.ptx.ld.global_.b32(gload_4, matrix_a.ptr_to([head]))
            txl.assign(a_value, txl.reinterpret(gload_4, ty="float32"))
            txl.assign(d_value, 0.0)
            if HAS_D:
                txl.assign(d_value, _load_weight(d_weight, head, WEIGHT_DTYPE))

            if HAS_CU_SEQLENS:
                txl.assign(b_base, txl.cast(bos, "int64") * b_stride_batch)
                txl.assign(b_tstride, b_stride_batch)
                txl.assign(c_base, txl.cast(bos, "int64") * c_stride_batch)
                txl.assign(c_tstride, c_stride_batch)
                txl.assign(x_base, txl.cast(bos, "int64") * x_stride_batch)
                txl.assign(x_tstride, x_stride_batch)
                txl.assign(dt_base, txl.cast(bos, "int64") * dt_stride_batch)
                txl.assign(dt_tstride, dt_stride_batch)
            else:
                txl.assign(b_base, txl.cast(seq_idx, "int64") * b_stride_batch)
                txl.assign(b_tstride, b_stride_mtp)
                txl.assign(c_base, txl.cast(seq_idx, "int64") * c_stride_batch)
                txl.assign(c_tstride, c_stride_mtp)
                txl.assign(x_base, txl.cast(seq_idx, "int64") * x_stride_batch)
                txl.assign(x_tstride, x_stride_mtp)
                txl.assign(dt_base, txl.cast(seq_idx, "int64") * dt_stride_batch)
                txl.assign(dt_tstride, dt_stride_mtp)

        def load_bc_values(s_dst, src, src_base, src_tstride):
            with txl.serial((NTOKENS * DSTATE // 8 + 31) // 32) as load_iter:
                packed_i: txl.int32 = lane + load_iter * 32
                with txl.if_(packed_i < NTOKENS * DSTATE // 8), txl.then_():
                    step: txl.int32 = packed_i // (DSTATE // 8)
                    col: txl.int32 = packed_i % (DSTATE // 8) * 8
                    with txl.if_(step < active_seq_len), txl.then_():
                        txl.ptx["cp.async.cg.shared.global"](
                            s_dst.ptr_to([step * DSTATE_PAD + col]),
                            src.ptr_to(
                                [
                                    src_base
                                    + txl.cast(step, "int64") * src_tstride
                                    + kv_group * DSTATE
                                    + col
                                ]
                            ),
                            16,
                            16,
                        )

        def apply_z_gate(value, z_value):
            sub_0 = txl.local_scalar("float32")
            txl.ptx["sub.ftz.f32"](sub_0, txl.float32(0.0), z_value)
            mul_0 = txl.local_scalar("float32")
            txl.ptx["mul.ftz.f32"](mul_0, sub_0, txl.float32(_LOG2_E))
            exp2_0 = txl.local_scalar("float32")
            txl.ptx["ex2.approx.ftz.f32"](exp2_0, mul_0)
            exp_neg_z: txl.float32 = exp2_0
            add_0 = txl.local_scalar("float32")
            txl.ptx["add.ftz.f32"](add_0, txl.float32(1.0), exp_neg_z)
            div_0 = txl.local_scalar("float32")
            txl.ptx["div.approx.ftz.f32"](div_0, txl.float32(1.0), add_0)
            sigmoid_z: txl.float32 = div_0
            mul_1 = txl.local_scalar("float32")
            txl.ptx["mul.ftz.f32"](mul_1, z_value, sigmoid_z)
            txl.ptx["mul.ftz.f32"](value, value, mul_1)

        def update_sequence(IS_PAD: txl.constexpr):
            with txl.serial((NTOKENS + 3) // 4) as step_iter:
                step: txl.int32 = warp + step_iter * 4
                with txl.if_(step < active_seq_len), txl.then_():
                    with txl.serial((DIM_PER_CTA // 8 + 31) // 32) as col_iter:
                        col: txl.int32 = (lane + col_iter * 32) * 8
                        with txl.if_(col < DIM_PER_CTA), txl.then_():
                            txl.ptx["cp.async.cg.shared.global"](
                                s_x.ptr_to([step * DIM_PER_CTA + col]),
                                x.ptr_to(
                                    [
                                        x_base
                                        + txl.cast(step, "int64") * x_tstride
                                        + head * DIM
                                        + dim_offset
                                        + col
                                    ]
                                ),
                                16,
                                16,
                            )

            if not IS_PAD:
                with txl.serial(
                    (16 * DSTATE // (16 // STATE_BYTES) + 127) // 128
                ) as state_load_iter:
                    packed_i: txl.int32 = flat_tid + state_load_iter * 128
                    with txl.if_(packed_i < 16 * DSTATE // (16 // STATE_BYTES)), txl.then_():
                        state_row: txl.int32 = packed_i // (DSTATE // (16 // STATE_BYTES))
                        state_col: txl.int32 = (
                            packed_i % (DSTATE // (16 // STATE_BYTES)) * (16 // STATE_BYTES)
                        )
                        txl.ptx["cp.async.cg.shared.global"](
                            s_state.ptr_to([state_row * DSTATE_PAD + state_col]),
                            state.ptr_to(
                                [state_head_offset + (dim_offset + state_row) * DSTATE + state_col]
                            ),
                            16,
                            16,
                        )

            with txl.if_(flat_tid < active_seq_len), txl.then_():
                dt_value = txl.local_scalar("float32")
                txl.assign(
                    dt_value,
                    _load_weight(
                        dt, dt_base + txl.cast(flat_tid, "int64") * dt_tstride + head, WEIGHT_DTYPE
                    ),
                )
                if HAS_DT_BIAS:
                    txl.ptx["add.ftz.f32"](
                        dt_value, dt_value, _load_weight(dt_bias, head, WEIGHT_DTYPE)
                    )
                if DT_SOFTPLUS:
                    with txl.if_(dt_value <= txl.float32(20.0)), txl.then_():
                        mul_2 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_2, dt_value, txl.float32(_LOG2_E))
                        exp2_1 = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](exp2_1, mul_2)
                        dt_exp: txl.float32 = exp2_1
                        add_1 = txl.local_scalar("float32")
                        txl.ptx["add.ftz.f32"](add_1, txl.float32(1.0), dt_exp)
                        log2_0 = txl.local_scalar("float32")
                        txl.ptx["lg2.approx.ftz.f32"](log2_0, add_1)
                        txl.ptx["mul.ftz.f32"](dt_value, log2_0, txl.float32(_LN_2))
                txl.ptx.st.shared.b32(
                    s_dt.ptr_to([flat_tid]), txl.reinterpret(dt_value, ty="uint32")
                )

            with txl.if_(flat_tid < NTOKENS), txl.then_():
                step: txl.int32 = flat_tid
                dst_slot = txl.local_scalar("int64", init=-1)
                with txl.if_(txl.And(txl.Not(IS_PAD), step < active_seq_len)), txl.then_():
                    if HAS_DST_INDICES:
                        dst_index: txl.int64 = _global_load_index_s64(
                            dst_indices,
                            txl.cast(seq_idx, "int64") * dst_indices_stride_batch
                            + txl.cast(step, "int64") * dst_indices_stride_t,
                            INDEX_DTYPE,
                        )
                        with txl.if_(dst_index != txl.cast(pad_slot_id, "int64")), txl.then_():
                            txl.assign(dst_slot, dst_index)
                    elif HAS_INTERMEDIATE_STATES:
                        intermediate_index = txl.local_scalar("int64", init=state_batch)
                        if HAS_INTERMEDIATE_INDICES:
                            txl.assign(
                                intermediate_index,
                                _global_load_index_s64(intermediate_indices, seq_idx, INDEX_DTYPE),
                            )
                        txl.assign(
                            dst_slot, (intermediate_index * txl.cast(cache_steps, "int64") + step)
                        )
                    elif UPDATE_STATE:
                        with txl.if_(step == active_seq_len - 1), txl.then_():
                            txl.assign(dst_slot, state_batch)
                txl.ptx.st.shared.b64(s_dst_slots.ptr_to([step]), dst_slot)

            txl.ptx.cp.async_.commit_group()
            txl.ptx.cp.async_.wait_group(0)
            txl.ptx.bar.sync(txl.uint32(0))

            random_seed = txl.local_scalar("int64", init=0)
            if PHILOX_ROUNDS > 0:
                txl.ptx.ld.global_.s64(random_seed, rand_seed.ptr_to([0]))

            member: txl.int32 = lane % 8
            row_group: txl.int32 = lane // 8
            with txl.serial(NUM_PASSES) as pass_idx:
                pass_row: txl.int32 = warp * 4 + row_group
                local_row: txl.int32 = pass_idx * 16 + pass_row
                row_d: txl.int32 = dim_offset + local_row
                state_stage: txl.int32 = pass_idx % STATE_STAGES
                decode_scale = txl.local_scalar("float32", init=1.0)
                if SCALE_STATE and not IS_PAD:
                    gload_5 = txl.local_scalar("uint32")
                    txl.ptx.ld.global_.b32(
                        gload_5,
                        state_scale.ptr_to(
                            [state_batch * state_scale_stride_batch + head * DIM + row_d]
                        ),
                    )
                    txl.assign(decode_scale, txl.reinterpret(gload_5, ty="float32"))

                r_state = txl.alloc_local((NUM_TILES * PAIRS_PER_TILE_MEMBER,), "uint64")
                with txl.unroll(NUM_TILES) as tile_idx:
                    member_col: txl.int32 = (
                        tile_idx * ELEMS_PER_TILE + member * ELEMS_PER_TILE_MEMBER
                    )
                    with txl.if_(txl.And(member_col < DSTATE, txl.Not(IS_PAD))):
                        with txl.then_():
                            state_words = txl.alloc_local((4,), "uint32")
                            txl.ptx.ld.shared.v4.b32(
                                state_words[0],
                                state_words[1],
                                state_words[2],
                                state_words[3],
                                s_state.ptr_to(
                                    [(state_stage * 16 + pass_row) * DSTATE_PAD + member_col]
                                ),
                            )
                            with txl.unroll(PAIRS_PER_TILE_MEMBER) as pair_idx:
                                state_pair = txl.local_scalar("uint64")
                                if STATE_DTYPE == "bfloat16":
                                    txl.assign(
                                        state_pair, _bf16_word_to_f32x2(state_words[pair_idx])
                                    )
                                elif STATE_DTYPE == "float16":
                                    f16_f32_0 = txl.local_scalar("float32")
                                    txl.ptx.cvt.f32.f16(
                                        f16_f32_0,
                                        txl.cast(
                                            _extract_u16(state_words[pair_idx], False), "uint16"
                                        ),
                                    )
                                    f16_f32_1 = txl.local_scalar("float32")
                                    txl.ptx.cvt.f32.f16(
                                        f16_f32_1,
                                        txl.cast(
                                            _extract_u16(state_words[pair_idx], True), "uint16"
                                        ),
                                    )
                                    txl.assign(
                                        state_pair, txl.cuda.make_float2(f16_f32_0, f16_f32_1)
                                    )
                                elif STATE_DTYPE == "int16":
                                    i16_f32_0 = txl.local_scalar("float32")
                                    txl.ptx.cvt.rn.f32.s16(
                                        i16_f32_0,
                                        txl.reinterpret(
                                            txl.cast(
                                                _extract_u16(state_words[pair_idx], False), "uint16"
                                            ),
                                            ty="int16",
                                        ),
                                    )
                                    i16_f32_1 = txl.local_scalar("float32")
                                    txl.ptx.cvt.rn.f32.s16(
                                        i16_f32_1,
                                        txl.reinterpret(
                                            txl.cast(
                                                _extract_u16(state_words[pair_idx], True), "uint16"
                                            ),
                                            ty="int16",
                                        ),
                                    )
                                    txl.assign(
                                        state_pair, txl.cuda.make_float2(i16_f32_0, i16_f32_1)
                                    )
                                else:
                                    txl.assign(
                                        state_pair,
                                        txl.cuda.make_float2(
                                            txl.reinterpret(
                                                state_words[pair_idx * 2], ty="float32"
                                            ),
                                            txl.reinterpret(
                                                state_words[pair_idx * 2 + 1], ty="float32"
                                            ),
                                        ),
                                    )
                                if SCALE_STATE:
                                    txl.ptx.mul.f32x2(
                                        state_pair,
                                        state_pair,
                                        txl.cuda.make_float2(decode_scale, decode_scale),
                                    )
                                txl.ptx.mov.b64(
                                    r_state[tile_idx * PAIRS_PER_TILE_MEMBER + pair_idx], state_pair
                                )
                        with txl.else_():
                            with txl.unroll(PAIRS_PER_TILE_MEMBER) as pair_idx:
                                txl.ptx.mov.b64(
                                    r_state[tile_idx * PAIRS_PER_TILE_MEMBER + pair_idx],
                                    (txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))),
                                )

                b_step = txl.local_scalar("int32", init=0)
                c_step = txl.local_scalar("int32", init=0)
                x_step = txl.local_scalar("int32", init=0)
                dt_step = txl.local_scalar("int32", init=0)
                out_step = txl.local_scalar("int32", init=0)
                with txl.serial(NTOKENS) as step:
                    with txl.if_(step < active_seq_len), txl.then_():
                        dst_slot = txl.local_scalar("int64")
                        txl.ptx.ld.shared.b64(dst_slot, s_dst_slots.ptr_to([step]))
                        dt_value = txl.local_scalar("float32")
                        sload_0 = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(sload_0, s_dt.ptr_to([dt_step]))
                        txl.assign(dt_value, txl.reinterpret(sload_0, ty="float32"))
                        mul_3 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_3, a_value, dt_value)
                        mul_4 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_4, mul_3, txl.float32(_LOG2_E))
                        exp2_2 = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](exp2_2, mul_4)
                        da_value: txl.float32 = exp2_2
                        sload_1 = txl.local_scalar("uint16")
                        txl.ptx.ld.shared.b16(sload_1, s_x.ptr_to([x_step + local_row]))
                        bf16_f32_1 = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf16_f32_1, txl.cast(sload_1, "uint16"))
                        x_value: txl.float32 = bf16_f32_1
                        mul_5 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_5, dt_value, x_value)
                        dtx_value: txl.float32 = mul_5
                        out_pair = txl.local_scalar("uint64")
                        txl.assign(
                            out_pair, txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )

                        with txl.unroll(NUM_TILES) as tile_idx:
                            member_col: txl.int32 = (
                                tile_idx * ELEMS_PER_TILE + member * ELEMS_PER_TILE_MEMBER
                            )
                            with txl.if_(member_col < DSTATE), txl.then_():
                                b_words = txl.alloc_local((4,), "uint32")
                                c_words = txl.alloc_local((4,), "uint32")
                                if ELEMS_PER_TILE_MEMBER == 4:
                                    txl.ptx.ld.shared.v2.b32(
                                        b_words[0], b_words[1], s_b.ptr_to([b_step + member_col])
                                    )
                                    txl.ptx.ld.shared.v2.b32(
                                        c_words[0], c_words[1], s_c.ptr_to([c_step + member_col])
                                    )
                                else:
                                    txl.ptx.ld.shared.v4.b32(
                                        b_words[0],
                                        b_words[1],
                                        b_words[2],
                                        b_words[3],
                                        s_b.ptr_to([b_step + member_col]),
                                    )
                                    txl.ptx.ld.shared.v4.b32(
                                        c_words[0],
                                        c_words[1],
                                        c_words[2],
                                        c_words[3],
                                        s_c.ptr_to([c_step + member_col]),
                                    )
                                with txl.unroll(PAIRS_PER_TILE_MEMBER) as pair_idx:
                                    b_pair: txl.uint64 = _bf16_word_to_f32x2(b_words[pair_idx])
                                    c_pair: txl.uint64 = _bf16_word_to_f32x2(c_words[pair_idx])
                                    dbx_pair = txl.local_scalar("uint64")
                                    txl.ptx.mul.f32x2(
                                        dbx_pair, b_pair, txl.cuda.make_float2(dtx_value, dtx_value)
                                    )
                                    pair_index: txl.int32 = (
                                        tile_idx * PAIRS_PER_TILE_MEMBER + pair_idx
                                    )
                                    updated_state = txl.local_scalar("uint64")
                                    txl.ptx.fma.rn.f32x2(
                                        updated_state,
                                        txl.cuda.make_float2(da_value, da_value),
                                        r_state[pair_index],
                                        dbx_pair,
                                    )
                                    txl.ptx.mov.b64(r_state[pair_index], updated_state)
                                    txl.ptx.fma.rn.f32x2(out_pair, updated_state, c_pair, out_pair)

                        out_value = txl.local_scalar("float32")
                        txl.ptx["add.ftz.f32"](
                            out_value, txl.cuda.float2_x(out_pair), txl.cuda.float2_y(out_pair)
                        )
                        with txl.unroll(3) as delta_idx:
                            delta: txl.int32 = txl.shift_right(txl.int32(4), delta_idx)
                            txl.ptx["add.ftz.f32"](
                                out_value, out_value, _shfl_down_f32(out_value, delta)
                            )
                        with txl.if_(member == 0), txl.then_():
                            fma_0 = txl.local_scalar("float32")
                            txl.ptx["fma.rn.ftz.f32"](fma_0, d_value, x_value, out_value)
                            row_output: txl.float32 = fma_0
                            txl.ptx.st.shared.b32(
                                s_out.ptr_to([out_step + local_row]),
                                txl.reinterpret(row_output, ty="uint32"),
                            )

                        txl.assign(b_step, b_step + DSTATE_PAD)
                        txl.assign(c_step, c_step + DSTATE_PAD)
                        txl.assign(x_step, x_step + DIM_PER_CTA)
                        txl.assign(dt_step, dt_step + 1)
                        txl.assign(out_step, out_step + DIM_PER_CTA)

                        with txl.if_(dst_slot != txl.int64(-1)), txl.then_():
                            encode_scale = txl.local_scalar("float32", init=1.0)
                            if SCALE_STATE:
                                local_max = txl.local_scalar(
                                    "float32", init=txl.float32(_FLT_LOWEST)
                                )
                                with txl.unroll(NUM_TILES) as tile_idx:
                                    with txl.unroll(PAIRS_PER_TILE_MEMBER) as pair_idx:
                                        col0: txl.int32 = (
                                            tile_idx * ELEMS_PER_TILE
                                            + member * ELEMS_PER_TILE_MEMBER
                                            + pair_idx * 2
                                        )
                                        with txl.if_(col0 < DSTATE), txl.then_():
                                            state_pair = txl.local_scalar(
                                                "uint64",
                                                init=r_state[
                                                    tile_idx * PAIRS_PER_TILE_MEMBER + pair_idx
                                                ],
                                            )
                                            abs_0 = txl.local_scalar("float32")
                                            txl.ptx["abs.ftz.f32"](
                                                abs_0, txl.cuda.float2_x(state_pair)
                                            )
                                            abs_1 = txl.local_scalar("float32")
                                            txl.ptx["abs.ftz.f32"](
                                                abs_1, txl.cuda.float2_y(state_pair)
                                            )
                                            max_0 = txl.local_scalar("float32")
                                            txl.ptx["max.ftz.f32"](max_0, abs_0, abs_1)
                                            max_1 = txl.local_scalar("float32")
                                            txl.ptx["max.ftz.f32"](max_1, local_max, max_0)
                                            txl.assign(local_max, max_1)
                                with txl.unroll(3) as delta_idx:
                                    delta: txl.int32 = txl.shift_right(txl.int32(4), delta_idx)
                                    txl.ptx["max.ftz.f32"](
                                        local_max, local_max, _shfl_down_f32(local_max, delta)
                                    )
                                leader_lane: txl.int32 = txl.bitwise_and(lane, txl.int32(-8))
                                txl.assign(local_max, _shfl_idx_f32(local_max, leader_lane))
                                with txl.if_(local_max != txl.float32(0.0)), txl.then_():
                                    txl.ptx["div.approx.ftz.f32"](
                                        encode_scale, txl.float32(32767.0), local_max
                                    )

                            dst_base = txl.local_scalar("int64")
                            if HAS_INTERMEDIATE_STATES:
                                txl.assign(
                                    dst_base,
                                    (
                                        dst_slot * txl.cast(NHEADS * DIM * DSTATE, "int64")
                                        + head * DIM * DSTATE
                                        + row_d * DSTATE
                                    ),
                                )
                            else:
                                txl.assign(
                                    dst_base,
                                    (
                                        dst_slot * state_stride_batch
                                        + head * DIM * DSTATE
                                        + row_d * DSTATE
                                    ),
                                )

                            with txl.unroll(NUM_TILES) as tile_idx:
                                member_col: txl.int32 = (
                                    tile_idx * ELEMS_PER_TILE + member * ELEMS_PER_TILE_MEMBER
                                )
                                with txl.if_(member_col < DSTATE), txl.then_():
                                    store_words = txl.alloc_local((4,), "uint32")
                                    random_words = txl.alloc_local((4,), "uint32")
                                    with txl.unroll(PAIRS_PER_TILE_MEMBER) as pair_idx:
                                        pair_index: txl.int32 = (
                                            tile_idx * PAIRS_PER_TILE_MEMBER + pair_idx
                                        )
                                        state_pair = txl.local_scalar(
                                            "uint64", init=r_state[pair_index]
                                        )
                                        if SCALE_STATE:
                                            txl.ptx.mul.f32x2(
                                                state_pair,
                                                state_pair,
                                                txl.cuda.make_float2(encode_scale, encode_scale),
                                            )
                                            max_2 = txl.local_scalar("float32")
                                            txl.ptx["max.ftz.f32"](
                                                max_2,
                                                txl.cuda.float2_x(state_pair),
                                                txl.float32(-32767.0),
                                            )
                                            min_0 = txl.local_scalar("float32")
                                            txl.ptx["min.ftz.f32"](
                                                min_0, max_2, txl.float32(32767.0)
                                            )
                                            low_scaled: txl.float32 = min_0
                                            max_3 = txl.local_scalar("float32")
                                            txl.ptx["max.ftz.f32"](
                                                max_3,
                                                txl.cuda.float2_y(state_pair),
                                                txl.float32(-32767.0),
                                            )
                                            min_1 = txl.local_scalar("float32")
                                            txl.ptx["min.ftz.f32"](
                                                min_1, max_3, txl.float32(32767.0)
                                            )
                                            high_scaled: txl.float32 = min_1
                                            low_i32 = txl.local_scalar("int32")
                                            high_i32 = txl.local_scalar("int32")
                                            txl.ptx.cvt.rni.ftz.s32.f32(low_i32, low_scaled)
                                            txl.ptx.cvt.rni.ftz.s32.f32(high_i32, high_scaled)
                                            prmt_0 = txl.local_scalar("uint32")
                                            txl.ptx["prmt.b32"](
                                                prmt_0,
                                                txl.cast(
                                                    txl.reinterpret(low_i32, ty="uint32"), "uint32"
                                                ),
                                                txl.cast(
                                                    txl.reinterpret(high_i32, ty="uint32"), "uint32"
                                                ),
                                                txl.uint32(0x5410),
                                            )
                                            txl.ptx.mov.b32(store_words[pair_idx], prmt_0)
                                        elif PHILOX_ROUNDS > 0:
                                            element_idx: txl.int32 = pair_idx * 2
                                            with txl.if_(pair_idx % 2 == 0), txl.then_():
                                                offset_mad = txl.local_scalar("int32")
                                                txl.ptx.mad.lo.s32(
                                                    offset_mad,
                                                    row_d,
                                                    txl.int32(DSTATE),
                                                    state_ptr_offset_i32,
                                                )
                                                add_s32_0 = txl.local_scalar("int32")
                                                txl.ptx["add.s32"](
                                                    add_s32_0, offset_mad, member_col + element_idx
                                                )
                                                random_offset: txl.int32 = add_s32_0
                                                c0 = txl.local_scalar(
                                                    "uint32",
                                                    init=txl.reinterpret(
                                                        random_offset, ty="uint32"
                                                    ),
                                                )
                                                c1_signed = txl.local_scalar("int32")
                                                txl.ptx.shr.s32(
                                                    c1_signed, random_offset, txl.uint32(31)
                                                )
                                                c1 = txl.local_scalar(
                                                    "uint32",
                                                    init=txl.reinterpret(c1_signed, ty="uint32"),
                                                )
                                                c2 = txl.local_scalar("uint32", init=0)
                                                c3 = txl.local_scalar("uint32", init=0)
                                                seed_u64: txl.uint64 = txl.reinterpret(
                                                    random_seed, ty="uint64"
                                                )
                                                k0 = txl.local_scalar(
                                                    "uint32", init=txl.cast(seed_u64, "uint32")
                                                )
                                                k1 = txl.local_scalar(
                                                    "uint32",
                                                    init=txl.cast(
                                                        txl.shift_right(seed_u64, txl.uint64(32)),
                                                        "uint32",
                                                    ),
                                                )
                                                with txl.unroll(10) as philox_round:
                                                    old_c0: txl.uint32 = c0
                                                    old_c2: txl.uint32 = c2
                                                    mul_hi_0 = txl.local_scalar("uint32")
                                                    txl.ptx["mul.hi.u32"](
                                                        mul_hi_0, txl.uint32(0xCD9E8D57), old_c2
                                                    )
                                                    next_c0: txl.uint32 = txl.bitwise_xor(
                                                        txl.bitwise_xor(mul_hi_0, c1), k0
                                                    )
                                                    mul_hi_1 = txl.local_scalar("uint32")
                                                    txl.ptx["mul.hi.u32"](
                                                        mul_hi_1, txl.uint32(0xD2511F53), old_c0
                                                    )
                                                    next_c2: txl.uint32 = txl.bitwise_xor(
                                                        txl.bitwise_xor(mul_hi_1, c3), k1
                                                    )
                                                    mul_lo_0 = txl.local_scalar("int32")
                                                    txl.ptx["mul.lo.s32"](
                                                        mul_lo_0,
                                                        txl.int32(-845247145),
                                                        txl.reinterpret(old_c2, ty="int32"),
                                                    )
                                                    next_c1: txl.int32 = mul_lo_0
                                                    mul_lo_1 = txl.local_scalar("int32")
                                                    txl.ptx["mul.lo.s32"](
                                                        mul_lo_1,
                                                        txl.int32(-766435501),
                                                        txl.reinterpret(old_c0, ty="int32"),
                                                    )
                                                    next_c3: txl.int32 = mul_lo_1
                                                    add_s32_1 = txl.local_scalar("int32")
                                                    txl.ptx["add.s32"](
                                                        add_s32_1,
                                                        txl.reinterpret(k0, ty="int32"),
                                                        txl.int32(-1640531527),
                                                    )
                                                    next_k0: txl.int32 = add_s32_1
                                                    add_s32_2 = txl.local_scalar("int32")
                                                    txl.ptx["add.s32"](
                                                        add_s32_2,
                                                        txl.reinterpret(k1, ty="int32"),
                                                        txl.int32(-1150833019),
                                                    )
                                                    next_k1: txl.int32 = add_s32_2
                                                    txl.assign(c0, next_c0)
                                                    txl.assign(
                                                        c1, txl.reinterpret(next_c1, ty="uint32")
                                                    )
                                                    txl.assign(c2, next_c2)
                                                    txl.assign(
                                                        c3, txl.reinterpret(next_c3, ty="uint32")
                                                    )
                                                    txl.assign(
                                                        k0, txl.reinterpret(next_k0, ty="uint32")
                                                    )
                                                    txl.assign(
                                                        k1, txl.reinterpret(next_k1, ty="uint32")
                                                    )
                                                txl.ptx.mov.b32(random_words[0], c0)
                                                txl.ptx.mov.b32(random_words[1], c1)
                                                txl.ptx.mov.b32(random_words[2], c2)
                                                txl.ptx.mov.b32(random_words[3], c3)
                                            packed_f16 = txl.local_scalar("uint32")
                                            _cvt_rs_f16x2_f32(
                                                packed_f16,
                                                txl.cuda.float2_y(state_pair),
                                                txl.cuda.float2_x(state_pair),
                                                # PTX 9.7.10.24: each 16-bit half of rbits is 13 random bits
                                                # "with 3 MSBs are 0"; the source passes the Philox word unmasked.
                                                txl.bitwise_and(random_words[pair_idx % 2], txl.uint32(0x1FFF1FFF)),
                                                backend_config=backend_config,
                                            )
                                            txl.ptx.mov.b32(store_words[pair_idx], (packed_f16))
                                        elif STATE_DTYPE == "bfloat16":
                                            low_bits = txl.local_scalar("uint16")
                                            f32_bf16_0 = txl.local_scalar("uint16")
                                            txl.ptx.cvt.rn.bf16.f32(
                                                f32_bf16_0, txl.cuda.float2_x(state_pair)
                                            )
                                            txl.assign(low_bits, (f32_bf16_0))
                                            high_bits = txl.local_scalar("uint16")
                                            f32_bf16_1 = txl.local_scalar("uint16")
                                            txl.ptx.cvt.rn.bf16.f32(
                                                f32_bf16_1, txl.cuda.float2_y(state_pair)
                                            )
                                            txl.assign(high_bits, (f32_bf16_1))
                                            txl.ptx.mov.b32(
                                                store_words[pair_idx], low_bits, high_bits
                                            )
                                        elif STATE_DTYPE == "float16":
                                            low_bits = txl.local_scalar("uint16")
                                            high_bits = txl.local_scalar("uint16")
                                            txl.ptx.cvt.rn.f16.f32(
                                                low_bits, txl.cuda.float2_x(state_pair)
                                            )
                                            txl.ptx.cvt.rn.f16.f32(
                                                high_bits, txl.cuda.float2_y(state_pair)
                                            )
                                            txl.ptx.mov.b32(
                                                store_words[pair_idx], low_bits, high_bits
                                            )
                                        else:
                                            txl.ptx.mov.b32(
                                                store_words[pair_idx * 2],
                                                txl.reinterpret(
                                                    txl.cuda.float2_x(state_pair), ty="uint32"
                                                ),
                                            )
                                            txl.ptx.mov.b32(
                                                store_words[pair_idx * 2 + 1],
                                                txl.reinterpret(
                                                    txl.cuda.float2_y(state_pair), ty="uint32"
                                                ),
                                            )
                                    if HAS_INTERMEDIATE_STATES:
                                        txl.ptx.st.global_.v4.b32(
                                            intermediate_states.ptr_to([dst_base + member_col]),
                                            store_words[0],
                                            store_words[1],
                                            store_words[2],
                                            store_words[3],
                                        )
                                    else:
                                        txl.ptx.st.global_.v4.b32(
                                            state.ptr_to([dst_base + member_col]),
                                            store_words[0],
                                            store_words[1],
                                            store_words[2],
                                            store_words[3],
                                        )

                            with txl.if_(txl.And(SCALE_STATE, member == 0)), txl.then_():
                                rcp_0 = txl.local_scalar("float32")
                                txl.ptx["rcp.approx.ftz.f32"](rcp_0, encode_scale)
                                new_decode_scale: txl.float32 = rcp_0
                                scale_offset = txl.local_scalar("int64")
                                if HAS_INTERMEDIATE_STATES:
                                    txl.assign(
                                        scale_offset,
                                        (
                                            dst_slot * txl.cast(NHEADS * DIM, "int64")
                                            + head * DIM
                                            + row_d
                                        ),
                                    )
                                    txl.ptx.st.global_.b32(
                                        intermediate_scales.ptr_to([scale_offset]),
                                        txl.reinterpret(new_decode_scale, ty="uint32"),
                                    )
                                else:
                                    txl.assign(
                                        scale_offset,
                                        (dst_slot * state_scale_stride_batch + head * DIM + row_d),
                                    )
                                    txl.ptx.st.global_.b32(
                                        state_scale.ptr_to([scale_offset]),
                                        txl.reinterpret(new_decode_scale, ty="uint32"),
                                    )

                with txl.if_(txl.And(NUM_PASSES > 1, pass_idx < NUM_PASSES - 1)), txl.then_():
                    next_stage: txl.int32 = (pass_idx + 1) % STATE_STAGES
                    next_dim_base: txl.int32 = dim_offset + (pass_idx + 1) * 16
                    if not IS_PAD:
                        with txl.serial(
                            (16 * DSTATE // (16 // STATE_BYTES) + 127) // 128
                        ) as state_load_iter:
                            packed_i: txl.int32 = flat_tid + state_load_iter * 128
                            with txl.if_(packed_i < 16 * DSTATE // (16 // STATE_BYTES)), txl.then_():
                                state_row: txl.int32 = packed_i // (DSTATE // (16 // STATE_BYTES))
                                state_col: txl.int32 = (
                                    packed_i % (DSTATE // (16 // STATE_BYTES)) * (16 // STATE_BYTES)
                                )
                                txl.ptx["cp.async.cg.shared.global"](
                                    s_state.ptr_to(
                                        [(next_stage * 16 + state_row) * DSTATE_PAD + state_col]
                                    ),
                                    state.ptr_to(
                                        [
                                            state_head_offset
                                            + (next_dim_base + state_row) * DSTATE
                                            + state_col
                                        ]
                                    ),
                                    16,
                                    16,
                                )
                    txl.ptx.cp.async_.commit_group()
                    txl.ptx.cp.async_.wait_group(0)
                    txl.ptx.bar.sync(txl.uint32(0))

            txl.ptx.bar.sync(txl.uint32(0))
            with txl.serial((NTOKENS + 3) // 4) as output_iter:
                step: txl.int32 = warp + output_iter * 4
                with txl.if_(step < active_seq_len), txl.then_():
                    out_base = txl.local_scalar("int64")
                    z_base = txl.local_scalar("int64")
                    if HAS_CU_SEQLENS:
                        txl.assign(
                            out_base,
                            (
                                txl.cast(bos + step, "int64") * out_stride_batch
                                + head * DIM
                                + dim_offset
                            ),
                        )
                        txl.assign(
                            z_base,
                            (
                                txl.cast(bos + step, "int64") * z_stride_batch
                                + head * DIM
                                + dim_offset
                            ),
                        )
                    else:
                        txl.assign(
                            out_base,
                            (
                                txl.cast(seq_idx, "int64") * out_stride_batch
                                + txl.cast(step, "int64") * out_stride_mtp
                                + head * DIM
                                + dim_offset
                            ),
                        )
                        txl.assign(
                            z_base,
                            (
                                txl.cast(seq_idx, "int64") * z_stride_batch
                                + txl.cast(step, "int64") * z_stride_mtp
                                + head * DIM
                                + dim_offset
                            ),
                        )

                    if DIM_PER_CTA >= 32:
                        output_count: txl.int32 = DIM_PER_CTA // 32
                        local_col: txl.int32 = lane * output_count
                        out_words = txl.alloc_local((4,), "uint32")
                        if DIM_PER_CTA == 32:
                            sload_2 = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.b32(
                                sload_2, s_out.ptr_to([step * DIM_PER_CTA + local_col])
                            )
                            txl.ptx.mov.b32(out_words[0], sload_2)
                        elif DIM_PER_CTA == 64:
                            if OUT_ALIGNED:
                                txl.ptx.ld.shared.v2.b32(
                                    out_words[0],
                                    out_words[1],
                                    s_out.ptr_to([step * DIM_PER_CTA + local_col]),
                                )
                            else:
                                sload_3 = txl.local_scalar("uint32")
                                txl.ptx.ld.shared.b32(
                                    sload_3, s_out.ptr_to([step * DIM_PER_CTA + local_col])
                                )
                                txl.ptx.mov.b32(out_words[0], sload_3)
                                sload_4 = txl.local_scalar("uint32")
                                txl.ptx.ld.shared.b32(
                                    sload_4, s_out.ptr_to([step * DIM_PER_CTA + local_col + 1])
                                )
                                txl.ptx.mov.b32(out_words[1], sload_4)
                        elif OUT_ALIGNED_16:
                            txl.ptx.ld.shared.v4.b32(
                                out_words[0],
                                out_words[1],
                                out_words[2],
                                out_words[3],
                                s_out.ptr_to([step * DIM_PER_CTA + local_col]),
                            )
                        elif OUT_ALIGNED:
                            # K (nvcc) splits the 16-byte read when s_out is only 8-byte aligned.
                            with txl.unroll(2) as half:
                                txl.ptx.ld.shared.v2.b32(
                                    out_words[half * 2],
                                    out_words[half * 2 + 1],
                                    s_out.ptr_to([step * DIM_PER_CTA + local_col + half * 2]),
                                )
                        else:
                            with txl.unroll(4) as word:
                                sload_6 = txl.local_scalar("uint32")
                                txl.ptx.ld.shared.b32(
                                    sload_6, s_out.ptr_to([step * DIM_PER_CTA + local_col + word])
                                )
                                txl.ptx.mov.b32(out_words[word], sload_6)
                        z_bits = txl.alloc_local((4,), "uint16")
                        if HAS_Z:
                            if DIM_PER_CTA == 32:
                                txl.ptx.ld.global_.b16(z_bits[0], z.ptr_to([z_base + local_col]))
                            elif DIM_PER_CTA == 64:
                                txl.ptx.ld.global_.v2.b16(
                                    z_bits[0], z_bits[1], z.ptr_to([z_base + local_col])
                                )
                            else:
                                txl.ptx.ld.global_.v4.b16(
                                    z_bits[0],
                                    z_bits[1],
                                    z_bits[2],
                                    z_bits[3],
                                    z.ptr_to([z_base + local_col]),
                                )
                        output_bits = txl.alloc_local((4,), "uint16")
                        with txl.unroll(DIM_PER_CTA // 32) as element:
                            value = txl.local_scalar(
                                "float32", init=txl.reinterpret(out_words[element], ty="float32")
                            )
                            if HAS_Z:
                                bf16_f32_2 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(
                                    bf16_f32_2, txl.cast(z_bits[element], "uint16")
                                )
                                z_value: txl.float32 = bf16_f32_2
                                apply_z_gate(value, z_value)
                            txl.ptx.cvt.rn.bf16.f32(output_bits[element], value)
                        if DIM_PER_CTA == 32:
                            txl.ptx.st.global_.b16(
                                output.ptr_to([out_base + local_col]), output_bits[0]
                            )
                        elif DIM_PER_CTA == 64:
                            txl.ptx.st.global_.v2.b16(
                                output.ptr_to([out_base + local_col]),
                                output_bits[0],
                                output_bits[1],
                            )
                        else:
                            txl.ptx.st.global_.v4.b16(
                                output.ptr_to([out_base + local_col]),
                                output_bits[0],
                                output_bits[1],
                                output_bits[2],
                                output_bits[3],
                            )
                    else:
                        with txl.if_(lane < DIM_PER_CTA), txl.then_():
                            value = txl.local_scalar("float32")
                            sload_5 = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.b32(
                                sload_5, s_out.ptr_to([step * DIM_PER_CTA + lane])
                            )
                            txl.assign(value, txl.reinterpret(sload_5, ty="float32"))
                            if HAS_Z:
                                gload_6 = txl.local_scalar("uint16")
                                txl.ptx.ld.global_.b16(gload_6, z.ptr_to([z_base + lane]))
                                bf16_f32_3 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_3, txl.cast(gload_6, "uint16"))
                                z_value: txl.float32 = bf16_f32_3
                                apply_z_gate(value, z_value)
                            f32_bf16_2 = txl.local_scalar("uint16")
                            txl.ptx.cvt.rn.bf16.f32(f32_bf16_2, value)
                            output_bit: txl.uint16 = f32_bf16_2
                            txl.ptx.st.global_.b16(output.ptr_to([out_base + lane]), output_bit)

        def run_active_sequence():
            prepare_active_sequence()
            mk.take(launcher, item, owns=sequence_owns())
            with load_b:
                load_bc_values(s_b, matrix_b, b_base, b_tstride)
            with load_c:
                load_bc_values(s_c, matrix_c, c_base, c_tstride)
            if ASSUME_NO_PAD:
                update_sequence(False)
            else:
                with txl.if_(is_pad != 0):
                    with txl.then_():
                        update_sequence(True)
                    with txl.else_():
                        update_sequence(False)

        # One task per CTA (a sequence, a head, a DIM partition). Its last stores have no barrier after them, so
        # the bytes stay with it until the launch ends.
        item = (seq_idx * NHEADS + head) * spec["CTAS_PER_HEAD"] + cta_z
        with mk.task("update", item):
            mk.take(launcher, item, owns=prepare_owns())
            prepare_sequence()
            if HAS_CU_SEQLENS:
                with txl.if_(seq_len > 0), txl.then_():
                    run_active_sequence()
            else:
                run_active_sequence()

    return selective_state_update_mtp_simple.func
