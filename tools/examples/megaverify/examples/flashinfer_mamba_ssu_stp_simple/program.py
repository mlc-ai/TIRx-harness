# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer selective-state-update STP simple kernel decomposed into Tasks; see records/flashinfer_mamba_ssu_stp_simple/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.mamba.selective_state_update_stp_simple import (
    _FLT_LOWEST,
    _LN_2,
    _LOG2_E,
    _f32_to_state_bits,
    _global_load_index_s64,
    _load_f32_vector,
    _load_two_byte_vector,
    _load_weight,
    _shfl_down_f32,
    _shfl_idx_f32,
    _specialization,
    _state_bits_to_f32,
    _store_f32_vector,
    _store_two_byte_vector,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    """Build the K entry for one simple specialization."""
    spec = _specialization(kwargs)

    DIM = spec["DIM"]
    DSTATE = spec["DSTATE"]
    HAS_D = spec["HAS_D"]
    HAS_DST_INDICES = spec["HAS_DST_INDICES"]
    HAS_DT_BIAS = spec["HAS_DT_BIAS"]
    HAS_STATE_INDICES = spec["HAS_STATE_INDICES"]
    HAS_Z = spec["HAS_Z"]
    INDEX_DTYPE = spec["INDEX_DTYPE"]
    LANE_STATE_COUNT = spec["LANE_STATE_COUNT"]
    PHILOX_ROUNDS = spec["PHILOX_ROUNDS"]
    ROWS_PER_BLOCK = spec["ROWS_PER_BLOCK"]
    SCALE_STATE = spec["SCALE_STATE"]
    STATE_BYTES = spec["STATE_BYTES"]
    STATE_DTYPE = spec["STATE_DTYPE"]
    STATE_ITERATIONS = spec["STATE_ITERATIONS"]
    STATE_VECTOR = spec["STATE_VECTOR"]
    WEIGHT_DTYPE = spec["WEIGHT_DTYPE"]

    def _span(lo, n, present=True):
        """[lo, lo + n), or [0, 0) when not ``present``."""
        lo = txl.if_then_else(present, txl.cast(lo, "int64"), txl.int64(0))
        return slice(lo, lo + txl.if_then_else(present, txl.cast(n, "int64"), txl.int64(0)))

    def row_owns(
        state, state_scale, x, z, matrix_b, matrix_c, output,
        s_x, s_z, s_b, s_c, s_out, s_scale,
        batch_i, head, dim_tile, group, state_batch, state_off, dst_off, scale_off, dst_scale_off,
        x_stride, z_stride, b_stride, c_stride, out_stride, update_state, pad_slot_id,
    ):
        """The tile's rows of x, z and the output, its group's B and C, the shared buffers, and its state rows:
        R the source slot's, W the destination's when the state is updated (W alone when they coincide); none
        for a padding slot."""
        rows = txl.min(ROWS_PER_BLOCK, DIM - dim_tile * ROWS_PER_BLOCK)
        first = txl.cast(dim_tile * ROWS_PER_BLOCK, "int64")
        head_rows = txl.cast(head * DIM, "int64") + first
        live = state_batch != txl.cast(pad_slot_id, "int64")
        write = txl.And(update_state != 0, live)
        read = txl.And(live, txl.Not(txl.And(write, state_off == dst_off)))
        owns = (
            R(x[_span(txl.cast(batch_i, "int64") * x_stride + head_rows, rows)]),
            R(matrix_b[_span(txl.cast(batch_i, "int64") * b_stride + group * DSTATE, DSTATE)]),
            R(matrix_c[_span(txl.cast(batch_i, "int64") * c_stride + group * DSTATE, DSTATE)]),
            W(output[_span(txl.cast(batch_i, "int64") * out_stride + head_rows, rows)]),
            W(s_x[:]), W(s_z[:]), W(s_b[:]), W(s_c[:]), W(s_out[:]),
            R(state[_span(state_off + first * DSTATE, rows * DSTATE, read)]),
            W(state[_span(dst_off + first * DSTATE, rows * DSTATE, write)]),
        )
        if HAS_Z:
            owns += (R(z[_span(txl.cast(batch_i, "int64") * z_stride + head_rows, rows)]),)
        if SCALE_STATE:
            owns += (
                W(s_scale[:]),
                R(state_scale[_span(scale_off + first, rows, read)]),
                W(state_scale[_span(dst_scale_off + first, rows, write)]),
            )
        return owns

    @txl.kernel()
    def selective_state_update_stp_simple(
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
        rand_seed: txl.Tensor((txl.int64(),), "int64"),
        output: txl.Tensor((txl.int64(),), "bfloat16"),
        state_stride_batch: "int64",
        state_scale_stride_batch: "int64",
        x_stride_batch: "int64",
        dt_stride_batch: "int64",
        b_stride_batch: "int64",
        c_stride_batch: "int64",
        z_stride_batch: "int64",
        out_stride_batch: "int64",
        state_indices_stride_batch: "int64",
        dst_indices_stride_batch: "int64",
        nheads_runtime: "int32",
        ngroups_runtime: "int32",
        dt_softplus: "int32",
        update_state: "int32",
        pad_slot_id: "int32",
        dim_tiles_runtime: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(spec["BATCH"], spec["NHEADS"], dim_tiles_runtime), block=4 * 32
            ),
            backend_config=backend_config,
        )
        launcher = mk.link()

        batch_i, head, dim_tile = txl.cta_id()
        smem = txl.smem_pool()
        s_x = smem.alloc((spec["ROWS_PER_BLOCK"],), "bfloat16", align=16)
        s_z = smem.alloc((spec["ROWS_PER_BLOCK"],), "bfloat16", align=16)
        s_b = smem.alloc((spec["DSTATE"],), "bfloat16", align=16)
        s_c = smem.alloc((spec["DSTATE"],), "bfloat16", align=16)
        s_out = smem.alloc((spec["ROWS_PER_BLOCK"],), "float32", align=4)
        s_scale = (
            smem.alloc((spec["ROWS_PER_BLOCK"],), "float32", align=16)
            if spec["SCALE_STATE"]
            else s_out
        )
        roles = txl.specialize()
        load_x = roles.role("load_x_and_scale", warps=[0])
        load_b = roles.role("load_b", warps=[1])
        load_z = roles.role("load_z", warps=[2])
        load_c = roles.role("load_c", warps=[3])

        lane_ctx = txl.local_scalar("int32")
        dim_offset_ctx = txl.local_scalar("int32")
        txl.assign(lane_ctx, txl.lane_id())
        txl.assign(dim_offset_ctx, dim_tile * ROWS_PER_BLOCK)
        lane = lane_ctx
        warp = txl.warp_id()
        dim_offset = dim_offset_ctx
        rows_per_warp = (ROWS_PER_BLOCK + 3) // 4
        group_ctx = txl.local_scalar("int32")
        random_seed_ctx = txl.local_scalar("int64")
        state_batch_ctx = txl.local_scalar("int64")
        state_head_offset_ctx = txl.local_scalar("int64")
        dst_state_head_offset_ctx = txl.local_scalar("int64")
        scale_head_offset_ctx = txl.local_scalar("int64")
        dst_scale_head_offset_ctx = txl.local_scalar("int64")
        dt_value_ctx = txl.local_scalar("float32")
        da_value_ctx = txl.local_scalar("float32")
        d_value_ctx = txl.local_scalar("float32")

        def prepare_cta():
            # TIRX_TRANSCRIBE_START selective_state_update_stp_simple

            random_seed = txl.local_scalar("int64", init=0)
            if PHILOX_ROUNDS > 0 and not SCALE_STATE:
                txl.ptx.ld.global_.s64(random_seed, rand_seed.ptr_to([0]))

            state_batch = txl.local_scalar("int64")
            if HAS_STATE_INDICES:
                txl.assign(
                    state_batch,
                    _global_load_index_s64(
                        state_indices, batch_i * state_indices_stride_batch, INDEX_DTYPE
                    ),
                )
            else:
                txl.assign(state_batch, txl.cast(batch_i, "int64"))
            dst_state_batch = txl.local_scalar("int64")
            if HAS_DST_INDICES:
                txl.assign(
                    dst_state_batch,
                    _global_load_index_s64(
                        dst_indices, batch_i * dst_indices_stride_batch, INDEX_DTYPE
                    ),
                )
            else:
                txl.assign(dst_state_batch, state_batch)

            state_head_offset: txl.int64 = state_batch * state_stride_batch + txl.cast(
                head * DIM * DSTATE, "int64"
            )
            dst_state_head_offset: txl.int64 = dst_state_batch * state_stride_batch + txl.cast(
                head * DIM * DSTATE, "int64"
            )
            scale_head_offset: txl.int64 = state_batch * state_scale_stride_batch + txl.cast(
                head * DIM, "int64"
            )
            dst_scale_head_offset: txl.int64 = (
                dst_state_batch * state_scale_stride_batch + txl.cast(head * DIM, "int64")
            )

            gload_4 = txl.local_scalar("uint32")
            txl.ptx.ld.global_.b32(gload_4, matrix_a.ptr_to([head]))
            a_value: txl.float32 = txl.reinterpret(gload_4, ty="float32")
            dt_value = txl.local_scalar("float32")
            txl.assign(
                dt_value,
                _load_weight(dt, txl.cast(batch_i, "int64") * dt_stride_batch + head, WEIGHT_DTYPE),
            )
            if HAS_DT_BIAS:
                txl.ptx["add.ftz.f32"](
                    dt_value, dt_value, _load_weight(dt_bias, head, WEIGHT_DTYPE)
                )
            with txl.if_(dt_softplus != 0), txl.then_():
                with txl.if_(dt_value <= txl.float32(20.0)), txl.then_():
                    mul_0 = txl.local_scalar("float32")
                    txl.ptx["mul.ftz.f32"](mul_0, dt_value, txl.float32(_LOG2_E))
                    exp2_0 = txl.local_scalar("float32")
                    txl.ptx["ex2.approx.ftz.f32"](exp2_0, mul_0)
                    softplus_exp: txl.float32 = exp2_0
                    add_0 = txl.local_scalar("float32")
                    txl.ptx["add.ftz.f32"](add_0, txl.float32(1.0), softplus_exp)
                    log2_0 = txl.local_scalar("float32")
                    txl.ptx["lg2.approx.ftz.f32"](log2_0, add_0)
                    txl.ptx["mul.ftz.f32"](dt_value, log2_0, txl.float32(_LN_2))
            mul_1 = txl.local_scalar("float32")
            txl.ptx["mul.ftz.f32"](mul_1, a_value, dt_value)
            mul_2 = txl.local_scalar("float32")
            txl.ptx["mul.ftz.f32"](mul_2, mul_1, txl.float32(_LOG2_E))
            exp2_1 = txl.local_scalar("float32")
            txl.ptx["ex2.approx.ftz.f32"](exp2_1, mul_2)
            da_value: txl.float32 = exp2_1
            d_value = txl.local_scalar("float32", init=0.0)
            if HAS_D:
                txl.assign(d_value, _load_weight(d_weight, head, WEIGHT_DTYPE))

            txl.assign(group_ctx, head // (nheads_runtime // ngroups_runtime))
            txl.assign(random_seed_ctx, random_seed)
            txl.assign(state_batch_ctx, state_batch)
            txl.assign(state_head_offset_ctx, state_head_offset)
            txl.assign(dst_state_head_offset_ctx, dst_state_head_offset)
            txl.assign(scale_head_offset_ctx, scale_head_offset)
            txl.assign(dst_scale_head_offset_ctx, dst_scale_head_offset)
            txl.assign(dt_value_ctx, dt_value)
            txl.assign(da_value_ctx, da_value)
            txl.assign(d_value_ctx, d_value)

        def load_x_and_scale():
            scale_head_offset: txl.int64 = scale_head_offset_ctx
            with txl.serial((ROWS_PER_BLOCK + 31) // 32) as preload_iter:
                local_row: txl.int32 = lane + preload_iter * 32
                row_d: txl.int32 = dim_offset + local_row
                with txl.if_(txl.And(local_row < ROWS_PER_BLOCK, row_d < DIM)), txl.then_():
                    gload_5 = txl.local_scalar("uint16")
                    txl.ptx.ld.global_.b16(
                        gload_5,
                        x.ptr_to(
                            [txl.cast(batch_i, "int64") * x_stride_batch + head * DIM + row_d]
                        ),
                    )
                    x_bits: txl.uint16 = gload_5
                    txl.ptx.st.shared.b16(s_x.ptr_to([local_row]), x_bits)
            if SCALE_STATE:
                with txl.serial((ROWS_PER_BLOCK + 31) // 32) as scale_iter:
                    local_row: txl.int32 = lane + scale_iter * 32
                    row_d: txl.int32 = dim_offset + local_row
                    with txl.if_(txl.And(local_row < ROWS_PER_BLOCK, row_d < DIM)), txl.then_():
                        gload_6 = txl.local_scalar("uint32")
                        txl.ptx.ld.global_.b32(
                            gload_6, state_scale.ptr_to([scale_head_offset + row_d])
                        )
                        scale_bits: txl.uint32 = gload_6
                        txl.ptx.st.shared.b32(s_scale.ptr_to([local_row]), scale_bits)

        def load_bc_values(s_dst, src, src_stride):
            group: txl.int32 = group_ctx
            bc_i: txl.int32 = lane * 8
            with txl.if_(bc_i < DSTATE), txl.then_():
                bc_words = txl.alloc_local((4,), "uint32")
                txl.ptx.ld.global_.v4.b32(
                    bc_words[0],
                    bc_words[1],
                    bc_words[2],
                    bc_words[3],
                    src.ptr_to([txl.cast(batch_i, "int64") * src_stride + group * DSTATE + bc_i]),
                )
                txl.ptx.st.shared.v4.b32(
                    s_dst.ptr_to([bc_i]), bc_words[0], bc_words[1], bc_words[2], bc_words[3]
                )

        def load_z_values():
            with txl.serial((ROWS_PER_BLOCK + 31) // 32) as preload_iter:
                local_row: txl.int32 = lane + preload_iter * 32
                row_d: txl.int32 = dim_offset + local_row
                with txl.if_(txl.And(local_row < ROWS_PER_BLOCK, row_d < DIM)), txl.then_():
                    if HAS_Z:
                        gload_7 = txl.local_scalar("uint16")
                        txl.ptx.ld.global_.b16(
                            gload_7,
                            z.ptr_to(
                                [txl.cast(batch_i, "int64") * z_stride_batch + head * DIM + row_d]
                            ),
                        )
                        z_bits: txl.uint16 = gload_7
                        txl.ptx.st.shared.b16(s_z.ptr_to([local_row]), z_bits)
                    else:
                        txl.ptx.st.shared.b16(s_z.ptr_to([local_row]), txl.uint16(0))

        def update_rows():
            random_seed: txl.int64 = random_seed_ctx
            state_batch: txl.int64 = state_batch_ctx
            state_head_offset: txl.int64 = state_head_offset_ctx
            dst_state_head_offset: txl.int64 = dst_state_head_offset_ctx
            dt_value: txl.float32 = dt_value_ctx
            da_value: txl.float32 = da_value_ctx
            d_value: txl.float32 = d_value_ctx

            with txl.serial(rows_per_warp) as row_in_warp:
                local_row_ctx = txl.local_scalar("int32", init=warp * rows_per_warp + row_in_warp)
                local_row: txl.int32 = local_row_ctx
                row_d_ctx = txl.local_scalar("int32", init=dim_offset + local_row)
                row_d: txl.int32 = row_d_ctx
                with txl.if_(row_d < DIM), txl.then_():
                    sload_0 = txl.local_scalar("uint16")
                    txl.ptx.ld.shared.b16(sload_0, s_x.ptr_to([local_row]))
                    bf16_f32_2 = txl.local_scalar("float32")
                    txl.ptx.cvt.f32.bf16(bf16_f32_2, txl.cast(sload_0, "uint16"))
                    x_value: txl.float32 = bf16_f32_2
                    decode_scale = txl.local_scalar("float32", init=1.0)
                    new_state_max = txl.local_scalar("float32", init=txl.float32(_FLT_LOWEST))
                    if SCALE_STATE:
                        sload_1 = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(sload_1, s_scale.ptr_to([local_row]))
                        txl.assign(decode_scale, txl.reinterpret(sload_1, ty="float32"))
                    mul_3 = txl.local_scalar("float32")
                    txl.ptx["mul.ftz.f32"](mul_3, d_value, x_value)
                    d_times_x: txl.float32 = mul_3
                    out_value = txl.local_scalar(
                        "float32", init=txl.if_then_else(lane == 0, d_times_x, txl.float32(0.0))
                    )
                    new_states = txl.alloc_local((LANE_STATE_COUNT,), "float32")
                    with txl.unroll(STATE_ITERATIONS) as state_iter:
                        state_i_ctx = txl.local_scalar(
                            "int32", init=(state_iter * 32 + lane) * STATE_VECTOR
                        )
                        state_i: txl.int32 = state_i_ctx
                        if STATE_BYTES == 2:
                            r_state = txl.alloc_local((STATE_VECTOR,), "uint16")
                            with txl.unroll(STATE_VECTOR) as e:
                                txl.ptx.mov.b16(r_state[e], txl.uint16(0))
                            with txl.if_(state_batch != txl.cast(pad_slot_id, "int64")), txl.then_():
                                loaded_state = _load_two_byte_vector(
                                    state,
                                    state_head_offset + row_d * DSTATE + state_i,
                                    STATE_VECTOR,
                                    "global",
                                )
                                with txl.unroll(STATE_VECTOR) as e:
                                    txl.ptx.mov.b16(r_state[e], loaded_state[e])
                        else:
                            r_state = txl.alloc_local((STATE_VECTOR,), "uint32")
                            with txl.unroll(STATE_VECTOR) as e:
                                txl.ptx.mov.b32(r_state[e], txl.uint32(0))
                            with txl.if_(state_batch != txl.cast(pad_slot_id, "int64")), txl.then_():
                                loaded_state = _load_f32_vector(
                                    state,
                                    state_head_offset + row_d * DSTATE + state_i,
                                    STATE_VECTOR,
                                )
                                with txl.unroll(STATE_VECTOR) as e:
                                    txl.ptx.mov.b32(r_state[e], loaded_state[e])

                        b_bits = txl.alloc_local((STATE_VECTOR,), "uint16")
                        c_bits = txl.alloc_local((STATE_VECTOR,), "uint16")
                        random_words = txl.alloc_local((4,), "uint32")
                        sr_raw = txl.alloc_local((STATE_VECTOR,), "uint32")
                        with txl.unroll(STATE_VECTOR) as e:
                            with (
                                txl.if_(
                                    txl.And(
                                        txl.And(PHILOX_ROUNDS > 0, txl.Not(SCALE_STATE)), e % 4 == 0
                                    )
                                ),
                                txl.then_(),
                            ):
                                random_offset: txl.uint64 = txl.cast(
                                    state_head_offset + row_d * DSTATE + state_i + e, "uint64"
                                )
                                c0 = txl.local_scalar(
                                    "uint32", init=txl.cast(random_offset, "uint32")
                                )
                                c1 = txl.local_scalar(
                                    "uint32",
                                    init=txl.cast(
                                        txl.shift_right(random_offset, txl.uint64(32)), "uint32"
                                    ),
                                )
                                c2 = txl.local_scalar("uint32", init=0)
                                c3 = txl.local_scalar("uint32", init=0)
                                k0 = txl.local_scalar(
                                    "uint32",
                                    init=txl.cast(
                                        txl.reinterpret(random_seed, ty="uint64"), "uint32"
                                    ),
                                )
                                k1 = txl.local_scalar(
                                    "uint32",
                                    init=txl.cast(
                                        txl.shift_right(
                                            txl.reinterpret(random_seed, ty="uint64"),
                                            txl.uint64(32),
                                        ),
                                        "uint32",
                                    ),
                                )
                                with txl.unroll(10) as philox_round:
                                    old_c0: txl.uint32 = c0
                                    old_c2: txl.uint32 = c2
                                    mul_hi_0 = txl.local_scalar("uint32")
                                    txl.ptx["mul.hi.u32"](mul_hi_0, txl.uint32(0xCD9E8D57), old_c2)
                                    hi_b: txl.uint32 = mul_hi_0
                                    next_c0: txl.uint32 = txl.bitwise_xor(
                                        txl.bitwise_xor(hi_b, c1), k0
                                    )
                                    mul_hi_1 = txl.local_scalar("uint32")
                                    txl.ptx["mul.hi.u32"](mul_hi_1, txl.uint32(0xD2511F53), old_c0)
                                    hi_a: txl.uint32 = mul_hi_1
                                    next_c2: txl.uint32 = txl.bitwise_xor(
                                        txl.bitwise_xor(hi_a, c3), k1
                                    )
                                    mul_lo_0 = txl.local_scalar("int32")
                                    txl.ptx["mul.lo.s32"](
                                        mul_lo_0,
                                        txl.int32(-845247145),
                                        txl.reinterpret(old_c2, ty="int32"),
                                    )
                                    next_c1_s: txl.int32 = mul_lo_0
                                    mul_lo_1 = txl.local_scalar("int32")
                                    txl.ptx["mul.lo.s32"](
                                        mul_lo_1,
                                        txl.int32(-766435501),
                                        txl.reinterpret(old_c0, ty="int32"),
                                    )
                                    next_c3_s: txl.int32 = mul_lo_1
                                    add_s32_0 = txl.local_scalar("int32")
                                    txl.ptx["add.s32"](
                                        add_s32_0,
                                        txl.reinterpret(k0, ty="int32"),
                                        txl.int32(-1640531527),
                                    )
                                    next_k0_s: txl.int32 = add_s32_0
                                    add_s32_1 = txl.local_scalar("int32")
                                    txl.ptx["add.s32"](
                                        add_s32_1,
                                        txl.reinterpret(k1, ty="int32"),
                                        txl.int32(-1150833019),
                                    )
                                    next_k1_s: txl.int32 = add_s32_1
                                    txl.assign(c0, next_c0)
                                    txl.assign(c1, txl.reinterpret(next_c1_s, ty="uint32"))
                                    txl.assign(c2, next_c2)
                                    txl.assign(c3, txl.reinterpret(next_c3_s, ty="uint32"))
                                    txl.assign(k0, txl.reinterpret(next_k0_s, ty="uint32"))
                                    txl.assign(k1, txl.reinterpret(next_k1_s, ty="uint32"))
                                txl.ptx.mov.b32(random_words[0], c0)
                                txl.ptx.mov.b32(random_words[1], c1)
                                txl.ptx.mov.b32(random_words[2], c2)
                                txl.ptx.mov.b32(random_words[3], c3)

                            state_value = txl.local_scalar("float32")
                            txl.assign(state_value, _state_bits_to_f32(r_state[e], STATE_DTYPE))
                            if SCALE_STATE:
                                txl.ptx["mul.ftz.f32"](state_value, state_value, decode_scale)
                            if STATE_VECTOR == 3:
                                txl.ptx.ld.shared.b16(b_bits[e], s_b.ptr_to([state_i + e]))
                                bf16_f32_3 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_3, txl.cast(b_bits[e], "uint16"))
                                b_value: txl.float32 = bf16_f32_3
                                txl.ptx.ld.shared.b16(c_bits[e], s_c.ptr_to([state_i + e]))
                                bf16_f32_4 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_4, txl.cast(c_bits[e], "uint16"))
                                c_value: txl.float32 = bf16_f32_4
                            else:
                                with txl.if_(e == 0), txl.then_():
                                    loaded_b = _load_two_byte_vector(
                                        s_b, state_i, STATE_VECTOR, "shared"
                                    )
                                    with txl.unroll(STATE_VECTOR) as copy_e:
                                        txl.ptx.mov.b16(b_bits[copy_e], loaded_b[copy_e])
                                bf16_f32_5 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_5, txl.cast(b_bits[e], "uint16"))
                                b_value: txl.float32 = bf16_f32_5
                                with txl.if_(e == 0), txl.then_():
                                    loaded_c = _load_two_byte_vector(
                                        s_c, state_i, STATE_VECTOR, "shared"
                                    )
                                    with txl.unroll(STATE_VECTOR) as copy_e:
                                        txl.ptx.mov.b16(c_bits[copy_e], loaded_c[copy_e])
                                bf16_f32_6 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_6, txl.cast(c_bits[e], "uint16"))
                                c_value: txl.float32 = bf16_f32_6

                            mul_4 = txl.local_scalar("float32")
                            txl.ptx["mul.ftz.f32"](mul_4, b_value, dt_value)
                            db_value: txl.float32 = mul_4
                            mul_5 = txl.local_scalar("float32")
                            txl.ptx["mul.ftz.f32"](mul_5, db_value, x_value)
                            db_x: txl.float32 = mul_5
                            fma_0 = txl.local_scalar("float32")
                            txl.ptx["fma.rn.ftz.f32"](fma_0, state_value, da_value, db_x)
                            new_state: txl.float32 = fma_0
                            if SCALE_STATE:
                                abs_0 = txl.local_scalar("float32")
                                txl.ptx["abs.ftz.f32"](abs_0, new_state)
                                magnitude: txl.float32 = abs_0
                                txl.ptx["max.ftz.f32"](new_state_max, new_state_max, magnitude)
                                txl.ptx.mov.b32(
                                    new_states[state_iter * STATE_VECTOR + e], new_state
                                )
                            elif PHILOX_ROUNDS > 0:
                                random13: txl.uint32 = txl.bitwise_and(
                                    random_words[e % 4], txl.uint32(0x1FFF)
                                )
                                txl.ptx.cvt.rs.f16x2.f32(
                                    sr_raw[e], txl.float32(0.0), new_state, random13
                                )
                            elif STATE_BYTES == 2:
                                txl.ptx.mov.b16(
                                    r_state[e], _f32_to_state_bits(new_state, STATE_DTYPE)
                                )
                            else:
                                txl.ptx.mov.b32(
                                    r_state[e], _f32_to_state_bits(new_state, STATE_DTYPE)
                                )
                            txl.ptx["fma.rn.ftz.f32"](out_value, new_state, c_value, out_value)

                        with (
                            txl.if_(
                                txl.And(
                                    txl.And(txl.Not(SCALE_STATE), update_state != 0),
                                    state_batch != txl.cast(pad_slot_id, "int64"),
                                )
                            ),
                            txl.then_(),
                        ):
                            if PHILOX_ROUNDS > 0:
                                sr_words = txl.alloc_local((STATE_VECTOR // 2,), "uint32")
                                with txl.unroll(STATE_VECTOR // 2) as pair:
                                    prmt_0 = txl.local_scalar("uint32")
                                    txl.ptx["prmt.b32"](
                                        prmt_0,
                                        txl.cast(sr_raw[2 * pair], "uint32"),
                                        txl.cast(sr_raw[2 * pair + 1], "uint32"),
                                        txl.uint32(0x5410),
                                    )
                                    txl.ptx.mov.b32(sr_words[pair], prmt_0)
                                if STATE_VECTOR == 2:
                                    txl.ptx.st.global_.b32(
                                        state.ptr_to(
                                            [dst_state_head_offset + row_d * DSTATE + state_i]
                                        ),
                                        sr_words[0],
                                    )
                                else:
                                    txl.ptx.st.global_.v2.b32(
                                        state.ptr_to(
                                            [dst_state_head_offset + row_d * DSTATE + state_i]
                                        ),
                                        sr_words[0],
                                        sr_words[1],
                                    )
                            elif STATE_BYTES == 2:
                                _store_two_byte_vector(
                                    state,
                                    dst_state_head_offset + row_d * DSTATE + state_i,
                                    r_state,
                                    STATE_VECTOR,
                                )
                            else:
                                _store_f32_vector(
                                    state,
                                    dst_state_head_offset + row_d * DSTATE + state_i,
                                    r_state,
                                    STATE_VECTOR,
                                )

                    with txl.unroll(5) as delta_i:
                        delta: txl.int32 = txl.shift_right(txl.int32(16), delta_i)
                        txl.ptx["add.ftz.f32"](
                            out_value, out_value, _shfl_down_f32(out_value, delta)
                        )
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.st.shared.b32(
                            s_out.ptr_to([local_row]), txl.reinterpret(out_value, ty="uint32")
                        )

                    with (
                        txl.if_(
                            txl.And(
                                txl.And(SCALE_STATE, update_state != 0),
                                state_batch != txl.cast(pad_slot_id, "int64"),
                            )
                        ),
                        txl.then_(),
                    ):
                        with txl.unroll(5) as delta_i:
                            delta: txl.int32 = txl.shift_right(txl.int32(16), delta_i)
                            txl.ptx["max.ftz.f32"](
                                new_state_max, new_state_max, _shfl_down_f32(new_state_max, delta)
                            )
                        txl.cuda.warp_sync()
                        txl.assign(new_state_max, _shfl_idx_f32(new_state_max, txl.int32(0)))
                        encode_scale = txl.local_scalar("float32", init=1.0)
                        with txl.if_(new_state_max != txl.float32(0.0)), txl.then_():
                            txl.ptx["div.approx.ftz.f32"](
                                encode_scale, txl.float32(32767.0), new_state_max
                            )
                        rcp_0 = txl.local_scalar("float32")
                        txl.ptx["rcp.approx.ftz.f32"](rcp_0, encode_scale)
                        new_decode_scale: txl.float32 = rcp_0
                        with txl.unroll(STATE_ITERATIONS) as state_iter:
                            state_i: txl.int32 = (state_iter * 32 + lane) * STATE_VECTOR
                            quantized = txl.alloc_local((STATE_VECTOR,), "int32")
                            packed_quantized = txl.alloc_local((STATE_VECTOR // 2,), "uint32")
                            with txl.unroll(STATE_VECTOR) as e:
                                mul_6 = txl.local_scalar("float32")
                                txl.ptx["mul.ftz.f32"](
                                    mul_6, new_states[state_iter * STATE_VECTOR + e], encode_scale
                                )
                                scaled: txl.float32 = mul_6
                                max_0 = txl.local_scalar("float32")
                                txl.ptx["max.ftz.f32"](max_0, scaled, txl.float32(-32767.0))
                                clipped_low: txl.float32 = max_0
                                min_0 = txl.local_scalar("float32")
                                txl.ptx["min.ftz.f32"](min_0, clipped_low, txl.float32(32767.0))
                                clipped: txl.float32 = min_0
                                txl.ptx.cvt.rni.ftz.s32.f32(quantized[e], clipped)
                            with txl.unroll(STATE_VECTOR // 2) as pair:
                                prmt_1 = txl.local_scalar("uint32")
                                txl.ptx["prmt.b32"](
                                    prmt_1,
                                    txl.cast(
                                        txl.reinterpret(quantized[2 * pair], ty="uint32"), "uint32"
                                    ),
                                    txl.cast(
                                        txl.reinterpret(quantized[2 * pair + 1], ty="uint32"),
                                        "uint32",
                                    ),
                                    txl.uint32(0x5410),
                                )
                                txl.ptx.mov.b32(packed_quantized[pair], prmt_1)
                            if STATE_VECTOR == 2:
                                txl.ptx.st.global_.b32(
                                    state.ptr_to(
                                        [dst_state_head_offset + row_d * DSTATE + state_i]
                                    ),
                                    packed_quantized[0],
                                )
                            elif STATE_VECTOR == 4:
                                txl.ptx.st.global_.v2.b32(
                                    state.ptr_to(
                                        [dst_state_head_offset + row_d * DSTATE + state_i]
                                    ),
                                    packed_quantized[0],
                                    packed_quantized[1],
                                )
                            else:
                                txl.ptx.st.global_.v4.b32(
                                    state.ptr_to(
                                        [dst_state_head_offset + row_d * DSTATE + state_i]
                                    ),
                                    packed_quantized[0],
                                    packed_quantized[1],
                                    packed_quantized[2],
                                    packed_quantized[3],
                                )
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.st.shared.b32(
                                s_scale.ptr_to([local_row]),
                                txl.reinterpret(new_decode_scale, ty="uint32"),
                            )

        def store_outputs():
            state_batch: txl.int64 = state_batch_ctx
            dst_scale_head_offset: txl.int64 = dst_scale_head_offset_ctx
            with txl.serial((ROWS_PER_BLOCK + 127) // 128) as output_iter:
                row_in_warp: txl.int32 = lane + output_iter * 32
                local_row: txl.int32 = warp * rows_per_warp + row_in_warp
                row_d: txl.int32 = dim_offset + local_row
                with txl.if_(txl.And(row_in_warp < rows_per_warp, row_d < DIM)), txl.then_():
                    out_value = txl.local_scalar("float32")
                    sload_2 = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.b32(sload_2, s_out.ptr_to([local_row]))
                    txl.assign(out_value, txl.reinterpret(sload_2, ty="float32"))
                    if HAS_Z:
                        sload_3 = txl.local_scalar("uint16")
                        txl.ptx.ld.shared.b16(sload_3, s_z.ptr_to([local_row]))
                        bf16_f32_7 = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf16_f32_7, txl.cast(sload_3, "uint16"))
                        z_value: txl.float32 = bf16_f32_7
                        sub_0 = txl.local_scalar("float32")
                        txl.ptx["sub.ftz.f32"](sub_0, txl.float32(0.0), z_value)
                        neg_z: txl.float32 = sub_0
                        mul_7 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_7, neg_z, txl.float32(_LOG2_E))
                        z_exp_arg: txl.float32 = mul_7
                        exp2_2 = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](exp2_2, z_exp_arg)
                        exp_neg_z: txl.float32 = exp2_2
                        add_1 = txl.local_scalar("float32")
                        txl.ptx["add.ftz.f32"](add_1, txl.float32(1.0), exp_neg_z)
                        denominator: txl.float32 = add_1
                        div_0 = txl.local_scalar("float32")
                        txl.ptx["div.approx.ftz.f32"](div_0, txl.float32(1.0), denominator)
                        sigmoid_z: txl.float32 = div_0
                        mul_8 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_8, z_value, sigmoid_z)
                        silu_z: txl.float32 = mul_8
                        txl.ptx["mul.ftz.f32"](out_value, out_value, silu_z)
                    f32_bf16_1 = txl.local_scalar("uint16")
                    txl.ptx.cvt.rn.bf16.f32(f32_bf16_1, out_value)
                    output_bits: txl.uint16 = f32_bf16_1
                    txl.ptx.st.global_.b16(
                        output.ptr_to(
                            [txl.cast(batch_i, "int64") * out_stride_batch + head * DIM + row_d]
                        ),
                        output_bits,
                    )
            with (
                txl.if_(
                    txl.And(
                        txl.And(SCALE_STATE, update_state != 0),
                        state_batch != txl.cast(pad_slot_id, "int64"),
                    )
                ),
                txl.then_(),
            ):
                with txl.serial((ROWS_PER_BLOCK + 127) // 128) as scale_iter:
                    row_in_warp: txl.int32 = lane + scale_iter * 32
                    local_row: txl.int32 = warp * rows_per_warp + row_in_warp
                    row_d: txl.int32 = dim_offset + local_row
                    with txl.if_(txl.And(row_in_warp < rows_per_warp, row_d < DIM)), txl.then_():
                        sload_4 = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(sload_4, s_scale.ptr_to([local_row]))
                        scale_bits: txl.uint32 = sload_4
                        txl.ptx.st.global_.b32(
                            state_scale.ptr_to([dst_scale_head_offset + row_d]), scale_bits
                        )

        # One task per CTA (a batch row, a head, a tile of DIM rows). Its last stores have no barrier after them,
        # so the bytes stay with it until the launch ends.
        item = (batch_i * spec["NHEADS"] + head) * dim_tiles_runtime + dim_tile
        with mk.task("update", item):
            prepare = (R(matrix_a[head : head + 1]), R(dt[_span(batch_i * dt_stride_batch + head, 1)]))
            if PHILOX_ROUNDS > 0 and not SCALE_STATE:
                prepare += (R(rand_seed[0:1]),)
            if HAS_STATE_INDICES:
                prepare += (R(state_indices[_span(batch_i * state_indices_stride_batch, 1)]),)
            if HAS_DST_INDICES:
                prepare += (R(dst_indices[_span(batch_i * dst_indices_stride_batch, 1)]),)
            if HAS_DT_BIAS:
                prepare += (R(dt_bias[head : head + 1]),)
            if HAS_D:
                prepare += (R(d_weight[head : head + 1]),)
            mk.take(launcher, item, owns=prepare)
            prepare_cta()
            mk.take(launcher, item, owns=row_owns(
                state, state_scale, x, z, matrix_b, matrix_c, output,
                s_x, s_z, s_b, s_c, s_out, s_scale,
                batch_i, head, dim_tile, group_ctx, state_batch_ctx, state_head_offset_ctx,
                dst_state_head_offset_ctx, scale_head_offset_ctx, dst_scale_head_offset_ctx,
                x_stride_batch, z_stride_batch, b_stride_batch, c_stride_batch, out_stride_batch,
                update_state, pad_slot_id,
            ))
            with load_x:
                load_x_and_scale()
            with load_b:
                load_bc_values(s_b, matrix_b, b_stride_batch)
            with load_z:
                load_z_values()
            with load_c:
                load_bc_values(s_c, matrix_c, c_stride_batch)
            txl.cuda.cta_sync()
            update_rows()
            txl.cuda.cta_sync()
            store_outputs()

    return selective_state_update_stp_simple.func
