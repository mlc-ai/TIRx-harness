# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer selective-state-update MTP vertical kernel decomposed into Tasks; see records/flashinfer_mamba_ssu_mtp_vertical/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.mamba.selective_state_update_mtp_vertical import (
    _LN_2,
    _LOG2_E,
    _global_load_index_s64,
    _load_weight,
    _philox4x32,
    _shfl_down_f32,
    _specialization,
    _store_state_row,
    _tma_g2s_4d,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    spec = _specialization(kwargs)
    NHEADS = spec["NHEADS"]
    DIM = spec["DIM"]
    DSTATE = spec["DSTATE"]
    NTOKENS = spec["NTOKENS"]
    HEADS_PER_GROUP = spec["HEADS_PER_GROUP"]
    NUM_PASSES = spec["NUM_PASSES"]
    STATE_BYTES = spec["STATE_BYTES"]
    STATE_STAGE_VALUES = DIM * DSTATE
    STATE_VALUES_PER_THREAD = spec["STATE_VALUES_PER_THREAD"]
    HAS_INTERMEDIATE_STATES = spec["HAS_INTERMEDIATE_STATES"]
    HAS_Z = spec["HAS_Z"]
    HAS_D = spec["HAS_D"]
    HAS_DT_BIAS = spec["HAS_DT_BIAS"]
    PHILOX_ROUNDS = spec["PHILOX_ROUNDS"]
    STATE_DTYPE = spec["STATE_DTYPE"]
    WEIGHT_DTYPE = spec["WEIGHT_DTYPE"]
    INDEX_DTYPE = spec["INDEX_DTYPE"]

    @txl.kernel()
    def selective_state_update_mtp_vertical(
        tensor_state: txl.Ptr(txl.TensorMap),
        tensor_b: txl.Ptr(txl.TensorMap),
        tensor_c: txl.Ptr(txl.TensorMap),
        tensor_x: txl.Ptr(txl.TensorMap),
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
        cu_seqlens: txl.Tensor((txl.int64(),), str(kwargs["cu_seqlens_dtype"])),
        num_accepted_tokens: txl.Tensor((txl.int64(),), str(kwargs["accepted_dtype"])),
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
                grid=(spec["BATCH"], spec["NUM_HEAD_CHUNKS"]), block=16 * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=2),
            backend_config=backend_config,
        )

        batch_i, head_chunk = txl.cta_id()
        head_base = head_chunk * 3
        launcher = mk.link()
        item = batch_i * spec["NUM_HEAD_CHUNKS"] + head_chunk
        # Every thread reads the slot before the roles split: a Task of its own.
        route = mk.task("route", item)
        route.__enter__()
        if spec["HAS_STATE_INDICES"]:
            mk.take(launcher, item, owns=R(state_indices[batch_i : batch_i + 1]))
            if spec["INDEX_DTYPE"] == "int32":
                _t1 = txl.local_scalar("int32")
                txl.ptx.ld.global_.nc.b32(_t1, state_indices.ptr_to([batch_i]))
                state_batch = txl.cast(_t1, "int64")
            else:
                _t2 = txl.local_scalar("int64")
                txl.ptx.ld.global_.nc.b64(_t2, state_indices.ptr_to([batch_i]))
                state_batch = _t2
        else:
            state_batch = txl.cast(batch_i, "int64")
        route.__exit__(None, None, None)

        smem = txl.smem_pool()
        s_b = smem.alloc((3 * spec["NTOKENS"] * spec["DSTATE"],), "bfloat16", align=128)
        s_c = smem.alloc((3 * spec["NTOKENS"] * spec["DSTATE"],), "bfloat16", align=128)
        s_dt = smem.alloc((3 * spec["NTOKENS"],), "float32", align=128)
        s_state = smem.alloc((3 * spec["DIM"] * spec["DSTATE"],), spec["STATE_DTYPE"], align=128)
        s_x = smem.alloc((3 * spec["NTOKENS"] * spec["DIM"],), "bfloat16", align=128)
        s_out = smem.alloc((3 * spec["NTOKENS"] * spec["DIM"],), "float32", align=128)
        bar_bc = txl.MBarrier(smem, 3)
        bar_empty = txl.MBarrier(smem, 3)
        bar_full = txl.MBarrier(smem, 3)
        bar_out = txl.MBarrier(smem, 3)
        bar_done = txl.MBarrier(smem, 3)
        # Port (records/flashinfer_mamba_ssu_mtp_vertical/plan.md): each barrier counts only its givers (the source also counted its waiters' arrivals).
        bar_bc.init(32)
        bar_empty.init(128)
        bar_full.init(1)
        bar_out.init(128)
        bar_done.init(32)
        txl.cuda.cta_sync()
        # Each barrier stage is one head's (group's) and completes once: handoff ``group``. Waits spin on the phase (no
        # suspend hint, as the source).
        bc_link = mk.link(mk.contracts.Mbarrier, bar_bc, wait_hint="none")
        empty_link = mk.link(mk.contracts.Mbarrier, bar_empty, wait_hint="none")
        full_link = mk.link(mk.contracts.Mbarrier, bar_full, wait_hint="none")
        out_link = mk.link(mk.contracts.Mbarrier, bar_out, wait_hint="none")
        done_link = mk.link(mk.contracts.Mbarrier, bar_done, wait_hint="none")
        is_pad_slot = state_batch == txl.cast(pad_slot_id, "int64")

        def wait(link, group, owns=()):
            mk.take(link, group, at=(group, 0), owns=owns)

        def block(buf, group, size):
            return buf[group * size : (group + 1) * size]

        def state_tile(head):
            """The head's state tile of the slot: the TMA loads it, the update threads store the new state over
            it (W when the state is updated, R otherwise; none for a padding slot)."""
            lo = txl.if_then_else(is_pad_slot, txl.int64(0), state_batch * state_stride_batch + head * DIM * DSTATE)
            n = txl.if_then_else(is_pad_slot, txl.int64(0), txl.int64(DIM * DSTATE))
            writes = update_state != 0
            return (W(state[lo : lo + txl.if_then_else(writes, n, txl.int64(0))]),
                    R(state[lo : lo + txl.if_then_else(writes, txl.int64(0), n)]))

        roles = txl.specialize()
        update = roles.role("update", warps=list(range(12)))
        load = roles.role("load", warps=[12, 13, 14])
        epilogue = roles.role("epilogue", warps=[15])

        s_state_u16 = s_state.view("uint16")
        s_state_u32 = s_state.view("uint32")
        bar_bc_buf = bar_bc.buf
        bar_empty_buf = bar_empty.buf
        bar_full_buf = bar_full.buf
        bar_out_buf = bar_out.buf
        bar_done_buf = bar_done.buf
        intermediate_state_stride_batch = txl.int64(NTOKENS * NHEADS * DIM * DSTATE)

        def update_head(group, head, IS_PAD: txl.constexpr):
            lane: txl.int32 = txl.tid_in_role() & 31
            compute_warp: txl.int32 = txl.warp_id_in_role() % 4
            mk.take(launcher, item, owns=update_owns(group, head, IS_PAD))
            random_seed = txl.local_scalar("int64", init=0)
            if PHILOX_ROUNDS > 0 and not IS_PAD:
                txl.ptx.ld.global_.s64(random_seed, rand_seed.ptr_to([0]))
            icache_idx = txl.local_scalar("int64", init=state_batch)
            if HAS_INTERMEDIATE_STATES and not IS_PAD:
                txl.assign(
                    icache_idx, _global_load_index_s64(intermediate_indices, batch_i, INDEX_DTYPE)
                )

            gload_0 = txl.local_scalar("uint32")
            txl.ptx.ld.global_.b32(gload_0, matrix_a.ptr_to([head]))
            a_value: txl.float32 = txl.reinterpret(gload_0, ty="float32")
            d_value = txl.local_scalar("float32", init=0.0)
            if HAS_D:
                txl.assign(d_value, _load_weight(d_weight, head, WEIGHT_DTYPE))
            bias_value = txl.local_scalar("float32", init=0.0)
            if HAS_DT_BIAS:
                txl.assign(bias_value, _load_weight(dt_bias, head, WEIGHT_DTYPE))

            if HAS_INTERMEDIATE_STATES and not IS_PAD:
                mk.take(launcher, item, owns=intermediate_owns(icache_idx, head))
            mk.give(empty_link, group, at=(group,), owns=())
            wait(bc_link, group, owns=(R(block(s_b, group, NTOKENS * DSTATE)),
                                       R(block(s_c, group, NTOKENS * DSTATE))))

            with txl.serial((NTOKENS + 3) // 4) as step_iter:
                dt_step: txl.int32 = compute_warp + step_iter * 4
                with txl.if_(txl.And(dt_step < NTOKENS, lane == 0)), txl.then_():
                    dt_value = txl.local_scalar("float32")
                    txl.assign(
                        dt_value,
                        _load_weight(
                            dt,
                            txl.cast(batch_i, "int64") * dt_stride_batch
                            + txl.cast(dt_step, "int64") * dt_stride_mtp
                            + head,
                            WEIGHT_DTYPE,
                        ),
                    )
                    if HAS_DT_BIAS:
                        txl.ptx["add.ftz.f32"](dt_value, dt_value, bias_value)
                    with (
                        txl.if_(txl.And(dt_softplus != 0, dt_value <= txl.float32(20.0))),
                        txl.then_(),
                    ):
                        mul_0 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_0, dt_value, txl.float32(_LOG2_E))
                        exp_arg: txl.float32 = mul_0
                        exp2_0 = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](exp2_0, exp_arg)
                        exp_value: txl.float32 = exp2_0
                        add_0 = txl.local_scalar("float32")
                        txl.ptx["add.ftz.f32"](add_0, txl.float32(1.0), exp_value)
                        log2_0 = txl.local_scalar("float32")
                        txl.ptx["lg2.approx.ftz.f32"](log2_0, add_0)
                        log_value: txl.float32 = log2_0
                        txl.ptx["mul.ftz.f32"](dt_value, log_value, txl.float32(_LN_2))
                    txl.ptx.st.shared.b32(
                        s_dt.ptr_to([group * NTOKENS + dt_step]),
                        txl.reinterpret(dt_value, ty="uint32"),
                    )

            # Port (records/flashinfer_mamba_ssu_mtp_vertical/plan.md): the group's lane-0 dt values (s_dt) cross warps at this barrier (the source ordered them
            # by every update thread's arrival on full).
            txl.ptx.bar.sync(txl.cast(1 + group, "uint32"), txl.uint32(128))
            wait(full_link, group,
                 owns=(R(block(s_state, group, STATE_STAGE_VALUES)),
                       R(block(s_x, group, NTOKENS * DIM)), *(() if IS_PAD else state_tile(head))))
            lane_indicator: txl.float32 = txl.if_then_else(
                lane == 0, txl.float32(1.0), txl.float32(0.0)
            )
            seed_u64: txl.uint64 = txl.reinterpret(random_seed, ty="uint64")
            seed_lo: txl.uint32 = txl.cast(seed_u64, "uint32")
            seed_hi: txl.uint32 = txl.cast(txl.shift_right(seed_u64, txl.uint64(32)), "uint32")
            state_head_i32: txl.int32 = txl.cast(
                state_batch * state_stride_batch + txl.cast(head * DIM * DSTATE, "int64"), "int32"
            )

            pass_idx = txl.local_scalar("int32", init=0)
            with txl.while_(pass_idx < NUM_PASSES):
                row_offset: txl.int32 = compute_warp * (DIM // 4) + pass_idx * 4
                r_state = txl.alloc_local((4, STATE_VALUES_PER_THREAD), "float32")
                with txl.unroll(4) as wr:
                    dd: txl.int32 = row_offset + wr
                    if IS_PAD:
                        with txl.unroll(STATE_VALUES_PER_THREAD) as ii:
                            txl.ptx.mov.b32(r_state[wr, ii], txl.float32(0.0))
                    elif STATE_DTYPE == "float32":
                        state_words = txl.alloc_local((4,), "uint32")
                        txl.ptx.ld.shared.v4.b32(
                            state_words[0],
                            state_words[1],
                            state_words[2],
                            state_words[3],
                            s_state_u32.ptr_to(
                                [
                                    (
                                        group * DIM * DSTATE
                                        + dd * DSTATE
                                        + lane * STATE_VALUES_PER_THREAD
                                    )
                                ]
                            ),
                        )
                        with txl.unroll(4) as ii:
                            txl.ptx.mov.b32(
                                r_state[wr, ii], txl.reinterpret(state_words[ii], ty="float32")
                            )
                    else:
                        state_bits = txl.alloc_local((4,), "uint16")
                        state_index: txl.int32 = (
                            group * DIM * DSTATE + dd * DSTATE + lane * STATE_VALUES_PER_THREAD
                        )
                        if DSTATE == 64:
                            txl.ptx.ld.shared.v2.b16(
                                state_bits[0], state_bits[1], s_state_u16.ptr_to([state_index])
                            )
                        elif DSTATE == 96:
                            with txl.unroll(3) as ii:
                                sload_0 = txl.local_scalar("uint16")
                                txl.ptx.ld.shared.b16(
                                    sload_0, s_state_u16.ptr_to([state_index + ii])
                                )
                                txl.ptx.mov.b16(state_bits[ii], sload_0)
                        else:
                            txl.ptx.ld.shared.v4.b16(
                                state_bits[0],
                                state_bits[1],
                                state_bits[2],
                                state_bits[3],
                                s_state_u16.ptr_to([state_index]),
                            )
                        with txl.unroll(STATE_VALUES_PER_THREAD) as ii:
                            if STATE_DTYPE == "bfloat16":
                                bf16_f32_0 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_0, txl.cast(state_bits[ii], "uint16"))
                                txl.ptx.mov.b32(r_state[wr, ii], bf16_f32_0)
                            else:
                                f16_f32_0 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.f16(f16_f32_0, txl.cast(state_bits[ii], "uint16"))
                                txl.ptx.mov.b32(r_state[wr, ii], f16_f32_0)

                row_random = txl.alloc_local((4, 4), "uint32")
                if PHILOX_ROUNDS > 0 and not IS_PAD:
                    with txl.unroll(4) as wr:
                        dd: txl.int32 = row_offset + wr
                        add_s32_0 = txl.local_scalar("int32")
                        txl.ptx["add.s32"](
                            add_s32_0, state_head_i32, dd * DSTATE + lane * STATE_VALUES_PER_THREAD
                        )
                        random_counter: txl.int32 = add_s32_0
                        random_words = txl.alloc_local((4,), "uint32")
                        _philox4x32(
                            random_words,
                            seed_lo,
                            seed_hi,
                            random_counter,
                            PHILOX_ROUNDS=PHILOX_ROUNDS,
                        )
                        with txl.unroll(4) as ri:
                            # Port: cvt.rs.f16x2 takes rbits with zero reserved bits (records/flashinfer_mamba_ssu_mtp_vertical/plan.md).
                            txl.ptx.mov.b32(row_random[wr, ri], txl.bitwise_and(random_words[ri], txl.uint32(0x1FFF1FFF)))

                step = txl.local_scalar("int32", init=0)
                with txl.while_(step < NTOKENS):
                    sload_1 = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.b32(sload_1, s_dt.ptr_to([group * NTOKENS + step]))
                    shared_dt: txl.float32 = txl.reinterpret(sload_1, ty="float32")
                    mul_1 = txl.local_scalar("float32")
                    txl.ptx["mul.ftz.f32"](mul_1, a_value, shared_dt)
                    mul_2 = txl.local_scalar("float32")
                    txl.ptx["mul.ftz.f32"](mul_2, mul_1, txl.float32(_LOG2_E))
                    exp2_1 = txl.local_scalar("float32")
                    txl.ptx["ex2.approx.ftz.f32"](exp2_1, mul_2)
                    da_value: txl.float32 = exp2_1
                    b_values = txl.alloc_local((STATE_VALUES_PER_THREAD,), "float32")
                    c_values = txl.alloc_local((STATE_VALUES_PER_THREAD,), "float32")
                    b_bits = txl.alloc_local((4,), "uint16")
                    c_bits = txl.alloc_local((4,), "uint16")
                    bc_col: txl.int32 = lane * STATE_VALUES_PER_THREAD
                    b_index: txl.int32 = group * NTOKENS * DSTATE + step * DSTATE + bc_col
                    c_index: txl.int32 = group * NTOKENS * DSTATE + step * DSTATE + bc_col
                    if DSTATE == 64:
                        txl.ptx.ld.shared.v2.b16(b_bits[0], b_bits[1], s_b.ptr_to([b_index]))
                        txl.ptx.ld.shared.v2.b16(c_bits[0], c_bits[1], s_c.ptr_to([c_index]))
                    elif DSTATE == 96:
                        with txl.unroll(3) as ii:
                            txl.ptx.ld.shared.b16(b_bits[ii], s_b.ptr_to([b_index + ii]))
                            txl.ptx.ld.shared.b16(c_bits[ii], s_c.ptr_to([c_index + ii]))
                    else:
                        txl.ptx.ld.shared.v4.b16(
                            b_bits[0], b_bits[1], b_bits[2], b_bits[3], s_b.ptr_to([b_index])
                        )
                        txl.ptx.ld.shared.v4.b16(
                            c_bits[0], c_bits[1], c_bits[2], c_bits[3], s_c.ptr_to([c_index])
                        )
                    with txl.unroll(STATE_VALUES_PER_THREAD) as ii:
                        txl.ptx.cvt.f32.bf16(b_values[ii], txl.cast(b_bits[ii], "uint16"))
                        txl.ptx.cvt.f32.bf16(c_values[ii], txl.cast(c_bits[ii], "uint16"))

                    with txl.unroll(4) as wr:
                        dd: txl.int32 = row_offset + wr
                        sload_2 = txl.local_scalar("uint16")
                        txl.ptx.ld.shared.b16(
                            sload_2, s_x.ptr_to([group * NTOKENS * DIM + step * DIM + dd])
                        )
                        bf16_f32_1 = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf16_f32_1, txl.cast(sload_2, "uint16"))
                        x_value: txl.float32 = bf16_f32_1
                        mul_3 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_3, d_value, x_value)
                        d_times_x: txl.float32 = mul_3
                        out_value = txl.local_scalar("float32", init=0.0)
                        with txl.unroll(STATE_VALUES_PER_THREAD) as ii:
                            mul_4 = txl.local_scalar("float32")
                            txl.ptx["mul.ftz.f32"](mul_4, b_values[ii], shared_dt)
                            db_value: txl.float32 = mul_4
                            mul_5 = txl.local_scalar("float32")
                            txl.ptx["mul.ftz.f32"](mul_5, db_value, x_value)
                            db_x: txl.float32 = mul_5
                            fma_0 = txl.local_scalar("float32")
                            txl.ptx["fma.rn.ftz.f32"](fma_0, r_state[wr, ii], da_value, db_x)
                            new_state: txl.float32 = fma_0
                            txl.ptx.mov.b32(r_state[wr, ii], new_state)
                            with txl.if_(ii == 0):
                                with txl.then_():
                                    mul_6 = txl.local_scalar("float32")
                                    txl.ptx["mul.ftz.f32"](mul_6, new_state, c_values[ii])
                                    state_c: txl.float32 = mul_6
                                    txl.ptx["fma.rn.ftz.f32"](
                                        out_value, d_times_x, lane_indicator, state_c
                                    )
                                with txl.else_():
                                    txl.ptx["fma.rn.ftz.f32"](
                                        out_value, new_state, c_values[ii], out_value
                                    )
                        with txl.unroll(5) as delta_i:
                            delta: txl.int32 = txl.shift_right(txl.int32(16), delta_i)
                            txl.ptx["add.ftz.f32"](
                                out_value, out_value, _shfl_down_f32(out_value, delta)
                            )
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.st.shared.b32(
                                s_out.ptr_to([group * NTOKENS * DIM + step * DIM + dd]),
                                txl.reinterpret(out_value, ty="uint32"),
                            )

                    if not IS_PAD:
                        write_final: txl.int32 = txl.if_then_else(
                            step == NTOKENS - 1, txl.if_then_else(update_state != 0, 1, 0), 0
                        )
                        if HAS_INTERMEDIATE_STATES:
                            with txl.if_(write_final != 0):
                                with txl.then_():
                                    with txl.unroll(4) as wr:
                                        dd: txl.int32 = row_offset + wr
                                        intermediate_base: txl.int64 = (
                                            icache_idx * intermediate_state_stride_batch
                                            + txl.cast(step * NHEADS * DIM * DSTATE, "int64")
                                            + head * DIM * DSTATE
                                            + dd * DSTATE
                                            + lane * STATE_VALUES_PER_THREAD
                                        )
                                        final_base: txl.int64 = (
                                            state_batch * state_stride_batch
                                            + head * DIM * DSTATE
                                            + dd * DSTATE
                                            + lane * STATE_VALUES_PER_THREAD
                                        )
                                        random_words = txl.alloc_local((4,), "uint32")
                                        with txl.unroll(4) as ri:
                                            txl.ptx.mov.b32(random_words[ri], row_random[wr, ri])
                                        _store_state_row(
                                            r_state,
                                            wr,
                                            random_words,
                                            state,
                                            intermediate_states,
                                            intermediate_base,
                                            final_base,
                                            txl.int32(1),
                                            DSTATE=DSTATE,
                                            STATE_DTYPE=STATE_DTYPE,
                                            STATE_VALUES_PER_THREAD=STATE_VALUES_PER_THREAD,
                                            HAS_INTERMEDIATE_STATES=True,
                                            PHILOX_ROUNDS=PHILOX_ROUNDS,
                                            backend_config=backend_config,
                                        )
                                with txl.else_():
                                    with txl.unroll(4) as wr:
                                        dd: txl.int32 = row_offset + wr
                                        intermediate_base: txl.int64 = (
                                            icache_idx * intermediate_state_stride_batch
                                            + txl.cast(step * NHEADS * DIM * DSTATE, "int64")
                                            + head * DIM * DSTATE
                                            + dd * DSTATE
                                            + lane * STATE_VALUES_PER_THREAD
                                        )
                                        random_words = txl.alloc_local((4,), "uint32")
                                        with txl.unroll(4) as ri:
                                            txl.ptx.mov.b32(random_words[ri], row_random[wr, ri])
                                        _store_state_row(
                                            r_state,
                                            wr,
                                            random_words,
                                            state,
                                            intermediate_states,
                                            intermediate_base,
                                            txl.int64(0),
                                            txl.int32(0),
                                            DSTATE=DSTATE,
                                            STATE_DTYPE=STATE_DTYPE,
                                            STATE_VALUES_PER_THREAD=STATE_VALUES_PER_THREAD,
                                            HAS_INTERMEDIATE_STATES=True,
                                            PHILOX_ROUNDS=PHILOX_ROUNDS,
                                            backend_config=backend_config,
                                        )
                        else:
                            with txl.if_(write_final != 0), txl.then_():
                                with txl.unroll(4) as wr:
                                    dd: txl.int32 = row_offset + wr
                                    final_base: txl.int64 = (
                                        state_batch * state_stride_batch
                                        + head * DIM * DSTATE
                                        + dd * DSTATE
                                        + lane * STATE_VALUES_PER_THREAD
                                    )
                                    random_words = txl.alloc_local((4,), "uint32")
                                    with txl.unroll(4) as ri:
                                        txl.ptx.mov.b32(random_words[ri], row_random[wr, ri])
                                    _store_state_row(
                                        r_state,
                                        wr,
                                        random_words,
                                        state,
                                        intermediate_states,
                                        txl.int64(0),
                                        final_base,
                                        txl.int32(1),
                                        DSTATE=DSTATE,
                                        STATE_DTYPE=STATE_DTYPE,
                                        STATE_VALUES_PER_THREAD=STATE_VALUES_PER_THREAD,
                                        HAS_INTERMEDIATE_STATES=False,
                                        PHILOX_ROUNDS=PHILOX_ROUNDS,
                                        backend_config=backend_config,
                                    )
                    txl.assign(step, step + 1)
                txl.assign(pass_idx, pass_idx + 1)

            mk.give(out_link, group, at=(group,), owns=W(block(s_out, group, NTOKENS * DIM)))
            wait(done_link, group)

        def update_owns(group, head, IS_PAD):
            """A group's thread: the head's parameters and dt values (lane 0 of each warp loads some tokens'), the
            seed and cache slot, the group's s_dt (written by the lanes 0) and s_out (lane 0 of each warp stores its
            rows)."""
            b64 = txl.cast(batch_i, "int64")
            owns = (R(matrix_a[head : head + 1]), W(block(s_dt, group, NTOKENS)), W(block(s_out, group, NTOKENS * DIM)))
            owns += tuple(R(dt[b64 * dt_stride_batch + t * dt_stride_mtp + head :
                               b64 * dt_stride_batch + t * dt_stride_mtp + head + 1]) for t in range(NTOKENS))
            if HAS_D:
                owns += (R(d_weight[head : head + 1]),)
            if HAS_DT_BIAS:
                owns += (R(dt_bias[head : head + 1]),)
            if PHILOX_ROUNDS > 0 and not IS_PAD:
                owns += (R(rand_seed[0:1]),)
            if HAS_INTERMEDIATE_STATES and not IS_PAD:
                owns += (R(intermediate_indices[batch_i : batch_i + 1]),)
            return owns

        def intermediate_owns(icache_idx, head):
            """The head's intermediate states of every token in the cache slot."""
            return tuple(W(intermediate_states[icache_idx * intermediate_state_stride_batch
                                               + (t * NHEADS + head) * DIM * DSTATE :
                                               icache_idx * intermediate_state_stride_batch
                                               + (t * NHEADS + head + 1) * DIM * DSTATE])
                         for t in range(NTOKENS))

        def load_owns(group, head, kv_group, IS_PAD):
            """The load warp's lane 0: the shared stage, x, B and C of its group, the TMA boxes it loads, and the
            state tile (unless padding)."""
            owns = (
                W(block(s_b, group, NTOKENS * DSTATE)), W(block(s_c, group, NTOKENS * DSTATE)),
                W(block(s_state, group, STATE_STAGE_VALUES)), W(block(s_x, group, NTOKENS * DIM)),
                R((tensor_b, (0, DSTATE), (kv_group, kv_group + 1), (0, NTOKENS), (batch_i, batch_i + 1))),
                R((tensor_c, (0, DSTATE), (kv_group, kv_group + 1), (0, NTOKENS), (batch_i, batch_i + 1))),
                R((tensor_x, (0, DIM), (head, head + 1), (0, NTOKENS), (batch_i, batch_i + 1))),
            )
            if not IS_PAD:
                owns += state_tile(head)
            return owns

        def epilogue_owns():
            """The epilogue warp: z and the outputs of the CTA's heads, every token."""
            b64 = txl.cast(batch_i, "int64")
            owns = ()
            for g in range(3):
                n = txl.if_then_else(head_base + g < NHEADS, DIM, 0)
                for t in range(NTOKENS):
                    out = b64 * out_stride_batch + t * out_stride_mtp + (head_base + g) * DIM
                    owns += (W(output[out : out + n]),)
                    if HAS_Z:
                        zb = b64 * z_stride_batch + t * z_stride_mtp + (head_base + g) * DIM
                        owns += (R(z[zb : zb + n]),)
            return owns

        def run_update(is_pad):
            group = txl.warp_id_in_role() // 4
            head = head_base + group
            with txl.if_(head < NHEADS), txl.then_():
                update_head(group, head, is_pad)

        def load_head(group, head, IS_PAD: txl.constexpr):
            lane: txl.int32 = txl.tid_in_role() & 31
            kv_group: txl.int32 = head // HEADS_PER_GROUP
            with txl.if_(lane == 0), txl.then_():
                mk.take(launcher, item, owns=load_owns(group, head, kv_group, IS_PAD))
                _tma_g2s_4d(
                    s_b.ptr_to([group * NTOKENS * DSTATE]),
                    tensor_b,
                    0,
                    kv_group,
                    0,
                    batch_i,
                    bar_bc_buf.ptr_to([group]),
                )
                _tma_g2s_4d(
                    s_c.ptr_to([group * NTOKENS * DSTATE]),
                    tensor_c,
                    0,
                    kv_group,
                    0,
                    batch_i,
                    bar_bc_buf.ptr_to([group]),
                )
                mk.arm(bc_link, group, at=(group,), tx=2 * NTOKENS * DSTATE * 2)
                mk.give(bc_link, group, at=(group,), completion="target", arrival_count=32,
                        owns=(W(block(s_b, group, NTOKENS * DSTATE)), W(block(s_c, group, NTOKENS * DSTATE))))

            wait(empty_link, group)
            with txl.if_(lane == 0), txl.then_():
                if not IS_PAD:
                    _tma_g2s_4d(
                        s_state.ptr_to([group * STATE_STAGE_VALUES]),
                        tensor_state,
                        0,
                        0,
                        head,
                        state_batch,
                        bar_full_buf.ptr_to([group]),
                    )
                _tma_g2s_4d(
                    s_x.ptr_to([group * NTOKENS * DIM]),
                    tensor_x,
                    0,
                    head,
                    0,
                    batch_i,
                    bar_full_buf.ptr_to([group]),
                )
                loaded = (W(block(s_state, group, STATE_STAGE_VALUES)), W(block(s_x, group, NTOKENS * DIM)))
                if IS_PAD:
                    mk.give(full_link, group, at=(group,), completion="target", tx=NTOKENS * DIM * 2,
                            owns=loaded)
                else:
                    mk.give(full_link, group, at=(group,), completion="target",
                            tx=DIM * DSTATE * STATE_BYTES + NTOKENS * DIM * 2, owns=(*loaded, *state_tile(head)))

        def run_load(is_pad):
            group = txl.warp_id_in_role()
            head = head_base + group
            with txl.if_(head < NHEADS), txl.then_():
                load_head(group, head, is_pad)

        def run_epilogue():
            lane: txl.int32 = txl.tid_in_role()
            with txl.serial(3) as group:
                head: txl.int32 = head_base + group
                with txl.if_(head < NHEADS), txl.then_():
                    wait(out_link, group, owns=R(block(s_out, group, NTOKENS * DIM)))
                    with txl.unroll(NTOKENS) as step:
                        out_base: txl.int64 = (
                            txl.cast(batch_i, "int64") * out_stride_batch
                            + txl.cast(step, "int64") * out_stride_mtp
                            + head * DIM
                        )
                        z_base: txl.int64 = (
                            txl.cast(batch_i, "int64") * z_stride_batch
                            + txl.cast(step, "int64") * z_stride_mtp
                            + head * DIM
                        )
                        out_words = txl.alloc_local((4,), "uint32")
                        z_bits = txl.alloc_local((4,), "uint16")
                        output_bits = txl.alloc_local((4,), "uint16")
                        if DIM == 64:
                            d: txl.int32 = lane * 2
                            txl.ptx.ld.shared.v2.b32(
                                out_words[0],
                                out_words[1],
                                s_out.ptr_to([group * NTOKENS * DIM + step * DIM + d]),
                            )
                            if HAS_Z:
                                txl.ptx.ld.global_.v2.b16(
                                    z_bits[0], z_bits[1], z.ptr_to([(z_base + d)])
                                )
                            with txl.unroll(2) as k:
                                out_value = txl.local_scalar(
                                    "float32", init=txl.reinterpret(out_words[k], ty="float32")
                                )
                                if HAS_Z:
                                    bf16_f32_2 = txl.local_scalar("float32")
                                    txl.ptx.cvt.f32.bf16(bf16_f32_2, txl.cast(z_bits[k], "uint16"))
                                    z_value: txl.float32 = bf16_f32_2
                                    sub_0 = txl.local_scalar("float32")
                                    txl.ptx["sub.ftz.f32"](sub_0, txl.float32(0.0), z_value)
                                    mul_7 = txl.local_scalar("float32")
                                    txl.ptx["mul.ftz.f32"](mul_7, sub_0, txl.float32(_LOG2_E))
                                    exp2_2 = txl.local_scalar("float32")
                                    txl.ptx["ex2.approx.ftz.f32"](exp2_2, mul_7)
                                    exp_neg_z: txl.float32 = exp2_2
                                    add_1 = txl.local_scalar("float32")
                                    txl.ptx["add.ftz.f32"](add_1, txl.float32(1.0), exp_neg_z)
                                    div_0 = txl.local_scalar("float32")
                                    txl.ptx["div.approx.ftz.f32"](div_0, txl.float32(1.0), add_1)
                                    sigmoid_z: txl.float32 = div_0
                                    mul_8 = txl.local_scalar("float32")
                                    txl.ptx["mul.ftz.f32"](mul_8, z_value, sigmoid_z)
                                    txl.ptx["mul.ftz.f32"](out_value, out_value, mul_8)
                                txl.ptx.cvt.rn.bf16.f32(output_bits[k], out_value)
                            txl.ptx.st.global_.v2.b16(
                                output.ptr_to([out_base + d]), output_bits[0], output_bits[1]
                            )
                        else:
                            d: txl.int32 = lane * 4
                            txl.ptx.ld.shared.v4.b32(
                                out_words[0],
                                out_words[1],
                                out_words[2],
                                out_words[3],
                                s_out.ptr_to([(group * NTOKENS * DIM + step * DIM + d)]),
                            )
                            if HAS_Z:
                                txl.ptx.ld.global_.v4.b16(
                                    z_bits[0],
                                    z_bits[1],
                                    z_bits[2],
                                    z_bits[3],
                                    z.ptr_to([(z_base + d)]),
                                )
                            with txl.unroll(4) as k:
                                out_value = txl.local_scalar(
                                    "float32", init=txl.reinterpret(out_words[k], ty="float32")
                                )
                                if HAS_Z:
                                    bf16_f32_3 = txl.local_scalar("float32")
                                    txl.ptx.cvt.f32.bf16(bf16_f32_3, txl.cast(z_bits[k], "uint16"))
                                    z_value: txl.float32 = bf16_f32_3
                                    sub_1 = txl.local_scalar("float32")
                                    txl.ptx["sub.ftz.f32"](sub_1, txl.float32(0.0), z_value)
                                    mul_9 = txl.local_scalar("float32")
                                    txl.ptx["mul.ftz.f32"](mul_9, sub_1, txl.float32(_LOG2_E))
                                    exp2_3 = txl.local_scalar("float32")
                                    txl.ptx["ex2.approx.ftz.f32"](exp2_3, mul_9)
                                    exp_neg_z: txl.float32 = exp2_3
                                    add_2 = txl.local_scalar("float32")
                                    txl.ptx["add.ftz.f32"](add_2, txl.float32(1.0), exp_neg_z)
                                    div_1 = txl.local_scalar("float32")
                                    txl.ptx["div.approx.ftz.f32"](div_1, txl.float32(1.0), add_2)
                                    sigmoid_z: txl.float32 = div_1
                                    mul_10 = txl.local_scalar("float32")
                                    txl.ptx["mul.ftz.f32"](mul_10, z_value, sigmoid_z)
                                    txl.ptx["mul.ftz.f32"](out_value, out_value, mul_10)
                                txl.ptx.cvt.rn.bf16.f32(output_bits[k], out_value)
                            txl.ptx.st.global_.v4.b16(
                                output.ptr_to([out_base + d]),
                                output_bits[0],
                                output_bits[1],
                                output_bits[2],
                                output_bits[3],
                            )
                    mk.give(done_link, group, at=(group,), owns=())

        with update, mk.task("update", item):
            with txl.if_(state_batch == txl.cast(pad_slot_id, "int64")):
                with txl.then_():
                    run_update(True)
                with txl.else_():
                    run_update(False)
        with load, mk.task("load", item):
            with txl.if_(state_batch == txl.cast(pad_slot_id, "int64")):
                with txl.then_():
                    run_load(True)
                with txl.else_():
                    run_load(False)
        with epilogue, mk.task("epilogue", item):
            mk.take(launcher, item, owns=epilogue_owns())
            run_epilogue()

    return selective_state_update_mtp_vertical.func
