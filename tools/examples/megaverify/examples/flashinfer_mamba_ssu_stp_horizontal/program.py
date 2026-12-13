# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer selective-state-update STP horizontal kernel decomposed into Tasks; see records/flashinfer_mamba_ssu_stp_horizontal/plan.md."""

import contextlib
from typing import Any

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.mamba.selective_state_update_stp_horizontal import (
    _LN_2,
    _LOG2_E,
    _copy_bf16x8_g2s,
    _f32_to_state_bits,
    _lane_mask,
    _load_two_byte_vector,
    _load_weight,
    _philox4x32_horizontal,
    _simple,
    _specialization,
    _state_bits_to_f32,
    _store_two_byte_vector,
    _tma_g2s_horizontal,
    _tma_s2g_horizontal,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    """Build the K entry for one horizontal specialization."""
    spec = _specialization(kwargs)
    DIM = spec["DIM"]
    DSTATE = spec["DSTATE"]
    HEADS_GROUP_RATIO = spec["HEADS_GROUP_RATIO"]
    STATE_DTYPE = spec["STATE_DTYPE"]
    WEIGHT_DTYPE = spec["WEIGHT_DTYPE"]
    INDEX_DTYPE = spec["INDEX_DTYPE"]
    HAS_STATE_INDICES = spec["HAS_STATE_INDICES"]
    HAS_DST_INDICES = spec["HAS_DST_INDICES"]
    HAS_Z = spec["HAS_Z"]
    HAS_D = spec["HAS_D"]
    HAS_DT_BIAS = spec["HAS_DT_BIAS"]
    PHILOX_ROUNDS = spec["PHILOX_ROUNDS"]
    STATE_BYTES = spec["STATE_BYTES"]
    STATE_VALUES_PER_BANK = spec["STATE_VALUES_PER_BANK"]
    STAGE_COLS = spec["STAGE_COLS"]
    NUM_STAGES = spec["NUM_STAGES"]
    ITEMS_PER_THREAD = spec["ITEMS_PER_THREAD"]
    STATE_STAGE_VALUES = spec["STATE_STAGE_VALUES"]
    STATE_STAGE_BYTES = spec["STATE_STAGE_BYTES"]

    @txl.kernel()
    def selective_state_update_stp_horizontal(
        tensor_state: txl.Ptr(txl.TensorMap),
        state: txl.Tensor((txl.int64(),), spec["STATE_DTYPE"]),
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
        x_stride_batch: "int64",
        dt_stride_batch: "int64",
        b_stride_batch: "int64",
        c_stride_batch: "int64",
        z_stride_batch: "int64",
        out_stride_batch: "int64",
        state_indices_stride_batch: "int64",
        dst_indices_stride_batch: "int64",
        dt_softplus: "int32",
        update_state: "int32",
        pad_slot_id: "int32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(spec["BATCH"], spec["NHEADS"]), block=spec["NUM_WARPS"] * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=spec["MIN_BLOCKS_PER_SM"]),
            backend_config=backend_config,
        )

        batch_i, head = txl.cta_id()
        smem = txl.smem_pool()
        s_state = smem.alloc(
            (spec["NUM_STAGES"] * spec["STATE_STAGE_VALUES"],), spec["STATE_DTYPE"], align=128
        )
        s_b = smem.alloc((spec["DSTATE"],), "bfloat16", align=16)
        s_c = smem.alloc((spec["DSTATE"],), "bfloat16", align=16)
        empty = txl.MBarrier(smem, spec["NUM_STAGES"])
        full = txl.MBarrier(smem, spec["NUM_STAGES"])
        consumers_ready = txl.MBarrier(smem, 1)
        # Port (records/flashinfer_mamba_ssu_stp_horizontal/plan.md): each ring barrier counts only its givers (the source also counted its own waiter's arrival).
        empty.init(spec["CONSUMER_WARPS"] * 32)
        full.init(1)
        consumers_ready.init(spec["CONSUMER_WARPS"] * 32)
        txl.cuda.cta_sync()
        launcher = mk.link()
        # The source's _mbarrier_arrive_wait rendezvous: every participant arrives, then spins on the phase (no suspend hint, as the source).
        empty_link = mk.link(mk.contracts.Mbarrier, empty, wait_hint="none")
        full_link = mk.link(mk.contracts.Mbarrier, full, wait_hint="none")
        ready_link = mk.link(mk.contracts.Mbarrier, consumers_ready, wait_hint="none")
        item = batch_i * spec["NHEADS"] + head

        def stage_view(stage):
            return W(s_state[stage * spec["STATE_STAGE_VALUES"] : (stage + 1) * spec["STATE_STAGE_VALUES"]])

        # The source and destination slots, read by both roles before their pipelines (set in run_role_body).
        slots = {}

        def source_block(k):
            """Column block ``k`` of the source tile, which the TMA loaded into a stage: it travels with the stage
            (full, then empty back) so that the producer's TMA store of those columns follows the load's completion.
            W when the state is updated in place, R otherwise, none for a padding slot."""
            src, dst = slots["src"], slots["dst"]
            reads = src != txl.cast(pad_slot_id, "int64")
            in_place = txl.And(reads, txl.And(update_state != 0, dst == src))
            lo = txl.if_then_else(reads, src, txl.int64(0))
            cols = (k * spec["STAGE_COLS"], (k + 1) * spec["STAGE_COLS"])

            def block(present):
                hi = lo + txl.if_then_else(present, txl.int64(1), txl.int64(0))
                return (tensor_state, cols, (0, DIM), (head, head + 1), (lo, hi))

            return W(block(in_place)), R(block(txl.And(reads, txl.Not(in_place))))

        def producer_take_stage(j, stage, returned):
            """Producer step ``j``: rendezvous on empty for the ring slot the consumers returned (with the source
            block it held, from step ``j - NUM_STAGES``)."""
            phase = (j // spec["NUM_STAGES"]) % 2
            owns = (stage_view(stage),)
            if returned:
                owns += source_block(j - spec["NUM_STAGES"])
            mk.take(empty_link, j, at=(stage, phase), owns=owns)

        roles = txl.specialize()
        consumer = roles.role("consumer", warps=list(range(spec["CONSUMER_WARPS"])))
        producer = roles.role("producer", warps=[spec["CONSUMER_WARPS"]])

        empty_barriers_buf = empty.buf
        full_barriers_buf = full.buf
        consumers_ready_buf = consumers_ready.buf

        def producer_pipeline(
            state_batch, dst_state_batch, READ_STATE: txl.constexpr, WRITE_STATE: txl.constexpr
        ):
            with txl.unroll(NUM_STAGES) as fill_iter:
                fill_stage: txl.int32 = fill_iter
                fill_column: txl.int32 = fill_iter * STAGE_COLS
                producer_take_stage(fill_iter, fill_stage, returned=False)
                if READ_STATE:
                    _tma_g2s_horizontal(
                        s_state.ptr_to([fill_stage * STATE_STAGE_VALUES]),
                        tensor_state,
                        fill_column,
                        head,
                        state_batch,
                        full_barriers_buf.ptr_to([fill_stage]),
                    )
                    mk.give(full_link, fill_iter, at=(fill_stage,), completion="target",
                            tx=STATE_STAGE_BYTES, owns=(stage_view(fill_stage), *source_block(fill_iter)))
                else:
                    mk.give(full_link, fill_iter, at=(fill_stage,), owns=stage_view(fill_stage))

            with txl.unroll(DSTATE // STAGE_COLS - NUM_STAGES) as steady_iter:
                steady_stage: txl.int32 = (NUM_STAGES + steady_iter) % NUM_STAGES
                read_column: txl.int32 = (NUM_STAGES + steady_iter) * STAGE_COLS
                write_column: txl.int32 = steady_iter * STAGE_COLS
                producer_take_stage(NUM_STAGES + steady_iter, steady_stage, returned=True)
                if READ_STATE or WRITE_STATE:
                    txl.ptx.fence.proxy.async_.shared__cta()
                    if WRITE_STATE:
                        _tma_s2g_horizontal(
                            s_state.ptr_to([steady_stage * STATE_STAGE_VALUES]),
                            tensor_state,
                            write_column,
                            head,
                            dst_state_batch,
                        )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                    if READ_STATE:
                        _tma_g2s_horizontal(
                            s_state.ptr_to([steady_stage * STATE_STAGE_VALUES]),
                            tensor_state,
                            read_column,
                            head,
                            state_batch,
                            full_barriers_buf.ptr_to([steady_stage]),
                        )
                        mk.give(full_link, NUM_STAGES + steady_iter, at=(steady_stage,), completion="target",
                                tx=STATE_STAGE_BYTES,
                                owns=(stage_view(steady_stage), *source_block(NUM_STAGES + steady_iter)))
                    else:
                        mk.give(full_link, NUM_STAGES + steady_iter, at=(steady_stage,),
                                owns=stage_view(steady_stage))
                else:
                    mk.give(full_link, NUM_STAGES + steady_iter, at=(steady_stage,),
                            owns=stage_view(steady_stage))

            with txl.unroll(NUM_STAGES) as drain_iter:
                drain_stage: txl.int32 = (
                    NUM_STAGES + (DSTATE // STAGE_COLS - NUM_STAGES) + drain_iter
                ) % NUM_STAGES
                write_column: txl.int32 = (
                    DSTATE // STAGE_COLS - NUM_STAGES + drain_iter
                ) * STAGE_COLS
                producer_take_stage(DSTATE // STAGE_COLS + drain_iter, drain_stage, returned=True)
                if WRITE_STATE:
                    txl.ptx.fence.proxy.async_.shared__cta()
                    _tma_s2g_horizontal(
                        s_state.ptr_to([drain_stage * STATE_STAGE_VALUES]),
                        tensor_state,
                        write_column,
                        head,
                        dst_state_batch,
                    )
                    txl.ptx.cp.async_.bulk.commit_group()
                    txl.ptx.cp.async_.bulk.wait_group.read(0)

        def dispatch_producer(state_batch, dst_state_batch):
            read_state: txl.bool = state_batch != txl.cast(pad_slot_id, "int64")
            with txl.if_(read_state):
                with txl.then_():
                    with txl.if_(update_state != 0):
                        with txl.then_():
                            producer_pipeline(
                                state_batch, dst_state_batch, READ_STATE=True, WRITE_STATE=True
                            )
                        with txl.else_():
                            producer_pipeline(
                                state_batch, dst_state_batch, READ_STATE=True, WRITE_STATE=False
                            )
                with txl.else_():
                    producer_pipeline(
                        state_batch, dst_state_batch, READ_STATE=False, WRITE_STATE=False
                    )

        def consumer_pipeline(
            out_accum,
            d,
            member,
            row_group,
            a_value,
            dt_value,
            x_value,
            random_seed,
            state_ptr_offset,
            USE_STATE_CACHE: txl.constexpr,
        ):
            mul_0 = txl.local_scalar("float32")
            txl.ptx["mul.ftz.f32"](mul_0, a_value, dt_value)
            a_dt: txl.float32 = mul_0
            mul_1 = txl.local_scalar("float32")
            txl.ptx["mul.ftz.f32"](mul_1, a_dt, txl.float32(_LOG2_E))
            a_dt_exp_arg: txl.float32 = mul_1
            exp2_0 = txl.local_scalar("float32")
            txl.ptx["ex2.approx.ftz.f32"](exp2_0, a_dt_exp_arg)
            d_a: txl.float32 = exp2_0
            padded_state_d_a = txl.local_scalar("float32", init=0.0)
            if not USE_STATE_CACHE:
                txl.ptx["mul.ftz.f32"](padded_state_d_a, d_a, txl.float32(0.0))

            out_value = txl.local_scalar("float32", init=0.0)
            random_words = txl.alloc_local((4,), "uint32")
            i_begin = txl.local_scalar("int32", init=0)
            state_pipe = txl.PipelineState(NUM_STAGES, phase=0)
            with txl.while_(i_begin < DSTATE):
                step = i_begin // STAGE_COLS
                mk.take(full_link, step, at=(state_pipe.stage, state_pipe.phase),
                        owns=(stage_view(state_pipe.stage), *source_block(step)))
                with txl.unroll(ITEMS_PER_THREAD // STATE_VALUES_PER_BANK) as item_iter:
                    item: txl.int32 = item_iter * STATE_VALUES_PER_BANK
                    base_column: txl.int32 = item + member * ITEMS_PER_THREAD
                    sequence_index: txl.int32 = row_group * STAGE_COLS + base_column
                    bank_cycle: txl.int32 = (sequence_index // STATE_VALUES_PER_BANK) // 32
                    ii: txl.int32 = (base_column + STATE_VALUES_PER_BANK * bank_cycle) % STAGE_COLS
                    state_column: txl.int32 = i_begin + ii
                    state_index: txl.int32 = (
                        state_pipe.stage * STATE_STAGE_VALUES + d * STAGE_COLS + ii
                    )

                    if STATE_BYTES == 2:
                        r_state = _load_two_byte_vector(
                            s_state, state_index, STATE_VALUES_PER_BANK, "shared"
                        )
                        b_bits = _load_two_byte_vector(
                            s_b, state_column, STATE_VALUES_PER_BANK, "shared"
                        )
                        c_bits = _load_two_byte_vector(
                            s_c, state_column, STATE_VALUES_PER_BANK, "shared"
                        )
                        with txl.if_(txl.And(PHILOX_ROUNDS > 0, item_iter % 2 == 0)), txl.then_():
                            random_offset: txl.int64 = state_ptr_offset + txl.cast(
                                d * DSTATE + state_column, "int64"
                            )
                            _philox4x32_horizontal(
                                random_words,
                                random_seed,
                                random_offset,
                                PHILOX_ROUNDS=PHILOX_ROUNDS,
                            )
                        sr_raw = txl.alloc_local((STATE_VALUES_PER_BANK,), "uint32")
                        with txl.unroll(STATE_VALUES_PER_BANK) as e:
                            state_value = txl.local_scalar("float32", init=0.0)
                            if USE_STATE_CACHE:
                                txl.assign(state_value, _state_bits_to_f32(r_state[e], STATE_DTYPE))
                            bf16_f32_1 = txl.local_scalar("float32")
                            txl.ptx.cvt.f32.bf16(bf16_f32_1, txl.cast(b_bits[e], "uint16"))
                            b_value: txl.float32 = bf16_f32_1
                            bf16_f32_2 = txl.local_scalar("float32")
                            txl.ptx.cvt.f32.bf16(bf16_f32_2, txl.cast(c_bits[e], "uint16"))
                            c_value: txl.float32 = bf16_f32_2
                            mul_2 = txl.local_scalar("float32")
                            txl.ptx["mul.ftz.f32"](mul_2, b_value, dt_value)
                            d_b: txl.float32 = mul_2
                            state_d_a = txl.local_scalar("float32", init=padded_state_d_a)
                            if USE_STATE_CACHE:
                                txl.ptx["mul.ftz.f32"](state_d_a, state_value, d_a)
                            fma_0 = txl.local_scalar("float32")
                            txl.ptx["fma.rn.ftz.f32"](fma_0, x_value, d_b, state_d_a)
                            new_state: txl.float32 = fma_0
                            if PHILOX_ROUNDS > 0:
                                random13: txl.uint32 = txl.bitwise_and(
                                    random_words[(item + e) % 4], txl.uint32(0x1FFF)
                                )
                                txl.ptx.cvt.rs.f16x2.f32(
                                    sr_raw[e], txl.float32(0.0), new_state, random13
                                )
                            else:
                                txl.ptx.mov.b16(
                                    r_state[e], _f32_to_state_bits(new_state, STATE_DTYPE)
                                )
                            txl.ptx["fma.rn.ftz.f32"](out_value, c_value, new_state, out_value)

                        if PHILOX_ROUNDS > 0:
                            prmt_0 = txl.local_scalar("uint32")
                            txl.ptx["prmt.b32"](
                                prmt_0,
                                txl.cast(sr_raw[0], "uint32"),
                                txl.cast(sr_raw[1], "uint32"),
                                txl.uint32(0x5410),
                            )
                            packed_state: txl.uint32 = prmt_0
                            txl.ptx.st.shared.b32(s_state.ptr_to([state_index]), packed_state)
                        else:
                            _store_two_byte_vector(
                                s_state, state_index, r_state, STATE_VALUES_PER_BANK, "shared"
                            )
                    else:
                        sload_0 = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(sload_0, s_state.ptr_to([state_index]))
                        state_word: txl.uint32 = sload_0
                        state_value = txl.local_scalar("float32", init=0.0)
                        if USE_STATE_CACHE:
                            txl.assign(state_value, txl.reinterpret(state_word, ty="float32"))
                        sload_1 = txl.local_scalar("uint16")
                        txl.ptx.ld.shared.b16(sload_1, s_b.ptr_to([state_column]))
                        bf16_f32_3 = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf16_f32_3, txl.cast(sload_1, "uint16"))
                        b_value: txl.float32 = bf16_f32_3
                        sload_2 = txl.local_scalar("uint16")
                        txl.ptx.ld.shared.b16(sload_2, s_c.ptr_to([state_column]))
                        bf16_f32_4 = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf16_f32_4, txl.cast(sload_2, "uint16"))
                        c_value: txl.float32 = bf16_f32_4
                        mul_3 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_3, b_value, dt_value)
                        d_b: txl.float32 = mul_3
                        state_d_a = txl.local_scalar("float32", init=padded_state_d_a)
                        if USE_STATE_CACHE:
                            txl.ptx["mul.ftz.f32"](state_d_a, state_value, d_a)
                        fma_1 = txl.local_scalar("float32")
                        txl.ptx["fma.rn.ftz.f32"](fma_1, x_value, d_b, state_d_a)
                        new_state: txl.float32 = fma_1
                        txl.ptx["fma.rn.ftz.f32"](out_value, c_value, new_state, out_value)
                        txl.ptx.st.shared.b32(
                            s_state.ptr_to([state_index]), txl.reinterpret(new_state, ty="uint32")
                        )

                mk.give(empty_link, step + NUM_STAGES, at=(state_pipe.stage,),
                        owns=(stage_view(state_pipe.stage), *source_block(step)))
                txl.assign(i_begin, i_begin + STAGE_COLS)
                state_pipe.advance()

            txl.assign(out_accum[0], out_value)

        def route_owns():
            """The slot indices and the seed, which every thread of both roles reads."""
            owns = ()
            if HAS_STATE_INDICES:
                owns += (R(state_indices[batch_i * state_indices_stride_batch : batch_i * state_indices_stride_batch + 1]),)
            if HAS_DST_INDICES:
                owns += (R(dst_indices[batch_i * dst_indices_stride_batch : batch_i * dst_indices_stride_batch + 1]),)
            if PHILOX_ROUNDS > 0:
                owns += (R(rand_seed[0:1]),)
            return owns

        def state_rows(batch, present):
            """The head's whole state tile of slot ``batch`` (the TMA box walks its columns)."""
            lo = txl.if_then_else(present, batch, txl.int64(0))
            return (tensor_state, (0, DSTATE), (0, DIM), (head, head + 1),
                    (lo, lo + txl.if_then_else(present, txl.int64(1), txl.int64(0))))

        def producer_owns(state_batch, dst_batch):
            """R the source slot's tile (the TMA loads), W the destination's (the TMA stores); W alone when they
            coincide; none for a padding slot."""
            reads = state_batch != txl.cast(pad_slot_id, "int64")
            writes = txl.And(reads, update_state != 0)
            only_read = txl.And(reads, txl.Not(txl.And(writes, dst_batch == state_batch)))
            return (R(state_rows(state_batch, only_read)), W(state_rows(dst_batch, writes)))

        def consumer_owns(warp, lane):
            """The ring (each stage is first returned to empty), the head's parameters, the row's x and z, and its
            output (stored by the row's member-0 lane)."""
            d = warp * 16 + lane % 16
            row = txl.cast(batch_i, "int64") * x_stride_batch + head * DIM + d
            owns = (
                W(s_state[:]),
                R(matrix_a[head : head + 1]),
                R(dt[txl.cast(batch_i, "int64") * dt_stride_batch + head : txl.cast(batch_i, "int64") * dt_stride_batch + head + 1]),
                R(x[row : row + 1]),
                W(output[txl.cast(batch_i, "int64") * out_stride_batch + head * DIM + d :
                         txl.cast(batch_i, "int64") * out_stride_batch + head * DIM + d
                         + txl.if_then_else(lane // 16 == 0, 1, 0)]),
            )
            if HAS_D:
                owns += (R(d_weight[head : head + 1]),)
            if HAS_DT_BIAS:
                owns += (R(dt_bias[head : head + 1]),)
            if HAS_Z:
                z_row = txl.cast(batch_i, "int64") * z_stride_batch + head * DIM + d
                owns += (R(z[z_row : z_row + 1]),)
            return owns

        def staged(warp):
            """B (warp 0) and C (warp 1) in shared memory."""
            return (W(s_b[0 : txl.if_then_else(warp == 0, DSTATE, 0)]),
                    W(s_c[0 : txl.if_then_else(warp == 1, DSTATE, 0)]))

        def stage_owns(warp):
            """B (warp 0) and C (warp 1) and their shared copies."""
            group = head // HEADS_GROUP_RATIO
            b_row = txl.cast(batch_i, "int64") * b_stride_batch + group * DSTATE
            c_row = txl.cast(batch_i, "int64") * c_stride_batch + group * DSTATE
            return (R(matrix_b[b_row : b_row + txl.if_then_else(warp == 0, DSTATE, 0)]),
                    R(matrix_c[c_row : c_row + txl.if_then_else(warp == 1, DSTATE, 0)])) + staged(warp)

        role_task = {}

        def run_role(ROLE: txl.constexpr):
            # One Task per role and CTA. Its last stores (the outputs, the TMA stores) have no barrier after them,
            # so the bytes stay with it until the launch ends.
            role_task["name"] = ROLE
            role_task["task"] = mk.task(ROLE, item)
            role_task["task"].__enter__()
            mk.take(launcher, item, owns=route_owns())
            run_role_body(ROLE)
            role_task["task"].__exit__(None, None, None)

        @contextlib.contextmanager
        def in_task(name):
            """Leave the role's Task for Task `name` of the same item, then continue the role's."""
            role_task["task"].__exit__(None, None, None)
            with mk.task(name, item):
                yield
            role_task["task"] = mk.task(role_task["name"], item)
            role_task["task"].__enter__()

        def run_role_body(ROLE: txl.constexpr):
            # TIRX_TRANSCRIBE_START selective_state_update_stp_horizontal

            flat_tid: txl.int32 = txl.tid_in_role()
            random_seed = txl.local_scalar("int64", init=0)
            if PHILOX_ROUNDS > 0:
                _t1 = txl.local_scalar("int64")
                txl.ptx.ld.global_.b64(_t1, rand_seed.ptr_to([0]))
                txl.assign(random_seed, _t1)

            lane: txl.int32 = _lane_mask(flat_tid)
            warp: txl.int32 = flat_tid >> 5
            group: txl.int32 = head // HEADS_GROUP_RATIO

            state_batch = txl.local_scalar("int64")
            if HAS_STATE_INDICES:
                if INDEX_DTYPE == "int32":
                    _t2 = txl.local_scalar("int64")
                    txl.ptx.ld.global_.s32(
                        _t2, state_indices.ptr_to([(batch_i * state_indices_stride_batch)])
                    )
                    txl.assign(state_batch, _t2)
                else:
                    _t3 = txl.local_scalar("int64")
                    txl.ptx.ld.global_.b64(
                        _t3, state_indices.ptr_to([(batch_i * state_indices_stride_batch)])
                    )
                    txl.assign(state_batch, _t3)
            else:
                txl.assign(state_batch, txl.cast(batch_i, "int64"))

            dst_state_batch_i32 = txl.local_scalar("int32", init=0)
            dst_state_batch_i64 = txl.local_scalar("int64", init=state_batch)
            if HAS_DST_INDICES:
                if INDEX_DTYPE == "int32":
                    _t4 = txl.local_scalar("int32")
                    txl.ptx.ld.global_.b32(
                        _t4, dst_indices.ptr_to([(batch_i * dst_indices_stride_batch)])
                    )
                    txl.assign(dst_state_batch_i32, _t4)
                else:
                    _t5 = txl.local_scalar("int64")
                    txl.ptx.ld.global_.b64(
                        _t5, dst_indices.ptr_to([(batch_i * dst_indices_stride_batch)])
                    )
                    txl.assign(dst_state_batch_i64, _t5)

            state_ptr_offset: txl.int64 = state_batch * state_stride_batch + txl.cast(
                head * DIM * DSTATE, "int64"
            )

            txl.keep_alive(state.data)
            slots["src"] = state_batch
            slots["dst"] = (txl.cast(dst_state_batch_i32, "int64") if HAS_DST_INDICES and INDEX_DTYPE == "int32"
                            else dst_state_batch_i64)

            if ROLE == "producer":
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    mk.take(launcher, item, owns=producer_owns(
                        state_batch,
                        txl.cast(dst_state_batch_i32, "int64") if HAS_DST_INDICES and INDEX_DTYPE == "int32"
                        else dst_state_batch_i64,
                    ))
                    if HAS_DST_INDICES and INDEX_DTYPE == "int32":
                        dispatch_producer(state_batch, dst_state_batch_i32)
                    else:
                        dispatch_producer(state_batch, dst_state_batch_i64)
            else:
                mk.take(launcher, item, owns=consumer_owns(warp, lane))
                with txl.unroll(NUM_STAGES) as arrive_stage:
                    mk.give(empty_link, arrive_stage, at=(arrive_stage,), owns=stage_view(arrive_stage))

                gload_2 = txl.local_scalar("uint32")
                txl.ptx.ld.global_.b32(gload_2, matrix_a.ptr_to([head]))
                a_value: txl.float32 = txl.reinterpret(gload_2, ty="float32")
                d_value = txl.local_scalar("float32", init=0.0)
                if HAS_D:
                    txl.assign(d_value, _load_weight(d_weight, head, WEIGHT_DTYPE))
                dt_value = txl.local_scalar("float32")
                txl.assign(
                    dt_value,
                    _load_weight(
                        dt, txl.cast(batch_i, "int64") * dt_stride_batch + head, WEIGHT_DTYPE
                    ),
                )
                if HAS_DT_BIAS:
                    bias_value: txl.float32 = _load_weight(dt_bias, head, WEIGHT_DTYPE)
                    txl.ptx["add.ftz.f32"](dt_value, dt_value, bias_value)
                with txl.if_(dt_softplus != 0), txl.then_():
                    with txl.if_(dt_value <= txl.float32(20.0)), txl.then_():
                        mul_4 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_4, dt_value, txl.float32(_LOG2_E))
                        dt_exp_arg: txl.float32 = mul_4
                        exp2_1 = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](exp2_1, dt_exp_arg)
                        dt_exp: txl.float32 = exp2_1
                        add_0 = txl.local_scalar("float32")
                        txl.ptx["add.ftz.f32"](add_0, txl.float32(1.0), dt_exp)
                        dt_one_plus: txl.float32 = add_0
                        log2_0 = txl.local_scalar("float32")
                        txl.ptx["lg2.approx.ftz.f32"](log2_0, dt_one_plus)
                        dt_log2: txl.float32 = log2_0
                        txl.ptx["mul.ftz.f32"](dt_value, dt_log2, txl.float32(_LN_2))

                # Warps 0 and 1 stage B and C in a Task of their own: they hand them to every consumer at the
                # consumers' rendezvous (a give and its take belong to different Tiles).
                stage_task = in_task("stage")
                stage_task.__enter__()
                mk.take(launcher, item, owns=stage_owns(warp))
                with txl.if_(warp == 0):
                    with txl.then_():
                        b_column = txl.local_scalar("int32", init=lane * 8)
                        with txl.while_(b_column < DSTATE):
                            _copy_bf16x8_g2s(
                                matrix_b,
                                txl.cast(batch_i, "int64") * b_stride_batch
                                + group * DSTATE
                                + b_column,
                                s_b,
                                b_column,
                            )
                            txl.assign(b_column, b_column + 32 * 8)
                    with txl.else_():
                        with txl.if_(warp == 1), txl.then_():
                            c_column = txl.local_scalar("int32", init=lane * 8)
                            with txl.while_(c_column < DSTATE):
                                _copy_bf16x8_g2s(
                                    matrix_c,
                                    txl.cast(batch_i, "int64") * c_stride_batch
                                    + group * DSTATE
                                    + c_column,
                                    s_c,
                                    c_column,
                                )
                                txl.assign(c_column, c_column + 32 * 8)
                stage_task.__exit__(None, None, None)

                row_group: txl.int32 = lane % 16
                member: txl.int32 = lane // 16
                d: txl.int32 = warp * 16 + row_group
                gload_3 = txl.local_scalar("uint16")
                txl.ptx.ld.global_.b16(
                    gload_3,
                    x.ptr_to([txl.cast(batch_i, "int64") * x_stride_batch + head * DIM + d]),
                )
                bf16_f32_5 = txl.local_scalar("float32")
                txl.ptx.cvt.f32.bf16(bf16_f32_5, txl.cast(gload_3, "uint16"))
                x_value: txl.float32 = bf16_f32_5
                z_value = txl.local_scalar("float32", init=0.0)
                if HAS_Z:
                    gload_4 = txl.local_scalar("uint16")
                    txl.ptx.ld.global_.b16(
                        gload_4,
                        z.ptr_to([txl.cast(batch_i, "int64") * z_stride_batch + head * DIM + d]),
                    )
                    bf16_f32_6 = txl.local_scalar("float32")
                    txl.ptx.cvt.f32.bf16(bf16_f32_6, txl.cast(gload_4, "uint16"))
                    txl.assign(z_value, bf16_f32_6)

                # Warp 0 staged B, warp 1 C; every consumer thread reads both after the rendezvous.
                with in_task("stage"):
                    mk.give(ready_link, 0, at=(0, 0), owns=staged(warp), completion="thread")
                mk.take(ready_link, 0, at=(0, 0), owns=(R(s_b[:]), R(s_c[:])))
                out_accum = txl.alloc_local((1,), "float32")
                txl.assign(out_accum[0], 0.0)
                with txl.if_(state_batch != txl.cast(pad_slot_id, "int64")):
                    with txl.then_():
                        consumer_pipeline(
                            out_accum,
                            d,
                            member,
                            row_group,
                            a_value,
                            dt_value,
                            x_value,
                            random_seed,
                            state_ptr_offset,
                            USE_STATE_CACHE=True,
                        )
                    with txl.else_():
                        consumer_pipeline(
                            out_accum,
                            d,
                            member,
                            row_group,
                            a_value,
                            dt_value,
                            x_value,
                            random_seed,
                            state_ptr_offset,
                            USE_STATE_CACHE=False,
                        )

                out_value = txl.local_scalar("float32", init=out_accum[0])
                txl.ptx["add.ftz.f32"](
                    out_value, out_value, _simple._shfl_down_f32(out_value, txl.int32(16))
                )
                with txl.if_(member == 0), txl.then_():
                    txl.ptx["fma.rn.ftz.f32"](out_value, d_value, x_value, out_value)
                    if HAS_Z:
                        sub_0 = txl.local_scalar("float32")
                        txl.ptx["sub.ftz.f32"](sub_0, txl.float32(0.0), z_value)
                        neg_z: txl.float32 = sub_0
                        mul_5 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_5, neg_z, txl.float32(_LOG2_E))
                        z_exp_arg: txl.float32 = mul_5
                        exp2_2 = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](exp2_2, z_exp_arg)
                        exp_neg_z: txl.float32 = exp2_2
                        add_1 = txl.local_scalar("float32")
                        txl.ptx["add.ftz.f32"](add_1, txl.float32(1.0), exp_neg_z)
                        denominator: txl.float32 = add_1
                        div_0 = txl.local_scalar("float32")
                        txl.ptx["div.approx.ftz.f32"](div_0, txl.float32(1.0), denominator)
                        sigmoid_z: txl.float32 = div_0
                        mul_6 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_6, z_value, sigmoid_z)
                        silu_z: txl.float32 = mul_6
                        txl.ptx["mul.ftz.f32"](out_value, out_value, silu_z)
                    f32_bf16_0 = txl.local_scalar("uint16")
                    txl.ptx.cvt.rn.bf16.f32(f32_bf16_0, out_value)
                    output_bits: txl.uint16 = f32_bf16_0
                    txl.ptx.st.global_.b16(
                        output.ptr_to(
                            [txl.cast(batch_i, "int64") * out_stride_batch + head * DIM + d]
                        ),
                        output_bits,
                    )

        with consumer:
            run_role("consumer")
        with producer:
            run_role("producer")

    return selective_state_update_stp_horizontal.func
