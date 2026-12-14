# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer selective-state-update STP vertical kernel decomposed into Tasks; see records/flashinfer_mamba_ssu_stp_vertical/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.mamba.selective_state_update_stp_vertical import (
    _BULK_G2S,
    _FLT_LOWEST,
    _LN_2,
    _LOG2_E,
    _f32_to_state_bits,
    _lane_mask,
    _load_two_byte_vector,
    _load_weight_nc,
    _philox4x32,
    _simple,
    _specialization,
    _state_bits_to_f32,
    _store_two_byte_vector,
    _tma_g2s,
    _tma_s2g,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    """Build the K entry for one vertical specialization."""
    spec = _specialization(kwargs)
    DIM = spec["DIM"]
    DSTATE = spec["DSTATE"]
    STATE_DTYPE = spec["STATE_DTYPE"]
    WEIGHT_DTYPE = spec["WEIGHT_DTYPE"]
    INDEX_DTYPE = spec["INDEX_DTYPE"]
    HAS_STATE_INDICES = spec["HAS_STATE_INDICES"]
    HAS_DST_INDICES = spec["HAS_DST_INDICES"]
    HAS_Z = spec["HAS_Z"]
    HAS_D = spec["HAS_D"]
    HAS_DT_BIAS = spec["HAS_DT_BIAS"]
    SCALE_STATE = spec["SCALE_STATE"]
    PHILOX_ROUNDS = spec["PHILOX_ROUNDS"]
    STATE_BYTES = spec["STATE_BYTES"]
    STATE_VALUES_PER_BANK = spec["STATE_VALUES_PER_BANK"]
    STATE_ITERATIONS = spec["STATE_ITERATIONS"]
    NEW_STATE_COUNT = spec["NEW_STATE_COUNT"]
    STATE_STAGE_VALUES = spec["STATE_STAGE_VALUES"]
    STATE_STAGE_BYTES = spec["STATE_STAGE_BYTES"]
    INPUT_BYTES = spec["INPUT_BYTES"]

    @txl.kernel()
    def selective_state_update_stp_vertical(
        tensor_state: txl.Ptr(txl.TensorMap),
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
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(spec["BATCH"], spec["NHEADS"]), block=5 * 32),
            backend_config=backend_config,
        )

        batch_i, head = txl.cta_id()
        smem = txl.smem_pool()
        s_state = smem.alloc((3 * spec["STATE_STAGE_VALUES"],), spec["STATE_DTYPE"], align=128)
        s_x = smem.alloc((spec["DIM"],), "bfloat16", align=16)
        s_z = smem.alloc((spec["DIM"],), "bfloat16", align=16)
        s_b = smem.alloc((spec["DSTATE"],), "bfloat16", align=16)
        s_c = smem.alloc((spec["DSTATE"],), "bfloat16", align=16)
        s_out = smem.alloc((spec["DIM"],), "float32", align=4)
        s_scale = smem.alloc((spec["DIM"],), "float32", align=128) if spec["SCALE_STATE"] else s_out
        empty = txl.MBarrier(smem, 3)
        full = txl.MBarrier(smem, 3)
        consumers_ready = txl.MBarrier(smem, 1)
        # Port (records/flashinfer_mamba_ssu_stp_vertical/plan.md): each ring barrier counts only its givers (the source also counted its own waiter's arrival).
        empty.init(128)
        full.init(1)
        consumers_ready.init(128)
        txl.cuda.cta_sync()
        launcher = mk.link()
        # The source's _mbarrier_arrive_wait rendezvous: every participant arrives, then spins on the phase (no suspend hint, as the source).
        empty_link = mk.link(mk.contracts.Mbarrier, empty, wait_hint="none")
        full_link = mk.link(mk.contracts.Mbarrier, full, wait_hint="none")
        ready_link = mk.link(mk.contracts.Mbarrier, consumers_ready, wait_hint="none")
        item = batch_i * spec["NHEADS"] + head
        NUM_STAGES = 3
        # The source and destination slots, read by both roles before their pipelines (set in run_role_body).
        slots = {}

        def stage_view(stage):
            return W(s_state[stage * spec["STATE_STAGE_VALUES"] : (stage + 1) * spec["STATE_STAGE_VALUES"]])

        def present(lo, keep):
            return lo + txl.if_then_else(keep, txl.int64(1), txl.int64(0))

        def source_block(k):
            """Rows ``16k .. 16k + 16`` of the source tile, which the TMA loaded into a stage: they travel with the
            stage (full, then empty back) so that the producer's TMA store of those rows follows the load's
            completion. W when the state is updated in place, R otherwise, none for a padding slot."""
            src, dst = slots["src"], slots["dst"]
            reads = src != txl.cast(pad_slot_id, "int64")
            in_place = txl.And(reads, txl.And(update_state != 0, dst == src))
            lo = txl.if_then_else(reads, src, txl.int64(0))
            rows = (k * 16, k * 16 + 16)

            def block(keep):
                return (tensor_state, (0, DSTATE), rows, (head, head + 1), (lo, present(lo, keep)))

            return W(block(in_place)), R(block(txl.And(reads, txl.Not(in_place))))

        def scale_rows(batch, keep):
            """The head's ``DIM`` decode scales of slot ``batch``."""
            lo = txl.if_then_else(keep, batch * state_scale_stride_batch + txl.cast(head * DIM, "int64"), txl.int64(0))
            return state_scale[lo : lo + txl.if_then_else(keep, txl.int64(DIM), txl.int64(0))]

        def scale_in_place():
            """The consumers store the source slot's scales back: the bulk load's read travels to them with full."""
            src, dst = slots["src"], slots["dst"]
            if not SCALE_STATE:
                return txl.bool(False)
            return txl.And(txl.And(src != txl.cast(pad_slot_id, "int64"), update_state != 0), dst == src)

        def inputs(stage0, kind=R):
            """Step 0 brings the vectors (x, B, C, z and the scales) along with the first state stage: the producer
            gives what its bulk copies wrote, the consumers read them."""
            n = lambda size: size if stage0 is True else txl.if_then_else(stage0, size, 0)
            owns = (kind(s_x[0 : n(DIM)]), kind(s_b[0 : n(DSTATE)]), kind(s_c[0 : n(DSTATE)]))
            if HAS_Z:
                owns += (kind(s_z[0 : n(DIM)]),)
            if SCALE_STATE:
                owns += (W(s_scale[0 : n(DIM)]), W(scale_rows(slots["src"], scale_in_place() if stage0 is True else txl.And(stage0, scale_in_place()))))
            return owns

        def producer_take_stage(j, stage, returned):
            """Producer step ``j``: rendezvous on empty for the ring slot the consumers returned (with the source
            rows it held, from step ``j - NUM_STAGES``)."""
            phase = (j // NUM_STAGES) % 2
            owns = (stage_view(stage),)
            if returned:
                owns += source_block(j - NUM_STAGES)
            mk.take(empty_link, j, at=(stage, phase), owns=owns)

        roles = txl.specialize()
        consumer = roles.role("consumer", warps=range(4))
        producer = roles.role("producer", warps=[4])

        empty_barriers_buf = empty.buf
        full_barriers_buf = full.buf
        consumers_ready_buf = consumers_ready.buf

        def producer_pipeline(
            group,
            state_batch,
            dst_state_batch,
            READ_STATE: txl.constexpr,
            WRITE_STATE: txl.constexpr,
        ):
            # Phase 1, stage 0: vector inputs and the first optional state tile share
            # one full barrier transaction, exactly as in producer_func_vertical.
            producer_take_stage(0, 0, returned=False)
            txl.ptx[_BULK_G2S](
                s_x.ptr_to([0]),
                x.ptr_to([(txl.cast(batch_i, "int64") * x_stride_batch + head * DIM)]),
                txl.uint32(DIM * 2),
                full_barriers_buf.ptr_to([0]),
            )
            txl.ptx[_BULK_G2S](
                s_b.ptr_to([0]),
                matrix_b.ptr_to([(txl.cast(batch_i, "int64") * b_stride_batch + group * DSTATE)]),
                txl.uint32(DSTATE * 2),
                full_barriers_buf.ptr_to([0]),
            )
            txl.ptx[_BULK_G2S](
                s_c.ptr_to([0]),
                matrix_c.ptr_to([(txl.cast(batch_i, "int64") * c_stride_batch + group * DSTATE)]),
                txl.uint32(DSTATE * 2),
                full_barriers_buf.ptr_to([0]),
            )
            if HAS_Z:
                txl.ptx[_BULK_G2S](
                    s_z.ptr_to([0]),
                    z.ptr_to([(txl.cast(batch_i, "int64") * z_stride_batch + head * DIM)]),
                    txl.uint32(DIM * 2),
                    full_barriers_buf.ptr_to([0]),
                )
            if SCALE_STATE:
                txl.ptx[_BULK_G2S](
                    s_scale.ptr_to([0]),
                    state_scale.ptr_to([(state_batch * state_scale_stride_batch + head * DIM)]),
                    txl.uint32(DIM * 4),
                    full_barriers_buf.ptr_to([0]),
                )
            if READ_STATE:
                _tma_g2s(
                    s_state.ptr_to([0]),
                    tensor_state,
                    0,
                    head,
                    state_batch,
                    full_barriers_buf.ptr_to([0]),
                )
                mk.give(full_link, 0, at=(0,), completion="target", tx=STATE_STAGE_BYTES + INPUT_BYTES,
                        owns=(stage_view(0), *source_block(0), *inputs(True, W)))
            else:
                mk.give(full_link, 0, at=(0,), completion="target", tx=INPUT_BYTES,
                        owns=(stage_view(0), *inputs(True, W)))

            # Phase 1, stages 1 and 2: state-only fill.
            with txl.unroll(1, 3) as fill_iter:
                fill_stage: txl.int32 = fill_iter
                fill_d: txl.int32 = fill_iter * 16
                producer_take_stage(fill_iter, fill_stage, returned=False)
                if READ_STATE:
                    _tma_g2s(
                        s_state.ptr_to([fill_stage * STATE_STAGE_VALUES]),
                        tensor_state,
                        fill_d,
                        head,
                        state_batch,
                        full_barriers_buf.ptr_to([fill_stage]),
                    )
                    mk.give(full_link, fill_iter, at=(fill_stage,), completion="target", tx=STATE_STAGE_BYTES,
                            owns=(stage_view(fill_stage), *source_block(fill_iter)))
                else:
                    mk.give(full_link, fill_iter, at=(fill_stage,), owns=stage_view(fill_stage))

            # Phase 2: every reused stage is stored before its next load.
            with txl.unroll(DIM // 16 - 3) as steady_iter:
                steady_stage: txl.int32 = (3 + steady_iter) % 3
                d_read: txl.int32 = (3 + steady_iter) * 16
                d_write: txl.int32 = steady_iter * 16
                producer_take_stage(3 + steady_iter, steady_stage, returned=True)
                if READ_STATE or WRITE_STATE:
                    txl.ptx.fence.proxy.async_.shared__cta()
                    if WRITE_STATE:
                        _tma_s2g(
                            s_state.ptr_to([steady_stage * STATE_STAGE_VALUES]),
                            tensor_state,
                            d_write,
                            head,
                            dst_state_batch,
                        )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                    if READ_STATE:
                        _tma_g2s(
                            s_state.ptr_to([steady_stage * STATE_STAGE_VALUES]),
                            tensor_state,
                            d_read,
                            head,
                            state_batch,
                            full_barriers_buf.ptr_to([steady_stage]),
                        )
                        mk.give(full_link, 3 + steady_iter, at=(steady_stage,), completion="target",
                                tx=STATE_STAGE_BYTES,
                                owns=(stage_view(steady_stage), *source_block(3 + steady_iter)))
                    else:
                        mk.give(full_link, 3 + steady_iter, at=(steady_stage,), owns=stage_view(steady_stage))
                else:
                    mk.give(full_link, 3 + steady_iter, at=(steady_stage,), owns=stage_view(steady_stage))

            # Phase 3: wait for and drain the final three shared state tiles.
            with txl.unroll(3) as drain_iter:
                drain_stage: txl.int32 = (DIM // 16 + drain_iter) % 3
                drain_d: txl.int32 = (DIM // 16 - 3 + drain_iter) * 16
                producer_take_stage(DIM // 16 + drain_iter, drain_stage, returned=True)
                if WRITE_STATE:
                    txl.ptx.fence.proxy.async_.shared__cta()
                    _tma_s2g(
                        s_state.ptr_to([drain_stage * STATE_STAGE_VALUES]),
                        tensor_state,
                        drain_d,
                        head,
                        dst_state_batch,
                    )
                    txl.ptx.cp.async_.bulk.commit_group()
                    txl.ptx.cp.async_.bulk.wait_group.read(0)

        def consumer_pipeline(
            lane,
            warp,
            d_value,
            dt_value,
            da_value,
            lane_indicator,
            random_seed,
            state_ptr_offset,
            USE_STATE_CACHE: txl.constexpr,
        ):
            d_begin = txl.local_scalar("int32", init=0)
            state_pipe = txl.PipelineState(3, phase=0)
            with txl.while_(d_begin < DIM):
                step = d_begin // 16
                mk.take(full_link, step, at=(state_pipe.stage, state_pipe.phase),
                        owns=(stage_view(state_pipe.stage), *source_block(step), *inputs(step == 0)))
                with txl.unroll(4) as row_iter:
                    dd: txl.int32 = warp + row_iter * 4
                    row_d: txl.int32 = d_begin + dd
                    sload_0 = txl.local_scalar("uint16")
                    txl.ptx.ld.shared.b16(sload_0, s_x.ptr_to([row_d]))
                    bf16_f32_1 = txl.local_scalar("float32")
                    txl.ptx.cvt.f32.bf16(bf16_f32_1, txl.cast(sload_0, "uint16"))
                    x_value: txl.float32 = bf16_f32_1
                    mul_0 = txl.local_scalar("float32")
                    txl.ptx["mul.ftz.f32"](mul_0, d_value, x_value)
                    d_times_x: txl.float32 = mul_0
                    out_value = txl.local_scalar("float32")
                    txl.ptx["mul.ftz.f32"](out_value, d_times_x, lane_indicator)
                    decode_scale = txl.local_scalar("float32", init=1.0)
                    new_state_max = txl.local_scalar("float32", init=txl.float32(_FLT_LOWEST))
                    if SCALE_STATE:
                        sload_1 = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(sload_1, s_scale.ptr_to([row_d]))
                        txl.assign(decode_scale, txl.reinterpret(sload_1, ty="float32"))
                    new_states = txl.alloc_local((NEW_STATE_COUNT,), "float32")

                    with txl.serial(STATE_ITERATIONS) as state_iter:
                        state_i: txl.int32 = (state_iter * 32 + lane) * STATE_VALUES_PER_BANK
                        with txl.if_(state_i < DSTATE), txl.then_():
                            state_index: txl.int32 = (
                                state_pipe.stage * STATE_STAGE_VALUES + dd * DSTATE + state_i
                            )
                            if STATE_BYTES == 2:
                                r_state = _load_two_byte_vector(
                                    s_state, state_index, STATE_VALUES_PER_BANK, "shared"
                                )
                                b_bits = _load_two_byte_vector(
                                    s_b, state_i, STATE_VALUES_PER_BANK, "shared"
                                )
                                c_bits = _load_two_byte_vector(
                                    s_c, state_i, STATE_VALUES_PER_BANK, "shared"
                                )
                                random_words = txl.alloc_local((4,), "uint32")
                                sr_raw = txl.alloc_local((STATE_VALUES_PER_BANK,), "uint32")
                                if PHILOX_ROUNDS > 0 and not SCALE_STATE:
                                    random_offset: txl.uint64 = txl.cast(
                                        state_ptr_offset + row_d * DSTATE + state_i, "uint64"
                                    )
                                    _philox4x32(
                                        random_words,
                                        random_seed,
                                        random_offset,
                                        PHILOX_ROUNDS=PHILOX_ROUNDS,
                                    )
                                with txl.unroll(STATE_VALUES_PER_BANK) as e:
                                    state_value = txl.local_scalar("float32", init=0.0)
                                    if USE_STATE_CACHE:
                                        txl.assign(
                                            state_value, _state_bits_to_f32(r_state[e], STATE_DTYPE)
                                        )
                                        if SCALE_STATE:
                                            txl.ptx["mul.ftz.f32"](
                                                state_value, state_value, decode_scale
                                            )
                                    bf16_f32_2 = txl.local_scalar("float32")
                                    txl.ptx.cvt.f32.bf16(bf16_f32_2, txl.cast(b_bits[e], "uint16"))
                                    b_value: txl.float32 = bf16_f32_2
                                    bf16_f32_3 = txl.local_scalar("float32")
                                    txl.ptx.cvt.f32.bf16(bf16_f32_3, txl.cast(c_bits[e], "uint16"))
                                    c_value: txl.float32 = bf16_f32_3
                                    mul_1 = txl.local_scalar("float32")
                                    txl.ptx["mul.ftz.f32"](mul_1, b_value, dt_value)
                                    db_value: txl.float32 = mul_1
                                    mul_2 = txl.local_scalar("float32")
                                    txl.ptx["mul.ftz.f32"](mul_2, db_value, x_value)
                                    db_x: txl.float32 = mul_2
                                    fma_0 = txl.local_scalar("float32")
                                    txl.ptx["fma.rn.ftz.f32"](fma_0, state_value, da_value, db_x)
                                    new_state: txl.float32 = fma_0
                                    if SCALE_STATE:
                                        abs_0 = txl.local_scalar("float32")
                                        txl.ptx["abs.ftz.f32"](abs_0, new_state)
                                        magnitude: txl.float32 = abs_0
                                        txl.ptx["max.ftz.f32"](
                                            new_state_max, new_state_max, magnitude
                                        )
                                        txl.ptx.mov.b32(
                                            new_states[state_iter * STATE_VALUES_PER_BANK + e],
                                            new_state,
                                        )
                                    elif PHILOX_ROUNDS > 0:
                                        random13: txl.uint32 = txl.bitwise_and(
                                            random_words[e], txl.uint32(0x1FFF)
                                        )
                                        txl.ptx.cvt.rs.f16x2.f32(
                                            sr_raw[e], txl.float32(0.0), new_state, random13
                                        )
                                    else:
                                        txl.ptx.mov.b16(
                                            r_state[e], _f32_to_state_bits(new_state, STATE_DTYPE)
                                        )
                                    txl.ptx["fma.rn.ftz.f32"](
                                        out_value, new_state, c_value, out_value
                                    )

                                if not SCALE_STATE:
                                    if PHILOX_ROUNDS > 0:
                                        prmt_0 = txl.local_scalar("uint32")
                                        txl.ptx["prmt.b32"](
                                            prmt_0,
                                            txl.cast(sr_raw[0], "uint32"),
                                            txl.cast(sr_raw[1], "uint32"),
                                            txl.uint32(0x5410),
                                        )
                                        packed_sr: txl.uint32 = prmt_0
                                        txl.ptx.st.shared.b32(
                                            s_state.ptr_to([state_index]), packed_sr
                                        )
                                    else:
                                        _store_two_byte_vector(
                                            s_state,
                                            state_index,
                                            r_state,
                                            STATE_VALUES_PER_BANK,
                                            "shared",
                                        )
                            else:
                                sload_2 = txl.local_scalar("uint32")
                                txl.ptx.ld.shared.b32(sload_2, s_state.ptr_to([state_index]))
                                state_word: txl.uint32 = sload_2
                                state_value = txl.local_scalar("float32", init=0.0)
                                if USE_STATE_CACHE:
                                    txl.assign(
                                        state_value, txl.reinterpret(state_word, ty="float32")
                                    )
                                sload_3 = txl.local_scalar("uint16")
                                txl.ptx.ld.shared.b16(sload_3, s_b.ptr_to([state_i]))
                                bf16_f32_4 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_4, txl.cast(sload_3, "uint16"))
                                b_value: txl.float32 = bf16_f32_4
                                sload_4 = txl.local_scalar("uint16")
                                txl.ptx.ld.shared.b16(sload_4, s_c.ptr_to([state_i]))
                                bf16_f32_5 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_5, txl.cast(sload_4, "uint16"))
                                c_value: txl.float32 = bf16_f32_5
                                mul_3 = txl.local_scalar("float32")
                                txl.ptx["mul.ftz.f32"](mul_3, b_value, dt_value)
                                db_value: txl.float32 = mul_3
                                mul_4 = txl.local_scalar("float32")
                                txl.ptx["mul.ftz.f32"](mul_4, db_value, x_value)
                                db_x: txl.float32 = mul_4
                                fma_1 = txl.local_scalar("float32")
                                txl.ptx["fma.rn.ftz.f32"](fma_1, state_value, da_value, db_x)
                                new_state: txl.float32 = fma_1
                                txl.ptx["fma.rn.ftz.f32"](out_value, new_state, c_value, out_value)
                                txl.ptx.st.shared.b32(
                                    s_state.ptr_to([state_index]),
                                    txl.reinterpret(new_state, ty="uint32"),
                                )

                    with txl.unroll(5) as delta_i:
                        delta: txl.int32 = txl.shift_right(txl.int32(16), delta_i)
                        txl.ptx["add.ftz.f32"](
                            out_value, out_value, _simple._shfl_down_f32(out_value, delta)
                        )
                    with txl.if_(lane == 0), txl.then_():
                        txl.ptx.st.shared.b32(
                            s_out.ptr_to([row_d]), txl.reinterpret(out_value, ty="uint32")
                        )

                    if SCALE_STATE and USE_STATE_CACHE:
                        with txl.unroll(5) as delta_i:
                            delta: txl.int32 = txl.shift_right(txl.int32(16), delta_i)
                            txl.ptx["max.ftz.f32"](
                                new_state_max,
                                new_state_max,
                                _simple._shfl_down_f32(new_state_max, delta),
                            )
                        # Unlike the simple kernel, the frozen vertical source has no
                        # standalone __syncwarp between max reduction and broadcast.
                        # Port: the simple kernel's warp_sync, so that every lane's read of s_scale[row_d] is ordered
                        # before lane 0 stores the row's new scale (records/flashinfer_mamba_ssu_stp_vertical/plan.md).
                        txl.cuda.warp_sync()
                        txl.assign(
                            new_state_max, _simple._shfl_idx_f32(new_state_max, txl.int32(0))
                        )
                        encode_scale = txl.local_scalar("float32", init=1.0)
                        with txl.if_(new_state_max != txl.float32(0.0)), txl.then_():
                            txl.ptx["div.approx.ftz.f32"](
                                encode_scale, txl.float32(32767.0), new_state_max
                            )
                        rcp_0 = txl.local_scalar("float32")
                        txl.ptx["rcp.approx.ftz.f32"](rcp_0, encode_scale)
                        new_decode_scale: txl.float32 = rcp_0
                        with txl.serial(STATE_ITERATIONS) as state_iter:
                            state_i: txl.int32 = (state_iter * 32 + lane) * STATE_VALUES_PER_BANK
                            with txl.if_(state_i < DSTATE), txl.then_():
                                quantized = txl.alloc_local((STATE_VALUES_PER_BANK,), "int32")
                                with txl.unroll(STATE_VALUES_PER_BANK) as e:
                                    mul_5 = txl.local_scalar("float32")
                                    txl.ptx["mul.ftz.f32"](
                                        mul_5,
                                        new_states[state_iter * STATE_VALUES_PER_BANK + e],
                                        encode_scale,
                                    )
                                    scaled: txl.float32 = mul_5
                                    max_0 = txl.local_scalar("float32")
                                    txl.ptx["max.ftz.f32"](max_0, scaled, txl.float32(-32767.0))
                                    clipped_low: txl.float32 = max_0
                                    min_0 = txl.local_scalar("float32")
                                    txl.ptx["min.ftz.f32"](min_0, clipped_low, txl.float32(32767.0))
                                    clipped: txl.float32 = min_0
                                    txl.ptx.cvt.rni.ftz.s32.f32(quantized[e], clipped)
                                prmt_1 = txl.local_scalar("uint32")
                                txl.ptx["prmt.b32"](
                                    prmt_1,
                                    txl.cast(txl.reinterpret(quantized[0], ty="uint32"), "uint32"),
                                    txl.cast(txl.reinterpret(quantized[1], ty="uint32"), "uint32"),
                                    txl.uint32(0x5410),
                                )
                                packed_i16: txl.uint32 = prmt_1
                                state_index: txl.int32 = (
                                    state_pipe.stage * STATE_STAGE_VALUES + dd * DSTATE + state_i
                                )
                                txl.ptx.st.shared.b32(s_state.ptr_to([state_index]), packed_i16)
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.st.shared.b32(
                                s_scale.ptr_to([row_d]),
                                txl.reinterpret(new_decode_scale, ty="uint32"),
                            )

                txl.ptx.fence.proxy.async_.shared__cta()
                mk.give(empty_link, step + NUM_STAGES, at=(state_pipe.stage,),
                        owns=(stage_view(state_pipe.stage), *source_block(step)))
                txl.assign(d_begin, d_begin + 16)
                state_pipe.advance()

        def route_owns():
            """The slot indices and the seed, which every thread of both roles reads."""
            owns = ()
            if HAS_STATE_INDICES:
                owns += (R(state_indices[batch_i * state_indices_stride_batch : batch_i * state_indices_stride_batch + 1]),)
            if HAS_DST_INDICES:
                owns += (R(dst_indices[batch_i * dst_indices_stride_batch : batch_i * dst_indices_stride_batch + 1]),)
            if PHILOX_ROUNDS > 0 and not SCALE_STATE:
                owns += (R(rand_seed[0:1]),)
            return owns

        def state_tile(batch, keep):
            """The head's whole state tile of slot ``batch`` (the TMA box walks its rows)."""
            lo = txl.if_then_else(keep, batch, txl.int64(0))
            return (tensor_state, (0, DSTATE), (0, DIM), (head, head + 1), (lo, present(lo, keep)))

        def producer_owns(group):
            """The vectors the bulk copies read and their shared copies; R the source slot's tile (the TMA loads), W the destination's (the
            TMA stores), W alone when they coincide, none for a padding slot; the source scales (W when the
            consumers store them back in place)."""
            b64 = txl.cast(batch_i, "int64")
            x_row = b64 * x_stride_batch + head * DIM
            b_row = b64 * b_stride_batch + group * DSTATE
            c_row = b64 * c_stride_batch + group * DSTATE
            owns = (R(x[x_row : x_row + DIM]), R(matrix_b[b_row : b_row + DSTATE]), R(matrix_c[c_row : c_row + DSTATE]),
                    *inputs(True, W))
            if HAS_Z:
                z_row = b64 * z_stride_batch + head * DIM
                owns += (R(z[z_row : z_row + DIM]),)
            src, dst = slots["src"], slots["dst"]
            reads = src != txl.cast(pad_slot_id, "int64")
            writes = txl.And(reads, update_state != 0)
            only_read = txl.And(reads, txl.Not(txl.And(writes, dst == src)))
            owns += (R(state_tile(src, only_read)), W(state_tile(dst, writes)))
            if SCALE_STATE:
                owns += (R(scale_rows(src, txl.Not(scale_in_place()))),)  # W in place: in inputs()
            return owns

        def consumer_owns():
            """The ring (each stage is first returned to empty), the head's parameters and the shared outputs."""
            b64 = txl.cast(batch_i, "int64")
            owns = (
                W(s_state[:]),
                W(s_out[:]),
                R(matrix_a[head : head + 1]),
                R(dt[b64 * dt_stride_batch + head : b64 * dt_stride_batch + head + 1]),
            )
            if HAS_D:
                owns += (R(d_weight[head : head + 1]),)
            if HAS_DT_BIAS:
                owns += (R(dt_bias[head : head + 1]),)
            return owns

        def finished():
            """What the consumers hand to `finish` at their rendezvous: the output sums, and the z copy and the
            scales (with the source slot's when stored back in place)."""
            owns = (W(s_out[:]),)
            if HAS_Z:
                owns += (R(s_z[:]),)
            if SCALE_STATE:
                owns += (W(s_scale[:]), W(scale_rows(slots["src"], scale_in_place())))
            return owns

        def finish_owns(warp, lane):
            """The row's output, and the destination scales when they are not the source's."""
            row_d = warp * 32 + lane
            out_row = txl.cast(batch_i, "int64") * out_stride_batch + head * DIM + row_d
            owns = (W(output[out_row : out_row + txl.if_then_else(row_d < DIM, 1, 0)]),)
            if SCALE_STATE:
                src, dst = slots["src"], slots["dst"]
                writes = txl.And(txl.And(src != txl.cast(pad_slot_id, "int64"), update_state != 0),
                                 txl.Not(scale_in_place()))
                owns += (W(scale_rows(dst, writes)),)
            return owns

        role_task = {}

        def run_role(ROLE: txl.constexpr):
            # One Task per role and CTA. Its last stores (the outputs, the TMA stores) have no barrier after them,
            # so the bytes stay with it until the launch ends.
            role_task["task"] = mk.task(ROLE, item)
            role_task["task"].__enter__()
            mk.take(launcher, item, owns=route_owns())
            run_role_body(ROLE)
            role_task["task"].__exit__(None, None, None)

        def run_role_body(ROLE: txl.constexpr):
            flat_tid: txl.int32 = txl.thread_id()
            # TIRX_TRANSCRIBE_START selective_state_update_stp_vertical

            random_seed = txl.local_scalar("int64", init=0)
            if PHILOX_ROUNDS > 0 and not SCALE_STATE:
                txl.ptx.ld.global_.s64(random_seed, rand_seed.ptr_to([0]))

            lane: txl.int32 = _lane_mask(flat_tid)
            warp: txl.int32 = flat_tid >> 5
            group: txl.int32 = head // (nheads_runtime // ngroups_runtime)

            state_batch = txl.local_scalar("int64")
            if HAS_STATE_INDICES:
                if INDEX_DTYPE == "int32":
                    _t3 = txl.local_scalar("int32")
                    txl.ptx.ld.global_.nc.s32(
                        _t3, state_indices.ptr_to([(batch_i * state_indices_stride_batch)])
                    )
                    txl.assign(state_batch, txl.cast(_t3, "int64"))
                else:
                    _t4 = txl.local_scalar("int64")
                    txl.ptx.ld.global_.nc.s64(
                        _t4, state_indices.ptr_to([(batch_i * state_indices_stride_batch)])
                    )
                    txl.assign(state_batch, _t4)
            else:
                txl.assign(state_batch, txl.cast(batch_i, "int64"))

            dst_state_batch = txl.local_scalar("int64")
            if HAS_DST_INDICES:
                if INDEX_DTYPE == "int32":
                    _t5 = txl.local_scalar("int32")
                    txl.ptx.ld.global_.nc.s32(
                        _t5, dst_indices.ptr_to([(batch_i * dst_indices_stride_batch)])
                    )
                    txl.assign(dst_state_batch, txl.cast(_t5, "int64"))
                else:
                    _t6 = txl.local_scalar("int64")
                    txl.ptx.ld.global_.nc.s64(
                        _t6, dst_indices.ptr_to([(batch_i * dst_indices_stride_batch)])
                    )
                    txl.assign(dst_state_batch, _t6)
            else:
                txl.assign(dst_state_batch, state_batch)

            state_ptr_offset: txl.int64 = state_batch * state_stride_batch + txl.cast(
                head * DIM * DSTATE, "int64"
            )
            scale_head_offset: txl.int64 = state_batch * state_scale_stride_batch + txl.cast(
                head * DIM, "int64"
            )
            dst_scale_head_offset: txl.int64 = (
                dst_state_batch * state_scale_stride_batch + txl.cast(head * DIM, "int64")
            )

            txl.keep_alive(state.data)
            slots["src"] = state_batch
            slots["dst"] = dst_state_batch

            if ROLE == "producer":
                read_state: txl.bool = state_batch != txl.cast(pad_slot_id, "int64")
                write_state: txl.bool = txl.And(read_state, update_state != 0)
                with txl.if_(lane == 0), txl.then_():
                    mk.take(launcher, item, owns=producer_owns(group))
                    with txl.if_(read_state):
                        with txl.then_():
                            with txl.if_(write_state):
                                with txl.then_():
                                    producer_pipeline(
                                        group,
                                        state_batch,
                                        dst_state_batch,
                                        READ_STATE=True,
                                        WRITE_STATE=True,
                                    )
                                with txl.else_():
                                    producer_pipeline(
                                        group,
                                        state_batch,
                                        dst_state_batch,
                                        READ_STATE=True,
                                        WRITE_STATE=False,
                                    )
                        with txl.else_():
                            producer_pipeline(
                                group,
                                state_batch,
                                dst_state_batch,
                                READ_STATE=False,
                                WRITE_STATE=False,
                            )
            else:
                mk.take(launcher, item, owns=consumer_owns())
                with txl.unroll(3) as arrive_stage:
                    mk.give(empty_link, arrive_stage, at=(arrive_stage,), owns=stage_view(arrive_stage))

                _t7 = txl.local_scalar("uint32")
                txl.ptx.ld.global_.nc.b32(_t7, matrix_a.ptr_to([head]))
                a_value: txl.float32 = txl.reinterpret(_t7, ty="float32")
                d_value = txl.local_scalar("float32", init=0.0)
                if HAS_D:
                    txl.assign(d_value, _load_weight_nc(d_weight, head, WEIGHT_DTYPE))
                dt_value = txl.local_scalar("float32")
                txl.assign(
                    dt_value,
                    _load_weight_nc(
                        dt, txl.cast(batch_i, "int64") * dt_stride_batch + head, WEIGHT_DTYPE
                    ),
                )
                if HAS_DT_BIAS:
                    bias_value: txl.float32 = _load_weight_nc(dt_bias, head, WEIGHT_DTYPE)
                    txl.ptx["add.ftz.f32"](dt_value, dt_value, bias_value)
                with txl.if_(dt_softplus != 0), txl.then_():
                    with txl.if_(dt_value <= txl.float32(20.0)), txl.then_():
                        mul_6 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_6, dt_value, txl.float32(_LOG2_E))
                        exp_arg: txl.float32 = mul_6
                        exp2_0 = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](exp2_0, exp_arg)
                        exp_value: txl.float32 = exp2_0
                        add_0 = txl.local_scalar("float32")
                        txl.ptx["add.ftz.f32"](add_0, txl.float32(1.0), exp_value)
                        one_plus_exp: txl.float32 = add_0
                        log2_0 = txl.local_scalar("float32")
                        txl.ptx["lg2.approx.ftz.f32"](log2_0, one_plus_exp)
                        log_value: txl.float32 = log2_0
                        txl.ptx["mul.ftz.f32"](dt_value, log_value, txl.float32(_LN_2))
                mul_7 = txl.local_scalar("float32")
                txl.ptx["mul.ftz.f32"](mul_7, a_value, dt_value)
                da_arg: txl.float32 = mul_7
                mul_8 = txl.local_scalar("float32")
                txl.ptx["mul.ftz.f32"](mul_8, da_arg, txl.float32(_LOG2_E))
                da_exp_arg: txl.float32 = mul_8
                exp2_1 = txl.local_scalar("float32")
                txl.ptx["ex2.approx.ftz.f32"](exp2_1, da_exp_arg)
                da_value: txl.float32 = exp2_1
                lane_indicator: txl.float32 = txl.if_then_else(
                    lane == 0, txl.float32(1.0), txl.float32(0.0)
                )

                with txl.if_(state_batch != txl.cast(pad_slot_id, "int64")):
                    with txl.then_():
                        consumer_pipeline(
                            lane,
                            warp,
                            d_value,
                            dt_value,
                            da_value,
                            lane_indicator,
                            random_seed,
                            state_ptr_offset,
                            USE_STATE_CACHE=True,
                        )
                    with txl.else_():
                        consumer_pipeline(
                            lane,
                            warp,
                            d_value,
                            dt_value,
                            da_value,
                            lane_indicator,
                            random_seed,
                            state_ptr_offset,
                            USE_STATE_CACHE=False,
                        )

                # Lane 0 of warp w stored the output sums (and new scales) of rows w, w + 4, ...; thread
                # warp * 32 + lane finishes row warp * 32 + lane after the rendezvous, in Task `finish` (a give and
                # its take belong to different Tiles).
                mk.give(ready_link, 0, at=(0, 0), owns=finished(), completion="thread")
                row_d: txl.int32 = warp * 32 + lane
                role_task["task"].__exit__(None, None, None)
                role_task["task"] = mk.task("finish", item)
                role_task["task"].__enter__()
                mk.take(launcher, item, owns=finish_owns(warp, lane))
                mk.take(ready_link, 0, at=(0, 0), owns=finished())
                with txl.if_(row_d < DIM), txl.then_():
                    out_value = txl.local_scalar("float32")
                    sload_5 = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.b32(sload_5, s_out.ptr_to([row_d]))
                    txl.assign(out_value, txl.reinterpret(sload_5, ty="float32"))
                    if HAS_Z:
                        sload_6 = txl.local_scalar("uint16")
                        txl.ptx.ld.shared.b16(sload_6, s_z.ptr_to([row_d]))
                        bf16_f32_6 = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf16_f32_6, txl.cast(sload_6, "uint16"))
                        z_value: txl.float32 = bf16_f32_6
                        sub_0 = txl.local_scalar("float32")
                        txl.ptx["sub.ftz.f32"](sub_0, txl.float32(0.0), z_value)
                        neg_z: txl.float32 = sub_0
                        mul_9 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_9, neg_z, txl.float32(_LOG2_E))
                        z_exp_arg: txl.float32 = mul_9
                        exp2_2 = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](exp2_2, z_exp_arg)
                        exp_neg_z: txl.float32 = exp2_2
                        add_1 = txl.local_scalar("float32")
                        txl.ptx["add.ftz.f32"](add_1, txl.float32(1.0), exp_neg_z)
                        denominator: txl.float32 = add_1
                        div_0 = txl.local_scalar("float32")
                        txl.ptx["div.approx.ftz.f32"](div_0, txl.float32(1.0), denominator)
                        sigmoid_z: txl.float32 = div_0
                        mul_10 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_10, z_value, sigmoid_z)
                        silu_z: txl.float32 = mul_10
                        txl.ptx["mul.ftz.f32"](out_value, out_value, silu_z)
                    f32_bf16_0 = txl.local_scalar("uint16")
                    txl.ptx.cvt.rn.bf16.f32(f32_bf16_0, out_value)
                    output_bits: txl.uint16 = f32_bf16_0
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
                    with txl.if_(row_d < DIM), txl.then_():
                        sload_7 = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(sload_7, s_scale.ptr_to([row_d]))
                        scale_bits: txl.uint32 = sload_7
                        txl.ptx.st.global_.b32(
                            state_scale.ptr_to([dst_scale_head_offset + row_d]), scale_bits
                        )

        with producer:
            run_role("producer")
        with consumer:
            run_role("consumer")

    return selective_state_update_stp_vertical.func
