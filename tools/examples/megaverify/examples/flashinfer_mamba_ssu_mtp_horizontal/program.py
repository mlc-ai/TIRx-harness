# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer selective-state-update MTP horizontal kernel decomposed into Tasks; see records/flashinfer_mamba_ssu_mtp_horizontal/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import resolve_backend_config
from tvm_tirx.ir import PrimType, PtrType

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.mamba.selective_state_update_mtp_horizontal import (
    _LN_2,
    _LOG2_E,
    _bf16_word_to_f32x2,
    _extract_u16,
    _global_load_index_s64,
    _load_weight,
    _philox4x32,
    _shfl_down_f32,
    _simple_min_blocks_per_sm,
    _specialization,
    _store_state_tile,
    _tma_g2s_4d,
    _use_simple_dispatch,
)
from examples.flashinfer_mamba_ssu_mtp_simple import program as _simple

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    spec = _specialization(kwargs)
    arch = resolve_backend_config(backend_config)["cuda"]["arch"]
    if _use_simple_dispatch(spec, arch):
        simple_kwargs = dict(kwargs)
        simple_kwargs["_assume_no_pad"] = int(kwargs.get("pad_every", 0)) == 0
        simple_kwargs["_schedule_heads_first"] = spec["BATCH"] >= 64
        if (
            spec["BATCH"],
            spec["NHEADS"],
            spec["DIM"],
            spec["DSTATE"],
            spec["NTOKENS"],
            spec["HEADS_PER_GROUP"],
            spec["STATE_DTYPE"],
        ) == (1, 64, 64, 128, 6, 8, "float32"):
            simple_kwargs["_ctas_per_head"] = 1
        min_blocks = _simple_min_blocks_per_sm(spec, arch)
        if min_blocks is not None:
            simple_kwargs["_min_blocks_per_sm"] = min_blocks
        # The MTP simple port (examples/flashinfer_mamba_ssu_mtp_simple).
        return _simple.get_kernel(**simple_kwargs, backend_config=backend_config)
    NHEADS = spec["NHEADS"]
    DIM = spec["DIM"]
    DSTATE = spec["DSTATE"]
    NTOKENS = spec["NTOKENS"]
    HEADS_PER_GROUP = spec["HEADS_PER_GROUP"]
    NUM_TMA_LOADS = spec["NUM_TMA_LOADS"]
    DSTATE_PAD = spec["DSTATE_PAD"]
    STATE_BYTES = spec["STATE_BYTES"]
    STATE_STAGE_BYTES = spec["STATE_STAGE_BYTES"]
    STATE_STAGE_WORDS = STATE_STAGE_BYTES // 4
    ELEMS_PER_TILE_MEMBER = spec["ELEMS_PER_TILE_MEMBER"]
    PAIRS_PER_TILE_MEMBER = spec["PAIRS_PER_TILE_MEMBER"]
    ELEMS_PER_TILE = spec["ELEMS_PER_TILE"]
    NUM_TILES = spec["NUM_TILES"]
    HAS_INTERMEDIATE_STATES = spec["HAS_INTERMEDIATE_STATES"]
    HAS_Z = spec["HAS_Z"]
    HAS_D = spec["HAS_D"]
    HAS_DT_BIAS = spec["HAS_DT_BIAS"]
    UPDATE_STATE = spec["UPDATE_STATE"]
    PHILOX_ROUNDS = spec["PHILOX_ROUNDS"]
    STATE_DTYPE = spec["STATE_DTYPE"]
    WEIGHT_DTYPE = spec["WEIGHT_DTYPE"]
    INDEX_DTYPE = spec["INDEX_DTYPE"]
    thor_bf16_shape = arch.startswith("sm_110") and STATE_DTYPE == "bfloat16"
    use_direct_state_index = thor_bf16_shape and (
        (spec["BATCH"], DIM, DSTATE, NTOKENS, HEADS_PER_GROUP)
        in ((64, 128, 128, 4, 8), (64, 64, 128, 4, 16), (64, 64, 64, 4, 8))
        or (
            INDEX_DTYPE == "int32"
            and (spec["BATCH"], DIM, DSTATE, NTOKENS, HEADS_PER_GROUP) == (64, 64, 128, 4, 8)
        )
    )
    use_direct_bc_index = thor_bf16_shape and (
        (spec["BATCH"], DIM, DSTATE, NTOKENS, HEADS_PER_GROUP)
        in ((64, 128, 128, 4, 8), (64, 64, 128, 4, 16), (64, 64, 64, 4, 8))
        or (
            (HAS_INTERMEDIATE_STATES or WEIGHT_DTYPE == "bfloat16")
            and (spec["BATCH"], DIM, DSTATE, NTOKENS, HEADS_PER_GROUP) == (64, 64, 128, 4, 8)
        )
    )
    min_blocks = 7
    if arch.startswith("sm_110"):
        if HAS_INTERMEDIATE_STATES:
            min_blocks = 6
        elif (
            STATE_DTYPE == "float16"
            and PHILOX_ROUNDS == 0
            and (spec["BATCH"], DIM, DSTATE, NTOKENS, HEADS_PER_GROUP) == (64, 64, 128, 4, 8)
        ):
            min_blocks = 5
        elif (
            spec["BATCH"],
            DIM,
            DSTATE,
            NTOKENS,
            HEADS_PER_GROUP,
            STATE_DTYPE,
            WEIGHT_DTYPE,
            INDEX_DTYPE,
            HAS_Z,
            HAS_D,
            HAS_DT_BIAS,
            UPDATE_STATE,
        ) == (64, 64, 128, 4, 8, "bfloat16", "float32", "int64", False, True, True, True):
            min_blocks = 10
        elif (
            STATE_DTYPE == "bfloat16"
            and WEIGHT_DTYPE == "bfloat16"
            and (spec["BATCH"], DIM, DSTATE, NTOKENS, HEADS_PER_GROUP) == (64, 64, 128, 4, 8)
        ):
            min_blocks = 10
        elif (
            STATE_DTYPE == "bfloat16"
            and INDEX_DTYPE == "int32"
            and (spec["BATCH"], DIM, DSTATE, NTOKENS, HEADS_PER_GROUP) == (64, 64, 128, 4, 8)
        ):
            min_blocks = 5
        elif (
            STATE_DTYPE == "bfloat16"
            and HAS_Z
            and (spec["BATCH"], DIM, DSTATE, NTOKENS, HEADS_PER_GROUP) == (64, 64, 128, 4, 8)
        ):
            min_blocks = 5
        elif STATE_DTYPE == "bfloat16" and (spec["BATCH"], DIM, DSTATE, NTOKENS) in (
            (64, 64, 64, 4),
            (64, 64, 128, 2),
        ):
            min_blocks = 7 if DSTATE == 64 else 8
        elif STATE_DTYPE == "bfloat16" and (
            spec["BATCH"],
            DIM,
            DSTATE,
            NTOKENS,
            HEADS_PER_GROUP,
        ) == (64, 64, 128, 8, 8):
            min_blocks = 9
        elif STATE_DTYPE == "bfloat16" and (
            spec["BATCH"],
            DIM,
            DSTATE,
            NTOKENS,
            HEADS_PER_GROUP,
        ) == (64, 64, 128, 4, 1):
            min_blocks = 8
        elif STATE_DTYPE == "bfloat16" and (
            spec["BATCH"],
            DIM,
            DSTATE,
            NTOKENS,
            HEADS_PER_GROUP,
        ) == (64, 64, 128, 4, 16):
            min_blocks = 6
        elif STATE_DTYPE == "bfloat16" and (
            spec["BATCH"],
            DIM,
            DSTATE,
            NTOKENS,
            HEADS_PER_GROUP,
        ) == (64, 128, 128, 4, 8):
            min_blocks = 10
        elif STATE_DTYPE == "bfloat16" and (
            spec["BATCH"],
            DIM,
            DSTATE,
            NTOKENS,
            HEADS_PER_GROUP,
        ) == (64, 64, 128, 4, 64):
            min_blocks = 5

    @txl.kernel()
    def selective_state_update_mtp_horizontal(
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
            launch=txl.cuda.LaunchConfig(grid=(spec["BATCH"], spec["NHEADS"]), block=5 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=min_blocks),
            backend_config=resolve_backend_config(backend_config),
        )

        batch_i, head = txl.cta_id()
        launcher = mk.link()
        item = batch_i * spec["NHEADS"] + head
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
        s_b = smem.alloc((spec["NTOKENS"] * spec["DSTATE_PAD"],), "bfloat16", align=128)
        s_c = smem.alloc((spec["NTOKENS"] * spec["DSTATE_PAD"],), "bfloat16", align=128)
        s_state_words = smem.alloc((2 * spec["STATE_STAGE_BYTES"] // 4,), "uint32", align=128)
        s_x = smem.alloc((spec["NTOKENS"] * spec["DIM"],), "bfloat16", align=128)
        s_dt = smem.alloc((spec["NTOKENS"],), "float32", align=4)
        s_out = smem.alloc((spec["NTOKENS"] * spec["DIM"],), "float32", align=4)
        empty = txl.MBarrier(smem, 2, leader=True)
        full = txl.MBarrier(smem, 2, leader=True)
        out_ready = txl.MBarrier(smem, 1, leader=True)
        with txl.if_(txl.thread_id() == 0), txl.then_():
            # Port (records/flashinfer_mamba_ssu_mtp_horizontal/plan.md): each ring barrier counts only its givers (the source also counted its waiters' arrivals).
            empty.init(128)
            full.init(1)
            out_ready.init(128)
        txl.cuda.cta_sync()
        # The source's _mbarrier_arrive_wait_parity: every participant arrives, then spins on the phase (no suspend hint, as the source).
        empty_link = mk.link(mk.contracts.Mbarrier, empty, wait_hint="none")
        full_link = mk.link(mk.contracts.Mbarrier, full, wait_hint="none")
        ready_link = mk.link(mk.contracts.Mbarrier, out_ready, wait_hint="none")
        is_pad_slot = state_batch == txl.cast(pad_slot_id, "int64")

        def stage_view(stage):
            return W(s_state_words[stage * (STATE_STAGE_BYTES // 4) : (stage + 1) * (STATE_STAGE_BYTES // 4)])

        sizes = {"s_dt": NTOKENS, "s_b": NTOKENS * DSTATE_PAD, "s_c": NTOKENS * DSTATE_PAD, "s_x": NTOKENS * DIM}
        buffers = {"s_dt": s_dt, "s_b": s_b, "s_c": s_c, "s_x": s_x}

        def first(tl, name):
            """Shared buffer ``name`` travels with the first stage (handoff 0) only."""
            return buffers[name][0 : txl.if_then_else(tl == 0, sizes[name], 0)]

        def state_rows(tl):
            """Rows ``32 tl .. 32 tl + 32`` of the head's state tile, which the TMA loads into a stage: W to the
            update threads, which store the new state over them, R without update; none for a padding slot."""
            lo = txl.if_then_else(is_pad_slot, txl.int64(0),
                                  state_batch * state_stride_batch + head * DIM * DSTATE + tl * 32 * DSTATE)
            n = txl.if_then_else(is_pad_slot, txl.int64(0), txl.int64(32 * DSTATE))
            return (W if UPDATE_STATE else R)(state[lo : lo + n])

        roles = txl.specialize()
        update = roles.role("update", warps=[0, 1, 2, 3])
        load = roles.role("load", warps=[4])

        s_b_words = s_b.view("uint32")
        s_c_words = s_c.view("uint32")
        if use_direct_state_index:
            s_state_values = s_state_words.view(STATE_DTYPE)
        empty_barriers = empty.buf
        full_barriers = full.buf
        out_ready_barrier = out_ready.buf

        def run_update(IS_PAD: txl.constexpr):
            update_task = mk.task("update", item)
            update_task.__enter__()
            lane: txl.int32 = txl.lane_id()
            compute_warp: txl.int32 = txl.warp_id_in_role()
            mk.take(launcher, item, owns=update_owns(compute_warp * 32 + lane, IS_PAD))
            random_seed = txl.local_scalar("int64", init=0)
            if PHILOX_ROUNDS > 0 and not IS_PAD:
                txl.ptx.ld.global_.s64(random_seed, rand_seed.ptr_to([0]))

            if HAS_INTERMEDIATE_STATES and not IS_PAD:
                icache_idx = txl.local_scalar(
                    "int64", init=_global_load_index_s64(intermediate_indices, batch_i, INDEX_DTYPE)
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
                mk.take(launcher, item, owns=intermediate_owns(icache_idx))
            mk.give(empty_link, 0, at=(0,), owns=stage_view(0))
            mk.give(empty_link, 1, at=(1,), owns=stage_view(1))

            flat_thread: txl.int32 = compute_warp * 32 + lane
            with txl.if_(flat_thread < NTOKENS), txl.then_():
                dt_value = txl.local_scalar("float32")
                txl.assign(
                    dt_value,
                    _load_weight(
                        dt,
                        txl.cast(batch_i, "int64") * dt_stride_batch
                        + txl.cast(flat_thread, "int64") * dt_stride_mtp
                        + head,
                        WEIGHT_DTYPE,
                    ),
                )
                if HAS_DT_BIAS:
                    txl.ptx["add.ftz.f32"](dt_value, dt_value, bias_value)
                with txl.if_(txl.And(dt_softplus != 0, dt_value <= txl.float32(20.0))), txl.then_():
                    mul_0 = txl.local_scalar("float32")
                    txl.ptx["mul.ftz.f32"](mul_0, dt_value, txl.float32(_LOG2_E))
                    exp2_0 = txl.local_scalar("float32")
                    txl.ptx["ex2.approx.ftz.f32"](exp2_0, mul_0)
                    exp_value: txl.float32 = exp2_0
                    add_0 = txl.local_scalar("float32")
                    txl.ptx["add.ftz.f32"](add_0, txl.float32(1.0), exp_value)
                    log2_0 = txl.local_scalar("float32")
                    txl.ptx["lg2.approx.ftz.f32"](log2_0, add_0)
                    log_value: txl.float32 = log2_0
                    txl.ptx["mul.ftz.f32"](dt_value, log_value, txl.float32(_LN_2))
                txl.ptx.st.shared.b32(
                    s_dt.ptr_to([flat_thread]), txl.reinterpret(dt_value, ty="uint32")
                )
            # Port (records/flashinfer_mamba_ssu_mtp_horizontal/plan.md): the threads below NTOKENS stored the dt values, which the other warps read after this
            # barrier (the source ordered them by every update thread's arrival on full).
            txl.ptx.bar.sync(txl.cast(1, "uint32"), txl.uint32(128))

            member: txl.int32 = lane % 8
            row_group: txl.int32 = lane // 8
            state_ptr_offset_i32: txl.int32 = txl.cast(
                state_batch * state_stride_batch + txl.cast(head * DIM * DSTATE, "int64"), "int32"
            )

            state_pipe = txl.PipelineState(2, phase=0)
            with txl.unroll(NUM_TMA_LOADS) as tl:
                mk.take(full_link, tl, at=(state_pipe.stage, state_pipe.phase),
                        owns=(*(() if IS_PAD else (stage_view(state_pipe.stage), state_rows(tl))),
                              R(first(tl, "s_b")), R(first(tl, "s_c")), R(first(tl, "s_x"))))

                with txl.serial(2) as sp:
                    sram_row: txl.int32 = sp * 16 + compute_warp * 4 + row_group
                    dd: txl.int32 = tl * 32 + sram_row
                    state_values = txl.alloc_local((NUM_TILES * PAIRS_PER_TILE_MEMBER,), "uint64")

                    with txl.unroll(NUM_TILES) as tile:
                        member_col: txl.int32 = (
                            tile * ELEMS_PER_TILE + member * ELEMS_PER_TILE_MEMBER
                        )
                        pair_base: txl.int32 = tile * PAIRS_PER_TILE_MEMBER
                        with txl.if_(txl.And(txl.Not(IS_PAD), member_col < DSTATE)):
                            with txl.then_():
                                state_words = txl.alloc_local((4,), "uint32")
                                if use_direct_state_index:
                                    state_address = s_state_values.ptr_to(
                                        [
                                            state_pipe.stage * (STATE_STAGE_BYTES // STATE_BYTES)
                                            + sram_row * DSTATE_PAD
                                            + member_col
                                        ]
                                    )
                                else:
                                    state_word_index: txl.int32 = (
                                        state_pipe.stage * STATE_STAGE_BYTES
                                        + (sram_row * DSTATE_PAD + member_col) * STATE_BYTES
                                    ) // 4
                                    state_address = s_state_words.ptr_to([state_word_index])
                                txl.ptx.ld.shared.v4.b32(
                                    state_words[0],
                                    state_words[1],
                                    state_words[2],
                                    state_words[3],
                                    state_address,
                                )
                                with txl.unroll(PAIRS_PER_TILE_MEMBER) as pair:
                                    if STATE_DTYPE == "bfloat16":
                                        txl.assign(
                                            state_values[pair_base + pair],
                                            _bf16_word_to_f32x2(state_words[pair]),
                                        )
                                    elif STATE_DTYPE == "float16":
                                        f16_f32_0 = txl.local_scalar("float32")
                                        txl.ptx.cvt.f32.f16(
                                            f16_f32_0,
                                            txl.cast(
                                                _extract_u16(state_words[pair], False), "uint16"
                                            ),
                                        )
                                        f16_f32_1 = txl.local_scalar("float32")
                                        txl.ptx.cvt.f32.f16(
                                            f16_f32_1,
                                            txl.cast(
                                                _extract_u16(state_words[pair], True), "uint16"
                                            ),
                                        )
                                        txl.assign(
                                            state_values[pair_base + pair],
                                            (txl.cuda.make_float2(f16_f32_0, f16_f32_1)),
                                        )
                                    else:
                                        txl.assign(
                                            state_values[pair_base + pair],
                                            (
                                                txl.cuda.make_float2(
                                                    txl.reinterpret(
                                                        state_words[pair * 2], ty="float32"
                                                    ),
                                                    txl.reinterpret(
                                                        state_words[pair * 2 + 1], ty="float32"
                                                    ),
                                                )
                                            ),
                                        )
                            with txl.else_():
                                with txl.unroll(PAIRS_PER_TILE_MEMBER) as pair:
                                    txl.assign(
                                        state_values[pair_base + pair],
                                        txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0)),
                                    )

                    random_words = txl.alloc_local((16,), "uint32")
                    if PHILOX_ROUNDS > 0 and not IS_PAD:
                        seed_lo: txl.uint32 = txl.cast(random_seed, "uint32")
                        seed_hi: txl.uint32 = txl.cast(
                            txl.shift_right(
                                txl.reinterpret(random_seed, ty="uint64"), txl.uint32(32)
                            ),
                            "uint32",
                        )
                        with txl.unroll(4) as random_group:
                            random_tile: txl.int32 = random_group // 2
                            random_e: txl.int32 = (random_group % 2) * 4
                            random_col: txl.int32 = (
                                random_tile * ELEMS_PER_TILE
                                + member * ELEMS_PER_TILE_MEMBER
                                + random_e
                            )
                            counter: txl.int32 = state_ptr_offset_i32 + dd * DSTATE + random_col
                            group_words = txl.alloc_local((4,), "uint32")
                            _philox4x32(
                                group_words, seed_lo, seed_hi, counter, PHILOX_ROUNDS=PHILOX_ROUNDS
                            )
                            with txl.unroll(4) as random_word:
                                # Port: cvt.rs.f16x2 takes rbits with zero reserved bits (records/flashinfer_mamba_ssu_mtp_horizontal/plan.md).
                                txl.ptx.mov.b32(
                                    random_words[random_group * 4 + random_word],
                                    txl.bitwise_and(group_words[random_word], txl.uint32(0x1FFF1FFF)),
                                )

                    bc_step = txl.local_scalar("int32", init=0)
                    x_step = txl.local_scalar("int32", init=0)
                    dt_step = txl.local_scalar("int32", init=0)
                    out_step = txl.local_scalar("int32", init=0)
                    if HAS_INTERMEDIATE_STATES and not IS_PAD:
                        intermediate_step_addr = txl.local_scalar(
                            "uint64",
                            init=txl.reinterpret(
                                intermediate_states.ptr_to(
                                    [
                                        icache_idx * txl.int64(NTOKENS * NHEADS * DIM * DSTATE)
                                        + txl.cast(head * DIM * DSTATE + dd * DSTATE, "int64")
                                    ]
                                ),
                                ty="uint64",
                            ),
                        )

                    with txl.serial(NTOKENS) as step:
                        dt_value = txl.local_scalar("float32")
                        sload_0 = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(sload_0, s_dt.ptr_to([dt_step]))
                        txl.assign(dt_value, txl.reinterpret(sload_0, ty="float32"))
                        mul_1 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_1, a_value, dt_value)
                        mul_2 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_2, mul_1, txl.float32(_LOG2_E))
                        exp2_1 = txl.local_scalar("float32")
                        txl.ptx["ex2.approx.ftz.f32"](exp2_1, mul_2)
                        da_value: txl.float32 = exp2_1
                        sload_1 = txl.local_scalar("uint16")
                        txl.ptx.ld.shared.b16(sload_1, s_x.ptr_to([x_step + dd]))
                        bf16_f32_0 = txl.local_scalar("float32")
                        txl.ptx.cvt.f32.bf16(bf16_f32_0, txl.cast(sload_1, "uint16"))
                        x_value: txl.float32 = bf16_f32_0
                        mul_3 = txl.local_scalar("float32")
                        txl.ptx["mul.ftz.f32"](mul_3, dt_value, x_value)
                        dtx_value: txl.float32 = mul_3
                        out_pair = txl.local_scalar("uint64")
                        txl.assign(
                            out_pair, txl.cuda.make_float2(txl.float32(0.0), txl.float32(0.0))
                        )

                        with txl.unroll(NUM_TILES) as tile:
                            member_col: txl.int32 = (
                                tile * ELEMS_PER_TILE + member * ELEMS_PER_TILE_MEMBER
                            )
                            with txl.if_(member_col < DSTATE), txl.then_():
                                b_words = txl.alloc_local((4,), "uint32")
                                c_words = txl.alloc_local((4,), "uint32")
                                if use_direct_bc_index:
                                    b_address = s_b.ptr_to([bc_step + member_col])
                                    c_address = s_c.ptr_to([bc_step + member_col])
                                else:
                                    b_word_index: txl.int32 = bc_step + member_col // 2
                                    c_word_index: txl.int32 = bc_step + member_col // 2
                                    b_address = s_b_words.ptr_to([b_word_index])
                                    c_address = s_c_words.ptr_to([c_word_index])
                                if PAIRS_PER_TILE_MEMBER == 2:
                                    txl.ptx.ld.shared.v2.b32(b_words[0], b_words[1], b_address)
                                    txl.ptx.ld.shared.v2.b32(c_words[0], c_words[1], c_address)
                                else:
                                    txl.ptx.ld.shared.v4.b32(
                                        b_words[0], b_words[1], b_words[2], b_words[3], b_address
                                    )
                                    txl.ptx.ld.shared.v4.b32(
                                        c_words[0], c_words[1], c_words[2], c_words[3], c_address
                                    )
                                with txl.unroll(PAIRS_PER_TILE_MEMBER) as pair:
                                    b_pair: txl.uint64 = _bf16_word_to_f32x2(b_words[pair])
                                    c_pair: txl.uint64 = _bf16_word_to_f32x2(c_words[pair])
                                    dbx_pair = txl.local_scalar("uint64")
                                    txl.ptx.mul.f32x2(
                                        dbx_pair, b_pair, txl.cuda.make_float2(dtx_value, dtx_value)
                                    )
                                    pair_index: txl.int32 = tile * PAIRS_PER_TILE_MEMBER + pair
                                    updated_state = txl.local_scalar("uint64")
                                    txl.ptx.fma.rn.f32x2(
                                        updated_state,
                                        txl.cuda.make_float2(da_value, da_value),
                                        state_values[pair_index],
                                        dbx_pair,
                                    )
                                    txl.ptx.mov.b64(state_values[pair_index], updated_state)
                                    txl.ptx.fma.rn.f32x2(out_pair, updated_state, c_pair, out_pair)

                        out_value = txl.local_scalar("float32")
                        txl.ptx["add.ftz.f32"](
                            out_value, txl.cuda.float2_x(out_pair), txl.cuda.float2_y(out_pair)
                        )
                        with txl.unroll(3) as delta_idx:
                            txl.ptx["add.ftz.f32"](
                                out_value,
                                out_value,
                                _shfl_down_f32(out_value, txl.shift_right(txl.int32(4), delta_idx)),
                            )
                        with txl.if_(member == 0), txl.then_():
                            fma_0 = txl.local_scalar("float32")
                            txl.ptx["fma.rn.ftz.f32"](fma_0, d_value, x_value, out_value)
                            txl.ptx.st.shared.b32(
                                s_out.ptr_to([out_step + dd]), txl.reinterpret(fma_0, ty="uint32")
                            )

                        txl.assign(
                            bc_step,
                            bc_step + (DSTATE_PAD if use_direct_bc_index else DSTATE_PAD // 2),
                        )
                        txl.assign(x_step, x_step + DIM)
                        txl.assign(dt_step, dt_step + 1)
                        txl.assign(out_step, out_step + DIM)

                        if HAS_INTERMEDIATE_STATES and not IS_PAD:
                            with txl.unroll(NUM_TILES) as tile:
                                member_col: txl.int32 = (
                                    tile * ELEMS_PER_TILE + member * ELEMS_PER_TILE_MEMBER
                                )
                                with txl.if_(member_col < DSTATE), txl.then_():
                                    _store_state_tile(
                                        state_values,
                                        tile * PAIRS_PER_TILE_MEMBER,
                                        random_words,
                                        tile * 8,
                                        txl.reinterpret(
                                            intermediate_step_addr
                                            + txl.cast(member_col * STATE_BYTES, "uint64"),
                                            ty=PtrType(PrimType(STATE_DTYPE), "global"),
                                        ),
                                        STATE_DTYPE=STATE_DTYPE,
                                        PAIRS_PER_TILE_MEMBER=PAIRS_PER_TILE_MEMBER,
                                        PHILOX_ROUNDS=PHILOX_ROUNDS,
                                        backend_config=backend_config,
                                    )
                            txl.assign(
                                intermediate_step_addr,
                                intermediate_step_addr
                                + txl.uint64(NHEADS * DIM * DSTATE * STATE_BYTES),
                            )

                        if UPDATE_STATE and not IS_PAD:
                            with txl.if_(step == NTOKENS - 1), txl.then_():
                                final_base: txl.int64 = state_batch * state_stride_batch + txl.cast(
                                    head * DIM * DSTATE + dd * DSTATE, "int64"
                                )
                                with txl.unroll(NUM_TILES) as tile:
                                    member_col: txl.int32 = (
                                        tile * ELEMS_PER_TILE + member * ELEMS_PER_TILE_MEMBER
                                    )
                                    with txl.if_(member_col < DSTATE), txl.then_():
                                        _store_state_tile(
                                            state_values,
                                            tile * PAIRS_PER_TILE_MEMBER,
                                            random_words,
                                            tile * 8,
                                            state.ptr_to([final_base + member_col]),
                                            STATE_DTYPE=STATE_DTYPE,
                                            PAIRS_PER_TILE_MEMBER=PAIRS_PER_TILE_MEMBER,
                                            PHILOX_ROUNDS=PHILOX_ROUNDS,
                                            backend_config=backend_config,
                                        )

                mk.give(empty_link, tl + 2, at=(state_pipe.stage,), owns=() if IS_PAD else stage_view(state_pipe.stage))
                state_pipe.advance()

            # The member-0 lanes stored the output sums; every warp stores some tokens' outputs after the rendezvous,
            # in Task `output` (a give and its take belong to different Tiles).
            mk.give(ready_link, 0, at=(0,), owns=W(s_out[:]), completion="thread")
            update_task.__exit__(None, None, None)
            output_task = mk.task("output", item)
            output_task.__enter__()
            mk.take(launcher, item, owns=output_owns())
            mk.take(ready_link, 0, at=(0, 0), owns=R(s_out[:]))
            with txl.unroll((NTOKENS + 3) // 4) as episode:
                step: txl.int32 = compute_warp + episode * 4
                with txl.if_(step < NTOKENS), txl.then_():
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
                    if DIM == 64:
                        d: txl.int32 = lane * 2
                        out_words = txl.alloc_local((2,), "uint32")
                        if NTOKENS == 1:
                            txl.ptx.ld.shared.b32(out_words[0], s_out.ptr_to([step * DIM + d]))
                            txl.ptx.ld.shared.b32(out_words[1], s_out.ptr_to([step * DIM + d + 1]))
                        else:
                            txl.ptx.ld.shared.v2.b32(
                                out_words[0], out_words[1], s_out.ptr_to([(step * DIM + d)])
                            )
                        z_bits = txl.alloc_local((2,), "uint16")
                        output_bits = txl.alloc_local((2,), "uint16")
                        if HAS_Z:
                            txl.ptx.ld.global_.v2.b16(
                                z_bits[0], z_bits[1], z.ptr_to([(z_base + d)])
                            )
                        with txl.unroll(2) as k:
                            out_value = txl.local_scalar(
                                "float32", init=txl.reinterpret(out_words[k], ty="float32")
                            )
                            if HAS_Z:
                                bf16_f32_1 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_1, txl.cast(z_bits[k], "uint16"))
                                z_value: txl.float32 = bf16_f32_1
                                sub_0 = txl.local_scalar("float32")
                                txl.ptx["sub.ftz.f32"](sub_0, txl.float32(0.0), z_value)
                                mul_4 = txl.local_scalar("float32")
                                txl.ptx["mul.ftz.f32"](mul_4, sub_0, txl.float32(_LOG2_E))
                                exp2_2 = txl.local_scalar("float32")
                                txl.ptx["ex2.approx.ftz.f32"](exp2_2, mul_4)
                                exp_neg: txl.float32 = exp2_2
                                add_1 = txl.local_scalar("float32")
                                txl.ptx["add.ftz.f32"](add_1, txl.float32(1.0), exp_neg)
                                div_0 = txl.local_scalar("float32")
                                txl.ptx["div.approx.ftz.f32"](div_0, txl.float32(1.0), add_1)
                                sigmoid: txl.float32 = div_0
                                mul_5 = txl.local_scalar("float32")
                                txl.ptx["mul.ftz.f32"](mul_5, z_value, sigmoid)
                                txl.ptx["mul.ftz.f32"](out_value, out_value, mul_5)
                            txl.ptx.cvt.rn.bf16.f32(output_bits[k], out_value)
                        txl.ptx.st.global_.v2.b16(
                            output.ptr_to([out_base + d]), output_bits[0], output_bits[1]
                        )
                    else:
                        d: txl.int32 = lane * 4
                        out_words = txl.alloc_local((4,), "uint32")
                        txl.ptx.ld.shared.v4.b32(
                            out_words[0],
                            out_words[1],
                            out_words[2],
                            out_words[3],
                            s_out.ptr_to([(step * DIM + d)]),
                        )
                        z_bits = txl.alloc_local((4,), "uint16")
                        output_bits = txl.alloc_local((4,), "uint16")
                        if HAS_Z:
                            txl.ptx.ld.global_.v4.b16(
                                z_bits[0], z_bits[1], z_bits[2], z_bits[3], z.ptr_to([(z_base + d)])
                            )
                        with txl.unroll(4) as k:
                            out_value = txl.local_scalar(
                                "float32", init=txl.reinterpret(out_words[k], ty="float32")
                            )
                            if HAS_Z:
                                bf16_f32_2 = txl.local_scalar("float32")
                                txl.ptx.cvt.f32.bf16(bf16_f32_2, txl.cast(z_bits[k], "uint16"))
                                z_value: txl.float32 = bf16_f32_2
                                sub_1 = txl.local_scalar("float32")
                                txl.ptx["sub.ftz.f32"](sub_1, txl.float32(0.0), z_value)
                                mul_6 = txl.local_scalar("float32")
                                txl.ptx["mul.ftz.f32"](mul_6, sub_1, txl.float32(_LOG2_E))
                                exp2_3 = txl.local_scalar("float32")
                                txl.ptx["ex2.approx.ftz.f32"](exp2_3, mul_6)
                                exp_neg: txl.float32 = exp2_3
                                add_2 = txl.local_scalar("float32")
                                txl.ptx["add.ftz.f32"](add_2, txl.float32(1.0), exp_neg)
                                div_1 = txl.local_scalar("float32")
                                txl.ptx["div.approx.ftz.f32"](div_1, txl.float32(1.0), add_2)
                                sigmoid: txl.float32 = div_1
                                mul_7 = txl.local_scalar("float32")
                                txl.ptx["mul.ftz.f32"](mul_7, z_value, sigmoid)
                                txl.ptx["mul.ftz.f32"](out_value, out_value, mul_7)
                            txl.ptx.cvt.rn.bf16.f32(output_bits[k], out_value)
                        txl.ptx.st.global_.v4.b16(
                            output.ptr_to([out_base + d]),
                            output_bits[0],
                            output_bits[1],
                            output_bits[2],
                            output_bits[3],
                        )
            output_task.__exit__(None, None, None)

        def loaded_inputs(tl):
            """B, C and x, which the first stage's transaction also counts."""
            return (W(first(tl, "s_b")), W(first(tl, "s_c")), W(first(tl, "s_x")))

        def load_owns(kv_group, IS_PAD):
            """The load lane: the shared B, C and x, the TMA boxes of B, C and x, and the state tile (the stages
            come from empty)."""
            owns = (
                W(s_b[:]), W(s_c[:]), W(s_x[:]),
                R((tensor_b, (0, DSTATE), (kv_group, kv_group + 1), (0, NTOKENS), (batch_i, batch_i + 1))),
                R((tensor_c, (0, DSTATE), (kv_group, kv_group + 1), (0, NTOKENS), (batch_i, batch_i + 1))),
                R((tensor_x, (0, DIM), (head, head + 1), (0, NTOKENS), (batch_i, batch_i + 1))),
            )
            if not IS_PAD:
                owns += tuple(state_rows(tl) for tl in range(NUM_TMA_LOADS))
            return owns

        def update_owns(flat_thread, IS_PAD):
            """An update thread: the ring (each stage is first returned to empty), the head's A, D and dt bias, its
            token's dt (threads below NTOKENS), the seed and cache index, s_dt and s_out."""
            b64 = txl.cast(batch_i, "int64")
            mine = txl.if_then_else(flat_thread < NTOKENS, 1, 0)
            dt_at = b64 * dt_stride_batch + txl.cast(flat_thread, "int64") * dt_stride_mtp + head
            owns = (W(s_state_words[:]), R(matrix_a[head : head + 1]), R(dt[dt_at : dt_at + mine]), W(s_dt[:]),
                    W(s_out[:]))
            if HAS_D:
                owns += (R(d_weight[head : head + 1]),)
            if HAS_DT_BIAS:
                owns += (R(dt_bias[head : head + 1]),)
            if PHILOX_ROUNDS > 0 and not IS_PAD:
                owns += (R(rand_seed[0:1]),)
            if HAS_INTERMEDIATE_STATES and not IS_PAD:
                owns += (R(intermediate_indices[batch_i : batch_i + 1]),)
            return owns

        def output_owns():
            """The head's z and outputs of every token (each warp stores some)."""
            b64 = txl.cast(batch_i, "int64")
            owns = ()
            for t in range(NTOKENS):
                out = b64 * out_stride_batch + t * out_stride_mtp + head * DIM
                owns += (W(output[out : out + DIM]),)
                if HAS_Z:
                    zb = b64 * z_stride_batch + t * z_stride_mtp + head * DIM
                    owns += (R(z[zb : zb + DIM]),)
            return owns

        def intermediate_owns(icache_idx):
            """The head's intermediate states of every token in the cache slot."""
            base = icache_idx * txl.int64(NTOKENS * NHEADS * DIM * DSTATE)
            return tuple(W(intermediate_states[base + (t * NHEADS + head) * DIM * DSTATE :
                                               base + (t * NHEADS + head + 1) * DIM * DSTATE])
                         for t in range(NTOKENS))

        def run_load(IS_PAD: txl.constexpr):
            lane: txl.int32 = txl.tid_in_role()
            kv_group: txl.int32 = head // HEADS_PER_GROUP
            with txl.if_(lane == 0), txl.then_():
                mk.take(launcher, item, owns=load_owns(kv_group, IS_PAD))
                _tma_g2s_4d(
                    s_b.ptr_to([0]), tensor_b, 0, kv_group, 0, batch_i, full_barriers.ptr_to([0])
                )
                _tma_g2s_4d(
                    s_c.ptr_to([0]), tensor_c, 0, kv_group, 0, batch_i, full_barriers.ptr_to([0])
                )
                _tma_g2s_4d(
                    s_x.ptr_to([0]), tensor_x, 0, head, 0, batch_i, full_barriers.ptr_to([0])
                )

            bcx_bytes: txl.int32 = 2 * NTOKENS * DSTATE_PAD * 2 + NTOKENS * DIM * 2
            state_pipe = txl.PipelineState(2, phase=0)
            with txl.unroll(NUM_TMA_LOADS) as tl:
                mk.take(empty_link, tl, at=(state_pipe.stage, state_pipe.phase),
                        owns=stage_view(state_pipe.stage) if not IS_PAD else W(
                            s_state_words[state_pipe.stage * (STATE_STAGE_BYTES // 4) :
                                          state_pipe.stage * (STATE_STAGE_BYTES // 4)
                                          + txl.if_then_else(tl < 2, STATE_STAGE_BYTES // 4, 0)]))
                with txl.if_(lane == 0), txl.then_():
                    if not IS_PAD:
                        # Port: the update threads read a reused stage through the generic proxy; the TMA
                        # overwrites it through the async proxy (records/flashinfer_mamba_ssu_mtp_horizontal/plan.md).
                        if NUM_TMA_LOADS > 2:
                            with txl.if_(tl >= 2), txl.then_():
                                txl.ptx.fence.proxy.async_.shared__cta()
                        _tma_g2s_4d(
                            s_state_words.ptr_to([state_pipe.stage * STATE_STAGE_WORDS]),
                            tensor_state,
                            0,
                            tl * 32,
                            head,
                            state_batch,
                            full_barriers.ptr_to([state_pipe.stage]),
                        )
                        transaction_bytes = txl.local_scalar("int32", init=STATE_STAGE_BYTES)
                        with txl.if_(tl == 0), txl.then_():
                            txl.assign(transaction_bytes, transaction_bytes + bcx_bytes)
                        mk.give(full_link, tl, at=(state_pipe.stage,), completion="target", tx=transaction_bytes,
                                owns=(stage_view(state_pipe.stage), state_rows(tl), *loaded_inputs(tl)))
                    else:
                        transaction_bytes = txl.local_scalar("int32", init=0)
                        with txl.if_(tl == 0), txl.then_():
                            txl.assign(transaction_bytes, bcx_bytes)
                        mk.give(full_link, tl, at=(state_pipe.stage,), completion="target", tx=transaction_bytes,
                                owns=loaded_inputs(tl))
                state_pipe.advance()

        with update:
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

    return selective_state_update_mtp_horizontal.func
