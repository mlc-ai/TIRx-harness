# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer one-warp recurrent-KDA decode decomposed into Tasks; see records/flashinfer_kda_decode_one_warp/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.kda.recurrent_kda_decode_one_warp import (
    DOT_REDUCTION_DUAL_ACCUM,
    HEAD_DIM,
    K_LANES,
    LOG2_E,
    NUM_TOKENS,
    VALUES_PER_THREAD,
    V_LANES,
    _add,
    _add_bf16,
    _bf16_to_f32,
    _div_rn,
    _dot8,
    _exp2,
    _f32_to_bf16,
    _fma,
    _fma_bf16,
    _load_bf16_bits,
    _load_bf16x4,
    _load_f32,
    _load_i32,
    _log2,
    _mul,
    _pack_bf16x2,
    _reduce_k_group,
    _rsqrt,
    _shfl_bfly_f32,
    _shfl_idx_f32,
    _specialization,
    _store_bf16_bits,
    _store_bf16_bits_pred,
    _store_bf16x8_words,
    _sub,
)

R, W = mk.permission.R, mk.permission.W


def _make_recurrent_kda_decode_one_warp(spec: dict[str, Any], *, backend_config=None):
    NUM_SEQS = spec["NUM_SEQS"]
    NUM_HEADS = spec["NUM_HEADS"]
    NUM_VALUE_HEADS = spec["NUM_VALUE_HEADS"]
    TILE_ROWS = spec["TILE_ROWS"]
    NUM_V_TILES = spec["NUM_V_TILES"]
    ROWS = spec["ROWS"]
    HEAD_ELEMENTS = spec["HEAD_ELEMENTS"]
    GQA_RATIO = spec["GQA_RATIO"]
    DOT_REDUCTION_SCHEDULE = spec["DOT_REDUCTION_SCHEDULE"]
    USE_LOWER_BOUND = spec["USE_LOWER_BOUND"]
    STATE_SLOT_STRIDE = spec["STATE_SLOT_STRIDE"]

    def step_owns(
        q, k, v, g, beta, state, a_log, dt_bias,
        batch_idx, value_head_idx, query_head_idx, v_offset, token_base_offset, seq_len,
        raw_slot, slot,
    ):
        """What the token step reads, and the state tile it updates in place: W when the slot is active; a
        padding row loads its q row instead of state (the repair), within its R of q."""
        token = txl.cast(txl.if_then_else(seq_len > 0, token_base_offset, txl.int32(0)), "int64")
        qk_row = (token * NUM_HEADS + txl.cast(query_head_idx, "int64")) * HEAD_DIM
        v_row = (token * NUM_VALUE_HEADS + txl.cast(value_head_idx, "int64")) * HEAD_DIM
        tile = (
            txl.cast(slot, "int64") * STATE_SLOT_STRIDE
            + txl.cast(value_head_idx, "int64") * HEAD_ELEMENTS
            + txl.cast(v_offset, "int64") * HEAD_DIM
        )
        active = txl.And(raw_slot >= 0, seq_len > 0)
        written = txl.if_then_else(active, txl.int64(TILE_ROWS * HEAD_DIM), txl.int64(0))
        head = txl.cast(query_head_idx, "int64")
        return (
            R(q[qk_row : qk_row + HEAD_DIM]),
            R(k[qk_row : qk_row + HEAD_DIM]),
            R(g[v_row : v_row + HEAD_DIM]),
            R(beta[v_row // HEAD_DIM : v_row // HEAD_DIM + 1]),
            R(v[v_row + txl.cast(v_offset, "int64") : v_row + txl.cast(v_offset, "int64") + TILE_ROWS]),
            R(a_log[head : head + 1]),
            R(dt_bias[head * HEAD_DIM : head * HEAD_DIM + HEAD_DIM]),
            W(state[tile : tile + written]),
        )

    @txl.kernel()
    def _recurrent_kda_decode_one_warp(
        q: txl.Tensor((txl.int64(),), "bfloat16"),
        k: txl.Tensor((txl.int64(),), "bfloat16"),
        v: txl.Tensor((txl.int64(),), "bfloat16"),
        g: txl.Tensor((txl.int64(),), "bfloat16"),
        beta: txl.Tensor((txl.int64(),), "bfloat16"),
        state: txl.Tensor((txl.int64(),), "bfloat16"),
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        a_log: txl.Tensor((txl.int64(),), "float32"),
        dt_bias: txl.Tensor((txl.int64(),), "float32"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int32"),
        ssm_state_indices: txl.Tensor((txl.int64(),), "int32"),
        scale: "float32",
        eps: "float32",
        lower_bound: "float32",
    ):
        # TIRX_TRANSCRIBE_START recurrent_kda_decode_one_warp
        # --- lane and CTA coordinates (recurrent_kda.py:229-246) ----------------
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=NUM_SEQS * NUM_VALUE_HEADS * NUM_V_TILES, block=1 * 32
            ),
            backend_config=backend_config,
        )
        launcher = mk.link()

        bidx = txl.cta_id()
        tidx_axis = txl.thread_id()
        tidx = txl.local_scalar("int32")
        v_tile_idx = txl.local_scalar("int32")
        bh = txl.local_scalar("int32")
        value_head_idx = txl.local_scalar("int32")
        batch_idx = txl.local_scalar("int32")
        query_head_idx = txl.local_scalar("int32")
        v_offset = txl.local_scalar("int32")
        k_lane = txl.local_scalar("int32")
        v_lane = txl.local_scalar("int32")
        txl.assign(
            tidx, txl.cast(txl.bitwise_and(txl.cast(tidx_axis, "uint32"), txl.uint32(31)), "int32")
        )
        txl.assign(v_tile_idx, bidx % NUM_V_TILES)
        txl.assign(bh, bidx // NUM_V_TILES)
        txl.assign(value_head_idx, bh % NUM_VALUE_HEADS)
        txl.assign(batch_idx, bh // NUM_VALUE_HEADS)
        txl.assign(query_head_idx, value_head_idx // GQA_RATIO)
        txl.assign(v_offset, v_tile_idx * TILE_ROWS)
        txl.assign(k_lane, tidx % K_LANES)
        txl.assign(v_lane, tidx // K_LANES)

        global_offset = txl.local_scalar("int32")
        out_row = txl.cast((batch_idx * NUM_VALUE_HEADS + value_head_idx) * HEAD_DIM, "int64")

        def gidx(offset):
            txl.assign(global_offset, offset)
            return txl.cast(global_offset, "int64")

        # One task per CTA (one warp, one V tile of one head of one sequence). Nothing follows its last stores,
        # so the bytes stay with it until the launch ends.
        with mk.task("decode", bidx):
            mk.take(launcher, bidx, owns=(
                R(cu_seqlens[batch_idx : batch_idx + 2]),
                R(ssm_state_indices[batch_idx * NUM_TOKENS : batch_idx * NUM_TOKENS + 1]),
                W(out[out_row + v_offset : out_row + v_offset + TILE_ROWS]),
            ))
            # --- sequence metadata (recurrent_kda.py:248-252) -----------------------
            token_base_offset = txl.local_scalar("int32")
            seq_len = txl.local_scalar("int32")
            txl.assign(token_base_offset, _load_i32(cu_seqlens, gidx(batch_idx)))
            txl.assign(seq_len, _load_i32(cu_seqlens, gidx(batch_idx + 1)) - token_base_offset)

            # --- zero-padded output prefill (recurrent_kda.py:253-255) --------------
            # Runs before the state load so inactive rows are defined even when the
            # token loop stores nothing.  Valid only because NUM_TOKENS == 1 makes the
            # token-axis index equal to batch_idx.
            with txl.if_(tidx < TILE_ROWS), txl.then_():
                _store_bf16_bits(
                    out,
                    gidx((batch_idx * NUM_VALUE_HEADS + value_head_idx) * HEAD_DIM + v_offset + tidx),
                    txl.uint16(0),
                )
            txl.cuda.warp_sync()

            # --- initial-state slot (recurrent_kda.py:257-272) ----------------------
            init_raw_slot = txl.local_scalar("int32")
            init_seq_idx = txl.local_scalar("int32")
            txl.assign(init_raw_slot, _load_i32(ssm_state_indices, gidx(batch_idx * NUM_TOKENS)))
            txl.assign(init_seq_idx, txl.max(init_raw_slot, 0))
            mk.take(launcher, bidx, owns=step_owns(
                q, k, v, g, beta, state, a_log, dt_bias,
                batch_idx, value_head_idx, query_head_idx, v_offset, token_base_offset, seq_len,
                init_raw_slot, init_seq_idx,
            ))

            # --- register storage (recurrent_kda.py:280-293); no SMEM, no mbarrier --
            h_reg = txl.alloc_local((ROWS * 8,), "float32")
            q_src = txl.alloc_local((VALUES_PER_THREAD,), "float32")
            k_src = txl.alloc_local((VALUES_PER_THREAD,), "float32")
            gate_src = txl.alloc_local((VALUES_PER_THREAD,), "float32")
            q_reg = txl.alloc_local((8,), "float32")
            k_reg = txl.alloc_local((8,), "float32")
            gate_reg = txl.alloc_local((8,), "float32")

            # --- state load (recurrent_kda.py:295-300) ------------------------------
            state_head_base = txl.local_scalar("int32")
            read_base = txl.local_scalar("int64")
            txl.assign(state_head_base, value_head_idx * HEAD_ELEMENTS + 8 * k_lane)
            txl.assign(
                read_base,
                txl.cast(init_seq_idx, "int64") * txl.cast(STATE_SLOT_STRIDE, "int64")
                + txl.cast(state_head_base, "int64"),
            )
            # Issue every row's load before widening any of them.  bench_suite times a
            # cold L2, so the figure of merit here is how many DRAM misses are in
            # flight; interleaving the widening with the loads lets each cvt chain sit
            # on the critical path of the next load.
            h_words = txl.alloc_local((4 * ROWS,), "uint32")
            # Repair: a padding row (negative slot) reads the first 16 bytes of its own q row, not slot 0's state.
            # Slot 0 may belong to an active sequence whose CTA writes it back in place, unordered with this load (a
            # data race, PTX 8.7.1); the padding row's state is unused (its output is predicated off, its write-back
            # skipped). Only the address is selected, arithmetically: a branch or a predicated load kept the other
            # inputs' loads from issuing with these (8-11% slower), a selected address does not.
            pad_row = (
                txl.cast(txl.if_then_else(seq_len > 0, token_base_offset, txl.int32(0)), "int64") * NUM_HEADS
                + txl.cast(query_head_idx, "int64")
            ) * HEAD_DIM
            pad_address = txl.local_scalar("uint64", init=txl.reinterpret(q.ptr_to([pad_row]), ty="uint64"))
            state_rows = txl.local_scalar("uint64", init=txl.cast(init_raw_slot >= 0, "uint64"))
            for j in range(ROWS):
                v_idx_l = txl.local_scalar("int32", init=v_offset + v_lane + V_LANES * j)
                txl.ptx.ld.global_.v4.b32(
                    h_words[j * 4], h_words[j * 4 + 1], h_words[j * 4 + 2], h_words[j * 4 + 3],
                    txl.reinterpret(
                        pad_address
                        + (
                            txl.reinterpret(state.ptr_to([read_base + txl.cast(v_idx_l * HEAD_DIM, "int64")]), ty="uint64")
                            - pad_address
                        ) * state_rows,
                        ty="handle",
                    ),
                )
            for j in range(ROWS):
                for pr in range(4):
                    w = txl.local_scalar("uint32", init=h_words[j * 4 + pr])
                    txl.ptx.mov.b32(
                        h_reg[j * 8 + 2 * pr],
                        _bf16_to_f32(txl.cast(txl.bitwise_and(w, txl.uint32(0xFFFF)), "uint16")),
                    )
                    txl.ptx.mov.b32(
                        h_reg[j * 8 + 2 * pr + 1],
                        _bf16_to_f32(txl.cast(txl.shift_right(w, txl.uint32(16)), "uint16")),
                    )

            # --- per-head gate constants (recurrent_kda.py:302-305) -----------------
            h_K_offset = txl.local_scalar("int32")
            A_log_val = txl.local_scalar("float32")
            txl.assign(h_K_offset, query_head_idx * HEAD_DIM)
            txl.assign(
                A_log_val, _exp2(_mul(_load_f32(a_log, gidx(query_head_idx)), txl.float32(LOG2_E)))
            )

            # --- loop-invariant lower-bound gate constants (recurrent_kda.py:124-127)
            # Both live inside compute_gate_value's per-i loop in the source and are
            # loop-invariant, so they are hoisted here.  The neg is folded into the
            # negated log2(e) immediate and emits no neg.f32.
            neg_A_log2e = txl.local_scalar("float32")
            lb_log2e = txl.local_scalar("float32")
            neg_A_log_val = txl.local_scalar("float32")
            txl.assign(neg_A_log2e, txl.float32(0.0))
            txl.assign(lb_log2e, txl.float32(0.0))
            txl.assign(neg_A_log_val, txl.float32(0.0))
            if USE_LOWER_BOUND:
                txl.assign(neg_A_log2e, _mul(A_log_val, txl.float32(-LOG2_E)))
                txl.assign(lb_log2e, _mul(lower_bound, txl.float32(LOG2_E)))
            else:
                txl.assign(neg_A_log_val, _mul(A_log_val, txl.float32(-1.0)))

            # =======================================================================
            # Token loop.  NUM_TOKENS == 1, so this runs exactly once; the source keeps
            # it a loop and the port keeps the same structure.
            # =======================================================================
            for token_t in range(NUM_TOKENS):
                # --- slot / activity resolution (recurrent_kda.py:321-332) ---------
                # The source reloads gSsmStateIndices here (:323) and re-clamps at :329.
                # At NUM_TOKENS == 1 both index the same element as the prologue, and the
                # CuTe compiler CSEs them into a single ld.global.b32 + max.s32.  Our PTX
                # helpers are opaque inline asm, so CSE cannot fire across them; reusing
                # the prologue values reproduces the source's *emitted* code exactly.
                raw_slot = txl.local_scalar("int32")
                has_token = txl.local_scalar("int32")
                is_active = txl.local_scalar("int32")
                token_offset = txl.local_scalar("int32")
                seq_idx = txl.local_scalar("int32")
                txl.assign(raw_slot, init_raw_slot)
                txl.assign(has_token, txl.cast(token_t < seq_len, "int32"))
                txl.assign(is_active, txl.cast(txl.cast(raw_slot >= 0, "int32") * has_token, "int32"))
                txl.assign(
                    token_offset,
                    txl.if_then_else(token_t < seq_len, token_base_offset + token_t, txl.int32(0)),
                )
                txl.assign(seq_idx, init_seq_idx)

                # --- per-head views and beta (recurrent_kda.py:333-346) ------------
                q_base = txl.local_scalar("int32")
                v_base = txl.local_scalar("int32")
                beta_val = txl.local_scalar("float32")
                txl.assign(q_base, (token_offset * NUM_HEADS + query_head_idx) * HEAD_DIM)
                txl.assign(v_base, (token_offset * NUM_VALUE_HEADS + value_head_idx) * HEAD_DIM)
                txl.assign(
                    beta_val,
                    _bf16_to_f32(
                        _load_bf16_bits(beta, gidx(token_offset * NUM_VALUE_HEADS + value_head_idx))
                    ),
                )

                # --- q/k/gate vector loads (recurrent_kda.py:353-358) --------------
                q_bits = _load_bf16x4(q, gidx(q_base + VALUES_PER_THREAD * tidx))
                k_bits = _load_bf16x4(k, gidx(q_base + VALUES_PER_THREAD * tidx))
                gate_bits = _load_bf16x4(g, gidx(v_base + VALUES_PER_THREAD * tidx))

                # --- V load, hoisted only at TILE_ROWS == 16 (recurrent_kda.py:359-364)
                v_loaded = txl.local_scalar("float32", init=txl.float32(0.0))
                if TILE_ROWS == 16:
                    with txl.if_(tidx < TILE_ROWS), txl.then_():
                        txl.assign(
                            v_loaded, _bf16_to_f32(_load_bf16_bits(v, gidx(v_base + v_offset + tidx)))
                        )

                # --- gate + q/k conversion (recurrent_kda.py:366-380, :88-148) -----
                for i in range(VALUES_PER_THREAD):
                    k_idx = txl.local_scalar("int32")
                    g_val = txl.local_scalar("float32")
                    txl.assign(k_idx, tidx * VALUES_PER_THREAD + i)
                    txl.ptx.mov.b32(q_src[i], _bf16_to_f32(q_bits[i]))
                    txl.ptx.mov.b32(k_src[i], _bf16_to_f32(k_bits[i]))
                    txl.assign(
                        g_val, _add_bf16(gate_bits[i], _load_f32(dt_bias, gidx(h_K_offset + k_idx)))
                    )
                    if USE_LOWER_BOUND:
                        denom = txl.local_scalar("float32")
                        txl.assign(denom, _add(txl.float32(1.0), _exp2(_mul(neg_A_log2e, g_val))))
                        txl.ptx.mov.b32(gate_src[i], _exp2(_div_rn(lb_log2e, denom)))
                    else:
                        exp_g = txl.local_scalar("float32")
                        log2_v = txl.local_scalar("float32")
                        txl.assign(exp_g, _exp2(_mul(g_val, txl.float32(LOG2_E))))
                        txl.assign(log2_v, _log2(_add(txl.float32(1.0), exp_g)))
                        txl.ptx.mov.b32(gate_src[i], _exp2(_mul(neg_A_log_val, log2_v)))

                # --- q/k sum of squares (recurrent_kda.py:382-404) -----------------
                q_sum_sq = txl.local_scalar("float32")
                k_sum_sq = txl.local_scalar("float32")
                txl.assign(q_sum_sq, txl.float32(0.0))
                txl.assign(k_sum_sq, txl.float32(0.0))
                if DOT_REDUCTION_SCHEDULE == DOT_REDUCTION_DUAL_ACCUM:
                    txl.assign(
                        q_sum_sq,
                        _add(
                            _fma_bf16(q_bits[2], q_bits[2], _mul(q_src[0], q_src[0])),
                            _fma_bf16(q_bits[3], q_bits[3], _mul(q_src[1], q_src[1])),
                        ),
                    )
                    txl.assign(
                        k_sum_sq,
                        _add(
                            _fma_bf16(k_bits[2], k_bits[2], _mul(k_src[0], k_src[0])),
                            _fma_bf16(k_bits[3], k_bits[3], _mul(k_src[1], k_src[1])),
                        ),
                    )
                else:
                    txl.assign(
                        q_sum_sq,
                        _add(
                            _fma_bf16(q_bits[0], q_bits[0], _mul(q_src[1], q_src[1])),
                            _fma_bf16(q_bits[2], q_bits[2], _mul(q_src[3], q_src[3])),
                        ),
                    )
                    txl.assign(
                        k_sum_sq,
                        _add(
                            _fma_bf16(k_bits[0], k_bits[0], _mul(k_src[1], k_src[1])),
                            _fma_bf16(k_bits[2], k_bits[2], _mul(k_src[3], k_src[3])),
                        ),
                    )

                # --- full-warp butterfly (recurrent_kda.py:405-411) ----------------
                for off_i in range(5):
                    shift = txl.local_scalar("int32", init=txl.shift_right(txl.int32(16), off_i))
                    txl.assign(q_sum_sq, _add(q_sum_sq, _shfl_bfly_f32(q_sum_sq, shift)))
                    txl.assign(k_sum_sq, _add(k_sum_sq, _shfl_bfly_f32(k_sum_sq, shift)))

                # --- scale factors (recurrent_kda.py:413-417) ----------------------
                q_scale_factor = txl.local_scalar("float32")
                k_scale_factor = txl.local_scalar("float32")
                txl.assign(q_scale_factor, _mul(_rsqrt(_add(q_sum_sq, eps)), scale))
                txl.assign(k_scale_factor, _rsqrt(_add(k_sum_sq, eps)))

                # --- broadcast the load view into the k_lane view (:418-436) -------
                for i in range(8):
                    source_lane = txl.local_scalar(
                        "int32", init=V_LANES * k_lane + i // VALUES_PER_THREAD
                    )
                    txl.ptx.mov.b32(
                        q_reg[i],
                        _mul(_shfl_idx_f32(q_src[i % VALUES_PER_THREAD], source_lane), q_scale_factor),
                    )
                    txl.ptx.mov.b32(
                        k_reg[i],
                        _mul(_shfl_idx_f32(k_src[i % VALUES_PER_THREAD], source_lane), k_scale_factor),
                    )
                    txl.ptx.mov.b32(
                        gate_reg[i], _shfl_idx_f32(gate_src[i % VALUES_PER_THREAD], source_lane)
                    )

                # --- late V load for the other schedules (recurrent_kda.py:437-439)
                if TILE_ROWS != 16:
                    with txl.if_(tidx < TILE_ROWS), txl.then_():
                        txl.assign(
                            v_loaded, _bf16_to_f32(_load_bf16_bits(v, gidx(v_base + v_offset + tidx)))
                        )

                # --- sequential rank-1 recurrence (recurrent_kda.py:440-460) -------
                for j in range(ROWS):
                    for i in range(8):
                        txl.ptx.mov.b32(h_reg[j * 8 + i], _mul(h_reg[j * 8 + i], gate_reg[i]))

                    pred = txl.local_scalar("float32")
                    v_idx = txl.local_scalar("int32")
                    v_val = txl.local_scalar("float32")
                    delta = txl.local_scalar("float32")
                    out_val = txl.local_scalar("float32")
                    txl.assign(
                        pred, _reduce_k_group(_dot8(h_reg, j * 8, k_reg, DOT_REDUCTION_SCHEDULE))
                    )
                    txl.assign(v_idx, v_offset + v_lane + V_LANES * j)
                    txl.assign(v_val, _shfl_idx_f32(v_loaded, v_lane + V_LANES * j))
                    txl.assign(delta, _mul(_sub(v_val, pred), beta_val))

                    for i in range(8):
                        txl.ptx.mov.b32(h_reg[j * 8 + i], _fma(k_reg[i], delta, h_reg[j * 8 + i]))

                    txl.assign(
                        out_val, _reduce_k_group(_dot8(h_reg, j * 8, q_reg, DOT_REDUCTION_SCHEDULE))
                    )

                    _store_bf16_bits_pred(
                        out,
                        gidx(v_base + v_idx),
                        _f32_to_bf16(out_val),
                        txl.And(is_active != 0, k_lane == j),
                    )

                # --- state writeback (recurrent_kda.py:462-469) --------------------
                # The source rebinds h_out to seq_idx at :463.  At NUM_TOKENS == 1 that
                # is the same slot the prologue loaded from, and a negative slot cannot
                # reach here because it clears is_active (:327).
                with txl.if_(is_active != 0), txl.then_():
                    write_base = txl.local_scalar(
                        "int64",
                        init=txl.cast(seq_idx, "int64") * txl.cast(STATE_SLOT_STRIDE, "int64")
                        + txl.cast(state_head_base, "int64"),
                    )
                    for j in range(ROWS):
                        v_idx_w = txl.local_scalar("int32", init=v_offset + v_lane + V_LANES * j)
                        words = txl.alloc_local((4,), "uint32")
                        for pair in range(4):
                            txl.ptx.mov.b32(
                                words[pair],
                                _pack_bf16x2(h_reg[j * 8 + 2 * pair + 1], h_reg[j * 8 + 2 * pair]),
                            )
                        _store_bf16x8_words(
                            state, write_base + txl.cast(v_idx_w * HEAD_DIM, "int64"), words
                        )

    return _recurrent_kda_decode_one_warp.func


def get_kernel(*, backend_config=None, **kwargs: Any):
    """Return the specialized one-warp recurrent-KDA decode PrimFunc."""
    return _make_recurrent_kda_decode_one_warp(_specialization(kwargs), backend_config=backend_config)
