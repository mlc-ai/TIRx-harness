# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer grouped-CTA recurrent-KDA decode decomposed into Tasks; see records/flashinfer_kda_decode_grouped/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.kda.recurrent_kda_decode_grouped import (
    GATE_MODE_PRECOMPUTED,
    GATE_MODE_SOFTPLUS,
    HEAD_DIM,
    L2_EPS,
    LOG2_E,
    VSPLIT,
    _add,
    _add_bf16,
    _bf16_to_f32,
    _exp2,
    _f32_to_bf16,
    _fma_bf16,
    _ks_join,
    _ld_shared_b32,
    _ld_shared_granule,
    _load_bf16_bits,
    _load_f32,
    _load_i32,
    _mul,
    _neg,
    _pack_bf16x2,
    _pack_f32x2,
    _rcp_rn,
    _rsqrt_no_ftz,
    _softplus,
    _specialization,
    _st_global_granule_no_alloc,
    _st_shared_f32,
    _st_shared_f32_pred,
    _store_bf16_bits,
    _store_bf16_bits_pred,
    _sub_bf16,
    _vadd,
    _vmul,
    _warp_reduce_sum,
)

R, W = mk.permission.R, mk.permission.W


def _make_recurrent_kda_decode_grouped(spec: dict[str, Any], *, backend_config=None):
    """Trace the grouped recurrence with K-owned launch and shared storage."""
    NUM_SEQS = spec["NUM_SEQS"]
    NUM_TOKENS = spec["NUM_TOKENS"]
    NUM_HEADS = spec["NUM_HEADS"]
    NUM_VALUE_HEADS = spec["NUM_VALUE_HEADS"]
    RATIO = spec["RATIO"]
    KS = spec["KS"]
    G = spec["G"]
    CPB = spec["CPB"]
    NT = spec["NT"]
    EPT = spec["EPT"]
    SW = spec["SW"]
    NUM_WARPS = spec["NUM_WARPS"]
    GATE_MODE = spec["GATE_MODE"]

    def tile(state, slot, hv, vz, present):
        """The CTA's rows of one state slot's head: [0, 0) when not ``present``."""
        lo = (
            txl.cast(slot, "int64") * STATE_SLOT_STRIDE
            + txl.cast(hv, "int64") * (HEAD_DIM * HEAD_DIM)
            + txl.cast(vz, "int64") * (CPB * HEAD_DIM)
        )
        lo = txl.if_then_else(present, lo, txl.int64(0))
        return state[lo : lo + txl.if_then_else(present, txl.int64(CPB * HEAD_DIM), txl.int64(0))]

    def row(buffer, start, length, present=True):
        lo = txl.if_then_else(present, txl.cast(start, "int64"), txl.int64(0))
        return buffer[lo : lo + txl.if_then_else(present, txl.int64(length), txl.int64(0))]
    STATE_SLOT_STRIDE = spec["STATE_SLOT_STRIDE"]
    QK_ELEMENTS = spec["QK_ELEMENTS"]
    V_ELEMENTS = spec["V_ELEMENTS"]
    BETA_ELEMENTS = spec["BETA_ELEMENTS"]
    STATE_ELEMENTS = spec["STATE_ELEMENTS"]
    A_LOG_ELEMENTS = spec["A_LOG_ELEMENTS"]
    DT_BIAS_ELEMENTS = spec["DT_BIAS_ELEMENTS"]
    CU_ELEMENTS = spec["CU_ELEMENTS"]
    SSM_IDX_ELEMENTS = spec["SSM_IDX_ELEMENTS"]
    NAT_ELEMENTS = spec["NAT_ELEMENTS"]

    @txl.kernel()
    def _recurrent_kda_decode_grouped(
        q: txl.Tensor((QK_ELEMENTS,), "bfloat16"),
        k: txl.Tensor((QK_ELEMENTS,), "bfloat16"),
        v: txl.Tensor((V_ELEMENTS,), "bfloat16"),
        g: txl.Tensor((V_ELEMENTS,), "bfloat16"),
        beta: txl.Tensor((BETA_ELEMENTS,), "bfloat16"),
        a_log: txl.Tensor((A_LOG_ELEMENTS,), "float32"),
        dt_bias: txl.Tensor((DT_BIAS_ELEMENTS,), "float32"),
        cu: txl.Tensor((CU_ELEMENTS,), "int32"),
        ssm_idx: txl.Tensor((SSM_IDX_ELEMENTS,), "int32"),
        nat: txl.Tensor((NAT_ELEMENTS,), "int32"),
        state: txl.Tensor((STATE_ELEMENTS,), "bfloat16"),
        out: txl.Tensor((V_ELEMENTS,), "bfloat16"),
        q_total: "int32",
        g_stride_q: "int32",
        state_slot_stride: "int64",
        scale: "float32",
        lower_bound: "float32",
    ):
        # TIRX_TRANSCRIBE_START recurrent_kda_decode_grouped
        # --- CTA and thread coordinates (recurrent_kda.py:512-524) -------------
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(NUM_VALUE_HEADS, NUM_SEQS, VSPLIT), block=NUM_WARPS * 32
            ),
            backend_config=backend_config,
        )
        launcher = mk.link()

        hv, n, vz = txl.cta_id()
        tid = txl.thread_id()
        lane = txl.lane_id()
        wid = txl.warp_id()
        h = txl.local_scalar("int32")
        d = txl.local_scalar("int32")
        txl.assign(h, hv // RATIO)
        txl.assign(d, tid % HEAD_DIM)  # phase-A element base
        if NUM_TOKENS == 1:
            # Single-use coordinates are cheaper as expressions: materializing
            # them extends their live range across phase A on the decode shape.
            v_idx: txl.int32 = vz * CPB + tid // KS
            part: txl.int32 = tid % KS
        else:
            # The recurrent loop reuses both coordinates for every token.
            # Compute them once rather than rebuilding their address DAG.
            v_idx_local = txl.local_scalar("int32")
            part_local = txl.local_scalar("int32")
            txl.assign(v_idx_local, vz * CPB + tid // KS)
            txl.assign(part_local, tid % KS)
            v_idx: txl.int32 = v_idx_local
            part: txl.int32 = part_local

        # --- shared memory (recurrent_kda.py:526-541) --------------------------
        # The pool is the single owner of type, layout, offsets, and total size.
        smem = txl.smem_pool()
        s_eg = smem.alloc((NUM_TOKENS * HEAD_DIM,), "float32", align=16)
        s_kr = smem.alloc((NUM_TOKENS * HEAD_DIM,), "float32", align=16)
        s_qr = smem.alloc((NUM_TOKENS * HEAD_DIM,), "float32", align=16)
        s_red = smem.alloc((NUM_TOKENS * 16,), "float32", align=16)

        # One task per CTA (one value head, one sequence, one V split). Nothing follows its last stores, so
        # the bytes stay with it until the launch ends.
        cta_item = (n * NUM_VALUE_HEADS + hv) * VSPLIT + vz
        with mk.task("decode", cta_item):
            meta = (R(cu[n : n + 2]), R(ssm_idx[n * NUM_TOKENS : n * NUM_TOKENS + NUM_TOKENS]))
            if NUM_TOKENS > 1:
                meta += (R(nat[n : n + 1]),)
            mk.take(launcher, cta_item, owns=meta)
            # --- row bounds (recurrent_kda.py:543-544) -----------------------------
            token_base: txl.int32 = _load_i32(cu, n)
            seq_len: txl.int32 = _load_i32(cu, n + 1) - token_base

            # --- initial checkpoint slot (recurrent_kda.py:551-560) ----------------
            # `nat` is read only for T > 1; SGLang never supplies it, so FlashInfer
            # substitutes a cached ones vector and `ic` collapses to 0.
            ic: txl.int32 = 0
            if NUM_TOKENS > 1:
                ic = txl.min(txl.max(_load_i32(nat, n) - 1, 0), NUM_TOKENS - 1)
            raw0: txl.int32 = _load_i32(ssm_idx, n * NUM_TOKENS + ic)
            slot0: txl.int32 = txl.max(raw0, 0)
            step = (
                R(a_log[h : h + 1]),
                R(dt_bias[h * HEAD_DIM : h * HEAD_DIM + HEAD_DIM]),
                W(s_eg[:]), W(s_kr[:]), W(s_qr[:]), W(s_red[:]),
                # slot0's tile: W when token ic updates it, R when its row is empty, none for padding (the repair:
                # padding reads its first token's q row instead)
                W(tile(state, slot0, hv, vz, txl.And(raw0 >= 0, ic < seq_len))),
                R(tile(state, slot0, hv, vz, txl.And(raw0 >= 0, ic >= seq_len))),
            )
            for t in range(NUM_TOKENS):
                pidx_o: txl.int32 = txl.if_then_else(t < seq_len, token_base + t, 0)
                step += (
                    R(row(q, (pidx_o * NUM_HEADS + h) * HEAD_DIM, HEAD_DIM)),
                    R(row(k, (pidx_o * NUM_HEADS + h) * HEAD_DIM, HEAD_DIM)),
                    R(row(g, pidx_o * g_stride_q + hv * HEAD_DIM, HEAD_DIM)),
                    R(row(v, (pidx_o * NUM_VALUE_HEADS + hv) * HEAD_DIM + vz * CPB, CPB)),
                    R(row(beta, pidx_o * NUM_VALUE_HEADS + hv, 1)),
                    W(row(out, ((token_base + t) * NUM_VALUE_HEADS + hv) * HEAD_DIM + vz * CPB, CPB, t < seq_len)),
                )
            mk.take(launcher, cta_item, owns=step)

            # --- state load: one (8, G) granule per thread (recurrent_kda.py:562-574)
            # Element (e, gi) sits at e + gi*KS*8 + part*8, so each granule's eight
            # elements are contiguous: one 16B eviction-hinted vector load.
            head_row: txl.int32 = hv * HEAD_DIM * HEAD_DIM + v_idx * HEAD_DIM
            read_base = txl.cast(slot0, "int64") * txl.cast(STATE_SLOT_STRIDE, "int64") + txl.cast(
                head_row, "int64"
            )
            s_pairs = txl.alloc_local((4 * G,), "uint64")  # THE recurrent carry
            s_words = txl.alloc_local((4 * G,), "uint32")  # BF16 pairs, widened after the barrier
            # Repair: a padding row (negative slot) reads the first 16 bytes of its first token's q row, not slot 0's
            # state. Slot 0, where the original clamps it, may belong to an active row whose CTA writes it back in
            # place, unordered with this load (a data race, PTX 8.7.1); the padding row's state is unused. Only the
            # address is selected, arithmetically: a branch around the loads cost 8-11% (one-warp port).
            q_row0 = txl.if_then_else(0 < seq_len, token_base, 0) * NUM_HEADS + h
            pad_address = txl.local_scalar(
                "uint64", init=txl.reinterpret(q.ptr_to([txl.cast(q_row0, "int64") * HEAD_DIM]), ty="uint64")
            )
            state_rows = txl.local_scalar("uint64", init=txl.cast(raw0 >= 0, "uint64"))
            for gi in range(G):
                state_address = txl.reinterpret(
                    state.ptr_to([read_base + txl.cast(gi * KS * 8 + part * 8, "int64")]), ty="uint64"
                )
                txl.ptx["ld.global.L1::no_allocate.v4.b32"](
                    s_words[gi * 4], s_words[gi * 4 + 1], s_words[gi * 4 + 2], s_words[gi * 4 + 3],
                    txl.reinterpret(pad_address + (state_address - pad_address) * state_rows, ty="handle"),
                )

            # --- loop-invariant gate constants (recurrent_kda.py:576-586) ----------
            av: txl.float32 = txl.float32(1.0)
            if GATE_MODE != GATE_MODE_PRECOMPUTED:
                av = _exp2(_mul(_load_f32(a_log, h), txl.float32(LOG2_E)))
            dtb = txl.alloc_local((EPT,), "float32")
            for e in range(EPT):
                txl.assign(dtb[e], _load_f32(dt_bias, h * HEAD_DIM + d + e * NT))

            # =======================================================================
            # Phase A: stage every token's gate/key/query (recurrent_kda.py:588-640)
            # Thread mapping is `d + e*NT` here, NOT the (v_idx, part) mapping below.
            # =======================================================================
            slots = txl.alloc_local((NUM_TOKENS,), "int32")
            ves = txl.alloc_local((NUM_TOKENS,), "uint16")  # stays BF16 until :681
            bbs = txl.alloc_local((NUM_TOKENS,), "float32")

            # Issue every token's global loads before consuming any of them.  With a
            # cold L2 -- which is what bench_suite measures, and what an inference
            # server sees -- the kernel is bound by how many DRAM misses are in flight,
            # not by instruction count.  Loading and consuming one token at a time keeps
            # only EPT*3+2 requests outstanding; hoisting all T tokens keeps T times as
            # many.
            q_bits = txl.alloc_local((NUM_TOKENS * EPT,), "uint16")
            k_bits = txl.alloc_local((NUM_TOKENS * EPT,), "uint16")
            g_bits = txl.alloc_local((NUM_TOKENS * EPT,), "uint16")
            b_bits = txl.alloc_local((NUM_TOKENS,), "uint16")
            for t in range(NUM_TOKENS):
                txl.assign(slots[t], _load_i32(ssm_idx, n * NUM_TOKENS + t))
                # Out-of-row tokens clamp to token 0 so the loads stay in bounds; the
                # value is discarded by the `active` predicate in phase B.
                pidx: txl.int32 = txl.if_then_else(t < seq_len, token_base + t, 0)
                txl.assign(ves[t], _load_bf16_bits(v, (pidx * NUM_VALUE_HEADS + hv) * HEAD_DIM + v_idx))
                txl.assign(b_bits[t], _load_bf16_bits(beta, pidx * NUM_VALUE_HEADS + hv))
                for e in range(EPT):
                    de_l: txl.int32 = d + e * NT
                    txl.assign(
                        q_bits[t * EPT + e],
                        _load_bf16_bits(q, (pidx * NUM_HEADS + h) * HEAD_DIM + de_l),
                    )
                    txl.assign(
                        k_bits[t * EPT + e],
                        _load_bf16_bits(k, (pidx * NUM_HEADS + h) * HEAD_DIM + de_l),
                    )
                    txl.assign(
                        g_bits[t * EPT + e],
                        _load_bf16_bits(g, pidx * g_stride_q + hv * HEAD_DIM + de_l),
                    )
            if NUM_TOKENS > 1:
                written = ()
                for t in range(NUM_TOKENS):
                    if t != 0:
                        written += (W(tile(state, slots[t], hv, vz, txl.And(slots[t] >= 0, t < seq_len))),)
                mk.take(launcher, cta_item, owns=written)
            for t in range(NUM_TOKENS):
                txl.assign(bbs[t], _bf16_to_f32(b_bits[t]))

                sqp: txl.float32 = txl.float32(0.0)
                skp: txl.float32 = txl.float32(0.0)
                for e in range(EPT):
                    de: txl.int32 = d + e * NT
                    qe = q_bits[t * EPT + e]
                    ke = k_bits[t * EPT + e]
                    ge = g_bits[t * EPT + e]

                    # The L2 partials consume the raw BF16 registers.
                    sqp = _fma_bf16(qe, qe, sqp)
                    skp = _fma_bf16(ke, ke, skp)

                    x: txl.float32 = _add_bf16(ge, dtb[e])
                    gate: txl.float32 = txl.float32(0.0)
                    if GATE_MODE == GATE_MODE_SOFTPLUS:
                        gate = _mul(_softplus(x), _neg(av))
                    else:
                        # The negation is its own instruction; it is not folded into a
                        # negative LOG2_E constant (recurrent_kda.py:623-627).
                        sig_e = _exp2(_mul(_mul(av, _neg(x)), txl.float32(LOG2_E)))
                        gate = _mul(lower_bound, _rcp_rn(_add(sig_e, txl.float32(1.0))))

                    # The staged key/query are the RAW values; L2 normalization is a
                    # scalar factor applied in phase B.  They convert here because the
                    # staging planes are FP32.
                    _st_shared_f32(s_eg, t * HEAD_DIM + de, _exp2(_mul(gate, txl.float32(LOG2_E))))
                    _st_shared_f32(s_kr, t * HEAD_DIM + de, _bf16_to_f32(ke))
                    _st_shared_f32(s_qr, t * HEAD_DIM + de, _bf16_to_f32(qe))

                # Full 32-lane butterfly, five rounds, DESCENDING offsets: the source's
                # warp_reduction_sum halves a group width.  FP32 addition is not
                # associative and the checkpoints must be exact, so the order matters.
                sqp = _warp_reduce_sum(sqp)
                skp = _warp_reduce_sum(skp)
                publish = txl.And(lane == 0, wid < SW)
                _st_shared_f32_pred(s_red, t * 16 + wid, sqp, publish)
                _st_shared_f32_pred(s_red, t * 16 + 8 + wid, skp, publish)

            # The ONLY barrier: it separates the two thread-index mappings.
            txl.cuda.cta_sync()

            # Nothing in phase A reads the state, so this placement reaches only
            # scheduling: same op, same extent, same instruction, same dependence order
            # as widening at the load site.  It is worth 15-20% on the T = 1 decode
            # shapes (dec_hv16_b4 0.855 -> 1.06-1.09 measured on a clock-verified GPU)
            # and is within run-to-run noise on every T > 1 shape, so it is
            # unconditional.  It used to sit behind a `T <= 2` constexpr because before
            # phase A issued all T tokens' loads up front it cost 2-3% at T = 8; that
            # cost is gone, and with it the boundary.
            for gi in range(G):
                for pr in range(4):
                    w = s_words[gi * 4 + pr]
                    lo = _bf16_to_f32(txl.cast(w, "uint16"))
                    hi = _bf16_to_f32(txl.cast(txl.shift_right(w, txl.uint32(16)), "uint16"))
                    txl.assign(s_pairs[gi * 4 + pr], _pack_f32x2(lo, hi))

            # =======================================================================
            # Phase B: sequential recurrence over the tokens (recurrent_kda.py:645-717)
            # =======================================================================
            kreg = txl.alloc_local((4 * G,), "uint64")  # keys, loaded in pass 1, reused in pass 2
            pvec = txl.alloc_local((4,), "uint64")
            ovec = txl.alloc_local((4,), "uint64")
            pf = txl.alloc_local((8,), "float32")
            words_w = txl.alloc_local((4,), "uint32")

            for t in range(NUM_TOKENS):
                slot: txl.int32 = slots[t]
                in_row = t < seq_len
                active = txl.And(in_row, slot >= 0)
                with txl.if_(active):
                    with txl.then_():
                        pidx_b: txl.int32 = token_base + t
                        base_t: txl.int32 = t * HEAD_DIM + part * 8

                        # ---- L2 factors (recurrent_kda.py:657-664); eps is hardcoded ----
                        sqt: txl.float32 = txl.float32(0.0)
                        skt: txl.float32 = txl.float32(0.0)
                        for w in range(SW):
                            sqt = _add(sqt, _ld_shared_b32(s_red, t * 16 + w))
                            skt = _add(skt, _ld_shared_b32(s_red, t * 16 + 8 + w))
                        rk: txl.float32 = _rsqrt_no_ftz(_add(skt, txl.float32(L2_EPS)))
                        rq: txl.float32 = _mul(_rsqrt_no_ftz(_add(sqt, txl.float32(L2_EPS))), scale)

                        # ---- pass 1: decay the state, accumulate the raw prediction ----
                        # gi == 0 is peeled so pvec is initialized by a mul, not fill+add.
                        #
                        # The four granule passes are `txl.serial`, not python `range`,
                        # so the emitted CUDA keeps a real `for` over the 4*G packed
                        # pairs and nvcc unrolls it itself.  Unrolling them here
                        # instead hands ptxas one 300-instruction straight line whose
                        # 32 live carry pairs it can no longer colour in place: it
                        # inserts ~22 register-copy MOVs per token (+181 over the
                        # recurrence, 3576 vs 3392 instructions) and costs 4.4% on
                        # ver_t8_hv12_b16.  Rolled, the recurrence is MOV-free.  Only
                        # these six loops matter -- every other loop in the kernel is
                        # trace-unrolled with no effect on the schedule.
                        egp = _ld_shared_granule(s_eg, base_t)
                        krp = _ld_shared_granule(s_kr, base_t)
                        with txl.serial(4) as pr:
                            sv = _vmul(s_pairs[pr], egp[pr])
                            txl.assign(s_pairs[pr], sv)
                            txl.assign(kreg[pr], krp[pr])
                            txl.assign(pvec[pr], _vmul(krp[pr], sv))
                        with txl.serial(1, G) as gi:
                            egp = _ld_shared_granule(s_eg, base_t + gi * KS * 8)
                            krp = _ld_shared_granule(s_kr, base_t + gi * KS * 8)
                            with txl.serial(4) as pr:
                                sv = _vmul(s_pairs[gi * 4 + pr], egp[pr])
                                txl.assign(s_pairs[gi * 4 + pr], sv)
                                txl.assign(kreg[gi * 4 + pr], krp[pr])
                                # mul then add -- the source emits no fma.*.f32x2.
                                txl.assign(pvec[pr], _vadd(pvec[pr], _vmul(krp[pr], sv)))

                        # ---- balanced 8-term tree, then the KS butterfly join ----
                        for pr in range(4):
                            txl.assign(pf[2 * pr], txl.cuda.float2_x(pvec[pr]))
                            txl.assign(pf[2 * pr + 1], txl.cuda.float2_y(pvec[pr]))
                        pred: txl.float32 = _add(
                            _add(_add(pf[0], pf[1]), _add(pf[2], pf[3])),
                            _add(_add(pf[4], pf[5]), _add(pf[6], pf[7])),
                        )
                        pred = _ks_join(pred, KS)

                        # ---- delta rule (:681): rk appears TWICE, by design ----
                        deltak: txl.float32 = _mul(_mul(rk, bbs[t]), _sub_bf16(ves[t], _mul(rk, pred)))
                        dpair = _pack_f32x2(deltak, deltak)

                        # ---- pass 2: rank-1 update, accumulate the raw output ----
                        qrp = _ld_shared_granule(s_qr, base_t)
                        with txl.serial(4) as pr:
                            sv = _vadd(s_pairs[pr], _vmul(kreg[pr], dpair))
                            txl.assign(s_pairs[pr], sv)
                            txl.assign(ovec[pr], _vmul(qrp[pr], sv))
                        with txl.serial(1, G) as gi:
                            qrp = _ld_shared_granule(s_qr, base_t + gi * KS * 8)
                            with txl.serial(4) as pr:
                                sv = _vadd(s_pairs[gi * 4 + pr], _vmul(kreg[gi * 4 + pr], dpair))
                                txl.assign(s_pairs[gi * 4 + pr], sv)
                                txl.assign(ovec[pr], _vadd(ovec[pr], _vmul(qrp[pr], sv)))

                        for pr in range(4):
                            txl.assign(pf[2 * pr], txl.cuda.float2_x(ovec[pr]))
                            txl.assign(pf[2 * pr + 1], txl.cuda.float2_y(ovec[pr]))
                        o: txl.float32 = _add(
                            _add(_add(pf[0], pf[1]), _add(pf[2], pf[3])),
                            _add(_add(pf[4], pf[5]), _add(pf[6], pf[7])),
                        )
                        o = _ks_join(o, KS)

                        # ---- output store, owned by part == 0 (:698-699) ----
                        # Predicated rather than branch-guarded: inline asm is opaque to
                        # ptxas, so an `if` around an asm store can never be if-converted.
                        _store_bf16_bits_pred(
                            out,
                            (pidx_b * NUM_VALUE_HEADS + hv) * HEAD_DIM + v_idx,
                            _f32_to_bf16(_mul(o, rq)),
                            txl.cast(part == 0, "int32"),
                        )

                        # ---- BF16 checkpoint write, eviction-hinted (:702-713) ----
                        write_base = txl.cast(slot, "int64") * txl.cast(
                            STATE_SLOT_STRIDE, "int64"
                        ) + txl.cast(head_row, "int64")
                        for gi in range(G):
                            for pr in range(4):
                                txl.assign(
                                    words_w[pr],
                                    _pack_bf16x2(
                                        txl.cuda.float2_y(s_pairs[gi * 4 + pr]),
                                        txl.cuda.float2_x(s_pairs[gi * 4 + pr]),
                                    ),
                                )
                            _st_global_granule_no_alloc(
                                state, write_base + txl.cast(gi * KS * 8 + part * 8, "int64"), words_w
                            )
                    with txl.else_():
                        # Pad rows still own their output element: the host allocates `out`
                        # uninitialized because the kernel defines every slot.
                        _store_bf16_bits_pred(
                            out,
                            ((token_base + t) * NUM_VALUE_HEADS + hv) * HEAD_DIM + v_idx,
                            txl.uint16(0),
                            txl.And(in_row, part == 0),
                        )

        # --- orphan packed suffix (recurrent_kda.py:719-725) --------------------
        # Carrier tokens owned by no row.  Reachable only in the T == 1 decode
        # layout: spec mode sizes `out` as N*NUM_TOKENS while cu_seqlens must step
        # by T, so q_total == cu[n_seq] there and this loop is empty.
        with txl.if_(txl.And(txl.And(n == 0, vz == 0), tid < HEAD_DIM)), txl.then_():
            with mk.task("zero_orphans", hv):
                mk.take(launcher, hv, owns=R(cu[NUM_SEQS : NUM_SEQS + 1]))
                covered: txl.int32 = _load_i32(cu, NUM_SEQS)
                out_rows = txl.decl_tensor((spec["Q_TOTAL"], NUM_VALUE_HEADS, HEAD_DIM), "bfloat16", data=out.data)
                mk.take(launcher, hv, owns=W(out_rows[covered:q_total, hv, :]))
                with txl.serial(covered, q_total, unroll=False) as pos:
                    for e in range(EPT):
                        _store_bf16_bits(
                            out, (pos * NUM_VALUE_HEADS + hv) * HEAD_DIM + tid + e * NT, txl.uint16(0)
                        )

    return _recurrent_kda_decode_grouped


def get_kernel(*, backend_config=None, **kwargs: Any):
    """Return the specialized grouped-CTA recurrent-KDA decode PrimFunc."""
    return _make_recurrent_kda_decode_grouped(_specialization(kwargs), backend_config=backend_config).func
