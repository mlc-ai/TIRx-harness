# This file is a TIRx port of code from MSA
# (https://github.com/MiniMax-AI/MSA @ 80434d7f), Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MSA sparse-attention forward combine decomposed into Tasks; see records/msa_sparse_atten_fwd_combine/plan.md."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.msa.sparse_atten_fwd_combine import (
    HEAD_DIM,
    KERNEL_META,
    K_BLOCK_SIZE,
    LN_2,
    LOG_2_E,
    NUM_THREADS,
    PERM_ROW_PAD,
    STAGES,
    TILE_M,
    WARPS,
    _TXL_DTYPES,
    _align_up,
    _partial_bytes,
)

R, W = mk.permission.R, mk.permission.W


def make_kernel(
    *,
    topk: int,
    partial_dtype: str = "float32",
    temperature: bool = False,
    output_scale: bool = False,
    seqused: bool = False,
    backend_config=None,
):
    """Trace one specialization of the combine kernel.

    The axes here are the compile-cache key the host entry uses
    (combine.py:1339-1352) minus the values production pins: head dim 128, bf16
    output, varlen, split counts present, LSE out present, ``use_pdl`` true.
    """
    if (TILE_M * topk) % NUM_THREADS != 0:
        raise ValueError(f"topk={topk} violates can_implement: (tile_m*topk) % num_threads != 0")
    partial_ty = _TXL_DTYPES[partial_dtype]
    pbytes = _partial_bytes(partial_dtype)
    # 128-bit copies: 4 fp32, 8 bf16/fp16, 16 fp8 elements per transaction, so
    # the thread grid over a k-block row and the rows per thread follow the
    # partial dtype (combine.py:112-134).
    o_elems = 16 // pbytes
    o_threads_per_row = K_BLOCK_SIZE // o_elems
    o_rows = TILE_M // (NUM_THREADS // o_threads_per_row)
    # The row group is `tidx // o_threads_per_row`: the column threads are
    # contiguous, so the shift is log2 of the threads per row (5 for fp32,
    # 4 for bf16/fp16, 3 for fp8), not log2 of the rows per group.
    o_row_shift = o_threads_per_row.bit_length() - 1
    # The output store partitions independently: 8 bf16 per 128-bit store
    # (combine.py:136-163), which is why 7a and 7b use different maps.
    out_elems = 16 // 2
    out_rows = TILE_M // (NUM_THREADS // (K_BLOCK_SIZE // out_elems))
    splits_pt = topk // (NUM_THREADS // TILE_M)
    # Byte map of SharedStorage (combine.py:383-397). sLSETemperature occupies
    # its slot unconditionally; every later offset depends on that.
    off_slse, off_slse_t = 0, topk * TILE_M * 4
    off_maxvalid = off_slse_t + topk * TILE_M * 4
    off_so = off_maxvalid + _align_up(TILE_M * 4, 128)
    off_sperm = off_so + _align_up(STAGES * TILE_M * K_BLOCK_SIZE * pbytes, 128)
    smem_total = off_sperm + _align_up(TILE_M * (K_BLOCK_SIZE + PERM_ROW_PAD) * 2, 128)
    # `min_blocks_per_mp = 3 if has_output_scale and use_pdl else 0`
    # (combine.py:1337).
    min_blocks_per_sm = 3 if output_scale else None

    OFF_SLSE, OFF_SLSE_T = off_slse, off_slse_t
    O_ELEMS, O_ROW_SHIFT, O_COL_MASK = o_elems, o_row_shift, o_threads_per_row - 1
    OUT_ELEMS = out_elems
    O_ROW_STEP = NUM_THREADS // o_threads_per_row
    OUT_ROW_STEP = NUM_THREADS // (K_BLOCK_SIZE // out_elems)
    PERM_ROW = K_BLOCK_SIZE + PERM_ROW_PAD
    SMEM_TOTAL = smem_total
    NUM_ROWS, OUT_ROWS, SPLITS_PT = o_rows, out_rows, splits_pt
    NUM_VALS = o_elems

    @txl.kernel()
    def msa_sparse_atten_fwd_combine(
        o_partial: txl.Tensor((txl.int64(),), partial_ty),
        lse_partial: txl.Tensor((txl.int64(),), "float32"),
        o_out: txl.Tensor((txl.int64(),), "bfloat16"),
        lse_out: txl.Tensor((txl.int64(),), "float32"),
        lse_temperature_partial: txl.Tensor((txl.int64(),), "float32"),
        lse_temperature_out: txl.Tensor((txl.int64(),), "float32"),
        cu_seqlens: txl.Tensor((txl.int64(),), "int32"),
        seqused_q: txl.Tensor((txl.int64(),), "int32"),
        split_counts: txl.Tensor((txl.int64(),), "int32"),
        output_scale_ptr: txl.Tensor((txl.int64(),), "float32"),
        stride_op_split: "int32",
        stride_op_q: "int32",
        stride_op_h: "int32",
        stride_lp_split: "int32",
        stride_lp_q: "int32",
        stride_o_q: "int32",
        stride_o_h: "int32",
        stride_l_q: "int32",
        stride_sc_q: "int32",
        qhead_per_kv: "int32",
        total_q: "int32",
        head_q: "int32",
        num_batches: "int32",
        head_div_mul: "int32",
        head_div_s1: "int32",
        head_div_s2: "int32",
    ):
        # ===== MSA COMBINE TRANSCRIPTION START =====
        # Grid: (ceil(seqlen*num_head / tile_m), ceil(head_dim / k_block), batch)
        # with the head axis innermost inside the flattened row index
        # (combine.py:401-418).
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(
                    (total_q * head_q + (TILE_M - 1)) // TILE_M,
                    HEAD_DIM // K_BLOCK_SIZE,
                    num_batches,
                ),
                block=WARPS * 32,
                programmatic_stream_serialization=True,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=min_blocks_per_sm),
            backend_config=backend_config,
        )

        m_block, k_block, batch = (
            txl.cuda.block_idx("x"),
            txl.cuda.block_idx("y"),
            txl.cuda.block_idx("z"),
        )
        tidx = txl.thread_id()

        # -------------------------------------------------------------------
        # Storage. One dynamic allocation carved into the source's five fields
        # at their exact byte offsets (combine.py:383-397). `sLSETemperature`
        # is allocated whether or not the temperature axis is on -- the source
        # declares it unconditionally, and every later offset depends on it.
        # -------------------------------------------------------------------
        pool = txl.smem_pool()
        raw = pool.alloc((SMEM_TOTAL,), "uint8", align=1024)
        pool.commit(SMEM_TOTAL)

        def _view(shape, dtype, byte_offset):
            return txl.decl_tensor(
                shape,
                dtype,
                data=txl.ptr_byte_offset(raw.data, byte_offset, ty=txl.Ptr(dtype, "shared.dyn")),
                scope="shared.dyn",
                align=1024,
            )

        s_lse = _view((topk * TILE_M,), "float32", OFF_SLSE)
        s_maxvalid = _view((TILE_M,), "int32", off_maxvalid)
        s_o = _view((STAGES * TILE_M * K_BLOCK_SIZE,), partial_ty, off_so)
        s_perm = _view((TILE_M * PERM_ROW,), "bfloat16", off_sperm)
        s_perm_i32 = _view((TILE_M * PERM_ROW // 2,), "uint32", off_sperm)
        if temperature:
            s_lse_t = _view((topk * TILE_M,), "float32", OFF_SLSE_T)

        # The thread decomposition the source's four tiled copies imply. These
        # are four distinct maps over the same 256 threads and they are never
        # interchanged: the staging pair walks (split, row) with order=(1, 0),
        # the read-back pair walks it with order=(0, 1), and the two epilogue
        # pairs differ again in row stride and vector width. Conflating any two
        # of them addresses real memory and fails only on some shapes.
        lse_row = txl.local_scalar("int32", init=txl.bitwise_and(tidx, 63))
        lse_split0 = txl.local_scalar("int32", init=txl.shift_right(tidx, 6))
        s2r_row = txl.local_scalar("int32", init=txl.shift_right(tidx, 2))
        s2r_split0 = txl.local_scalar("int32", init=txl.bitwise_and(tidx, 3))
        o_row0 = txl.local_scalar("int32", init=txl.shift_right(tidx, O_ROW_SHIFT))
        o_col = txl.local_scalar("int32", init=txl.bitwise_and(tidx, O_COL_MASK) * O_ELEMS)
        st_row0 = txl.local_scalar("int32", init=txl.shift_right(tidx, 4))
        st_col = txl.local_scalar("int32", init=txl.bitwise_and(tidx, 15) * OUT_ELEMS)

        def thread_outputs(q_offset, max_idx):
            """The thread's eight output columns of each of its rows and, for a split-0 thread of the first column
            block, its row's log-sum-exp (and temperature log-sum-exp)."""
            owns = ()
            for m in range(OUT_ROWS):
                idx = m_block * TILE_M + st_row0 + m * OUT_ROW_STEP
                at = txl.if_then_else(idx < max_idx,
                                      q_offset * stride_o_q + idx * HEAD_DIM + k_block * K_BLOCK_SIZE + st_col, 0)
                owns += (W(o_out[at : at + txl.if_then_else(idx < max_idx, OUT_ELEMS, 0)]),)
            idx = m_block * TILE_M + s2r_row
            stores = (txl.bitwise_or(s2r_split0, k_block) == 0) & (idx < max_idx)
            at = txl.if_then_else(stores, q_offset * stride_l_q + idx, 0)
            n = txl.if_then_else(stores, 1, 0)
            owns += (W(lse_out[at : at + n]),)
            if temperature:
                owns += (W(lse_temperature_out[at : at + n]),)
            return owns

        def _ld_u32(buf, index):
            """``ld.global.u32``, the form the reference emits for every i32
            field it reads. The reinterpret is a bitcast and costs nothing."""
            raw = txl.local_scalar("uint32")
            txl.ptx.ld.global_.u32(raw, buf.ptr_to([index]))
            return txl.reinterpret(raw, ty="int32")

        # -------------------------------------------------------------------
        # Prologue: varlen bounds and the K1 dependency (combine.py:531-550).
        # -------------------------------------------------------------------
        # The varlen bounds are read before griddepcontrol.wait: no grid of the stream writes them (TIRx-harness tools/docs/megaverify/checker-design.md §3.17).
        mk.launch_available(R(cu_seqlens[:]), *((R(seqused_q[:]),) if seqused else ()))
        # One Task per CTA (row tile, column block, batch): its cp.async ring and CTA barriers stay inside it.
        launcher = mk.link()
        item = (batch * (HEAD_DIM // K_BLOCK_SIZE) + k_block) * ((total_q * head_q + (TILE_M - 1)) // TILE_M) + m_block
        task = mk.task("combine", item)
        task.__enter__()
        mk.take(launcher, item, owns=(
            R(cu_seqlens[batch : batch + 2]), *((R(seqused_q[batch : batch + 1]),) if seqused else ()),
            R(o_partial[:]), R(lse_partial[:]), R(split_counts[:]), W(raw[:]),
            *((R(lse_temperature_partial[:]),) if temperature else ()),
            *((R(output_scale_ptr[0:1]),) if output_scale else ()),
        ))
        q_offset = txl.local_scalar("int32", init=_ld_u32(cu_seqlens, batch))
        seqlen = txl.local_scalar("int32")
        if seqused:
            txl.assign(seqlen, _ld_u32(seqused_q, batch))
        else:
            txl.assign(seqlen, _ld_u32(cu_seqlens, batch + 1) - q_offset)
        max_idx = txl.local_scalar("int32", init=seqlen * head_q)
        mk.take(launcher, item, owns=thread_outputs(q_offset, max_idx))

        with txl.if_(m_block * TILE_M < max_idx):
            with txl.then_():
                # The source opens this block at :547 and closes it at :1125:
                # the guard covers the WHOLE body, not just the wait. That is
                # what retires a tail CTA before it reaches any barrier, so
                # narrowing it to the wait would hang the remaining CTAs.
                txl.ptx.griddepcontrol.wait()

                def _divmod_row(idx):
                    """`decode_flat_row_idx` (combine.py:457-464).

                    The host precomputes the magic operands, so this is the reference's
                    seven-instruction sequence -- mul.hi + sub + shr + add + shr for the
                    quotient, mul.lo + sub for the remainder -- and not a `div.s32`.
                    """
                    q0 = txl.local_scalar("uint32")
                    txl.ptx.mul.hi.u32(
                        q0,
                        txl.reinterpret(idx, ty="uint32"),
                        txl.reinterpret(head_div_mul, ty="uint32"),
                    )
                    t = txl.local_scalar("uint32", init=txl.reinterpret(idx, ty="uint32") - q0)
                    t2 = txl.local_scalar(
                        "uint32",
                        init=txl.shift_right(t, txl.reinterpret(head_div_s1, ty="uint32")) + q0,
                    )
                    quot = txl.local_scalar(
                        "int32",
                        init=txl.reinterpret(
                            txl.shift_right(t2, txl.reinterpret(head_div_s2, ty="uint32")),
                            ty="int32",
                        ),
                    )
                    rem = txl.local_scalar("int32", init=idx - quot * head_q)
                    return quot, rem

                def _split_count(m_idx, head_idx, floor_div):
                    """`mSplitCounts[offset + m_idx, head_idx // qhead_per_kvhead]`.

                    Step 1's dividend is a fresh divmod remainder, known non-negative,
                    and the reference emits a bare `div.s32` there; step 2 reads its
                    dividend back from a register tensor, so the signed-floor fixup
                    survives (combine.py:642 vs :709).
                    """
                    group = (
                        txl.local_scalar("int32", init=head_idx // qhead_per_kv)
                        if floor_div
                        else txl.local_scalar("int32", init=txl.truncdiv(head_idx, qhead_per_kv))
                    )
                    return _ld_u32(split_counts, (q_offset + m_idx) * stride_sc_q + group)

                NEG_INF = txl.reinterpret(txl.uint32(0xFF800000), ty="float32")

                def _widen_words(dst, m, words):
                    """Widen a 128-bit staged partial to fp32 lanes.

                    bf16/fp16 carry 8 values per transaction and fp8 carries 16, so the
                    four staged words expand to NUM_VALS accumulator lanes. MSA moves
                    its fp8 tiles as raw bytes and converts through fp16, which is why
                    the fp8 path goes via a byte permute rather than a direct cvt
                    (combine.py:112-134 for the widths).
                    """
                    if partial_dtype in ("bfloat16", "float16"):
                        lo_op = "cvt.f32.bf16" if partial_dtype == "bfloat16" else "cvt.f32.f16"
                        for w in range(4):
                            for half in range(2):
                                half_bits = txl.local_scalar("uint16")
                                txl.ptx.mov.b16(
                                    half_bits,
                                    txl.cast(
                                        txl.bitwise_and(
                                            txl.shift_right(words[w], 16 * half), 0xFFFF
                                        ),
                                        "uint16",
                                    ),
                                )
                                txl.ptx[lo_op](dst[m * NUM_VALS + 2 * w + half], half_bits)
                    else:
                        # float8_e4m3: `cvt.rn.f16x2.e4m3x2` takes a byte PAIR and
                        # yields two halves, so four staged words are 8 conversions,
                        # not 16 with the high half thrown away.
                        for w in range(4):
                            for pair in range(2):
                                bp = txl.local_scalar("uint16")
                                txl.ptx.mov.b16(
                                    bp,
                                    txl.cast(
                                        txl.bitwise_and(
                                            txl.shift_right(words[w], 16 * pair), 0xFFFF
                                        ),
                                        "uint16",
                                    ),
                                )
                                h2 = txl.local_scalar("uint32")
                                txl.ptx["cvt.rn.f16x2.e4m3x2"](h2, bp)
                                for half in range(2):
                                    hb = txl.local_scalar("uint16")
                                    txl.ptx.mov.b16(
                                        hb,
                                        txl.cast(
                                            txl.bitwise_and(txl.shift_right(h2, 16 * half), 0xFFFF),
                                            "uint16",
                                        ),
                                    )
                                    txl.ptx["cvt.f32.f16"](
                                        dst[m * NUM_VALS + 4 * w + 2 * pair + half], hb
                                    )

                def _load_stage_vec(dst, m, stage, row):
                    """`autovec_copy(tOsO_partial[..., stage], tOrO_partial)`
                    (combine.py:939): one 128-bit shared read per staged row, widened
                    to fp32 when the partial dtype is narrower."""
                    ptr = s_o.ptr_to([stage * (TILE_M * K_BLOCK_SIZE) + row * K_BLOCK_SIZE + o_col])
                    w = [txl.local_scalar("uint32") for _ in range(4)]
                    txl.ptx.ld.shared.v4.b32(w[0], w[1], w[2], w[3], ptr)
                    if partial_dtype == "float32":
                        for v in range(4):
                            txl.assign(dst[m * NUM_VALS + v], txl.reinterpret(w[v], ty="float32"))
                    else:
                        _widen_words(dst, m, w)

                def _store_zero_vec(ptr):
                    """`tOsO_partial_cur[...].fill(0)` (combine.py:1161).

                    One 128-bit shared store of a splatted zero. The reference spells
                    it `st.shared.v4.f32` for fp32 partials and the same width for the
                    narrower ones, so the bit pattern is what varies, not the width.
                    """
                    zero = txl.local_scalar("uint32", init=txl.uint32(0))
                    txl.ptx.st.shared.v4.b32(ptr, zero, zero, zero, zero)

                # -------------------------------------------------------------------
                # Step 1: stage LSE_partial, -inf past a row's split count
                # (combine.py:636-673). One row per thread; four split slots strided
                # by four, which land 1024 bytes apart in the swizzled buffer.
                # -------------------------------------------------------------------
                def _slse_base(split_base, row):
                    """The swizzled element index of `sLSE[split_base, row]`.

                    `make_swizzle(3, 2, 3)` composed over a `(min(topk,8), 64)` atom
                    (combine.py:208-222): an XOR on bits 2..4 of the row-major index,
                    which the export computes as
                    `(((tid >> 3) & 28) ^ (tid & 252)) | (tid & 3)` for the staging map.
                    """
                    flat = split_base * TILE_M + row
                    # `offset ^= ((offset >> 5) & 7) << 2`. The export spells this as
                    # `(flat & 252) ^ ((flat >> 3) & 28)` because its two uses have
                    # `flat < 256`; written that way it silently drops bits 8 and above,
                    # which is wrong for step 6, whose split index is absolute and
                    # reaches topk-1. The XOR only touches bits 2..4, so this form
                    # agrees with the export everywhere the export applies.
                    return txl.bitwise_xor(
                        flat, txl.shift_left(txl.bitwise_and(txl.shift_right(flat, 5), 7), 2)
                    )

                idx1 = txl.local_scalar("int32", init=m_block * TILE_M + lse_row)
                with txl.if_(idx1 < max_idx):
                    with txl.then_():
                        m_idx1, head_idx1 = _divmod_row(idx1)
                        row_count = txl.local_scalar(
                            "int32", init=_split_count(m_idx1, head_idx1, False)
                        )
                        lse_row_base = txl.local_scalar(
                            "int64",
                            init=txl.cast((q_offset + m_idx1), "int64")
                            * txl.cast(stride_lp_q, "int64")
                            + txl.cast(head_idx1, "int64"),
                        )
                        for i in range(SPLITS_PT):
                            si = lse_split0 + 4 * i
                            dst = s_lse.ptr_to([_slse_base(lse_split0, lse_row) + i * (4 * TILE_M)])
                            with txl.if_(si < row_count):
                                with txl.then_():
                                    txl.ptx["cp.async.ca.shared.global"](
                                        dst,
                                        lse_partial.ptr_to(
                                            [
                                                lse_row_base
                                                + txl.cast(si, "int64")
                                                * txl.cast(stride_lp_split, "int64")
                                            ]
                                        ),
                                        4,
                                        4,
                                    )
                                    if temperature:
                                        txl.ptx["cp.async.ca.shared.global"](
                                            s_lse_t.ptr_to(
                                                [_slse_base(lse_split0, lse_row) + i * (4 * TILE_M)]
                                            ),
                                            lse_temperature_partial.ptr_to(
                                                [
                                                    lse_row_base
                                                    + txl.cast(si, "int64")
                                                    * txl.cast(stride_lp_split, "int64")
                                                ]
                                            ),
                                            4,
                                            4,
                                        )
                                with txl.else_():
                                    txl.ptx.st.shared.u32(dst, txl.uint32(0xFF800000))
                                    if temperature:
                                        txl.ptx.st.shared.u32(
                                            s_lse_t.ptr_to(
                                                [_slse_base(lse_split0, lse_row) + i * (4 * TILE_M)]
                                            ),
                                            txl.uint32(0xFF800000),
                                        )
                    with txl.else_():
                        for i in range(SPLITS_PT):
                            txl.ptx.st.shared.u32(
                                s_lse.ptr_to([_slse_base(lse_split0, lse_row) + i * (4 * TILE_M)]),
                                txl.uint32(0xFF800000),
                            )
                            if temperature:
                                txl.ptx.st.shared.u32(
                                    s_lse_t.ptr_to(
                                        [_slse_base(lse_split0, lse_row) + i * (4 * TILE_M)]
                                    ),
                                    txl.uint32(0xFF800000),
                                )
                txl.ptx.cp.async_.commit_group()

                # -------------------------------------------------------------------
                # Step 2: per-row indices, split counts and raw GMEM element pointers,
                # then prime the partial pipeline stages-1 deep (combine.py:679-739).
                # The out-of-range rows take a real predicated branch per row, with
                # the -1/0/0 defaults materialized first.
                # -------------------------------------------------------------------
                hidx = txl.alloc_local((NUM_ROWS,), "int32")
                midx = txl.alloc_local((NUM_ROWS,), "int32")
                scount = txl.alloc_local((NUM_ROWS,), "int32")
                rowptr = txl.alloc_local((NUM_ROWS,), "int64")

                for m in range(NUM_ROWS):
                    txl.assign(hidx[m], txl.int32(-1))
                    txl.assign(midx[m], txl.int32(0))
                    txl.assign(scount[m], txl.int32(0))
                    txl.assign(rowptr[m], txl.int64(0))
                    idx2 = txl.local_scalar(
                        "int32", init=m_block * TILE_M + o_row0 + m * O_ROW_STEP
                    )
                    with txl.if_(idx2 < max_idx):
                        with txl.then_():
                            q2, h2 = _divmod_row(idx2)
                            txl.assign(midx[m], q2)
                            txl.assign(hidx[m], h2)
                            txl.assign(scount[m], _split_count(q2, h2, True))
                            # `(q_offset + m_idx)*head_q*D + h*D` is identically
                            # `q_offset*head_q*D + idx*D`, because idx is exactly
                            # `m_idx*head_q + h` -- the divmod result is multiplied
                            # straight back out. Forming the address from idx keeps
                            # the seven-instruction divmod off the chain that gates
                            # this row's cp.async issue; the decomposition is still
                            # computed, because split_counts and the output store
                            # genuinely need m_idx and head_idx.
                            txl.assign(
                                rowptr[m],
                                txl.cast(q_offset, "int64") * txl.cast(stride_op_q, "int64")
                                + txl.cast(idx2, "int64") * txl.cast(HEAD_DIM, "int64")
                                + txl.cast(k_block * K_BLOCK_SIZE, "int64"),
                            )

                def _load_o_partial(split, stage):
                    """One pipeline stage (combine.py:1141-1161).

                    A live slot issues the 16-byte `cp.async.cg`; a dead one stores a
                    zero vector instead. The zero fill is what makes a ragged split
                    count safe, and it is a separate store in the reference -- not
                    cp.async's own ignore-src form.
                    """
                    for m in range(NUM_ROWS):
                        dst = s_o.ptr_to(
                            [
                                stage * (TILE_M * K_BLOCK_SIZE)
                                + (o_row0 + m * O_ROW_STEP) * K_BLOCK_SIZE
                                + o_col
                            ]
                        )
                        # The reference nests these: `if tOhidx[m] >= 0` wraps BOTH
                        # arms (combine.py:1143-1161), so a dead row gets neither the
                        # copy nor the fill. Collapsing them into a single `and`
                        # would make a dead row write 16 zero bytes the reference
                        # never writes.
                        with txl.if_(hidx[m] >= 0):
                            with txl.then_():
                                with txl.if_(split < scount[m]):
                                    with txl.then_():
                                        txl.ptx["cp.async.cg.shared.global"](
                                            dst,
                                            o_partial.ptr_to(
                                                [
                                                    rowptr[m]
                                                    + txl.cast(split, "int64")
                                                    * txl.cast(stride_op_split, "int64")
                                                    + txl.cast(o_col, "int64")
                                                ]
                                            ),
                                            16,
                                            16,
                                        )
                                    with txl.else_():
                                        _store_zero_vec(dst)

                for stage in range(STAGES - 1):
                    _load_o_partial(txl.int32(stage), stage)
                    txl.ptx.cp.async_.commit_group()

                # -------------------------------------------------------------------
                # Step 3: publish the staged LSE and read it back on the transposed
                # map (combine.py:746-757). The barrier is required because step 1
                # partitions sLSE by (split, row) and this reads it by (row, split).
                # -------------------------------------------------------------------
                txl.ptx.cp.async_.wait_group(STAGES - 1)
                txl.ptx.bar.sync(txl.uint32(0))

                lse_reg = txl.alloc_local((SPLITS_PT,), "float32")
                for i in range(SPLITS_PT):
                    txl.ptx.ld.shared.f32(
                        lse_reg[i],
                        s_lse.ptr_to([_slse_base(s2r_split0, s2r_row) + i * (4 * TILE_M)]),
                    )

                # -------------------------------------------------------------------
                # Step 4: the split reduction (combine.py:779-873). Every reduction is
                # over the four lanes t..t^3 that share a row, so each is two butterfly
                # shuffles -- laneMask 2 then 1.
                # -------------------------------------------------------------------
                def _shfl_bfly_f32(value, lane_mask):
                    out = txl.local_scalar("uint32")
                    txl.ptx.shfl_sync.bfly.b32(
                        out,
                        txl.reinterpret(value, ty="uint32"),
                        txl.uint32(lane_mask),
                        txl.uint32(31),
                        txl.uint32(0xFFFFFFFF),
                    )
                    return txl.reinterpret(out, ty="float32")

                def _shfl_bfly_i32(value, lane_mask):
                    out = txl.local_scalar("uint32")
                    txl.ptx.shfl_sync.bfly.b32(
                        out,
                        txl.reinterpret(value, ty="uint32"),
                        txl.uint32(lane_mask),
                        txl.uint32(31),
                        txl.uint32(0xFFFFFFFF),
                    )
                    return txl.reinterpret(out, ty="int32")

                # The tree over the thread's four register values is NaN-propagating.
                def _max_tree(vals):
                    """NaN-propagating pairwise max over the thread's register slots.

                    `ts2rrLSE[...].reduce(ReductionOp.MAX)` (combine.py:781-786)
                    reduces ALL of mode[1], which is `splits_pt` slots -- 1, 2, 4 or
                    8 as topk moves 4, 8, 16, 32. A tree written for four would
                    silently drop the upper half at topk 32, and only a shape with
                    more than 16 live splits would ever show it.
                    """
                    cur = list(vals)
                    while len(cur) > 1:
                        half = len(cur) // 2
                        nxt = []
                        for a in range(half):
                            out = txl.local_scalar("float32")
                            txl.ptx["max.NaN.f32"](out, cur[a], cur[a + half])
                            nxt.append(out)
                        if len(cur) % 2:
                            nxt.append(cur[-1])
                        cur = nxt
                    return cur[0]

                acc_max = _max_tree([lse_reg[i] for i in range(SPLITS_PT)])
                other2 = _shfl_bfly_f32(acc_max, 2)
                le2 = txl.local_scalar("uint32")
                txl.ptx.setp.le.f32(le2, acc_max, other2)
                nan2 = txl.local_scalar("uint32")
                txl.ptx.setp.nan.f32(nan2, other2, other2)
                pick = txl.local_scalar("float32")
                txl.ptx.selp.f32(pick, other2, acc_max, txl.ptx.pred(le2))
                step2v = txl.local_scalar("float32")
                txl.ptx.selp.f32(step2v, other2, pick, txl.ptx.pred(nan2))
                other1 = _shfl_bfly_f32(step2v, 1)
                lse_max = txl.local_scalar("float32")
                txl.ptx["max.f32"](lse_max, step2v, other1)

                # The index of the last live split, reduced through the same butterfly
                # shape but as a plain signed max.
                cand = txl.local_scalar("int32", init=txl.int32(-1))
                for i in range(SPLITS_PT):
                    live = txl.local_scalar("uint32")
                    txl.ptx.setp.neu.f32(live, lse_reg[i], NEG_INF)
                    coord = s2r_split0 + 4 * i if i else s2r_split0
                    sel = txl.local_scalar("int32")
                    txl.ptx.selp.b32(sel, coord, cand, txl.ptx.pred(live))
                    txl.assign(cand, sel)
                mv1 = _shfl_bfly_i32(cand, 2)
                mvt = txl.local_scalar("int32")
                txl.ptx["max.s32"](mvt, cand, mv1)
                mv2 = _shfl_bfly_i32(mvt, 2 - 1)
                max_valid = txl.local_scalar("int32")
                txl.ptx["max.s32"](max_valid, mvt, mv2)

                # exp2 scales. `lse_max * LOG2_E` is hoisted above the -inf select, so
                # the site carries five multiplies and not four.
                is_ninf = txl.local_scalar("uint32")
                txl.ptx.setp.eq.f32(is_ninf, lse_max, NEG_INF)
                scaled_max = txl.local_scalar("float32")
                txl.ptx["mul.f32"](scaled_max, lse_max, txl.float32(LOG_2_E))
                max_term = txl.local_scalar("float32")
                txl.ptx.selp.f32(max_term, txl.float32(0.0), scaled_max, txl.ptx.pred(is_ninf))

                lse_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                for i in range(SPLITS_PT):
                    scaled = txl.local_scalar("float32")
                    txl.ptx["mul.f32"](scaled, lse_reg[i], txl.float32(LOG_2_E))
                    arg = txl.local_scalar("float32")
                    txl.ptx["sub.f32"](arg, scaled, max_term)
                    txl.ptx.ex2.approx.ftz.f32(lse_reg[i], arg)
                    nxt = txl.local_scalar("float32")
                    txl.ptx["add.f32"](nxt, lse_sum, lse_reg[i])
                    txl.assign(lse_sum, nxt)
                sum1 = _shfl_bfly_f32(lse_sum, 2)
                sumt = txl.local_scalar("float32")
                txl.ptx["add.f32"](sumt, lse_sum, sum1)
                sum2 = _shfl_bfly_f32(sumt, 1)
                lse_sum_all = txl.local_scalar("float32")
                txl.ptx["add.f32"](lse_sum_all, sumt, sum2)

                # The source's three conditions become two compares: `sum == 0.0` and
                # `sum != sum` fuse into one unordered-equal.
                final_lse = txl.local_scalar("float32", init=NEG_INF)
                inv_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                bad_idx = txl.local_scalar("uint32")
                txl.ptx.setp.lt.s32(bad_idx, max_valid, txl.int32(0))
                bad_sum = txl.local_scalar("uint32")
                txl.ptx.setp.equ.f32(bad_sum, lse_sum_all, txl.float32(0.0))
                degenerate = txl.local_scalar("uint32")
                txl.ptx.or_.pred(degenerate, txl.ptx.pred(bad_idx), txl.ptx.pred(bad_sum))
                with txl.if_(degenerate == txl.uint32(0)):
                    with txl.then_():
                        lg = txl.local_scalar("float32")
                        txl.ptx.lg2.approx.ftz.f32(lg, lse_sum_all)
                        txl.ptx["fma.rn.f32"](final_lse, lg, txl.float32(LN_2), lse_max)
                        txl.ptx["rcp.rn.f32"](inv_sum, lse_sum_all)

                if temperature:
                    t_reg = txl.alloc_local((SPLITS_PT,), "float32")
                    for i in range(SPLITS_PT):
                        txl.ptx.ld.shared.f32(
                            t_reg[i],
                            s_lse_t.ptr_to([_slse_base(s2r_split0, s2r_row) + i * (4 * TILE_M)]),
                        )
                    t_max = _max_tree([t_reg[i] for i in range(SPLITS_PT)])
                    to2 = _shfl_bfly_f32(t_max, 2)
                    tle = txl.local_scalar("uint32")
                    txl.ptx.setp.le.f32(tle, t_max, to2)
                    tnan = txl.local_scalar("uint32")
                    txl.ptx.setp.nan.f32(tnan, to2, to2)
                    tpick = txl.local_scalar("float32")
                    txl.ptx.selp.f32(tpick, to2, t_max, txl.ptx.pred(tle))
                    tstep = txl.local_scalar("float32")
                    txl.ptx.selp.f32(tstep, to2, tpick, txl.ptx.pred(tnan))
                    to1 = _shfl_bfly_f32(tstep, 1)
                    t_max_all = txl.local_scalar("float32")
                    txl.ptx["max.f32"](t_max_all, tstep, to1)

                    t_ninf = txl.local_scalar("uint32")
                    txl.ptx.setp.eq.f32(t_ninf, t_max_all, NEG_INF)
                    t_scaled = txl.local_scalar("float32")
                    txl.ptx["mul.f32"](t_scaled, t_max_all, txl.float32(LOG_2_E))
                    t_term = txl.local_scalar("float32")
                    txl.ptx.selp.f32(t_term, txl.float32(0.0), t_scaled, txl.ptx.pred(t_ninf))
                    t_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                    for i in range(SPLITS_PT):
                        sc = txl.local_scalar("float32")
                        txl.ptx["mul.f32"](sc, t_reg[i], txl.float32(LOG_2_E))
                        ar = txl.local_scalar("float32")
                        txl.ptx["sub.f32"](ar, sc, t_term)
                        ev = txl.local_scalar("float32")
                        txl.ptx.ex2.approx.ftz.f32(ev, ar)
                        nx = txl.local_scalar("float32")
                        txl.ptx["add.f32"](nx, t_sum, ev)
                        txl.assign(t_sum, nx)
                    ts1 = _shfl_bfly_f32(t_sum, 2)
                    tst = txl.local_scalar("float32")
                    txl.ptx["add.f32"](tst, t_sum, ts1)
                    ts2 = _shfl_bfly_f32(tst, 1)
                    t_sum_all = txl.local_scalar("float32")
                    txl.ptx["add.f32"](t_sum_all, tst, ts2)

                    final_lse_t = txl.local_scalar("float32", init=NEG_INF)
                    t_bad = txl.local_scalar("uint32")
                    txl.ptx.setp.equ.f32(t_bad, t_sum_all, txl.float32(0.0))
                    t_degen = txl.local_scalar("uint32")
                    txl.ptx.or_.pred(t_degen, txl.ptx.pred(bad_idx), txl.ptx.pred(t_bad))
                    with txl.if_(t_degen == txl.uint32(0)):
                        with txl.then_():
                            tlg = txl.local_scalar("float32")
                            txl.ptx.lg2.approx.ftz.f32(tlg, t_sum_all)
                            txl.ptx["fma.rn.f32"](final_lse_t, tlg, txl.float32(LN_2), t_max_all)

                for i in range(SPLITS_PT):
                    txl.ptx["mul.f32"](lse_reg[i], lse_reg[i], inv_sum)
                # The scales overwrite the staged log-sum-exps in place; step 6 reads
                # them back on the O-partial map, which is why :907 is a barrier.
                for i in range(SPLITS_PT):
                    txl.ptx.st.shared.f32(
                        s_lse.ptr_to([_slse_base(s2r_split0, s2r_row) + i * (4 * TILE_M)]),
                        lse_reg[i],
                    )
                with txl.if_(s2r_split0 == 0):
                    with txl.then_():
                        txl.ptx.st.shared.u32(
                            s_maxvalid.ptr_to([s2r_row]), txl.reinterpret(max_valid, ty="uint32")
                        )

                # -------------------------------------------------------------------
                # Step 5: the authoritative LSE_out store (combine.py:880-898). The two
                # zero-tests are OR-fused into one compare, as at :815.
                # -------------------------------------------------------------------
                with txl.if_(txl.bitwise_or(s2r_split0, k_block) == 0):
                    with txl.then_():
                        idx5 = txl.local_scalar("int32", init=m_block * TILE_M + s2r_row)
                        with txl.if_(idx5 < max_idx):
                            with txl.then_():
                                # `(q_offset + m_idx)*head_q + h` is identically
                                # `q_offset*head_q + idx`, and these stores are the
                                # only consumers of the decomposition here, so the
                                # divmod drops out entirely.
                                txl.ptx.st.global_.f32(
                                    lse_out.ptr_to([q_offset * stride_l_q + idx5]), final_lse
                                )
                                if temperature:
                                    txl.ptx.st.global_.f32(
                                        lse_temperature_out.ptr_to([q_offset * stride_l_q + idx5]),
                                        final_lse_t,
                                    )

                # -------------------------------------------------------------------
                # Step 6: the accumulation loop over live splits (combine.py:907-953).
                # The barrier publishes both step-4 writes: the scales, which this
                # thread reads on a different row map, and sMaxValidSplit.
                # -------------------------------------------------------------------
                txl.ptx.bar.sync(txl.uint32(0))

                thr_max_valid = txl.local_scalar("int32")
                first_mv = txl.local_scalar("uint32")
                txl.ptx.ld.shared.u32(first_mv, s_maxvalid.ptr_to([o_row0]))
                txl.assign(thr_max_valid, txl.reinterpret(first_mv, ty="int32"))
                for m in range(1, NUM_ROWS):
                    mv = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.u32(mv, s_maxvalid.ptr_to([o_row0 + m * O_ROW_STEP]))
                    nxt = txl.local_scalar("int32")
                    txl.ptx["max.s32"](nxt, thr_max_valid, txl.reinterpret(mv, ty="int32"))
                    txl.assign(thr_max_valid, nxt)

                # The accumulator is zeroed in the preheader, ahead of the zero-trip
                # test, so a thread with no live split still carries zeros into step 7.
                acc = txl.alloc_local((NUM_ROWS * NUM_VALS,), "float32")
                for m in range(NUM_ROWS):
                    for v in range(NUM_VALS):
                        txl.assign(acc[m * NUM_VALS + v], txl.float32(0.0))

                stage_load = txl.local_scalar("int32", init=txl.int32(STAGES - 1))
                stage_compute = txl.local_scalar("int32", init=txl.int32(0))
                scale = txl.alloc_local((NUM_ROWS,), "float32")
                part = txl.alloc_local((NUM_ROWS * NUM_VALS,), "float32")

                with txl.serial(thr_max_valid + 1) as sp:
                    # Issue the next stage BEFORE the shared scale reads. The two
                    # are independent -- the copy is indexed by the ring cursor and
                    # the scales by the absolute split -- so putting the global
                    # transfers in flight first lets them overlap the shared-load
                    # latency instead of queueing behind it.
                    with txl.if_(sp + (STAGES - 1) <= thr_max_valid):
                        with txl.then_():
                            _load_o_partial(sp + (STAGES - 1), stage_load)
                    txl.ptx.cp.async_.commit_group()
                    for m in range(NUM_ROWS):
                        txl.ptx.ld.shared.f32(
                            scale[m], s_lse.ptr_to([_slse_base(sp, o_row0 + m * O_ROW_STEP)])
                        )
                    # Advance the ring cursor branchlessly: STAGES is a power of two
                    # and the cursor is non-negative, so `(x + 1) & (STAGES-1)`
                    # is a single instruction (combine.py:933, :940).
                    # A signed truncmod needs sign correction and a select emits
                    # a branch; both put a chain on the cursor that gates the
                    # next iteration's shared addresses, and the branch costs
                    # most on short loops (topk=4 runs at most four iterations).
                    txl.assign(stage_load, txl.bitwise_and(stage_load + 1, txl.int32(STAGES - 1)))
                    txl.ptx.cp.async_.wait_group(STAGES - 1)
                    for m in range(NUM_ROWS):
                        _load_stage_vec(part, m, stage_compute, o_row0 + m * O_ROW_STEP)
                    # Advance the ring cursor branchlessly: STAGES is a power of two
                    # and the cursor is non-negative, so `(x + 1) & (STAGES-1)`
                    # is a single instruction (combine.py:933, :940).
                    # A signed truncmod needs sign correction and a select emits
                    # a branch; both put a chain on the cursor that gates the
                    # next iteration's shared addresses, and the branch costs
                    # most on short loops (topk=4 runs at most four iterations).
                    txl.assign(
                        stage_compute, txl.bitwise_and(stage_compute + 1, txl.int32(STAGES - 1))
                    )
                    for m in range(NUM_ROWS):
                        # `setp.leu.f32` is unordered, so a NaN scale skips the row too;
                        # the `hidx >= 0` half reuses the predicate step 2 computed.
                        with txl.if_(txl.And(hidx[m] >= 0, scale[m] > txl.float32(0.0))):
                            with txl.then_():
                                for v in range(NUM_VALS):
                                    txl.ptx["fma.rn.f32"](
                                        acc[m * NUM_VALS + v],
                                        part[m * NUM_VALS + v],
                                        scale[m],
                                        acc[m * NUM_VALS + v],
                                    )

                txl.ptx.cp.async_.wait_group(0)
                txl.ptx.bar.sync(txl.uint32(0))

                # -------------------------------------------------------------------
                # Step 7a: scatter the accumulator into sO_perm in REAL column order
                # (combine.py:1011-1049). This inverts the permutation K1's STG.128
                # epilogue applied. Adjacent fake columns map to adjacent real ones, so
                # a converted bf16 pair is one 32-bit shared store.
                # -------------------------------------------------------------------
                if output_scale:
                    out_scale = txl.local_scalar("float32")
                    txl.ptx.ld.global_.f32(out_scale, output_scale_ptr.ptr_to([0]))
                    # The packed operand is loop-invariant; the reference
                    # broadcasts it once (scale_fp32p_t8 PTX:1578), not once
                    # per pair.
                    scale_pair = txl.local_scalar("uint64")
                    txl.ptx.mov.b64(scale_pair, out_scale, out_scale)

                def _fake_to_real(fake_col):
                    """Invert K1's STG.128 column permutation (copy_utils.py:861-906).

                    Three maps, selected by the PARTIAL dtype -- K1 chose the fake order
                    to get 128-bit stores out of its TMEM fragment, and the fragment
                    width is what differs. All three are the same shape: split off a
                    block, then swap a lane index with a group index inside it.
                    """
                    if partial_dtype in ("bfloat16", "float16"):
                        block, lane_w = 32, 8  # stg128_half_fake_col_to_real_col (:878)
                    elif partial_dtype == "float8_e4m3":
                        block, lane_w = 64, 16  # stg128_fp8_fake_col_to_real_col (:897)
                    else:
                        block, lane_w = 16, 4  # stg128_fake_col_to_real_col (:861)
                    nt = txl.bitwise_and(fake_col, -block)
                    inner = txl.bitwise_and(fake_col, block - 1)
                    lane = txl.truncdiv(inner, lane_w)
                    slot = txl.bitwise_and(inner, lane_w - 1)
                    group = txl.shift_right(slot, 1)
                    elem = txl.bitwise_and(slot, 1)
                    return nt + group * 8 + lane * 2 + elem

                for m in range(NUM_ROWS):
                    with txl.if_(hidx[m] >= 0):
                        with txl.then_():
                            for vp in range(NUM_VALS // 2):
                                v = 2 * vp
                                # real_col for the pair; the two halves differ only in
                                # bit 0, which is what makes them one 32-bit word.
                                real_col = _fake_to_real(o_col + v)
                                hi = acc[m * NUM_VALS + v + 1]
                                lo = acc[m * NUM_VALS + v]
                                if output_scale:
                                    # `cute.arch.mul_packed_f32x2` (combine.py:1030):
                                    # ONE packed multiply per pair. A packed f32x2
                                    # operand is a single 64-bit value, so the pair
                                    # is packed with mov.b64 and unpacked after.
                                    pk = txl.local_scalar("uint64")
                                    txl.ptx.mov.b64(pk, lo, hi)
                                    txl.ptx.mul.f32x2(pk, pk, scale_pair)
                                    scaled_hi = txl.local_scalar("float32")
                                    scaled_lo = txl.local_scalar("float32")
                                    txl.ptx.mov.b64(scaled_lo, scaled_hi, pk)
                                    hi, lo = scaled_hi, scaled_lo
                                word = txl.local_scalar("uint32")
                                txl.ptx["cvt.rn.bf16x2.f32"](word, hi, lo)
                                txl.ptx.st.shared.u32(
                                    s_perm_i32.ptr_to(
                                        [
                                            (o_row0 + m * O_ROW_STEP) * (PERM_ROW // 2)
                                            + txl.truncdiv(real_col, 2)
                                        ]
                                    ),
                                    word,
                                )

                # The re-partition point: 7a wrote sO_perm on the O-partial map, 7b
                # reads it on the output map, so every thread reads other threads' words.
                txl.ptx.bar.sync(txl.uint32(0))

                # -------------------------------------------------------------------
                # Step 7b: sO_perm -> registers -> GMEM, 128 bits at a time
                # (combine.py:1108-1125).
                # -------------------------------------------------------------------
                for m in range(OUT_ROWS):
                    row_out = st_row0 + m * OUT_ROW_STEP
                    w = [txl.local_scalar("uint32") for _ in range(4)]
                    txl.ptx.ld.shared.v4.b32(
                        w[0],
                        w[1],
                        w[2],
                        w[3],
                        s_perm_i32.ptr_to([row_out * (PERM_ROW // 2) + txl.truncdiv(st_col, 2)]),
                    )
                    idx7 = txl.local_scalar("int32", init=m_block * TILE_M + row_out)
                    with txl.if_(idx7 < max_idx):
                        with txl.then_():
                            # Same identity as the partial address and the LSE
                            # store: the decomposition is multiplied straight back
                            # out and has no other consumer here, so four divmods
                            # per thread leave the store path.
                            txl.ptx.st.global_.v4.b32(
                                o_out.ptr_to(
                                    [
                                        q_offset * stride_o_q
                                        + idx7 * HEAD_DIM
                                        + k_block * K_BLOCK_SIZE
                                        + st_col
                                    ]
                                ),
                                w[0],
                                w[1],
                                w[2],
                                w[3],
                            )
        task.__exit__(None, None, None)
        # ===== MSA COMBINE TRANSCRIPTION END =====

    return msa_sparse_atten_fwd_combine


def get_kernel(*, backend_config=None, **config):
    """Return the TIRx specialization selected by one config."""
    config.pop("label", None)
    kernel = make_kernel(
        topk=int(config["topk"]),
        partial_dtype=str(config.get("partial_dtype", "float32")),
        temperature=bool(config.get("temperature", False)),
        output_scale=bool(config.get("output_scale", False)),
        seqused=bool(config.get("seqused", False)),
        backend_config=backend_config,
    )
    return kernel.func.with_attr("global_symbol", KERNEL_META["name"])
