# This file is a TIRx port of code from MSA
# (https://github.com/MiniMax-AI/MSA @ 80434d7f), Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MSA sparse-attention forward (split partials) decomposed into one Task per CTA; see records/msa_sparse_atten_fwd/plan.md."""

import inspect

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.msa.sparse_atten_fwd import (
    BAR_EPILOGUE,
    BAR_KV_DEQUANT_K,
    BAR_KV_DEQUANT_V,
    BAR_KV_LOAD,
    BAR_LOAD_WG,
    BAR_TMEM_ALLOC,
    DEQUANT_BATCH,
    DTYPE_MODES,
    EX2_EMU_FREQ_CAUSAL,
    EX2_EMU_START_FRG,
    HEAD_DIM,
    KERNEL_META,
    KV_LOAD_WARP_BASE,
    KV_SUBTILES,
    K_TILE,
    LN_2,
    MASK_R2P_CHUNK,
    MMA_WARP_ID,
    M_BLOCK,
    NEG_INF,
    NUM_KV_LOAD_WARPS,
    NUM_Q_LOAD_WARPS,
    NUM_REGS_OTHER,
    NUM_THREADS,
    NUM_REGS_SOFTMAX_CAUSAL,
    NUM_REGS_SOFTMAX_NONCAUSAL,
    NUM_REGS_STORE_CAUSAL,
    NUM_REGS_STORE_NONCAUSAL,
    N_BLOCK,
    O_STAGE,
    QIDX_META_STAGES,
    Q_IDX_MASK,
    Q_LOAD_WARP_BASE,
    Q_STAGE,
    Q_SUBTILES,
    SLOT_MASK,
    SLOT_SHIFT,
    SOFTMAX1_WARP_BASE,
    SOFTMAX_THREADS,
    SPLIT_P_ARRIVE,
    S_STAGE,
    TMEM_TOTAL,
    TOKENS_PER_WARP,
    TOTAL_WARPS,
    USE_GATHER4,
    WARPS_PER_GROUP,
    WARP_SIZE,
    WORK_FIELDS,
    _DTYPE_BYTES,
    _GROUPS_PER_PARITY,
    _KS_PER_STORE,
    _KV_TMA_CACHE_HINT,
    _L2_PROMOTION_256B,
    _MMA_KIND,
    _P_STORE_REP,
    _Q_TMA_CACHE_HINT,
    _STORE_LANES,
    _SWIZZLE_128B,
    _TMA_G2S_2D_CACHE,
    _TMA_G2S_3D_CACHE,
    _TMA_G2S_4D_CACHE,
    _TMA_GATHER4_2D_CACHE,
    _TMA_GATHER4_PREFETCH,
    _TMEM_LD_16,
    _TMEM_LD_32,
    _TMEM_ST,
    DEQUANT_ITERS,
    _ex2_emulation_2,
    _fake_col,
    _MMA_CHAIN,
    _MMA_K,
    _PV_A_COL_STEP,
    _PV_K_16B,
    _instr_desc,
    _issue_qk,
    _mbar_expect_tx,
    _pack_p_words,
    _packed_f32x2,
    _resolve_gather4_rows,
    _row_max_128,
    _row_sum_128,
    _scale_gather,
    _scaled_exp2_row_sum_128,
    _store_o_partial,
    _swizzle_elems,
    _tcgen05_commit,
    _tirx_dtype,
    bar_sync_named,
    ld_global_i32,
    ld_shared_f32,
    ld_shared_i32,
    st_shared_f32,
    st_shared_i32,
    uceil_div_i32,
    udiv_i32,
)

R, W, tensor_map = mk.permission.R, mk.permission.W, mk.permission.tensor_map



def _dequant_kv_linked(src, dst, take_src, give_dst, bar_id, count_raw, group_tidx, batch):
    """The original's `_dequant_kv`, its staging wait and its ready arrive the links' take and give (records/msa_sparse_atten_fwd/plan.md).

    Convert one staged fp8 KV tile into the bf16 tile the MMA reads.

    A strided task loop over ``n_block * (head_dim / 16)`` chunks: sixteen fp8
    in through one 128-bit shared load, sixteen bf16 out through two, with the
    reference's byte-permute conversion between them. Both tiles carry the same
    logical (kv, head_dim) indexing in this port, so K and V differ only in
    which buffers they name.

    The two forms below differ only in how the loads are scheduled, and
    ``batch`` picks between them at trace time.
    """
    if batch == 1:
        # Both warpgroups are dequantizing -- BF16 Q over FP8 KV, WG0 on K and
        # WG1 on V. Batching the loads only makes 256 threads burst into the
        # same shared memory at once, and the rolled loop measured faster. A
        # `While`, because a counted loop gets no no-unroll pragma from TVM.
        with txl.if_(count_raw > 0), txl.then_():
            take_src()
            chunks_per_row = HEAD_DIM // 16
            it = txl.alloc_local((1,), "int32")
            txl.assign(it[0], 0)
            with txl.while_(it[0] < DEQUANT_ITERS):
                task = it[0] * SOFTMAX_THREADS + group_tidx
                row = udiv_i32(task, chunks_per_row)
                chunk = task - row * chunks_per_row
                src_words = txl.alloc_local((4,), "uint32")
                txl.ptx.ld.shared.v4.b32(
                    src_words[0],
                    src_words[1],
                    src_words[2],
                    src_words[3],
                    src.ptr_to([row, chunk * 16]),
                )
                out_words = txl.alloc_local((8,), "uint32")
                # Inlined rather than factored into a helper: nesting `@txl.inline` calls
                # turns the trace-time `w`/`half` into runtime variables and the register
                # file into indexed local memory.
                #
                # Four packed e4m3 bytes become two packed bf16x2 words. Not the hardware
                # `cvt.rn.bf16x2.e4m3x2`: the reference reassembles sign and mantissa by
                # hand and lets one `fma.rn.bf16x2` against the constant 0x7b807b80 apply
                # the exponent bias, keeping the conversion on the FMA pipe (utils.py:540).
                for w in range(4):
                    for half in range(2):
                        q = txl.alloc_local((1,), "uint32")
                        mant = txl.alloc_local((1,), "uint32")
                        acc = txl.alloc_local((1,), "uint32")
                        txl.ptx.prmt.b32(q[0], src_words[w], src_words[w], txl.uint32(0x1302))
                        with txl.if_(half == 1), txl.then_():
                            txl.ptx.shl.b32(q[0], q[0], txl.uint32(8))
                        txl.ptx.and_.b32(acc[0], q[0], txl.uint32(0x80008000))
                        txl.ptx.and_.b32(mant[0], q[0], txl.uint32(0x7F007F00))
                        txl.ptx.shr.u32(mant[0], mant[0], txl.uint32(4))
                        txl.ptx.or_.b32(acc[0], acc[0], mant[0])
                        txl.ptx.fma.rn.bf16x2(
                            out_words[w * 2 + half], acc[0], txl.uint32(0x7B807B80), txl.uint32(0)
                        )
                for half in range(2):
                    txl.ptx.st.shared.v4.b32(
                        dst.ptr_to([row, chunk * 16 + half * 8]),
                        out_words[half * 4],
                        out_words[half * 4 + 1],
                        out_words[half * 4 + 2],
                        out_words[half * 4 + 3],
                    )
                txl.assign(it[0], it[0] + 1)
            txl.ptx.fence.proxy.async_.shared__cta()
            bar_sync_named(bar_id, SOFTMAX_THREADS)
            with txl.if_(group_tidx == 0), txl.then_():
                give_dst()
    else:
        # One warpgroup at work: issue a batch of loads before converting any of
        # them, so the conversion chain -- eight dependent integer ops before
        # the FMA -- stops sitting on the critical path of the next load.
        staged = txl.alloc_local((4 * batch,), "uint32")
        with txl.if_(count_raw > 0), txl.then_():
            take_src()
            chunks_per_row = HEAD_DIM // 16
            for chunk_group in range(DEQUANT_ITERS // batch):
                for bi in range(batch):
                    task_l = (chunk_group * batch + bi) * SOFTMAX_THREADS + group_tidx
                    row_l = udiv_i32(task_l, chunks_per_row)
                    chunk_l = task_l - row_l * chunks_per_row
                    txl.ptx.ld.shared.v4.b32(
                        staged[bi * 4],
                        staged[bi * 4 + 1],
                        staged[bi * 4 + 2],
                        staged[bi * 4 + 3],
                        src.ptr_to([row_l, chunk_l * 16]),
                    )
                for bi in range(batch):
                    task = (chunk_group * batch + bi) * SOFTMAX_THREADS + group_tidx
                    row = udiv_i32(task, chunks_per_row)
                    chunk = task - row * chunks_per_row
                    out_words = txl.alloc_local((8,), "uint32")
                    # Inlined rather than factored into a helper: nesting `@txl.inline` calls
                    # turns the trace-time `w`/`half` into runtime variables and the register
                    # file into indexed local memory.
                    #
                    # Four packed e4m3 bytes become two packed bf16x2 words. Not the hardware
                    # `cvt.rn.bf16x2.e4m3x2`: the reference reassembles sign and mantissa by
                    # hand and lets one `fma.rn.bf16x2` against the constant 0x7b807b80 apply
                    # the exponent bias, keeping the conversion on the FMA pipe (utils.py:540).
                    for w in range(4):
                        for half in range(2):
                            q = txl.alloc_local((1,), "uint32")
                            mant = txl.alloc_local((1,), "uint32")
                            acc = txl.alloc_local((1,), "uint32")
                            txl.ptx.prmt.b32(
                                q[0], staged[bi * 4 + w], staged[bi * 4 + w], txl.uint32(0x1302)
                            )
                            with txl.if_(half == 1), txl.then_():
                                txl.ptx.shl.b32(q[0], q[0], txl.uint32(8))
                            txl.ptx.and_.b32(acc[0], q[0], txl.uint32(0x80008000))
                            txl.ptx.and_.b32(mant[0], q[0], txl.uint32(0x7F007F00))
                            txl.ptx.shr.u32(mant[0], mant[0], txl.uint32(4))
                            txl.ptx.or_.b32(acc[0], acc[0], mant[0])
                            txl.ptx.fma.rn.bf16x2(
                                out_words[w * 2 + half],
                                acc[0],
                                txl.uint32(0x7B807B80),
                                txl.uint32(0),
                            )
                    for half in range(2):
                        txl.ptx.st.shared.v4.b32(
                            dst.ptr_to([row, chunk * 16 + half * 8]),
                            out_words[half * 4],
                            out_words[half * 4 + 1],
                            out_words[half * 4 + 2],
                            out_words[half * 4 + 3],
                        )
            txl.ptx.fence.proxy.async_.shared__cta()
            bar_sync_named(bar_id, SOFTMAX_THREADS)
            with txl.if_(group_tidx == 0), txl.then_():
                give_dst()


def _issue_pv(
    pv_slot,
    v_desc,
    kind,
    operand_dtype,
    o_col,
    o_stage_stride,
    p_col,
    p_stage_stride,
    wait_last,
):
    """``original._issue_pv`` with a ``tcgen05.fence::after_thread_sync`` after its late-P wait (the take, records/msa_sparse_atten_fwd/plan.md)."""
    mma_k = _MMA_K[kind]
    steps = N_BLOCK // mma_k
    split_step = SPLIT_P_ARRIVE // mma_k
    with txl.unroll(steps) as ki:
        with txl.if_(ki == split_step), txl.then_():
            wait_last()
            # Port: the last quarter of P came from the softmax threads' tcgen05.st (records/msa_sparse_atten_fwd/plan.md).
            txl.ptx.tcgen05.fence__after_thread_sync()
        with txl.if_(txl.cuda.elect_sync()), txl.then_():
            txl.ptx[_MMA_CHAIN[kind]](
                txl.cast(o_col + pv_slot * o_stage_stride, "uint32"),
                txl.cast(p_col + pv_slot * p_stage_stride + ki * _PV_A_COL_STEP[kind], "uint32"),
                v_desc.add_16B_offset(ki * _PV_K_16B[kind]),
                txl.uint32(_instr_desc(operand_dtype, trans_b=True)),
                txl.uint32(0),
                txl.uint32(0),
                txl.uint32(0),
                txl.uint32(0),
                txl.ptx.pred(txl.cast(ki != 0, "uint32")),
            )


def _make_kernel(*, backend_config=None, **config):
    """Trace one native tirx-lite specialization and its exact launch ABI."""
    qheadperkv = int(config["qhead_per_kv"])
    causal = bool(config.get("causal", True))
    dtype_mode = str(config.get("dtype", "bf16"))
    partial_dtype = str(config.get("partial_dtype", "float32"))
    temperature = bool(config.get("temperature"))
    paged = bool(config.get("paged", False))
    seqused = bool(config.get("seqused", False))
    if seqused and not paged:
        raise ValueError("seqused_k is only supported together with page_table")

    # Trace-time register split and exp2 mix; see the constants block.
    num_regs_softmax = NUM_REGS_SOFTMAX_CAUSAL if causal else NUM_REGS_SOFTMAX_NONCAUSAL
    num_regs_store = NUM_REGS_STORE_CAUSAL if causal else NUM_REGS_STORE_NONCAUSAL
    ex2_emu_freq = EX2_EMU_FREQ_CAUSAL if causal else 0

    mode = DTYPE_MODES[dtype_mode]
    q_dtype = mode["q"]
    k_dtype = mode["k"]
    v_dtype = mode["v"]
    qk_dtype = mode["qk"]
    pv_dtype = mode["pv"]
    # `k_fp8_to_bf16` / `v_fp8_to_bf16` (:354-361): an fp8 tile that the MMA has
    # to see as bf16 is staged through a second shared buffer and dequantized by
    # a softmax warpgroup.
    k_stage_fp8 = k_dtype != qk_dtype
    v_stage_fp8 = v_dtype != pv_dtype
    q_ty = _tirx_dtype(q_dtype)
    k_ty = _tirx_dtype(k_dtype)
    v_ty = _tirx_dtype(v_dtype)
    qk_ty = _tirx_dtype(qk_dtype)
    pv_ty = _tirx_dtype(pv_dtype)
    partial_ty = _tirx_dtype(partial_dtype)
    qk_mma_kind = _MMA_KIND[qk_dtype]
    pv_mma_kind = _MMA_KIND[pv_dtype]
    q_bytes = _DTYPE_BYTES[q_dtype]
    k_bytes = _DTYPE_BYTES[k_dtype]
    v_bytes = _DTYPE_BYTES[v_dtype]
    # `q_load_tile` (:427-429): fp8 Q loads a full 128-wide row per token, bf16
    # Q loads two 64-wide k-subtiles.
    q_load_tile = HEAD_DIM if q_bytes == 1 else K_TILE
    q_tokens_per_group = M_BLOCK // qheadperkv

    def prepare_host(params):
        k = params["k"]
        v = params["v"]
        q_flat = params["q_flat"]
        num_heads_kv = params["num_heads_kv"]
        total_k = params["total_k"]
        total_q = params["total_q"]
        head_q = params["head_q"]

        # -------------------------------------------------------------------
        # TMA descriptors, encoded in the launcher prologue.
        #
        # MSA hands the gather4 Q descriptor in as a `uint8[128]` kernel argument
        # built on the host (`interface.py:1682-1688`). Every TIRx kernel in this
        # repository encodes its own instead, and the descriptor is a plain rank-2
        # tiled map either way -- the gather is in the instruction, not the map --
        # so the port drops that argument and encodes all of them here.
        #
        # K and V keep the KV-head axis as a descriptor mode, which is what makes
        # their loads `cp.async.bulk.tensor.3d` rather than 2-D over a pre-permuted
        # tensor. Both boxes are one 128-byte swizzle atom wide, so a 128-wide tile
        # takes two issues.
        # -----------------------------------------------------------------------
        # Paging appends a page mode and pins the token coordinate to 0; it changes
        # nothing about the first two dims. Dims are fastest-first, so the flat form
        # is (head_dim, total_k, head_kv) and the paged one
        # (head_dim, page_size, head_kv, num_pages) -- the `layout_t = [2,3,1,0]`
        # host permute (:380-397). A rank-3 encode against a rank-4 tensor is silent
        # garbage, which is why the rank follows the tensor and not the caller.
        k_map = txl.stack_alloca("tensormap", 1)
        if paged:
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                k_map,
                k_ty,
                4,
                k.data,
                HEAD_DIM,
                N_BLOCK,
                num_heads_kv,
                total_k // N_BLOCK,
                HEAD_DIM * k_bytes,
                N_BLOCK * HEAD_DIM * k_bytes,
                num_heads_kv * N_BLOCK * HEAD_DIM * k_bytes,
                _swizzle_elems(k_bytes),
                N_BLOCK,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                _SWIZZLE_128B,
                _L2_PROMOTION_256B,
                0,
            )
        else:
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                k_map,
                k_ty,
                3,
                k.data,
                HEAD_DIM,
                num_heads_kv,
                total_k,
                HEAD_DIM * k_bytes,
                num_heads_kv * HEAD_DIM * k_bytes,
                _swizzle_elems(k_bytes),
                1,
                N_BLOCK,
                1,
                1,
                1,
                0,
                _SWIZZLE_128B,
                _L2_PROMOTION_256B,
                0,
            )
        v_map = txl.stack_alloca("tensormap", 1)
        if paged:
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                v_map,
                v_ty,
                4,
                v.data,
                HEAD_DIM,
                N_BLOCK,
                num_heads_kv,
                total_k // N_BLOCK,
                HEAD_DIM * v_bytes,
                N_BLOCK * HEAD_DIM * v_bytes,
                num_heads_kv * N_BLOCK * HEAD_DIM * v_bytes,
                _swizzle_elems(v_bytes),
                N_BLOCK,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                _SWIZZLE_128B,
                _L2_PROMOTION_256B,
                0,
            )
        else:
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                v_map,
                v_ty,
                3,
                v.data,
                HEAD_DIM,
                num_heads_kv,
                total_k,
                HEAD_DIM * v_bytes,
                num_heads_kv * HEAD_DIM * v_bytes,
                _swizzle_elems(v_bytes),
                1,
                N_BLOCK,
                1,
                1,
                1,
                0,
                _SWIZZLE_128B,
                _L2_PROMOTION_256B,
                0,
            )
        # The fp8 staging path lands in a PLAIN buffer, so its descriptor must carry
        # no swizzle. The reference builds a separate `cpasync.make_tiled_tma_atom`
        # over a row-major box for exactly this reason (:474-479); reusing the
        # swizzled MMA descriptor writes permuted bytes that the dequantization then
        # reads back in logical order, which silently scrambles every row.
        k_stage_map = v_stage_map = None
        if k_stage_fp8 or v_stage_fp8:
            # The staging descriptor follows the same rank as the MMA one: paging is
            # a property of the tensor, not of who reads it. Leaving this rank-3
            # while the load arm issues the 4-D copy is an illegal instruction, and
            # the two are selected by different flags -- rank by `paged`, staging by
            # `k_stage_fp8` -- so they have to be kept in step by hand.
            k_stage_map = txl.stack_alloca("tensormap", 1)
            if paged:
                txl.call_packed(
                    "runtime.cuTensorMapEncodeTiled",
                    k_stage_map,
                    k_ty,
                    4,
                    k.data,
                    HEAD_DIM,
                    N_BLOCK,
                    num_heads_kv,
                    total_k // N_BLOCK,
                    HEAD_DIM * k_bytes,
                    N_BLOCK * HEAD_DIM * k_bytes,
                    num_heads_kv * N_BLOCK * HEAD_DIM * k_bytes,
                    HEAD_DIM,
                    N_BLOCK,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    0,
                    _L2_PROMOTION_256B,
                    0,
                )
            else:
                txl.call_packed(
                    "runtime.cuTensorMapEncodeTiled",
                    k_stage_map,
                    k_ty,
                    3,
                    k.data,
                    HEAD_DIM,
                    num_heads_kv,
                    total_k,
                    HEAD_DIM * k_bytes,
                    num_heads_kv * HEAD_DIM * k_bytes,
                    HEAD_DIM,
                    1,
                    N_BLOCK,
                    1,
                    1,
                    1,
                    0,
                    0,
                    _L2_PROMOTION_256B,
                    0,
                )
            v_stage_map = txl.stack_alloca("tensormap", 1)
            if paged:
                txl.call_packed(
                    "runtime.cuTensorMapEncodeTiled",
                    v_stage_map,
                    v_ty,
                    4,
                    v.data,
                    HEAD_DIM,
                    N_BLOCK,
                    num_heads_kv,
                    total_k // N_BLOCK,
                    HEAD_DIM * v_bytes,
                    N_BLOCK * HEAD_DIM * v_bytes,
                    num_heads_kv * N_BLOCK * HEAD_DIM * v_bytes,
                    HEAD_DIM,
                    N_BLOCK,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    0,
                    _L2_PROMOTION_256B,
                    0,
                )
            else:
                txl.call_packed(
                    "runtime.cuTensorMapEncodeTiled",
                    v_stage_map,
                    v_ty,
                    3,
                    v.data,
                    HEAD_DIM,
                    num_heads_kv,
                    total_k,
                    HEAD_DIM * v_bytes,
                    num_heads_kv * HEAD_DIM * v_bytes,
                    HEAD_DIM,
                    1,
                    N_BLOCK,
                    1,
                    1,
                    1,
                    0,
                    0,
                    _L2_PROMOTION_256B,
                    0,
                )

        # The TMA-Q box is one token group of `qheadperkv` rows; the gather4 box is
        # a single row, because the instruction supplies four row coordinates.
        q_map = txl.stack_alloca("tensormap", 1)
        txl.call_packed(
            "runtime.cuTensorMapEncodeTiled",
            q_map,
            q_ty,
            2,
            q_flat.data,
            HEAD_DIM,
            total_q * head_q,
            HEAD_DIM * q_bytes,
            _swizzle_elems(q_bytes),
            qheadperkv if not USE_GATHER4(qheadperkv) else 1,
            1,
            1,
            0,
            _SWIZZLE_128B,
            _L2_PROMOTION_256B,
            0,
        )

        return k_map, v_map, k_stage_map, v_stage_map, q_map

    def trace(values, host):
        k2q_q_indices = values["k2q_q_indices"]
        k2q_qsplit_indices = values["k2q_qsplit_indices"]
        k2q_row_ptr = values["k2q_row_ptr"]
        scheduler_metadata = values["scheduler_metadata"]
        work_count = values["work_count"]
        o_partial = values["o_partial"]
        lse_partial = values["lse_partial"]
        lse_temperature_partial = values.get("lse_temperature_partial")
        page_table = values.get("page_table")
        seqused_k = values.get("seqused_k")
        cu_seqlens_q = values["cu_seqlens_q"]
        cu_seqlens_k = values["cu_seqlens_k"]
        softmax_scale_log2 = values["softmax_scale_log2"]
        lse_temperature_scale_log2 = values["lse_temperature_scale_log2"]
        lse_temperature_inv_scale = values["lse_temperature_inv_scale"]
        num_kv_blocks = values["num_kv_blocks"]
        num_heads_kv = values["num_heads_kv"]
        seq_len_q = values["seq_len_q"]
        work_capacity = values["work_capacity"]
        total_k = values["total_k"]
        total_q = values["total_q"]
        head_q = values["head_q"]
        nnz = values["nnz"]
        total_rows = values["total_rows"]
        num_batches = values["num_batches"]
        topk = values["topk"]
        k_map, v_map, k_stage_map, v_stage_map, q_map = host

        # CUDA TRANSCRIPTION START
        block = txl.cta_id()
        tidx = txl.thread_id()
        # `make_warp_uniform(warp_idx())` (:706) lowers to a lane-0 shfl broadcast.
        # `txl.warp_id` is warp-uniform by construction, so the broadcast is redundant
        # here rather than load-bearing.
        warp_idx = txl.warp_id()
        lane_idx = txl.lane_id()

        def kv_box(tensor_map_handle, page, row_start):
            """The 128 keys (values) of the item's KV block, through the copy's TensorMap."""
            if paged:
                return tensor_map(txl.address_of(tensor_map_handle), (0, HEAD_DIM), (0, N_BLOCK),
                                  (head_kv_idx[0], head_kv_idx[0] + 1), (page, page + 1))
            return tensor_map(txl.address_of(tensor_map_handle), (0, HEAD_DIM), (head_kv_idx[0], head_kv_idx[0] + 1),
                              (row_start, row_start + N_BLOCK))

        def token_outputs(word, qi, count_raw, q_batch_off):
            """The rows the epilogue writes for one token of the run (none past its end)."""
            live = qi < count_raw
            split = txl.cast(txl.bitwise_and(txl.shift_right(word, SLOT_SHIFT), SLOT_MASK), "int64")
            q_abs = txl.cast(q_batch_off + txl.bitwise_and(word, Q_IDX_MASK), "int64")
            first = (split * txl.cast(total_q, "int64") + q_abs) * txl.cast(head_q, "int64") + txl.cast(
                head_kv_idx[0] * qheadperkv, "int64")
            at = txl.if_then_else(live, first, txl.int64(0))
            rows = txl.if_then_else(live, txl.int64(qheadperkv), txl.int64(0))
            owns = (W(o_partial[at * HEAD_DIM : (at + rows) * HEAD_DIM]), W(lse_partial[at : at + rows]))
            if temperature:
                owns += (W(lse_temperature_partial[at : at + rows]),)
            return owns

        launcher = mk.link()

        # Work-item decode and the CTA-level early-out (:689-705).
        # The grid is sized by the work list's CAPACITY, so the tail CTAs retire.
        work_count_val = ld_global_i32(work_count, 0)
        cta_valid_work = txl.cast(block < work_count_val, "int32")
        head_kv_idx = txl.alloc_local((1,), "int32")
        row_linear = txl.alloc_local((1,), "int32")
        work_q_begin = txl.alloc_local((1,), "int32")
        work_q_count = txl.alloc_local((1,), "int32")
        batch_idx = txl.alloc_local((1,), "int32")
        kv_block_idx = txl.alloc_local((1,), "int32")
        txl.assign(head_kv_idx[0], 0)
        txl.assign(row_linear[0], 0)
        txl.assign(work_q_begin[0], 0)
        txl.assign(work_q_count[0], 0)
        txl.assign(batch_idx[0], 0)
        txl.assign(kv_block_idx[0], 0)
        with txl.if_(cta_valid_work != 0), txl.then_():
            txl.assign(head_kv_idx[0], ld_global_i32(scheduler_metadata, block * WORK_FIELDS + 0))
            txl.assign(row_linear[0], ld_global_i32(scheduler_metadata, block * WORK_FIELDS + 1))
            txl.assign(work_q_begin[0], ld_global_i32(scheduler_metadata, block * WORK_FIELDS + 2))
            txl.assign(work_q_count[0], ld_global_i32(scheduler_metadata, block * WORK_FIELDS + 3))
            txl.assign(batch_idx[0], ld_global_i32(scheduler_metadata, block * WORK_FIELDS + 4))
            txl.assign(kv_block_idx[0], ld_global_i32(scheduler_metadata, block * WORK_FIELDS + 5))

        # -----------------------------------------------------------------------
        # Shared memory. The source's `@cute.struct SharedStorage` reads static but
        # is handed out by `SmemAllocator` from the dynamic pool; the export carries
        # `.extern .shared .align 1024 .b8 __dynamic_shmem__0[]`, so the matching
        # TIRx form is a pool allocation under `tirx.use_dyn_shared_memory`.
        # -----------------------------------------------------------------------
        smem = txl.smem_pool()
        pool = smem.pool
        s_k = smem.alloc((N_BLOCK, HEAD_DIM), qk_ty, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        # Same shape as sK: the TMA box's fastest dim is head_dim, so the tile
        # lands (kv rows, head_dim cols) with head_dim contiguous. For the PV
        # B operand that means N = head_dim is the contiguous axis, which is what
        # "MN-major" names (:386-387).
        s_v = smem.alloc((N_BLOCK, HEAD_DIM), pv_ty, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        s_q = smem.alloc((Q_STAGE * M_BLOCK, HEAD_DIM), q_ty, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM).buf
        if k_stage_fp8:
            s_k_fp8 = pool.alloc((N_BLOCK, HEAD_DIM), k_ty, align=1024)
        if v_stage_fp8:
            s_v_fp8 = pool.alloc((N_BLOCK, HEAD_DIM), v_ty, align=1024)

        s_scale = pool.alloc((O_STAGE * M_BLOCK * 2,), "float32", align=16)
        if temperature:
            s_scale_temp = pool.alloc((O_STAGE * M_BLOCK,), "float32", align=16)
        s_split_idx = pool.alloc((O_STAGE * q_tokens_per_group,), "int32", align=16)
        s_q_idx = pool.alloc((O_STAGE * q_tokens_per_group,), "int32", align=16)
        s_row_meta = pool.alloc((8,), "int32", align=16)
        s_diag_q_count = pool.alloc((1,), "int32", align=16)
        # `sPagedKvIdx` (:581): the physical page for this CTA's KV block. Allocated
        # unconditionally, exactly as the source does, so flat and paged share every
        # later offset in the pool; written by thread 0 and read by both KV-load
        # warps under `paged`.
        s_paged_kv_idx = pool.alloc((1,), "int32", align=16)
        s_q_load_m_idx = pool.alloc((Q_STAGE * q_tokens_per_group,), "int32", align=16)
        s_qidx_meta = pool.alloc((QIDX_META_STAGES * q_tokens_per_group,), "int32", align=16)

        bar_k = txl.MBarrier(pool, 1)
        bar_v = txl.MBarrier(pool, 1)
        if k_stage_fp8:
            bar_k_tma = txl.MBarrier(pool, 1)
        if v_stage_fp8:
            bar_v_tma = txl.MBarrier(pool, 1)
        bar_q_full = txl.TMABar(pool, Q_STAGE)
        bar_q_empty = txl.TCGen05Bar(pool, Q_STAGE)
        bar_s_full = txl.TCGen05Bar(pool, S_STAGE)
        bar_s_empty = txl.MBarrier(pool, S_STAGE)
        bar_p_full = txl.MBarrier(pool, S_STAGE)
        bar_p_empty = txl.TCGen05Bar(pool, S_STAGE)
        bar_p_last_full = txl.MBarrier(pool, S_STAGE)
        bar_p_last_empty = txl.TCGen05Bar(pool, S_STAGE)
        bar_o_full = txl.TCGen05Bar(pool, O_STAGE)
        bar_o_empty = txl.MBarrier(pool, O_STAGE)
        # Only the empty half of the stats pipe is live upstream: it is a credit on
        # `s_scale`, and nothing ever commits or waits on its full half (:2331,
        # :3019). The full half is still allocated so the word layout matches.
        bar_stats_full = txl.MBarrier(pool, O_STAGE)
        bar_stats_empty = txl.MBarrier(pool, O_STAGE)
        tmem_start_addr = pool.alloc((1,), "uint32", align=4)
        # K and V (records/msa_sparse_atten_fwd/plan.md): the MMA's tiles, from the KV warps or, with fp8 staging, from the converting
        # warpgroup, which takes the staging tile from the KV warps.
        k_link = mk.link(mk.contracts.Mbarrier, bar_k)
        v_link = mk.link(mk.contracts.Mbarrier, bar_v)
        k_tma_link = mk.link(mk.contracts.Mbarrier, bar_k_tma) if k_stage_fp8 else None
        v_tma_link = mk.link(mk.contracts.Mbarrier, bar_v_tma) if v_stage_fp8 else None
        # P and O between the MMA warp and the softmax warpgroups (records/msa_sparse_atten_fwd/plan.md).
        p_full_link = mk.link(mk.contracts.Mbarrier, bar_p_full)
        p_last_full_link = mk.link(mk.contracts.Mbarrier, bar_p_last_full)
        o_full_link = mk.link(mk.contracts.Mbarrier, bar_o_full)
        o_empty_link = mk.link(mk.contracts.Mbarrier, bar_o_empty)
        # TMEM is an instruction-level column space in tirx-lite. Keep the source's
        # allocation map as raw columns instead of creating a TIR tmem buffer:
        # S0/S1 occupy [0, 2*N_BLOCK), O0/O1 follow them.
        tmem_s_col = 0
        tmem_o_col = 2 * N_BLOCK
        tmem_stage_stride = N_BLOCK
        tmem_o_stage_stride = HEAD_DIM
        # P overlays the upper columns of each S tile (:369-371): the P store
        # destroys the tail of S, which is safe only because row_max and row_sum are
        # already out of it by then.
        p_width = _DTYPE_BYTES[pv_dtype] * 8
        tmem_s_to_p = N_BLOCK - N_BLOCK * p_width // 32
        tmem_p_col = tmem_s_col + tmem_s_to_p
        p_rep = _P_STORE_REP[pv_dtype]
        p_split = 4 * SPLIT_P_ARRIVE // N_BLOCK

        def tmem_cols(lo, count):
            return W((tmem_start_addr, 0, 128, lo, lo + count))

        def s_cols(slot):
            """S slot ``slot``: its 128 columns, P over the upper ones."""
            return tmem_cols(tmem_s_col + slot * tmem_stage_stride, N_BLOCK)

        def s_low(slot, present=True):
            """S slot ``slot`` below P (none unless ``present``)."""
            return tmem_cols(tmem_s_col + slot * tmem_stage_stride, txl.if_then_else(present, tmem_s_to_p, 0))

        def p_head(slot):
            return tmem_cols(tmem_p_col + slot * tmem_stage_stride, p_split * p_rep)

        def p_tail(slot):
            return tmem_cols(tmem_p_col + slot * tmem_stage_stride + p_split * p_rep, (4 - p_split) * p_rep)

        def o_cols(slot, present=True):
            return tmem_cols(tmem_o_col + slot * tmem_o_stage_stride, txl.if_then_else(present, HEAD_DIM, 0))

        # -----------------------------------------------------------------------
        # Prologue: descriptor prefetch, thread-0 metadata publish, barrier init.
        # -----------------------------------------------------------------------
        with txl.if_(warp_idx == 0), txl.then_():
            # One issue, not thirty-two: the prefetch is warp-uniform and rides the
            # memory pipeline, so letting the whole warp issue it costs L1TEX slots
            # for nothing. The reference elects a single lane (:663-669).
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(k_map))
                txl.ptx.prefetch.tensormap(txl.address_of(v_map))
                txl.ptx.prefetch.tensormap(txl.address_of(q_map))

        # The item's row metadata, published to the CTA through the bar.sync after the barrier inits.
        published = mk.link(mk.contracts.NamedBarrier, count=NUM_THREADS, rendezvous=True)

        # The Q ring's bytes: a slot is contiguous (its two K subtiles one after the other), unlike the swizzled
        # buffer's logical rows. A checker-only view: nothing in the kernel reads it.
        s_q_bytes = txl.decl_tensor(
            (Q_STAGE * M_BLOCK * HEAD_DIM * q_bytes,),
            "uint8",
            data=txl.ptr_byte_offset(s_q.ptr_to([0, 0]), 0, ty=txl.Ptr("uint8", s_q.ptr_to([0, 0]).ty.scope)),
            scope=s_q.ptr_to([0, 0]).ty.scope,
        )

        def q_ring_slot(slot):
            """Q ring slot ``slot``: the 128 rows the slot's loads write."""
            slot_bytes = M_BLOCK * HEAD_DIM * q_bytes
            return W(s_q_bytes[slot * slot_bytes : (slot + 1) * slot_bytes])

        def meta_slot(group, present=True):
            """The split words of Q group ``group`` (slot ``group % 16`` of s_qidx_meta); none unless ``present``."""
            first = txl.bitwise_and(group, QIDX_META_STAGES - 1) * q_tokens_per_group
            if present is True:
                return W(s_qidx_meta[first : first + q_tokens_per_group])
            return W(s_qidx_meta[first : first + txl.if_then_else(present, q_tokens_per_group, 0)])

        def q_box(slot, offset, rows):
            """``rows`` rows of a load's box in Q slot ``slot``, ``offset`` bytes into the slot."""
            start = slot * (M_BLOCK * HEAD_DIM * q_bytes) + offset
            return W(s_q_bytes[start : start + rows * q_load_tile * q_bytes])

        def row_metadata():
            return (W(s_row_meta[:]), W(s_diag_q_count[:]), W(s_paged_kv_idx[:]))

        with txl.if_(tidx == 0), txl.then_():
            # Thread 0 resolves the item's row: one Task, ending before the barrier inits (Residual).
            metadata = mk.task("metadata", block)
            metadata.__enter__()
            mk.take(launcher, block, owns=(
                R(k2q_row_ptr[:]), R(k2q_q_indices[:]), R(cu_seqlens_q[:]), R(cu_seqlens_k[:]),
                *((R(page_table[:]),) if paged else ()), *((R(seqused_k[:]),) if seqused else ()),
            ) + row_metadata())
            base_row_start = ld_global_i32(
                k2q_row_ptr, head_kv_idx[0] * (total_rows + 1) + row_linear[0]
            )
            row_start = base_row_start + work_q_begin[0]
            count_raw = work_q_count[0]
            # Upstream reads this as `mPageTable.shape[1]` (:211). The table is
            # rectangular because `page_size == blk_kv`, so `num_batches *
            # pages_per_seq == num_pages == total_k / page_size`, and the quotient
            # of two ABI scalars recovers it without a new argument.
            if paged:
                pages_per_seq = udiv_i32(udiv_i32(total_k, N_BLOCK), num_batches)
            # `_logical_seqlen_k` (:204-212), in the source's own priority order.
            # `seqused` is tested FIRST: checking paged first would silently
            # substitute the zero-padded paged capacity for a shorter supplied
            # length.
            if seqused:
                seqlen_k = ld_global_i32(seqused_k, batch_idx[0])
            elif paged:
                seqlen_k = pages_per_seq * N_BLOCK
            else:
                seqlen_k = ld_global_i32(cu_seqlens_k, batch_idx[0] + 1) - ld_global_i32(
                    cu_seqlens_k, batch_idx[0]
                )
            kv_valid_cols = txl.min(txl.max(seqlen_k - kv_block_idx[0] * N_BLOCK, 0), N_BLOCK)
            q_batch_offset = ld_global_i32(cu_seqlens_q, batch_idx[0])
            # Paging offsets by page, not by batch (:880-884).
            if paged:
                k_batch_offset = 0
            else:
                k_batch_offset = ld_global_i32(cu_seqlens_k, batch_idx[0])
            st_shared_i32(s_row_meta, 0, batch_idx[0])
            st_shared_i32(s_row_meta, 1, kv_block_idx[0])
            st_shared_i32(s_row_meta, 2, row_start)
            st_shared_i32(s_row_meta, 3, count_raw)
            st_shared_i32(s_row_meta, 4, kv_valid_cols)
            st_shared_i32(s_row_meta, 5, q_batch_offset)
            st_shared_i32(s_row_meta, 6, k_batch_offset)
            # Computed ONLY under `const_expr(self.causal)` (:892-901); a non-causal
            # build never loads `cu_seqlens_q[batch+1]` at all. Deliberately
            # unclamped: with `seqused_k` shorter than the Q length the offset goes
            # negative, the leading `seqlen_q - seqused_k[b]` queries have no legal
            # key, and their neutral partial is O = 0 with LSE = -inf. Clamping it
            # to a finite value would diverge from the source.
            causal_q_offset = txl.alloc_local((1,), "int32")
            txl.assign(causal_q_offset[0], 0)
            if causal:
                seqlen_q = ld_global_i32(cu_seqlens_q, batch_idx[0] + 1) - q_batch_offset
                txl.assign(causal_q_offset[0], seqlen_k - seqlen_q)
            st_shared_i32(s_row_meta, 7, causal_q_offset[0])

            # The physical page for this CTA's KV block, resolved once by thread 0
            # (:903-906, paged_kv.py:60-65) and published under the same fence as
            # the row metadata below -- paging adds no barrier of its own.
            if paged:
                st_shared_i32(
                    s_paged_kv_idx,
                    0,
                    ld_global_i32(page_table, batch_idx[0] * pages_per_seq + kv_block_idx[0]),
                )

            # The causal diagonal split point: a 32-step binary search over the CSR
            # row, which is sorted by q_idx (:259-285, :919-935). The export keeps
            # the loop rolled with exactly one probe load in the body.
            # Computed ONLY under `const_expr(self.causal)` (:919-934): a non-causal
            # build emits no search at all and leaves the count at zero, which is
            # also the only value its consumer would accept -- a search result there
            # would drive the diagonal mask over rows that have no diagonal.
            diag_q_count = txl.alloc_local((1,), "int32")
            txl.assign(diag_q_count[0], 0)
            with txl.if_(txl.And(txl.And(causal, count_raw > 0), kv_valid_cols > 0)), txl.then_():
                q_threshold = (kv_block_idx[0] * N_BLOCK + kv_valid_cols) - causal_q_offset[0]
                lo = txl.alloc_local((1,), "int32")
                hi = txl.alloc_local((1,), "int32")
                txl.assign(lo[0], 0)
                txl.assign(hi[0], count_raw)
                # A `While`, not a counted loop: TVM's C codegen consults no loop
                # annotation, so `txl.serial(..., unroll=False)` still leaves nvcc free
                # to unroll, and several copies of a body that is one dependent
                # global load cost more than the loop overhead they remove. The
                # condition also retires the search as soon as it converges instead
                # of predicating off the remaining fixed steps, which is most of them
                # whenever the CSR row is short.
                with txl.while_(lo[0] < hi[0]):
                    mid = udiv_i32(lo[0] + hi[0], 2)
                    probe = ld_global_i32(k2q_q_indices, head_kv_idx[0] * nnz + row_start + mid)
                    with txl.if_(probe < q_threshold):
                        with txl.then_():
                            txl.assign(lo[0], mid + 1)
                        with txl.else_():
                            txl.assign(hi[0], mid)
                txl.assign(diag_q_count[0], lo[0])
            st_shared_i32(s_diag_q_count, 0, diag_q_count[0])
            mk.give(published, block, at=(0,), owns=row_metadata())
            metadata.__exit__(None, None, None)

            bar_k.init(1)
            bar_v.init(1)
            # The source's expect_tx on the single-shot K/V barriers, the links' arm (records/msa_sparse_atten_fwd/plan.md).
            if k_stage_fp8:
                bar_k_tma.init(1)
                with mk.task("kv_arm", block):
                    mk.arm(k_tma_link, 0, at=(0,), tx=N_BLOCK * HEAD_DIM * k_bytes)
            else:
                with mk.task("kv_arm", block):
                    mk.arm(k_link, 0, at=(0,), tx=N_BLOCK * HEAD_DIM * k_bytes)
            if v_stage_fp8:
                bar_v_tma.init(1)
                with mk.task("kv_arm", block):
                    mk.arm(v_tma_link, 0, at=(0,), tx=N_BLOCK * HEAD_DIM * v_bytes)
            else:
                with mk.task("kv_arm", block):
                    mk.arm(v_link, 0, at=(0,), tx=N_BLOCK * HEAD_DIM * v_bytes)

        # Warp 1, not warp 0: thread 0 is already serialising the whole CTA behind
        # its metadata chain, whose binary search is 32 dependent global loads, and
        # every other thread is waiting at the barrier below. The pipe mbarriers do
        # not depend on any of that, so initialising them from another warp puts the
        # two on top of each other. The fence and CTA barrier that follow order both
        # against every consumer, so visibility is unchanged.
        with txl.if_(warp_idx == 1), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                with txl.unroll(Q_STAGE) as stage:
                    txl.ptx.mbarrier.init.shared.b64(bar_q_full.ptr_to([stage]), txl.uint32(1))
                    txl.ptx.mbarrier.init.shared.b64(bar_q_empty.ptr_to([stage]), txl.uint32(1))
                with txl.unroll(S_STAGE) as stage:
                    txl.ptx.mbarrier.init.shared.b64(bar_s_full.ptr_to([stage]), txl.uint32(1))
                    txl.ptx.mbarrier.init.shared.b64(
                        bar_s_empty.ptr_to([stage]), txl.uint32(SOFTMAX_THREADS)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        bar_p_full.ptr_to([stage]), txl.uint32(SOFTMAX_THREADS)
                    )
                    txl.ptx.mbarrier.init.shared.b64(bar_p_empty.ptr_to([stage]), txl.uint32(1))
                    txl.ptx.mbarrier.init.shared.b64(
                        bar_p_last_full.ptr_to([stage]), txl.uint32(SOFTMAX_THREADS)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        bar_p_last_empty.ptr_to([stage]), txl.uint32(1)
                    )
                with txl.unroll(O_STAGE) as stage:
                    txl.ptx.mbarrier.init.shared.b64(bar_o_full.ptr_to([stage]), txl.uint32(1))
                    txl.ptx.mbarrier.init.shared.b64(
                        bar_o_empty.ptr_to([stage]), txl.uint32(SOFTMAX_THREADS)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        bar_stats_full.ptr_to([stage]), txl.uint32(SOFTMAX_THREADS)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        bar_stats_empty.ptr_to([stage]), txl.uint32(SOFTMAX_THREADS)
                    )

        txl.ptx.fence.mbarrier_init.release.cluster()
        # The Q ring's free slots: the MMA warp's commit after QK(qi) frees Q slot qi % 2 (handoff qi); the load of
        # group g takes handoff g - 2, the first two from the barrier's initial phase.
        q_empty_link = mk.link(mk.contracts.Mbarrier, bar_q_empty)
        for stage in range(Q_STAGE):
            mk.give(q_empty_link, stage - Q_STAGE, at=(stage, 1), completion="init", owns=q_ring_slot(stage))
        # The split words of group g travel with its Q tile to the MMA warp (handoff g: the load warpgroup's arrive
        # and its TMA boxes), on to the softmax warpgroup with S(g) (handoff g), back to the MMA warp when that
        # warpgroup frees S(g + 2) (handoff g + 2) and to the load warpgroup with Q slot (g + 4) % 2 (handoff g + 4),
        # which rewrites the slot for group g + 16 (records/msa_sparse_atten_fwd/plan.md). Tensor Memory stays with the Task.
        q_full_link = mk.link(mk.contracts.Mbarrier, bar_q_full)
        s_full_link = mk.link(mk.contracts.Mbarrier, bar_s_full)
        s_empty_link = mk.link(mk.contracts.Mbarrier, bar_s_empty)
        for stage in range(S_STAGE):
            mk.give(s_empty_link, stage - S_STAGE, at=(stage, 1), completion="init", owns=())
        for stage in range(O_STAGE):
            mk.give(o_empty_link, stage - O_STAGE, at=(stage, 1), completion="init", owns=())
        # Count-only: the PV's commits free P (S(g + 2) hands the slot back), and the epilogue of group g frees the
        # warpgroup's statistics for group g + 2 (handoff g; init gives -2, -1).
        p_empty_link = mk.link(mk.contracts.Mbarrier, bar_p_empty)
        p_last_empty_link = mk.link(mk.contracts.Mbarrier, bar_p_last_empty)
        stats_empty_link = mk.link(mk.contracts.Mbarrier, bar_stats_empty)
        for stage in range(S_STAGE):
            mk.give(p_empty_link, stage - S_STAGE, at=(stage, 1), completion="init", owns=())
            mk.give(p_last_empty_link, stage - S_STAGE, at=(stage, 1), completion="init", owns=())
        for stage in range(O_STAGE):
            mk.give(stats_empty_link, stage - O_STAGE, at=(stage, 1), completion="init", owns=())
        # The softmax warpgroups' Tasks, which their epilogues leave for the statistics' release.
        softmax_task = {}

        # The row metadata's readers: every thread, at its role's start (records/msa_sparse_atten_fwd/plan.md); each role works in a Task of
        # its own.
        attention = mk.task("attention", block)
        attention.__enter__()
        # The source's __syncthreads after the inits: thread 0's row metadata to every thread.
        mk.take(published, block, at=(0,), owns=(R(s_row_meta[:]), R(s_diag_q_count[:]), R(s_paged_kv_idx[:])))
        attention.__exit__(None, None, None)

        # -----------------------------------------------------------------------
        # Role dispatch. A flat sequence of independent `if` blocks, each ANDed
        # with `cta_valid_work` -- not an if/elif chain (:991-1235).
        # -----------------------------------------------------------------------
        with txl.if_(warp_idx == TOTAL_WARPS - 1), txl.then_():
            # Warp 15 is idle and is NOT gated on cta_valid_work (:991-992).
            # Port: gated like its warpgroup's other three warps; in a CTA past the work list it would be the only
            # warp of the warpgroup to execute setmaxnreg (records/msa_sparse_atten_fwd/plan.md).
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(NUM_REGS_OTHER))

        # -----------------------------------------------------------------------
        # ROLE: Q-load warpgroup, warps 8..11 (:994-1047).
        # -----------------------------------------------------------------------
        with (
            txl.if_(txl.And(tidx >= Q_LOAD_WARP_BASE * WARP_SIZE, tidx < MMA_WARP_ID * WARP_SIZE)),
            txl.then_(),
        ):
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(num_regs_store))
                with mk.task("attention", block):
                    q_row_start = ld_shared_i32(s_row_meta, 2)
                    q_count_raw = ld_shared_i32(s_row_meta, 3)
                    q_batch_off = ld_shared_i32(s_row_meta, 5)
                q_load = mk.task("q_load", block)
                q_load.__enter__()
                mk.take(launcher, block, owns=(R(k2q_qsplit_indices[:]), W(s_q_load_m_idx[:]), W(s_qidx_meta[:])))
                # Deliberately NOT gated on KV validity: a sparse entry past the
                # sequence still runs the all-masked path so its partial is neutral
                # (:1007-1009).
                with txl.if_(q_count_raw > 0), txl.then_():
                    num_q_groups_load = uceil_div_i32(q_count_raw, q_tokens_per_group)
                    warp_in_wg = warp_idx - Q_LOAD_WARP_BASE
                    # `q_oob_m_idx = mQ_2d.shape[0] // qheadperkv` (:1855) -- one
                    # past the last Q *tile*, so an absent token gathers out of
                    # bounds and takes the descriptor's OOB fill. `total_q` alone
                    # would be an in-range row whenever num_heads_kv > 1.
                    q_oob_m_idx = total_q * num_heads_kv

                    if not USE_GATHER4(qheadperkv):
                        with txl.serial(0, num_q_groups_load, unroll=False) as qi_group:
                            slot = qi_group % Q_STAGE
                            phase = udiv_i32(qi_group, Q_STAGE) & 1
                            with txl.if_(warp_in_wg == 0), txl.then_():
                                mk.take(q_empty_link, qi_group - Q_STAGE, at=(slot, phase ^ 1),
                                        owns=(q_ring_slot(slot), meta_slot(qi_group - 6, qi_group >= 6)))
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    mk.arm(q_full_link, qi_group, at=(slot,), tx=M_BLOCK * HEAD_DIM * q_bytes)
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)

                            load_meta_slot = slot * q_tokens_per_group
                            qidx_meta_slot = (
                                qi_group & (QIDX_META_STAGES - 1)
                            ) * q_tokens_per_group
                            # One warp's low lanes publish the whole group: with
                            # qheadperkv >= 8 a group is at most 16 tokens
                            # (:1883-1898).
                            with (
                                txl.if_(txl.And(warp_in_wg == 0, lane_idx < q_tokens_per_group)),
                                txl.then_(),
                            ):
                                qi = qi_group * q_tokens_per_group + lane_idx
                                with txl.if_(qi < q_count_raw):
                                    with txl.then_():
                                        word = ld_global_i32(
                                            k2q_qsplit_indices,
                                            head_kv_idx[0] * nnz + q_row_start + qi,
                                        )
                                        st_shared_i32(s_qidx_meta, qidx_meta_slot + lane_idx, word)
                                        st_shared_i32(
                                            s_q_load_m_idx,
                                            load_meta_slot + lane_idx,
                                            (q_batch_off + txl.bitwise_and(word, Q_IDX_MASK))
                                            * num_heads_kv
                                            + head_kv_idx[0],
                                        )
                                    with txl.else_():
                                        st_shared_i32(s_qidx_meta, qidx_meta_slot + lane_idx, 0)
                                        st_shared_i32(
                                            s_q_load_m_idx, load_meta_slot + lane_idx, q_oob_m_idx
                                        )
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)
                            # Publish metadata only after every writer joins.
                            with txl.if_((warp_in_wg == 0) & (lane_idx == 0)), txl.then_():
                                mk.give(q_full_link, qi_group, at=(slot,), owns=meta_slot(qi_group))

                            with txl.unroll(TOKENS_PER_WARP(qheadperkv)) as qi_slot:
                                tok = warp_in_wg * TOKENS_PER_WARP(qheadperkv) + qi_slot
                                with txl.if_(tok < q_tokens_per_group), txl.then_():
                                    m_tile = ld_shared_i32(s_q_load_m_idx, load_meta_slot + tok)
                                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                        # The token's qheadperkv Q rows (out of bounds past the run).
                                        mk.take(launcher, block, owns=R(tensor_map(
                                            txl.address_of(q_map), (0, HEAD_DIM),
                                            (m_tile * qheadperkv, m_tile * qheadperkv + qheadperkv))))
                                        with txl.unroll(Q_SUBTILES(q_bytes)) as ks:
                                            txl.ptx[_TMA_G2S_2D_CACHE](
                                                txl.ptr_byte_offset(
                                                    s_q.ptr_to([0, 0]),
                                                    slot * M_BLOCK * HEAD_DIM * q_bytes
                                                    + ks * M_BLOCK * q_load_tile * q_bytes
                                                    + tok * qheadperkv * q_load_tile * q_bytes,
                                                    ty=txl.Ptr(q_ty, (s_q.ptr_to([0, 0])).ty.scope),
                                                ),
                                                txl.address_of(q_map),
                                                txl.int32(ks * q_load_tile),
                                                m_tile * qheadperkv,
                                                txl.cuda.cvta_generic_to_shared(
                                                    bar_q_full.ptr_to([slot])
                                                ),
                                                _Q_TMA_CACHE_HINT,
                                            )
                                            mk.give(q_full_link, qi_group, at=(slot,), completion="target",
                                                    owns=q_box(slot, ks * M_BLOCK * q_load_tile * q_bytes
                                                               + tok * qheadperkv * q_load_tile * q_bytes, qheadperkv))

                        with txl.if_(warp_in_wg == 0), txl.then_():
                            # One acquire past the end leaves the ring's empty half
                            # in the state the next work item expects (:1930-1935).
                            mk.take(
                                q_empty_link,
                                num_q_groups_load - Q_STAGE,
                                at=(
                                    num_q_groups_load % Q_STAGE,
                                    (udiv_i32(num_q_groups_load, Q_STAGE) & 1) ^ 1,
                                ),
                                owns=(q_ring_slot(num_q_groups_load % Q_STAGE),
                                      meta_slot(num_q_groups_load - 6, num_q_groups_load >= 6)),
                            )
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                # The arming arrive of a phase no load completes and nobody takes.
                                mk.give(q_full_link, num_q_groups_load, at=(num_q_groups_load % Q_STAGE,),
                                        completion="target", tx=M_BLOCK * HEAD_DIM * q_bytes, owns=())
                    else:
                        # ---- gather4 Q path, qheadperkv in {1, 2, 4} (:1624-1817) ----
                        # Each gather4 pulls four GMEM rows into one box, so a
                        # 128-row Q tile takes 8 gathers per warp.
                        gathers_per_warp = M_BLOCK // (NUM_Q_LOAD_WARPS * 4)
                        tokens_per_gather4 = 4 // qheadperkv
                        meta_iters = (q_tokens_per_group + NUM_Q_LOAD_WARPS * WARP_SIZE - 1) // (
                            NUM_Q_LOAD_WARPS * WARP_SIZE
                        )
                        with txl.serial(0, num_q_groups_load, unroll=False) as qi_group:
                            slot = qi_group % Q_STAGE
                            phase = udiv_i32(qi_group, Q_STAGE) & 1
                            with txl.if_(warp_in_wg == 0), txl.then_():
                                mk.take(q_empty_link, qi_group - Q_STAGE, at=(slot, phase ^ 1),
                                        owns=(q_ring_slot(slot), meta_slot(qi_group - 6, qi_group >= 6)))
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    mk.arm(q_full_link, qi_group, at=(slot,), tx=M_BLOCK * HEAD_DIM * q_bytes)
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)

                            qidx_meta_slot = (
                                txl.bitwise_and(qi_group, QIDX_META_STAGES - 1) * q_tokens_per_group
                            )
                            # This path's groups hold 32, 64 or 128 tokens, so the
                            # publish takes several sweeps of the whole warpgroup
                            # (:1671-1690).
                            with txl.unroll(meta_iters) as meta_iter:
                                tok_g4 = (
                                    meta_iter * NUM_Q_LOAD_WARPS + warp_in_wg
                                ) * WARP_SIZE + lane_idx
                                with txl.if_(tok_g4 < q_tokens_per_group), txl.then_():
                                    qi_g4 = qi_group * q_tokens_per_group + tok_g4
                                    with txl.if_(qi_g4 < q_count_raw):
                                        with txl.then_():
                                            st_shared_i32(
                                                s_qidx_meta,
                                                qidx_meta_slot + tok_g4,
                                                ld_global_i32(
                                                    k2q_qsplit_indices,
                                                    head_kv_idx[0] * nnz + q_row_start + qi_g4,
                                                ),
                                            )
                                        with txl.else_():
                                            st_shared_i32(s_qidx_meta, qidx_meta_slot + tok_g4, 0)
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)

                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                with txl.unroll(gathers_per_warp) as gather_slot:
                                    gather_idx = gather_slot * NUM_Q_LOAD_WARPS + warp_in_wg
                                    tok_base = gather_idx * tokens_per_gather4
                                    rows = txl.alloc_local((4,), "int32")
                                    _resolve_gather4_rows(
                                        rows,
                                        s_qidx_meta,
                                        qidx_meta_slot,
                                        tok_base,
                                        qi_base=qi_group * q_tokens_per_group,
                                        count_raw=q_count_raw,
                                        q_batch_off=q_batch_off,
                                        num_heads_kv=num_heads_kv,
                                        head_kv_idx=head_kv_idx[0],
                                        q_oob_m_idx=q_oob_m_idx,
                                        qheadperkv=qheadperkv,
                                    )
                                    # The gather's four Q rows (out of bounds past the run).
                                    mk.take(launcher, block, owns=tuple(
                                        R(tensor_map(txl.address_of(q_map), (0, HEAD_DIM), (rows[j], rows[j] + 1)))
                                        for j in range(4)))
                                    with txl.unroll(Q_SUBTILES(q_bytes)) as ks:
                                        with txl.if_(ks + 1 < Q_SUBTILES(q_bytes)), txl.then_():
                                            txl.ptx[_TMA_GATHER4_PREFETCH](
                                                txl.address_of(q_map),
                                                txl.int32((ks + 1) * q_load_tile),
                                                rows[0],
                                                rows[1],
                                                rows[2],
                                                rows[3],
                                                _Q_TMA_CACHE_HINT,
                                            )
                                        txl.ptx[_TMA_GATHER4_2D_CACHE](
                                            txl.ptr_byte_offset(
                                                s_q.ptr_to([0, 0]),
                                                slot * M_BLOCK * HEAD_DIM * q_bytes
                                                + ks * M_BLOCK * q_load_tile * q_bytes
                                                + gather_idx * 4 * q_load_tile * q_bytes,
                                                ty=txl.Ptr(q_ty, (s_q.ptr_to([0, 0])).ty.scope),
                                            ),
                                            txl.address_of(q_map),
                                            txl.int32(ks * q_load_tile),
                                            rows[0],
                                            rows[1],
                                            rows[2],
                                            rows[3],
                                            txl.cuda.cvta_generic_to_shared(
                                                bar_q_full.ptr_to([slot])
                                            ),
                                            _Q_TMA_CACHE_HINT,
                                        )
                                        mk.give(q_full_link, qi_group, at=(slot,), completion="target",
                                                owns=q_box(slot, ks * M_BLOCK * q_load_tile * q_bytes
                                                           + gather_idx * 4 * q_load_tile * q_bytes, 4))
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)
                            # Port: the arrive follows the gathers, which read the split words it hands over
                            # (records/msa_sparse_atten_fwd/plan.md).
                            with txl.if_((warp_in_wg == 0) & (lane_idx == 0)), txl.then_():
                                mk.give(q_full_link, qi_group, at=(slot,), owns=meta_slot(qi_group))

                        with txl.if_(warp_in_wg == 0), txl.then_():
                            mk.take(
                                q_empty_link,
                                num_q_groups_load - Q_STAGE,
                                at=(
                                    num_q_groups_load % Q_STAGE,
                                    (udiv_i32(num_q_groups_load, Q_STAGE) & 1) ^ 1,
                                ),
                                owns=(q_ring_slot(num_q_groups_load % Q_STAGE),
                                      meta_slot(num_q_groups_load - 6, num_q_groups_load >= 6)),
                            )
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                # The arming arrive of a phase no load completes and nobody takes.
                                mk.give(q_full_link, num_q_groups_load, at=(num_q_groups_load % Q_STAGE,),
                                        completion="target", tx=M_BLOCK * HEAD_DIM * q_bytes, owns=())

                q_load.__exit__(None, None, None)

        # -----------------------------------------------------------------------
        # ROLE: KV load, warps 13 and 14. One TMA each; there is no KV ring
        # (:1049-1086, :1519-1621).
        # -----------------------------------------------------------------------
        with (
            txl.if_(
                txl.And(
                    warp_idx >= KV_LOAD_WARP_BASE, warp_idx < KV_LOAD_WARP_BASE + NUM_KV_LOAD_WARPS
                )
            ),
            txl.then_(),
        ):
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(NUM_REGS_OTHER))
                with mk.task("attention", block):
                    kv_block_load = ld_shared_i32(s_row_meta, 1)
                    k_batch_off = ld_shared_i32(s_row_meta, 6)
                    kv_has_work = txl.cast(ld_shared_i32(s_row_meta, 3) > 0, "int32")
                with txl.if_(kv_has_work != 0), txl.then_():
                    kv_row_start = k_batch_off + kv_block_load * N_BLOCK
                    # Read warp-wide, in this warp's own arm, AFTER the has-work
                    # early-out (:1569 for K, :1610 for V -- two static loads in the
                    # module, not one hoisted read). Within an arm the value feeds
                    # every subtile issue.
                    with txl.if_(warp_idx == KV_LOAD_WARP_BASE), txl.then_():
                        page_idx_k = txl.alloc_local((1,), "int32")
                        if paged:
                            with mk.task("attention", block):
                                txl.assign(page_idx_k[0], ld_shared_i32(s_paged_kv_idx, 0))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_(), mk.task("kv_load", block):
                            # The K tile (or its staging), written by the copies below.
                            mk.take(launcher, block, owns=W((s_k_fp8 if k_stage_fp8 else s_k)[:]))
                            # The item's K block.
                            mk.take(launcher, block, owns=R(kv_box(k_stage_map if k_stage_fp8 else k_map, page_idx_k[0],
                                                                   kv_row_start)))
                            with txl.unroll(KV_SUBTILES(k_bytes)) as sub:
                                # PAGED_KV selects the rank and the coordinate tuple
                                # and nothing else; the staging destination is an
                                # independent axis (:1332-1340), so the two must not
                                # be composed with an `elif`.
                                if paged:
                                    txl.ptx[_TMA_G2S_4D_CACHE](
                                        txl.ptr_byte_offset(
                                            (s_k_fp8 if k_stage_fp8 else s_k).ptr_to([0, 0]),
                                            sub * N_BLOCK * _swizzle_elems(k_bytes) * k_bytes,
                                            ty=txl.Ptr(
                                                k_ty,
                                                (
                                                    (s_k_fp8 if k_stage_fp8 else s_k).ptr_to([0, 0])
                                                ).ty.scope,
                                            ),
                                        ),
                                        txl.address_of(k_stage_map if k_stage_fp8 else k_map),
                                        txl.int32(sub * _swizzle_elems(k_bytes)),
                                        txl.int32(0),
                                        head_kv_idx[0],
                                        page_idx_k[0],
                                        txl.cuda.cvta_generic_to_shared(
                                            (bar_k_tma if k_stage_fp8 else bar_k).ptr_to([0])
                                        ),
                                        _KV_TMA_CACHE_HINT,
                                    )
                                else:
                                    txl.ptx[_TMA_G2S_3D_CACHE](
                                        txl.ptr_byte_offset(
                                            (s_k_fp8 if k_stage_fp8 else s_k).ptr_to([0, 0]),
                                            sub * N_BLOCK * _swizzle_elems(k_bytes) * k_bytes,
                                            ty=txl.Ptr(
                                                k_ty,
                                                (
                                                    (s_k_fp8 if k_stage_fp8 else s_k).ptr_to([0, 0])
                                                ).ty.scope,
                                            ),
                                        ),
                                        txl.address_of(k_stage_map if k_stage_fp8 else k_map),
                                        txl.int32(sub * _swizzle_elems(k_bytes)),
                                        head_kv_idx[0],
                                        kv_row_start,
                                        txl.cuda.cvta_generic_to_shared(
                                            (bar_k_tma if k_stage_fp8 else bar_k).ptr_to([0])
                                        ),
                                        _KV_TMA_CACHE_HINT,
                                    )
                            # OUTSIDE the paged/flat conditional, as in the source
                            # (:1579-1580): an arm that omitted it would never signal
                            # the barrier and the MMA warp's wait would hang.
                            # The copies and the source's arrive.release.cta.
                            mk.give(k_tma_link if k_stage_fp8 else k_link, 0, at=(0,), completion="target",
                                    arrival_count=1, owns=W((s_k_fp8 if k_stage_fp8 else s_k)[:]))
                    with txl.if_(warp_idx == KV_LOAD_WARP_BASE + 1), txl.then_():
                        page_idx_v = txl.alloc_local((1,), "int32")
                        if paged:
                            with mk.task("attention", block):
                                txl.assign(page_idx_v[0], ld_shared_i32(s_paged_kv_idx, 0))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_(), mk.task("kv_load", block):
                            # The V tile (or its staging), written by the copies below.
                            mk.take(launcher, block, owns=W((s_v_fp8 if v_stage_fp8 else s_v)[:]))
                            # The item's V block.
                            mk.take(launcher, block, owns=R(kv_box(v_stage_map if v_stage_fp8 else v_map, page_idx_v[0],
                                                                   kv_row_start)))
                            with txl.unroll(KV_SUBTILES(v_bytes)) as sub:
                                if paged:
                                    txl.ptx[_TMA_G2S_4D_CACHE](
                                        txl.ptr_byte_offset(
                                            (s_v_fp8 if v_stage_fp8 else s_v).ptr_to([0, 0]),
                                            sub * N_BLOCK * _swizzle_elems(v_bytes) * v_bytes,
                                            ty=txl.Ptr(
                                                v_ty,
                                                (
                                                    (s_v_fp8 if v_stage_fp8 else s_v).ptr_to([0, 0])
                                                ).ty.scope,
                                            ),
                                        ),
                                        txl.address_of(v_stage_map if v_stage_fp8 else v_map),
                                        txl.int32(sub * _swizzle_elems(v_bytes)),
                                        txl.int32(0),
                                        head_kv_idx[0],
                                        page_idx_v[0],
                                        txl.cuda.cvta_generic_to_shared(
                                            (bar_v_tma if v_stage_fp8 else bar_v).ptr_to([0])
                                        ),
                                        _KV_TMA_CACHE_HINT,
                                    )
                                else:
                                    txl.ptx[_TMA_G2S_3D_CACHE](
                                        txl.ptr_byte_offset(
                                            (s_v_fp8 if v_stage_fp8 else s_v).ptr_to([0, 0]),
                                            sub * N_BLOCK * _swizzle_elems(v_bytes) * v_bytes,
                                            ty=txl.Ptr(
                                                v_ty,
                                                (
                                                    (s_v_fp8 if v_stage_fp8 else s_v).ptr_to([0, 0])
                                                ).ty.scope,
                                            ),
                                        ),
                                        txl.address_of(v_stage_map if v_stage_fp8 else v_map),
                                        txl.int32(sub * _swizzle_elems(v_bytes)),
                                        head_kv_idx[0],
                                        kv_row_start,
                                        txl.cuda.cvta_generic_to_shared(
                                            (bar_v_tma if v_stage_fp8 else bar_v).ptr_to([0])
                                        ),
                                        _KV_TMA_CACHE_HINT,
                                    )
                            # The copies and the source's arrive.release.cta.
                            mk.give(v_tma_link if v_stage_fp8 else v_link, 0, at=(0,), completion="target",
                                    arrival_count=1, owns=W((s_v_fp8 if v_stage_fp8 else s_v)[:]))
                    if k_stage_fp8 or v_stage_fp8:
                        bar_sync_named(BAR_KV_LOAD, WARP_SIZE * NUM_KV_LOAD_WARPS)

        # -----------------------------------------------------------------------
        # ROLE: the single MMA-issue warp, warp 12; also the TMEM allocator warp
        # (:1088-1111, :1938-2183).
        # -----------------------------------------------------------------------
        with txl.if_(warp_idx == MMA_WARP_ID), txl.then_():
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(NUM_REGS_OTHER))
                txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                    txl.address_of(tmem_start_addr[0]), txl.uint32(TMEM_TOTAL)
                )
                # The retrieve barrier spans both softmax warpgroups plus this warp
                # (:767-772). On the fp8 paths that also makes the first QK wait for
                # the shared-memory dequantization, without a separate edge.
                bar_sync_named(BAR_TMEM_ALLOC, WARP_SIZE * (WARPS_PER_GROUP * 2 + 1))

                with mk.task("attention", block):
                    mma_count_raw = ld_shared_i32(s_row_meta, 3)
                mma = mk.task("mma", block)
                mma.__enter__()
                mk.take(launcher, block, owns=tmem_cols(0, TMEM_TOTAL))
                with txl.if_(mma_count_raw > 0), txl.then_():
                    num_q_groups_mma = uceil_div_i32(mma_count_raw, q_tokens_per_group)

                    # Operand descriptors. The Q ring is walked by adding a
                    # compile-time 16-byte offset to the A descriptor rather than
                    # rebuilding it, which is what the source's `wrap`/`advance`
                    # pre-bound partials do in PTX registers (:1990-1995).
                    q_desc = txl.SmemDescriptor()
                    q_desc.init(s_q.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)
                    q_desc.make_lo_uniform()
                    k_desc = txl.SmemDescriptor()
                    k_desc.init(s_k.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)
                    k_desc.make_lo_uniform()
                    v_desc = txl.SmemDescriptor()
                    v_desc.init(s_v.ptr_to([0, 0]), ldo=1024, sdo=64, swizzle=3)
                    v_desc.make_lo_uniform()

                    mk.take(k_link, 0, at=(0, 0), owns=W(s_k[:]))

                    # Issue order (:2070-2077): Q0K, Q1K, P0V, Q2K, P1V, ...
                    # QK(qi) consumes S slot qi&1; PV(qi-2) frees that slot before
                    # QK(qi) reuses it, so a 2-slot S ring is safe.
                    mk.take(q_full_link, 0, at=(0, 0), owns=(q_ring_slot(0), meta_slot(0)))
                    mk.take(s_empty_link, -2, at=(0, 1), owns=())
                    _issue_qk(
                        0, 0, q_desc, k_desc, qk_mma_kind, qk_dtype, tmem_s_col, tmem_stage_stride
                    )
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        mk.give(s_full_link, 0, at=(0,), completion="tcgen05", owns=(meta_slot(0), s_cols(0)))
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        mk.give(q_empty_link, 0, at=(0,), completion="tcgen05", owns=q_ring_slot(0))

                    with txl.if_(num_q_groups_mma > 1), txl.then_():
                        mk.take(q_full_link, 1, at=(1, 0), owns=(q_ring_slot(1), meta_slot(1)))
                        mk.take(s_empty_link, -1, at=(1, 1), owns=())
                        _issue_qk(
                            1,
                            1,
                            q_desc,
                            k_desc,
                            qk_mma_kind,
                            qk_dtype,
                            tmem_s_col,
                            tmem_stage_stride,
                        )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(s_full_link, 1, at=(1,), completion="tcgen05", owns=(meta_slot(1), s_cols(1)))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(q_empty_link, 1, at=(1,), completion="tcgen05", owns=q_ring_slot(1))

                    # V is waited only after the two prologue QKs, so its TMA
                    # overlaps them (:2094).
                    mk.take(v_link, 0, at=(0, 0), owns=W(s_v[:]))

                    with txl.serial(2, num_q_groups_mma, unroll=False) as qi:
                        pv_qi = qi - 2
                        pv_slot = txl.bitwise_and(pv_qi, 1)
                        pv_phase = udiv_i32(pv_qi, 2) & 1
                        mk.take(p_full_link, pv_qi, at=(pv_slot, pv_phase), owns=p_head(pv_slot))
                        mk.take(o_empty_link, pv_qi - 2, at=(pv_slot, pv_phase ^ 1),
                                owns=o_cols(pv_slot, pv_qi >= 2))
                        # Port: P and the free O slot came from the softmax threads' tcgen05.st/ld (records/msa_sparse_atten_fwd/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        _issue_pv(
                            pv_slot,
                            v_desc,
                            pv_mma_kind,
                            pv_dtype,
                            tmem_o_col,
                            tmem_o_stage_stride,
                            tmem_p_col,
                            tmem_stage_stride,
                            lambda: mk.take(p_last_full_link, pv_qi, at=(pv_slot, pv_phase),
                                            owns=p_tail(pv_slot)),
                        )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(o_full_link, pv_qi, at=(pv_slot,), completion="tcgen05", owns=o_cols(pv_slot))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(p_last_empty_link, pv_qi, at=(pv_slot,), completion="tcgen05", owns=())
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(p_empty_link, pv_qi, at=(pv_slot,), completion="tcgen05", owns=())

                        q_slot = qi % Q_STAGE
                        q_phase = udiv_i32(qi, Q_STAGE) & 1
                        s_slot = txl.bitwise_and(qi, 1)
                        s_phase = udiv_i32(qi, 2) & 1
                        mk.take(q_full_link, qi, at=(q_slot, q_phase), owns=(q_ring_slot(q_slot), meta_slot(qi)))
                        mk.take(s_empty_link, qi - 2, at=(s_slot, s_phase ^ 1),
                                owns=(meta_slot(qi - 4, qi >= 4), s_low(s_slot, qi >= 2)))
                        # The S-slot test is a runtime branch that duplicates the
                        # whole 8-instruction chain in the emitted code; the Q-slot
                        # choice collapses into an address select (export: two
                        # chains behind `@%p bra`, one PV chain).
                        with txl.if_(s_slot == 0):
                            with txl.then_():
                                _issue_qk(
                                    0,
                                    q_slot,
                                    q_desc,
                                    k_desc,
                                    qk_mma_kind,
                                    qk_dtype,
                                    tmem_s_col,
                                    tmem_stage_stride,
                                )
                            with txl.else_():
                                _issue_qk(
                                    1,
                                    q_slot,
                                    q_desc,
                                    k_desc,
                                    qk_mma_kind,
                                    qk_dtype,
                                    tmem_s_col,
                                    tmem_stage_stride,
                                )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(s_full_link, qi, at=(s_slot,), completion="tcgen05",
                                    owns=(meta_slot(qi), s_cols(s_slot)))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(q_empty_link, qi, at=(q_slot,), completion="tcgen05",
                                    owns=(q_ring_slot(q_slot), meta_slot(qi - 4, qi >= 4)))

                    # Drain the last one or two PV tiles (:2152-2183).
                    drain_begin = txl.if_then_else(num_q_groups_mma == 1, 0, num_q_groups_mma - 2)
                    with txl.serial(drain_begin, num_q_groups_mma, unroll=False) as pv_qi2:
                        pv_slot2 = txl.bitwise_and(pv_qi2, 1)
                        pv_phase2 = udiv_i32(pv_qi2, 2) & 1
                        mk.take(p_full_link, pv_qi2, at=(pv_slot2, pv_phase2), owns=p_head(pv_slot2))
                        mk.take(o_empty_link, pv_qi2 - 2, at=(pv_slot2, pv_phase2 ^ 1),
                                owns=o_cols(pv_slot2, pv_qi2 >= 2))
                        # Port: P and the free O slot came from the softmax threads' tcgen05.st/ld (records/msa_sparse_atten_fwd/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        _issue_pv(
                            pv_slot2,
                            v_desc,
                            pv_mma_kind,
                            pv_dtype,
                            tmem_o_col,
                            tmem_o_stage_stride,
                            tmem_p_col,
                            tmem_stage_stride,
                            lambda: mk.take(p_last_full_link, pv_qi2, at=(pv_slot2, pv_phase2),
                                            owns=p_tail(pv_slot2)),
                        )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(o_full_link, pv_qi2, at=(pv_slot2,), completion="tcgen05", owns=o_cols(pv_slot2))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(p_last_empty_link, pv_qi2, at=(pv_slot2,), completion="tcgen05", owns=())
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(p_empty_link, pv_qi2, at=(pv_slot2,), completion="tcgen05", owns=())

                mma.__exit__(None, None, None)
                txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
                bar_sync_named(BAR_TMEM_ALLOC, WARP_SIZE * (WARPS_PER_GROUP * 2 + 1))
                # The contract forbids a native load on a shared buffer, so the
                # allocated base comes back through an explicit ld.shared.
                tmem_base = txl.alloc_local((1,), "uint32")
                txl.ptx.ld.shared.u32(tmem_base[0], tmem_start_addr.ptr_to([0]))
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                    tmem_base[0], txl.uint32(TMEM_TOTAL)
                )
                # No matching griddepcontrol.wait anywhere in this kernel, so no
                # launch attribute is needed -- only a waiting kernel needs one.
                txl.ptx.griddepcontrol.launch_dependents()

        # -----------------------------------------------------------------------
        # ROLE: softmax warpgroups 0 and 1, with the epilogue fused in
        # (:1113-1235, :2186-2352, :2659-3020).
        #
        # `stage` is a compile-time constant, so this body is emitted once per
        # warpgroup -- which is what the export shows, every single-site operation
        # inside it appearing exactly twice.
        # -----------------------------------------------------------------------
        def epilogue_step(
            stage, qi_group, qidx_meta_slot, group_tidx, count_raw, q_batch_off, scale_log2
        ):
            """Scale O by 1/row_sum and store it, then store LSE (:2659-3020).

            This departs from the reference, which reads O with
            ``Ld16x256bOp(Repetition(8))``. That shape's register map on SM100 is
            ``row = warp*32 + lane//4 + 8*((r//2)%2)``,
            ``col = pass*64 + (lane%4)*2 + (r//4)*8 + r%2`` -- one instruction
            covering a strided 64-row subset, whose 128-row bookkeeping has no
            counterpart in the reference to transcribe. This port reads with
            ``32x32b.x32`` instead, whose map is the identity (thread = M row,
            register = column). That is the shape all
            three merged flashmla epilogues use. The stored values are unchanged;
            the load instruction count per warpgroup goes from 2 to 4, and the
            swizzle-inverse column remap drops out, because it exists only to undo
            the 16x256b fragment's permutation.
            """
            slot = txl.bitwise_and(qi_group, 1)
            phase = udiv_i32(qi_group, 2) & 1
            mk.take(o_full_link, qi_group, at=(slot, phase), owns=o_cols(slot))
            # Port: O was written by the PV the commit tracks (records/msa_sparse_atten_fwd/plan.md).
            txl.ptx.tcgen05.fence__after_thread_sync()

            # Decode the packed qsplit once per group into the 2-deep caches; every
            # per-store read below comes out of these, never out of s_qidx_meta.
            with txl.if_(group_tidx < q_tokens_per_group), txl.then_():
                word = ld_shared_i32(s_qidx_meta, qidx_meta_slot + group_tidx)
                st_shared_i32(
                    s_q_idx,
                    slot * q_tokens_per_group + group_tidx,
                    txl.bitwise_and(word, Q_IDX_MASK),
                )
                st_shared_i32(
                    s_split_idx,
                    slot * q_tokens_per_group + group_tidx,
                    txl.bitwise_and(txl.shift_right(word, SLOT_SHIFT), SLOT_MASK),
                )
                # The token's output rows: its qheadperkv partial rows of its split slot and their LSEs.
                mk.take(launcher, block, owns=token_outputs(word, qi_group * q_tokens_per_group + group_tidx,
                                                            count_raw, q_batch_off))
            bar_sync_named(BAR_EPILOGUE + stage, SOFTMAX_THREADS)

            # Four `16x256b.x8` reads tile the 128x128 accumulator: the lane half
            # picks rows `lane_base + 0..15` of each warp's 32, the column half
            # picks 64 of the 128 columns. Each hands the thread 32 registers.
            #
            # This shape, not `32x32b`, is what makes the stores coalesce. Here
            # lanes 0-3 of a warp hold four columns of ONE row, so a store
            # instruction covers eight rows in contiguous 64-byte runs -- 16
            # sectors for 512 bytes, the minimum. Under `32x32b` the thread IS the
            # row, so every lane of a store lands on a different row 512 bytes
            # away: the same bytes at twice the sectors.
            warp_in_wg = group_tidx // WARP_SIZE
            lane_in_warp = group_tidx - warp_in_wg * WARP_SIZE
            row_of_lane = warp_in_wg * 32 + lane_in_warp // 4
            col_of_lane = (lane_in_warp % 4) * 2

            # `lane_base` and `col_base` stay Python ints through the inline call,
            # which keeps the TMEM address and the group's column base constant.
            def load_o_instruction(o_regs, lane_base, col_base):
                txl.ptx[_TMEM_LD_16](
                    *[o_regs[i] for i in range(32)],
                    txl.cast(tmem_o_col + slot * tmem_o_stage_stride + col_base, "uint32")
                    + txl.uint32(lane_base << 16),
                )

            def store_o_instruction(o_regs, lane_base, col_base):
                # Keep this as trace-time expansion: `grp` selects Python-list
                # registers and fixes the parity/store width for each emitted op.
                for grp in range(2 * _GROUPS_PER_PARITY[partial_dtype]):
                    parity = grp // _GROUPS_PER_PARITY[partial_dtype]
                    kb = (grp % _GROUPS_PER_PARITY[partial_dtype]) * _KS_PER_STORE[partial_dtype]
                    regs = [
                        4 * (kb + t) + 2 * parity + j
                        for t in range(_KS_PER_STORE[partial_dtype])
                        for j in (0, 1)
                    ]
                    # `tok` is the token within the group, `row_in_tok` the head
                    # inside that token.
                    row = row_of_lane + lane_base + 8 * parity
                    tok = udiv_i32(row, qheadperkv)
                    row_in_tok = row - tok * qheadperkv
                    qi = qi_group * q_tokens_per_group + tok
                    with txl.if_(qi < count_raw), txl.then_():
                        # Re-read per store, as the reference does: nothing here is
                        # hoisted out of the column loop, the reciprocal included
                        # (:2785-2800, measured one of each per 128-bit store).
                        q_idx_e = ld_shared_i32(s_q_idx, slot * q_tokens_per_group + tok)
                        split_e = ld_shared_i32(s_split_idx, slot * q_tokens_per_group + tok)
                        row_sum_e = ld_shared_f32(s_scale, slot * M_BLOCK * 2 + row)
                        safe_sum = txl.if_then_else(
                            txl.Or(row_sum_e == txl.float32(0.0), row_sum_e != row_sum_e),
                            txl.float32(1.0),
                            row_sum_e,
                        )
                        row_scale = txl.alloc_local((1,), "float32")
                        txl.ptx.rcp.approx.ftz.f32(row_scale[0], safe_sum)
                        q_abs_e = q_batch_off + q_idx_e
                        flat_row = (
                            txl.cast(split_e, "int64")
                            * txl.cast(total_q, "int64")
                            * txl.cast(head_q, "int64")
                            + txl.cast(q_abs_e, "int64") * txl.cast(head_q, "int64")
                            + txl.cast(head_kv_idx[0] * qheadperkv + row_in_tok, "int64")
                        )
                        # The group's first register sits at column
                        # `col_base + (lane%4)*2 + 8*kb`; the fake-column map turns
                        # that into the contiguous output address.
                        store_col = _fake_col(partial_dtype, col_base + col_of_lane + 8 * kb)
                        scaled = txl.alloc_local((_STORE_LANES[partial_dtype],), "float32")
                        _scale_gather(scaled, o_regs, regs, row_scale[0])
                        _store_o_partial(
                            o_partial,
                            flat_row * txl.int64(HEAD_DIM) + txl.cast(store_col, "int64"),
                            scaled,
                            partial_dtype,
                        )

            # All four reads are issued before the single wait. `wait::ld` drains
            # every TMEM load this thread has outstanding, so one after the last
            # issue still orders all four ahead of the first store that reads them
            # -- and the four now overlap instead of draining one at a time.
            o_regs_0 = txl.alloc_local((32,), "float32")
            o_regs_1 = txl.alloc_local((32,), "float32")
            o_regs_2 = txl.alloc_local((32,), "float32")
            o_regs_3 = txl.alloc_local((32,), "float32")
            load_o_instruction(o_regs_0, 0, 0)
            load_o_instruction(o_regs_1, 0, 64)
            load_o_instruction(o_regs_2, 16, 0)
            load_o_instruction(o_regs_3, 16, 64)
            txl.ptx.tcgen05.wait__ld.sync.aligned()
            store_o_instruction(o_regs_0, 0, 0)
            store_o_instruction(o_regs_1, 0, 64)
            store_o_instruction(o_regs_2, 16, 0)
            store_o_instruction(o_regs_3, 16, 64)

            # LSE: one row per thread (:2987-3016).
            tok_l = udiv_i32(group_tidx, qheadperkv)
            h_local = group_tidx - tok_l * qheadperkv
            with txl.if_(qi_group * q_tokens_per_group + tok_l < count_raw), txl.then_():
                row_sum_l = ld_shared_f32(s_scale, slot * M_BLOCK * 2 + group_tidx)
                row_max_l = ld_shared_f32(s_scale, slot * M_BLOCK * 2 + M_BLOCK + group_tidx)
                lg = txl.alloc_local((1,), "float32")
                txl.ptx.lg2.approx.ftz.f32(lg[0], row_sum_l)
                lse_val = txl.if_then_else(
                    txl.Or(row_sum_l == txl.float32(0.0), row_sum_l != row_sum_l),
                    -txl.infinity(ty="float32"),
                    (row_max_l * scale_log2 + lg[0]) * txl.float32(LN_2),
                )
                q_idx_l = ld_shared_i32(s_q_idx, slot * q_tokens_per_group + tok_l)
                split_l = ld_shared_i32(s_split_idx, slot * q_tokens_per_group + tok_l)
                h_abs = head_kv_idx[0] * qheadperkv + h_local
                lse_flat = (
                    txl.cast(split_l, "int64")
                    * txl.cast(total_q, "int64")
                    * txl.cast(head_q, "int64")
                    + txl.cast(q_batch_off + q_idx_l, "int64") * txl.cast(head_q, "int64")
                    + txl.cast(h_abs, "int64")
                )
                txl.ptx.st.global_.f32(lse_partial.ptr_to([lse_flat]), lse_val)
                if temperature:
                    temp_sum = ld_shared_f32(s_scale_temp, slot * M_BLOCK + group_tidx)
                    lgt = txl.alloc_local((1,), "float32")
                    txl.ptx.lg2.approx.ftz.f32(lgt[0], temp_sum)
                    lse_t = txl.if_then_else(
                        txl.Or(temp_sum == txl.float32(0.0), temp_sum != temp_sum),
                        NEG_INF,
                        (row_max_l * lse_temperature_scale_log2 + lgt[0]) * txl.float32(LN_2),
                    )
                    txl.ptx.st.global_.f32(lse_temperature_partial.ptr_to([lse_flat]), lse_t)

            bar_sync_named(BAR_EPILOGUE + stage, SOFTMAX_THREADS)
            # The release in a Task of its own: the warpgroup takes it two groups later (a give and its take belong
            # to different Tiles).
            softmax_task[stage].__exit__(None, None, None)
            with mk.task("stats_free", stage):
                mk.give(stats_empty_link, qi_group, at=(slot,), owns=())
            softmax_task[stage] = mk.task("softmax", stage)
            softmax_task[stage].__enter__()
            # Port: this thread's O loads are ordered before the free O slot is published (records/msa_sparse_atten_fwd/plan.md).
            txl.ptx.tcgen05.fence__before_thread_sync()
            mk.give(o_empty_link, qi_group, at=(slot,), owns=o_cols(slot))

        def softmax_warpgroup(stage):
            # Both softmax roles are consecutive 128-thread warpgroups, so the
            # low seven thread-rank bits are their exact role-local id.  This is
            # the native tirx-lite pattern used by FlashAttention-4 as well; unlike
            # ``tidx - stage * 128`` it also makes the 0..127 range explicit to
            # unsigned quotient lowering without relying on a separate warp-id
            # predicate to constrain ``tidx``.
            group_tidx = txl.local_scalar("int32", init=txl.bitwise_and(tidx, SOFTMAX_THREADS - 1))
            with mk.task("attention", block):
                kv_block_sm = ld_shared_i32(s_row_meta, 1)
                count_raw_sm = ld_shared_i32(s_row_meta, 3)
                kv_valid_cols = ld_shared_i32(s_row_meta, 4)
                q_batch_off_sm = ld_shared_i32(s_row_meta, 5)
                # Read unconditionally, as the source does (:1119-1127): both cells only
                # ever feed the diagonal mask, so a non-causal build leaves two dead
                # scalar loads behind rather than gating them away.
                causal_q_off = ld_shared_i32(s_row_meta, 7)
                diag_q_count_sm = ld_shared_i32(s_diag_q_count, 0)
            softmax_task[stage] = mk.task("softmax", stage)
            softmax_task[stage].__enter__()
            # The warpgroup's halves of the statistics and the epilogue caches; with fp8 staging the tile it
            # converts into.
            mk.take(launcher, block, owns=(
                W(s_scale[stage * M_BLOCK * 2 : (stage + 1) * M_BLOCK * 2]),
                *((W(s_scale_temp[stage * M_BLOCK : (stage + 1) * M_BLOCK]),) if temperature else ()),
                W(s_split_idx[stage * q_tokens_per_group : (stage + 1) * q_tokens_per_group]),
                W(s_q_idx[stage * q_tokens_per_group : (stage + 1) * q_tokens_per_group]),
                *((W(s_k[:]),) if stage == 0 and k_stage_fp8 else ()),
                *((W(s_v[:]),) if stage == 1 and v_stage_fp8 else ()),
            ))

            # FP8 staging (:1255-1303, :1488-1516). This is NOT in the load warps:
            # the TMA lands raw fp8 in the staging tile and a whole softmax
            # warpgroup converts it into the tile the MMA reads, before entering its
            # own loop. WG0 takes K, WG1 takes V.
            if stage == 0 and k_stage_fp8:
                _dequant_kv_linked(
                    s_k_fp8,
                    s_k,
                    lambda: mk.take(k_tma_link, 0, at=(0, 0), owns=W(s_k_fp8[:])),
                    lambda: mk.give(k_link, 0, at=(0,), owns=W(s_k[:])),
                    BAR_KV_DEQUANT_K,
                    count_raw_sm,
                    group_tidx,
                    1 if v_stage_fp8 else DEQUANT_BATCH,
                )
            if stage == 1 and v_stage_fp8:
                _dequant_kv_linked(
                    s_v_fp8,
                    s_v,
                    lambda: mk.take(v_tma_link, 0, at=(0, 0), owns=W(s_v_fp8[:])),
                    lambda: mk.give(v_link, 0, at=(0,), owns=W(s_v[:])),
                    BAR_KV_DEQUANT_V,
                    count_raw_sm,
                    group_tidx,
                    1 if k_stage_fp8 else DEQUANT_BATCH,
                )

            bar_sync_named(BAR_TMEM_ALLOC, WARP_SIZE * (WARPS_PER_GROUP * 2 + 1))

            # Each group re-enters the Task; its epilogue leaves it for the statistics' release.
            softmax_task[stage].__exit__(None, None, None)
            with txl.if_(count_raw_sm > 0), txl.then_():
                num_q_groups_sm = uceil_div_i32(count_raw_sm, q_tokens_per_group)
                # Zero unless causal (:2461-2463); it only ever offsets the
                # diagonal column limit, which a non-causal build never computes.
                if causal:
                    kv_block_col_start = kv_block_sm * N_BLOCK
                else:
                    kv_block_col_start = 0
                # WG0 takes the even Q groups, WG1 the odd ones (:2465-2468).
                num_stage_groups = udiv_i32(num_q_groups_sm + (1 - stage), 2)

                with txl.serial(0, num_stage_groups, unroll=False) as qi_iter:
                    softmax_task[stage] = mk.task("softmax", stage)
                    softmax_task[stage].__enter__()
                    qi_group = qi_iter * 2 + stage
                    phase = txl.bitwise_and(qi_iter, 1)
                    producer_phase = phase ^ 1
                    qidx_meta_slot = (
                        txl.bitwise_and(qi_group, QIDX_META_STAGES - 1) * q_tokens_per_group
                    )

                    # ---------------- softmax step (:2186-2352) ----------------
                    mk.take(s_full_link, qi_group, at=(stage, phase), owns=(meta_slot(qi_group), s_cols(stage)))
                    # Port: S was written by the QK the commit tracks (records/msa_sparse_atten_fwd/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    s_regs = txl.alloc_local((128,), "float32")
                    with txl.unroll(4) as chunk:
                        txl.ptx[_TMEM_LD_32](
                            *[s_regs[chunk * 32 + i] for i in range(32)],
                            txl.cuda.get_tmem_addr(
                                tmem_s_col + stage * tmem_stage_stride + chunk * 32, 0, 0
                            ),
                        )
                    txl.ptx.tcgen05.wait__ld.sync.aligned()

                    # Column-limit masking, and causal masking for the tokens on
                    # the diagonal. Both arms feed one r2p bit-test body, which is
                    # how the reference emits it too (mask.py:36-46, :71-121).
                    col_limit = txl.alloc_local((1,), "int32")
                    txl.assign(col_limit[0], kv_valid_cols)
                    if causal:
                        # How many of this group's tokens still sit on the causal
                        # diagonal and therefore need per-column masking
                        # (:2478-2486). A non-causal build passes a literal zero
                        # here and takes the column-limit-only arm (:2544-2548), so
                        # none of this is emitted.
                        qi_group_start = qi_group * q_tokens_per_group
                        masked_tok_count = txl.max(
                            0, txl.min(q_tokens_per_group, diag_q_count_sm - qi_group_start)
                        )
                        with txl.if_(masked_tok_count > 0), txl.then_():
                            tok_of_row = udiv_i32(group_tidx, qheadperkv)
                            q_idx_mask = txl.bitwise_and(
                                ld_shared_i32(s_qidx_meta, qidx_meta_slot + tok_of_row), Q_IDX_MASK
                            )
                            causal_col_limit = q_idx_mask + causal_q_off - kv_block_col_start + 1
                            txl.assign(col_limit[0], txl.min(kv_valid_cols, causal_col_limit))
                    with txl.if_(col_limit[0] < N_BLOCK), txl.then_():
                        with txl.unroll(N_BLOCK // MASK_R2P_CHUNK) as chunk:
                            shift = txl.max((chunk + 1) * MASK_R2P_CHUNK - col_limit[0], 0)
                            # `shr.u32` clamps a shift of 32 or more to zero, which
                            # is exactly what `r2p_bitmask_below` relies on for the
                            # chunks entirely past the column limit. A TIR-level
                            # shift is undefined there and leaves the chunk
                            # unmasked, which shows up as too-large row sums on the
                            # early query rows.
                            bits_reg = txl.alloc_local((1,), "uint32")
                            txl.ptx.shr.u32(
                                bits_reg[0], txl.uint32(0xFFFFFFFF), txl.cast(shift, "uint32")
                            )
                            bits = bits_reg[0]
                            signed_bits = txl.reinterpret(bits, ty="int32")
                            for i in range(MASK_R2P_CHUNK):
                                # The same bit pattern as the reference's
                                # `mask & (1 << i)`, spelled signed so bit 31 fits
                                # an int32 literal and stays one `and.b32` with an
                                # immediate rather than a shift plus a test.
                                imm = txl.local_scalar(
                                    "int32", init=txl.int32((1 << i) if i < 31 else -(1 << 31))
                                )
                                with (
                                    txl.if_(txl.bitwise_and(signed_bits, imm) == txl.int32(0)),
                                    txl.then_(),
                                ):
                                    txl.assign(s_regs[chunk * MASK_R2P_CHUNK + i], NEG_INF)

                    # One KV block per Q group, so this is always the first and
                    # only online-softmax step: no rescale of a running accumulator
                    # (:2284-2287).
                    row_max = txl.alloc_local((1,), "float32")
                    _row_max_128(s_regs, row_max, 0)
                    # `row_max_safe` (:246-247): a fully masked row has row_max
                    # -inf, and subtracting it would make every element NaN. The
                    # reference substitutes 0.0 before the scale-subtract; the
                    # row's sum then comes out 0 and the epilogue's zero guard
                    # turns it into a neutral partial.
                    txl.assign(
                        row_max[0],
                        txl.if_then_else(row_max[0] != NEG_INF, row_max[0], txl.float32(0.0)),
                    )
                    # Taken as a scalar, not recomputed: the reference folds
                    # `softmax_scale * log2(e)` on the host in double precision
                    # (:514), and redoing it in f32 here differs by one ULP, which
                    # propagates straight into every LSE.
                    scale_log2 = softmax_scale_log2
                    neg_max_scaled = -(row_max[0] * scale_log2)
                    with txl.unroll(N_BLOCK // 2) as ii:
                        i = ii * 2
                        _packed_f32x2(
                            "fma.rn.f32x2",
                            s_regs,
                            i,
                            i + 1,
                            s_regs[i],
                            s_regs[i + 1],
                            scale_log2,
                            scale_log2,
                            neg_max_scaled,
                            neg_max_scaled,
                        )

                    if temperature:
                        temp_row_sum = txl.alloc_local((1,), "float32")
                        _scaled_exp2_row_sum_128(s_regs, lse_temperature_inv_scale, temp_row_sum)

                    mk.take(p_last_empty_link, qi_group - 2, at=(stage, producer_phase), owns=())
                    mk.take(p_empty_link, qi_group - 2, at=(stage, producer_phase), owns=())

                    # exp2 with the reference's MUFU / polynomial mix, then the
                    # packed conversion into the P operand dtype (:2307-2312).
                    # 128 P values pack into 64 words as bf16, 32 as fp8; the
                    # store repetition follows (:2429-2439).
                    p_words = txl.alloc_local(
                        (N_BLOCK * _DTYPE_BYTES[pv_dtype] * 8 // 32,), "uint32"
                    )
                    # Preserve the parser kernel's trace-time expansion.  The
                    # zero-frequency specialization is also decided while tracing,
                    # so the modulo-by-zero arm remains unspellable.
                    for j in range(4):
                        for k in range(0, 32, 2):
                            # The zero-frequency arm is a SHORT-CIRCUIT, not a
                            # period of zero: `apply_exp2_convert` has its own
                            # `const_expr(ex2_emu_freq == 0)` branch
                            # (softmax.py:381-383) that takes real exp2 for both
                            # elements of every pair, with no polynomial and no
                            # `fmax` clamp. Reaching the modulo with a zero
                            # frequency would divide by zero at trace time.
                            if ex2_emu_freq == 0:
                                txl.ptx.ex2.approx.ftz.f32(s_regs[j * 32 + k], s_regs[j * 32 + k])
                                txl.ptx.ex2.approx.ftz.f32(
                                    s_regs[j * 32 + k + 1], s_regs[j * 32 + k + 1]
                                )
                            else:
                                use_mufu = txl.Or(
                                    (k % ex2_emu_freq) < (ex2_emu_freq - 4),
                                    txl.Or(j >= 3, j < EX2_EMU_START_FRG),
                                )
                                with txl.if_(use_mufu):
                                    with txl.then_():
                                        txl.ptx.ex2.approx.ftz.f32(
                                            s_regs[j * 32 + k], s_regs[j * 32 + k]
                                        )
                                        txl.ptx.ex2.approx.ftz.f32(
                                            s_regs[j * 32 + k + 1], s_regs[j * 32 + k + 1]
                                        )
                                    with txl.else_():
                                        _ex2_emulation_2(s_regs, j * 32 + k, j * 32 + k + 1)
                        _pack_p_words(p_words, s_regs, j, pv_dtype)

                    # Publish P in two pieces: the first three quarters early, so
                    # the MMA warp can start PV, and the last quarter on the
                    # separate barrier its instruction sequence blocks on.
                    split_idx = 4 * SPLIT_P_ARRIVE // N_BLOCK
                    rep = _P_STORE_REP[pv_dtype]
                    st_chain = _TMEM_ST[rep]
                    for k in range(4):
                        txl.ptx[st_chain](
                            txl.cuda.get_tmem_addr(
                                tmem_p_col + stage * tmem_stage_stride + k * rep, 0, 0
                            ),
                            *[p_words[k * rep + i] for i in range(rep)],
                        )
                        with txl.if_(k + 1 == split_idx), txl.then_():
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            # Port: the stores are ordered before P is published (records/msa_sparse_atten_fwd/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(p_full_link, qi_group, at=(stage,), owns=p_head(stage))
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # Port: likewise for the last quarter; it also covers the bar_s_empty arrive below (records/msa_sparse_atten_fwd/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(p_last_full_link, qi_group, at=(stage,), owns=p_tail(stage))

                    # The stats pipe's empty half is a credit on s_scale: it stops
                    # this group from overwriting the slot the epilogue two groups
                    # back has not drained (:2331).
                    mk.take(stats_empty_link, qi_group - 2, at=(stage, producer_phase), owns=())
                    row_sum = txl.alloc_local((1,), "float32")
                    _row_sum_128(s_regs, row_sum)
                    st_shared_f32(s_scale, stage * M_BLOCK * 2 + group_tidx, row_sum[0])
                    st_shared_f32(s_scale, stage * M_BLOCK * 2 + M_BLOCK + group_tidx, row_max[0])
                    if temperature:
                        st_shared_f32(s_scale_temp, stage * M_BLOCK + group_tidx, temp_row_sum[0])
                    txl.ptx.fence.proxy.async_.shared__cta()
                    # Frees S; returns the split words of the group before (its epilogue has read them).
                    mk.give(s_empty_link, qi_group, at=(stage,),
                            owns=(meta_slot(qi_group - 2, qi_group >= 2), s_low(stage)))

                    # ---------------- epilogue (:2659-3020) ----------------
                    bar_sync_named(BAR_EPILOGUE + stage, SOFTMAX_THREADS)
                    epilogue_step(
                        stage,
                        qi_group,
                        qidx_meta_slot,
                        group_tidx,
                        count_raw_sm,
                        q_batch_off_sm,
                        scale_log2,
                    )
                    softmax_task[stage].__exit__(None, None, None)

            bar_sync_named(BAR_TMEM_ALLOC, WARP_SIZE * (WARPS_PER_GROUP * 2 + 1))

        with txl.if_(warp_idx < SOFTMAX1_WARP_BASE), txl.then_():
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.inc.sync.aligned.u32(txl.uint32(num_regs_softmax))
                softmax_warpgroup(0)

        with (
            txl.if_(txl.And(warp_idx >= SOFTMAX1_WARP_BASE, warp_idx < Q_LOAD_WARP_BASE)),
            txl.then_(),
        ):
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.inc.sync.aligned.u32(txl.uint32(num_regs_softmax))
                softmax_warpgroup(1)


    parameters = [
        # K/V keep their three logical axes because the host-side TensorMap
        # encoding consumes that tensor ABI.  The body still addresses them
        # through the descriptor/base pointer; this rank is not a buffer view.
        ("k", txl.Tensor((txl.int64(), txl.int64(), txl.int64()), k_ty)),
        ("v", txl.Tensor((txl.int64(), txl.int64(), txl.int64()), v_ty)),
        ("k2q_q_indices", txl.Tensor((txl.int64(),), "int32")),
        ("k2q_qsplit_indices", txl.Tensor((txl.int64(),), "int32")),
        ("k2q_row_ptr", txl.Tensor((txl.int64(),), "int32")),
        ("scheduler_metadata", txl.Tensor((txl.int64(),), "int32")),
        ("work_count", txl.Tensor((txl.int64(),), "int32")),
        ("o_partial", txl.Tensor((txl.int64(),), partial_ty)),
        ("lse_partial", txl.Tensor((txl.int64(),), "float32")),
    ]
    if temperature:
        parameters.append(("lse_temperature_partial", txl.Tensor((txl.int64(),), "float32")))
    # Q is flattened only across token/head; HEAD_DIM remains the descriptor's
    # contiguous axis, so the launch argument is a rank-2 tensor.
    parameters.append(("q_flat", txl.Tensor((txl.int64(), txl.int64()), q_ty)))
    if paged:
        parameters.append(("page_table", txl.Tensor((txl.int64(),), "int32")))
    if seqused:
        parameters.append(("seqused_k", txl.Tensor((txl.int64(),), "int32")))
    parameters.extend(
        [
            ("cu_seqlens_q", txl.Tensor((txl.int64(),), "int32")),
            ("cu_seqlens_k", txl.Tensor((txl.int64(),), "int32")),
            ("softmax_scale_log2", "float32"),
            ("lse_temperature_scale_log2", "float32"),
            ("lse_temperature_inv_scale", "float32"),
            ("num_kv_blocks", "int32"),
            ("num_heads_kv", "int32"),
            ("seq_len_q", "int32"),
            ("work_capacity", "int32"),
            ("total_k", "int32"),
            ("total_q", "int32"),
            ("head_q", "int32"),
            ("nnz", "int32"),
            ("total_rows", "int32"),
            ("num_batches", "int32"),
            ("topk", "int32"),
        ]
    )
    names = tuple(name for name, _ in parameters)

    def entry(*args):
        values = dict(zip(names, args, strict=True))
        host = prepare_host(values)
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(block=TOTAL_WARPS * 32, grid=values["work_capacity"]),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )
        trace(values, host)

    entry.__name__ = KERNEL_META["name"]
    entry.__signature__ = inspect.Signature(
        [
            *[
                inspect.Parameter(
                    name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=annotation
                )
                for name, annotation in parameters
            ]
        ]
    )
    kernel = txl.kernel()(entry)
    return kernel.func


def get_kernel(*, backend_config=None, **config):
    """Return the native tirx-lite specialization for one compile key."""
    config.pop("label", None)
    return _make_kernel(**config, backend_config=backend_config)
