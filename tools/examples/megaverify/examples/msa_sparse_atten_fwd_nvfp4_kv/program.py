# This file is a TIRx port of code from MSA
# (https://github.com/MiniMax-AI/MSA @ 80434d7f), Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""MSA sparse-attention forward over NVFP4 K/V (split partials) decomposed into one Task per CTA; see records/msa_sparse_atten_fwd_nvfp4_kv/plan.md."""

import inspect

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.msa.sparse_atten_fwd_nvfp4_kv import (
    BAR_EPILOGUE,
    BAR_KV_DEQUANT_K,
    BAR_KV_DEQUANT_V,
    BAR_KV_LOAD,
    BAR_LOAD_WG,
    BAR_TMEM_ALLOC,
    DEQUANT_FP8_BATCH,
    DEQUANT_FP8_STAGED,
    DEQUANT_THREADS,
    DTYPE_MODES,
    EX2_EMU_FREQ_CAUSAL,
    EX2_EMU_RES,
    EX2_EMU_START_FRG,
    EX2_FRG_CNT,
    EX2_FRG_TILE,
    HEAD_DIM,
    KERNEL_META,
    KV_LOAD_WARP_BASE,
    K_TILE,
    LN_2,
    MASK_R2P_CHUNK,
    MMA_WARP_ID,
    M_BLOCK,
    NEG_INF,
    NUM_KV_LOAD_WARPS,
    NUM_Q_LOAD_WARPS,
    NUM_REGS_OTHER,
    NUM_REGS_SOFTMAX_CAUSAL,
    NUM_REGS_SOFTMAX_NONCAUSAL,
    NUM_REGS_STORE_CAUSAL,
    NUM_REGS_STORE_NONCAUSAL,
    NUM_THREADS,
    N_BLOCK,
    O_STAGE,
    PACKED_HEAD_DIM,
    QIDX_META_STAGES,
    Q_IDX_MASK,
    Q_LOAD_WARP_BASE,
    Q_STAGE,
    Q_SUBTILES,
    SCALE_COLS,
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
    _GATHER4_Q_CACHE_HINT,
    _GROUPS_PER_PARITY,
    _KS_PER_STORE,
    _L2_PROMOTION_256B,
    _MMA_CHAIN,
    _MMA_K,
    _MMA_KIND,
    _PV_A_COL_STEP,
    _PV_K_16B,
    _P_STORE_REP,
    _STORE_LANES,
    _SWIZZLE_128B,
    _TMA_G2S_2D_CACHE,
    _TMA_G2S_3D_CACHE,
    _TMA_G2S_4D_CACHE,
    _TMA_GATHER4_2D_CACHE,
    _TMA_GATHER4_PREFETCH,
    _TMA_NO_POLICY,
    _TMEM_LD_16,
    _TMEM_LD_32,
    _TMEM_ST,
    bar_arrive_named,
    bar_sync_named,
    _dequant_fp4x16_to_bf16,
    _dequant_fp4x8_scaled_e4m3,
    _ex2_emulation_2,
    _fake_col,
    _flat_kv_scale_row,
    _instr_desc,
    _issue_qk,
    ld_global_i32,
    ld_shared_f32,
    ld_shared_i32,
    _load_scale_bf16x2,
    _load_scale_e4m3_u8,
    _mbar_expect_tx,
    _pack_p_words,
    _packed_f32x2,
    _paged_kv_scale_row,
    _resolve_gather4_rows,
    _row_max_128,
    _row_sum_128,
    _scale_128x4_offset,
    _scale_gather,
    _scaled_exp2_row_sum_128,
    st_shared_f32,
    st_shared_i32,
    _store_o_partial,
    _swizzle_elems,
    _tcgen05_commit,
    _tirx_dtype,
    uceil_div_i32,
    udiv_i32,
)

R, W, tensor_map = mk.permission.R, mk.permission.W, mk.permission.tensor_map


def _dequant_kv_fp4(
    src,
    dst,
    scale,
    take_src,
    give_dst,
    bar_id,
    count_raw,
    group_tidx,
    token_base,
    num_heads_kv,
    head_kv_idx,
    k_global,
    mma_dtype,
    fold_global,
    paged,
    s_paged_kv_idx,
):
    """``original._dequant_kv_fp4``, copied so the controls can reach its synchronization; its staging wait and
    its ready arrive are the links' take and give (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).

    Turn one staged NVFP4 tile into the BF16 or FP8 tile the MMA reads.

    ``_load_k_fp4_to_smem`` / ``_load_v_fp4_to_smem`` (:1338-1674). The two are
    one program: they differ only in which staging buffer, destination and scale
    tensor they name, and -- in the source -- in a destination view whose
    majorness this port carries on the PV descriptor instead (see ``s_v``).

    A strided task loop, ``unroll=1``, over the tile's scale blocks. Sixteen FP4
    values arrive per task on the BF16 path and thirty-two on the FP8 pair path,
    because pairing two scale columns lets one task cover a whole 16-byte
    shared load.

    ``fold_global`` is the BF16-only ``has_k_global_scale`` hook: the tensor
    scale multiplies the block scale before either touches a value, which the
    export counts as one extra ``mul.rn.bf16x2`` (17 against 16). Under FP8 Q it
    is absent here and lands on the S accumulator instead.
    """
    with txl.if_(count_raw > 0), txl.then_():
        take_src()
        if mma_dtype == "float8_e4m3":
            # Pair form: two scale columns, 32 values, one 16-byte load.
            pairs_per_row = SCALE_COLS // 2
            total_pairs = N_BLOCK * pairs_per_row
            # BATCHED, against the source's rolled `unroll=1` (:1377).
            #
            # The codegen database's prefetch-depth entry keys the depth to how
            # many warpgroups contend on the same shared memory, and both
            # warpgroups dequantize here -- which argued for keeping this
            # rolled, and it was. But that measurement came from a different
            # kernel's fp8->bf16 pass at eight iterations per thread; this is
            # fp4->e4m3 at four, with a different instruction mix. The entry's
            # own boundary says depth transfers between neither kernels nor
            # passes and that only a sweep separates the axes, so it is measured
            # here rather than inherited.
            #
            # Issuing all four shared loads first means the conversion chain --
            # eight dependent ops before the first multiply -- stops sitting on
            # the critical path of the next load.
            staged = txl.alloc_local((DEQUANT_FP8_STAGED,), "uint32")
            for pre in range(DEQUANT_FP8_BATCH):
                task_pre = txl.local_scalar(
                    "int32", init=pre * DEQUANT_THREADS + group_tidx, name="task_pre"
                )
                row_pre = txl.local_scalar(
                    "int32", init=udiv_i32(task_pre, pairs_per_row), name="row_pre"
                )
                pair_pre = txl.local_scalar(
                    "int32", init=task_pre - row_pre * pairs_per_row, name="pair_pre"
                )
                txl.ptx.ld.shared.v4.b32(
                    staged[pre * 4],
                    staged[pre * 4 + 1],
                    staged[pre * 4 + 2],
                    staged[pre * 4 + 3],
                    src.ptr_to([row_pre, pair_pre * 16]),
                )
            for it in range(DEQUANT_FP8_BATCH):
                task = txl.local_scalar(
                    "int32", init=it * DEQUANT_THREADS + group_tidx, name="task"
                )
                row = txl.local_scalar("int32", init=udiv_i32(task, pairs_per_row), name="row")
                pair_col = txl.local_scalar(
                    "int32", init=task - row * pairs_per_row, name="pair_col"
                )
                if paged:
                    # Re-read EVERY ITERATION: the backend does not hoist this
                    # out of the rolled task loop (.loc 1 1384 K / :1558 V,
                    # inside the `.pragma "nounroll"` body), and lifting it
                    # changes the hottest loop's instruction count.
                    page_idx_d = txl.local_scalar(
                        "int32", init=ld_shared_i32(s_paged_kv_idx, 0), name="page_idx_d"
                    )
                    scale_row = txl.local_scalar(
                        "int32",
                        init=_paged_kv_scale_row(row, head_kv_idx, page_idx_d, num_heads_kv),
                        name="scale_row",
                    )
                else:
                    token = txl.local_scalar("int32", init=token_base + row, name="token")
                    scale_row = txl.local_scalar(
                        "int32",
                        init=_flat_kv_scale_row(token, head_kv_idx, num_heads_kv),
                        name="scale_row",
                    )
                src_words = txl.alloc_local((4,), "uint32")
                for w in range(4):
                    txl.assign(src_words[w], staged[it * 4 + w])
                scale_lo = _load_scale_e4m3_u8(
                    scale, _scale_128x4_offset(scale_row, pair_col * 2, SCALE_COLS)
                )
                scale_hi = _load_scale_e4m3_u8(
                    scale, _scale_128x4_offset(scale_row, pair_col * 2 + 1, SCALE_COLS)
                )
                out_words = txl.alloc_local((8,), "uint32")
                # `_dequant_fp4x32_to_fp8` (:1296-1317): the first two words take
                # the low scale column, the second two the high one.
                with txl.unroll(2) as w:
                    _dequant_fp4x8_scaled_e4m3(src_words[w], scale_lo, out_words, w * 2, w * 2 + 1)
                with txl.unroll(2) as w:
                    _dequant_fp4x8_scaled_e4m3(
                        src_words[w + 2], scale_hi, out_words, w * 2 + 4, w * 2 + 5
                    )
                with txl.unroll(2) as half:
                    txl.ptx.st.shared.v4.b32(
                        dst.ptr_to([row, pair_col * 32 + half * 16]),
                        out_words[half * 4],
                        out_words[half * 4 + 1],
                        out_words[half * 4 + 2],
                        out_words[half * 4 + 3],
                    )
        else:
            total_tasks = N_BLOCK * SCALE_COLS
            # ROLLED (`unroll=1`, :1444), for the same reason as the pair arm.
            with txl.serial(0, total_tasks // DEQUANT_THREADS, unroll=False) as it:
                task = txl.local_scalar(
                    "int32", init=it * DEQUANT_THREADS + group_tidx, name="task"
                )
                row = txl.local_scalar("int32", init=udiv_i32(task, SCALE_COLS), name="row")
                scale_col = txl.local_scalar(
                    "int32", init=task - row * SCALE_COLS, name="scale_col"
                )
                if paged:
                    # Same per-iteration re-read as the pair arm (.loc 1 1450 K
                    # / :1625 V, inside $L__BB0_89 / $L__BB0_120).
                    page_idx_s = txl.local_scalar(
                        "int32", init=ld_shared_i32(s_paged_kv_idx, 0), name="page_idx_s"
                    )
                    scale_row = txl.local_scalar(
                        "int32",
                        init=_paged_kv_scale_row(row, head_kv_idx, page_idx_s, num_heads_kv),
                        name="scale_row",
                    )
                else:
                    token = txl.local_scalar("int32", init=token_base + row, name="token")
                    scale_row = txl.local_scalar(
                        "int32",
                        init=_flat_kv_scale_row(token, head_kv_idx, num_heads_kv),
                        name="scale_row",
                    )
                src_words = txl.alloc_local((2,), "uint32")
                txl.ptx.ld.shared.v2.b32(
                    src_words[0], src_words[1], src.ptr_to([row, scale_col * 8])
                )
                combined = txl.alloc_local((1,), "uint32")
                _load_scale_bf16x2(
                    scale, _scale_128x4_offset(scale_row, scale_col, SCALE_COLS), combined
                )
                if fold_global:
                    # `cvt_f16x2_f32(g, g, BFloat16)` then `mul_bf16x2`
                    # (:1477-1483): the FP32 tensor scale is broadcast into both
                    # bf16 lanes and folded into the block scale, INSIDE the task
                    # loop -- the load is not hoisted, and the export shows one
                    # ld.global.f32 per task.
                    g = txl.alloc_local((1,), "float32")
                    txl.ptx.ld.global_.f32(g[0], k_global.ptr_to([0]))
                    g_bf16x2 = txl.alloc_local((1,), "uint32")
                    txl.ptx.cvt.rn.bf16x2.f32(g_bf16x2[0], g[0], g[0])
                    txl.ptx.mul.rn.bf16x2(combined[0], combined[0], g_bf16x2[0])
                out_words = txl.alloc_local((8,), "uint32")
                _dequant_fp4x16_to_bf16(src_words, combined[0], out_words)
                with txl.unroll(2) as half:
                    txl.ptx.st.shared.v4.b32(
                        dst.ptr_to([row, scale_col * 16 + half * 8]),
                        out_words[half * 4],
                        out_words[half * 4 + 1],
                        out_words[half * 4 + 2],
                        out_words[half * 4 + 3],
                    )
        txl.ptx.fence.proxy.async_.shared__cta()
        bar_sync_named(bar_id, DEQUANT_THREADS)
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
    """``original._issue_pv`` with a ``tcgen05.fence::after_thread_sync`` after its late-P wait (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md)."""
    mma_k = _MMA_K[kind]
    steps = N_BLOCK // mma_k
    split_step = SPLIT_P_ARRIVE // mma_k
    with txl.unroll(steps) as ki:
        with txl.if_(ki == split_step), txl.then_():
            wait_last()
            # Port: the last quarter of P came from the softmax threads' tcgen05.st (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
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
    dtype_mode = str(config.get("dtype", "bf16q"))
    partial_dtype = str(config.get("partial_dtype", "float32"))
    temperature = bool(config.get("temperature"))
    k_global = bool(config.get("k_global", True))
    paged = bool(config.get("paged", False))
    seqused = bool(config.get("seqused", False))
    if seqused and not paged:
        raise ValueError("seqused_k is only supported together with page_table")

    num_regs_softmax = NUM_REGS_SOFTMAX_CAUSAL if causal else NUM_REGS_SOFTMAX_NONCAUSAL
    num_regs_store = NUM_REGS_STORE_CAUSAL if causal else NUM_REGS_STORE_NONCAUSAL
    ex2_emu_freq = EX2_EMU_FREQ_CAUSAL if causal else 0

    mode = DTYPE_MODES[dtype_mode]
    q_dtype = mode["q"]
    # `k_dtype = v_dtype = q_dtype` (:333-334): the dequantization target is Q's
    # dtype, so unlike the BF16/FP8 forward there is no separate qk/pv choice
    # and ONE `mma_kind` covers both GEMMs (:347).
    mma_dtype = mode["mma"]
    qk_dtype = mma_dtype
    pv_dtype = mma_dtype
    q_ty = _tirx_dtype(q_dtype)
    qk_ty = _tirx_dtype(qk_dtype)
    pv_ty = _tirx_dtype(pv_dtype)
    partial_ty = _tirx_dtype(partial_dtype)
    qk_mma_kind = _MMA_KIND[qk_dtype]
    pv_mma_kind = _MMA_KIND[pv_dtype]
    q_bytes = _DTYPE_BYTES[q_dtype]
    mma_bytes = _DTYPE_BYTES[mma_dtype]
    # The FP8-Q-only hook: the K tensor scale cannot fold into E4M3 values, so
    # it multiplies the FP32 S accumulator instead (:2482-2491). Under BF16 Q it
    # folds into the dequantized K and this is False.
    s_hook_k_global = q_dtype == "float8_e4m3" and k_global
    fold_k_global = q_dtype != "float8_e4m3" and k_global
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

        # -----------------------------------------------------------------------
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
        # K and V are packed FP4 bytes and always land in a PLAIN staging tile, so
        # neither descriptor carries a swizzle -- the dequantization reads the tile
        # back in logical order, and a swizzled map would scramble every row while
        # still passing an isolated probe. Both keep the KV-head axis as a
        # descriptor mode, which is what makes the loads
        # `cp.async.bulk.tensor.3d`. The box spans the whole 64-byte packed row, so
        # one issue covers a tile: 8192 transaction bytes, half the sibling's.
        k_map = txl.stack_alloca("tensormap", 1)
        if paged:
            # Rank 4: the page becomes the outermost mode and the token coordinate
            # is pinned to 0. Load mode, completion, cache hint and the 8192-byte
            # transaction are unchanged from the flat form.
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                k_map,
                "uint8",
                4,
                k.data,
                PACKED_HEAD_DIM,
                N_BLOCK,
                num_heads_kv,
                total_k // N_BLOCK,
                PACKED_HEAD_DIM,
                N_BLOCK * PACKED_HEAD_DIM,
                num_heads_kv * N_BLOCK * PACKED_HEAD_DIM,
                PACKED_HEAD_DIM,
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
                k_map,
                "uint8",
                3,
                k.data,
                PACKED_HEAD_DIM,
                num_heads_kv,
                total_k,
                PACKED_HEAD_DIM,
                num_heads_kv * PACKED_HEAD_DIM,
                PACKED_HEAD_DIM,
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
        v_map = txl.stack_alloca("tensormap", 1)
        if paged:
            # Rank 4: the page becomes the outermost mode and the token coordinate
            # is pinned to 0. Load mode, completion, cache hint and the 8192-byte
            # transaction are unchanged from the flat form.
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled",
                v_map,
                "uint8",
                4,
                v.data,
                PACKED_HEAD_DIM,
                N_BLOCK,
                num_heads_kv,
                total_k // N_BLOCK,
                PACKED_HEAD_DIM,
                N_BLOCK * PACKED_HEAD_DIM,
                num_heads_kv * N_BLOCK * PACKED_HEAD_DIM,
                PACKED_HEAD_DIM,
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
                v_map,
                "uint8",
                3,
                v.data,
                PACKED_HEAD_DIM,
                num_heads_kv,
                total_k,
                PACKED_HEAD_DIM,
                num_heads_kv * PACKED_HEAD_DIM,
                PACKED_HEAD_DIM,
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

        return k_map, v_map, q_map

    def trace(values, host):
        k_scale = values["k_scale"]
        v_scale = values["v_scale"]
        k_global_scale = values.get("k_global_scale")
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
        scale_numel = values["scale_numel"]
        k_map, v_map, q_map = host

        # CUDA TRANSCRIPTION START
        block = txl.cta_id()
        tidx = txl.thread_id()
        # `make_warp_uniform(warp_idx())` (:657) lowers to a lane-0 shfl broadcast.
        # `txl.warp_id` is warp-uniform by construction, so the broadcast is redundant
        # here rather than load-bearing.
        warp_idx = txl.warp_id()
        lane_idx = txl.lane_id()

        def kv_box(tensor_map_handle, page, row_start):
            """The 128 packed keys (values) of the item's KV block, through the copy's TensorMap."""
            if paged:
                return tensor_map(txl.address_of(tensor_map_handle), (0, PACKED_HEAD_DIM), (0, N_BLOCK),
                                  (head_kv_idx[0], head_kv_idx[0] + 1), (page, page + 1))
            return tensor_map(txl.address_of(tensor_map_handle), (0, PACKED_HEAD_DIM),
                              (head_kv_idx[0], head_kv_idx[0] + 1), (row_start, row_start + N_BLOCK))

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

        # Work-item decode and the CTA-level early-out (:660-688).
        # The grid is sized by the work list's CAPACITY, so the tail CTAs retire.
        work_count_val = txl.local_scalar(
            "int32", init=ld_global_i32(work_count, 0), name="work_count_val"
        )
        cta_valid_work = txl.local_scalar(
            "int32", init=txl.cast(block < work_count_val, "int32"), name="cta_valid_work"
        )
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
        # The packed FP4 staging tiles, UNCONDITIONAL here -- every specialization of
        # this kernel dequantizes (:511-512), where the sibling gates its equivalents
        # on an fp8-staging predicate. Plain buffers, matching their unswizzled
        # descriptors.
        #
        # Both are declared (N_BLOCK, PACKED_HEAD_DIM) and indexed [token, byte].
        # The source declares sVFp4 column-major, (PACKED_HEAD_DIM, N_BLOCK) stride
        # (1, PACKED_HEAD_DIM) (:425-431), but its four dequant sites all compute the
        # same linear byte `row * (head_dim // 2) + byte_col` (:1398, :1464, :1572,
        # :1639) -- column-major V puts that byte at element (byte_col, row), i.e.
        # the same token-major packed bytes K reads from (row, byte_col). The two
        # tiles differ in declared layout, not in addressing.
        s_k_fp4 = pool.alloc((N_BLOCK, PACKED_HEAD_DIM), "uint8", align=1024)
        s_v_fp4 = pool.alloc((N_BLOCK, PACKED_HEAD_DIM), "uint8", align=1024)

        s_scale = pool.alloc((O_STAGE * M_BLOCK * 2,), "float32", align=16)
        if temperature:
            s_scale_temp = pool.alloc((O_STAGE * M_BLOCK,), "float32", align=16)
        s_split_idx = pool.alloc((O_STAGE * q_tokens_per_group,), "int32", align=16)
        s_q_idx = pool.alloc((O_STAGE * q_tokens_per_group,), "int32", align=16)
        s_row_meta = pool.alloc((8,), "int32", align=16)
        s_diag_q_count = pool.alloc((1,), "int32", align=16)
        # `sPagedKvIdx` (:552): the physical page for this CTA's KV block. Allocated
        # unconditionally, as the source does, so flat and paged share every later
        # offset. Written by thread 0; read by both KV-load warps AND, on the paged
        # path, once per iteration inside each dequant task loop.
        s_paged_kv_idx = pool.alloc((1,), "int32", align=16)
        s_q_load_m_idx = pool.alloc((Q_STAGE * q_tokens_per_group,), "int32", align=16)
        s_qidx_meta = pool.alloc((QIDX_META_STAGES * q_tokens_per_group,), "int32", align=16)

        bar_k = txl.MBarrier(pool, 1)
        bar_v = txl.MBarrier(pool, 1)
        # Unconditional, for the same reason the staging tiles are.
        bar_k_tma = txl.MBarrier(pool, 1)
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
        # K and V (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md): the KV warps' packed staging to the converting warpgroups (in the attention Task),
        # the converted tiles to the MMA warp.
        k_link = mk.link(mk.contracts.Mbarrier, bar_k)
        v_link = mk.link(mk.contracts.Mbarrier, bar_v)
        k_tma_link = mk.link(mk.contracts.Mbarrier, bar_k_tma)
        v_tma_link = mk.link(mk.contracts.Mbarrier, bar_v_tma)
        # P and O between the MMA warp and the softmax warpgroups (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
        p_full_link = mk.link(mk.contracts.Mbarrier, bar_p_full)
        p_last_full_link = mk.link(mk.contracts.Mbarrier, bar_p_last_full)
        o_full_link = mk.link(mk.contracts.Mbarrier, bar_o_full)
        o_empty_link = mk.link(mk.contracts.Mbarrier, bar_o_empty)

        # TMEM is represented by raw tcgen05 column operands in tirx-lite. The source
        # allocator's map is S0/S1 [0, 2*N_BLOCK), then O0/O1.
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

        # The item's row metadata and page, published to the CTA through the second bar.sync 0 of the prologue.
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
            return (W(s_row_meta[:]), W(s_diag_q_count[:]))

        # -----------------------------------------------------------------------
        # Prologue: descriptor prefetch, thread-0 metadata publish, barrier init.
        # -----------------------------------------------------------------------
        with txl.if_(warp_idx == 0), txl.then_():
            # ONLY the Q descriptor (:690-696). K and V are never prefetched -- the
            # export carries exactly one `prefetch.tensormap`. The two Q programs
            # also differ in election: the CUTE-atom (TMA-Q) arm issues it
            # unelected, the raw-descriptor gather4 arm elects one lane.
            if USE_GATHER4(qheadperkv):
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    txl.ptx.prefetch.tensormap(txl.address_of(q_map))
            else:
                txl.ptx.prefetch.tensormap(txl.address_of(q_map))

        # WARP 0, every lane, NO elect, and BEFORE the thread-0 metadata block
        # (:751-806). `mbarrier.init` is idempotent across the warp's 32 lanes, so
        # the reference does not elect, and the export shows the 24 inits inside a
        # plain `@%p bra` on the warp index with no `elect.sync`.
        with txl.if_(warp_idx == 0), txl.then_():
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
                txl.ptx.mbarrier.init.shared.b64(bar_p_last_empty.ptr_to([stage]), txl.uint32(1))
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

        # The pipeline init has its OWN fence and CTA barrier (:808-809); the
        # thread-0 metadata block below closes with a second pair (:891-892). Two
        # pairs, not one: the export carries `fence.mbarrier_init` twice.
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        with txl.if_(tidx == 0), txl.then_():
            # Thread 0 resolves the item's row: one Task, ending before the K/V barrier inits (Residual).
            metadata = mk.task("metadata", block)
            metadata.__enter__()
            mk.take(launcher, block, owns=(
                R(k2q_row_ptr[:]), R(k2q_q_indices[:]), R(cu_seqlens_q[:]), R(cu_seqlens_k[:]),
                *((R(seqused_k[:]),) if seqused else ()),
            ) + row_metadata())
            base_row_start = txl.local_scalar(
                "int32",
                init=ld_global_i32(k2q_row_ptr, head_kv_idx[0] * (total_rows + 1) + row_linear[0]),
                name="base_row_start",
            )
            row_start = txl.local_scalar(
                "int32", init=base_row_start + work_q_begin[0], name="row_start"
            )
            count_raw = txl.local_scalar("int32", init=work_q_count[0], name="count_raw")
            # Upstream reads this as `mPageTable.shape[1]` (:211). The table is
            # rectangular because `page_size == blk_kv`, so `num_batches *
            # pages_per_seq == num_pages == total_k / page_size`, and the quotient
            # of two ABI scalars recovers it without a new argument.
            if paged:
                pages_per_seq = txl.local_scalar(
                    "int32",
                    init=udiv_i32(udiv_i32(total_k, N_BLOCK), num_batches),
                    name="pages_per_seq",
                )
            # `_logical_seqlen_k` (:205-216) in the source's priority order:
            # `seqused` FIRST, then the paged capacity, then the cu_seqlens
            # difference. Testing paged first would substitute the zero-padded
            # capacity for a shorter supplied length.
            if seqused:
                seqlen_k = txl.local_scalar(
                    "int32", init=ld_global_i32(seqused_k, batch_idx[0]), name="seqlen_k"
                )
            elif paged:
                seqlen_k = txl.local_scalar("int32", init=pages_per_seq * N_BLOCK, name="seqlen_k")
            else:
                seqlen_k = txl.local_scalar(
                    "int32",
                    init=ld_global_i32(cu_seqlens_k, batch_idx[0] + 1)
                    - ld_global_i32(cu_seqlens_k, batch_idx[0]),
                    name="seqlen_k",
                )
            kv_valid_cols = txl.local_scalar(
                "int32",
                init=txl.min(txl.max(seqlen_k - kv_block_idx[0] * N_BLOCK, 0), N_BLOCK),
                name="kv_valid_cols",
            )
            q_batch_offset = txl.local_scalar(
                "int32", init=ld_global_i32(cu_seqlens_q, batch_idx[0]), name="q_batch_offset"
            )
            k_batch_offset = txl.local_scalar("int32", init=txl.int32(0), name="k_batch_offset")
            if not paged:
                txl.assign(k_batch_offset, ld_global_i32(cu_seqlens_k, batch_idx[0]))
            # `seqlen_q` and therefore `causal_q_offset` are needed BEFORE the
            # second store, because the eight words go out as TWO four-word vector
            # stores (:849, :863), not eight scalars.
            # Computed only under `causal` (:893-901 analogue). Deliberately
            # unclamped: with `seqused_k` shorter than the Q length the offset goes
            # negative and the leading queries store the neutral partial, O = 0 with
            # LSE = -inf. Clamping would diverge from the source.
            causal_q_offset_l = txl.alloc_local((1,), "int32")
            txl.assign(causal_q_offset_l[0], 0)
            if causal:
                seqlen_q = txl.local_scalar(
                    "int32",
                    init=ld_global_i32(cu_seqlens_q, batch_idx[0] + 1) - q_batch_offset,
                    name="seqlen_q",
                )
                txl.assign(causal_q_offset_l[0], seqlen_k - seqlen_q)
            causal_q_offset = txl.local_scalar(
                "int32", init=causal_q_offset_l[0], name="causal_q_offset"
            )
            txl.ptx.st.shared.v4.b32(
                s_row_meta.ptr_to([0]),
                txl.reinterpret(batch_idx[0], ty="uint32"),
                txl.reinterpret(kv_block_idx[0], ty="uint32"),
                txl.reinterpret(row_start, ty="uint32"),
                txl.reinterpret(count_raw, ty="uint32"),
            )
            txl.ptx.st.shared.v4.b32(
                s_row_meta.ptr_to([4]),
                txl.reinterpret(kv_valid_cols, ty="uint32"),
                txl.reinterpret(q_batch_offset, ty="uint32"),
                txl.reinterpret(k_batch_offset, ty="uint32"),
                txl.reinterpret(causal_q_offset, ty="uint32"),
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
                q_threshold = txl.local_scalar(
                    "int32",
                    init=(kv_block_idx[0] * N_BLOCK + kv_valid_cols) - causal_q_offset,
                    name="q_threshold",
                )
                lo = txl.alloc_local((1,), "int32")
                hi = txl.alloc_local((1,), "int32")
                txl.assign(lo[0], 0)
                txl.assign(hi[0], count_raw)
                # `_lower_bound_q_idx` (:264-286): a FIXED 32-trip loop with
                # `unroll=1` and a predicated body, not a data-dependent `while`.
                # 32 is an upper bound on any int32-sized row rather than a trip
                # count the search runs to convergence, and the export keeps it
                # rolled with exactly one probe load in the body.
                with txl.serial(0, 32, unroll=False) as _:
                    with txl.if_(lo[0] < hi[0]), txl.then_():
                        mid = txl.local_scalar("int32", init=udiv_i32(lo[0] + hi[0], 2), name="mid")
                        probe = txl.local_scalar(
                            "int32",
                            init=ld_global_i32(
                                k2q_q_indices, head_kv_idx[0] * nnz + row_start + mid
                            ),
                            name="probe",
                        )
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
            bar_k_tma.init(1)
            bar_v_tma.init(1)
            # 8192 bytes per tile: 128 tokens x 64 packed bytes, half what the same
            # tile costs unpacked.
            # The source's expect_tx on the single-shot staging barriers, the links' arm (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
            with mk.task("kv_arm", block):
                mk.arm(k_tma_link, 0, at=(0,), tx=N_BLOCK * PACKED_HEAD_DIM)
                mk.arm(v_tma_link, 0, at=(0,), tx=N_BLOCK * PACKED_HEAD_DIM)

        # The physical page for this CTA's KV block (:864-867). Warp 1, not thread 0:
        # it depends on nothing the metadata chain produces -- `batch_idx` and
        # `kv_block_idx` are read from the scheduler record by every thread, and
        # `pages_per_seq` is two divisions of ABI scalars -- while thread 0 is busy
        # with a 32-step binary search of dependent global loads. Behind that chain
        # its own global load lands on the critical path of every CTA, which the
        # long shapes amortize and a 10 us one does not. The publish still rides the
        # same fence and CTA barrier below, so visibility is unchanged and paging
        # still adds no barrier of its own.
        if paged:
            with txl.if_(txl.And(warp_idx == 1, cta_valid_work != 0)), txl.then_():
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    # Warp 1's elected lane reads the item's page: one Task.
                    page = mk.task("page", block)
                    page.__enter__()
                    mk.take(launcher, block, owns=(R(page_table[:]), W(s_paged_kv_idx[:])))
                    pages_per_seq_w1 = txl.local_scalar(
                        "int32",
                        init=udiv_i32(udiv_i32(total_k, N_BLOCK), num_batches),
                        name="pages_per_seq_w1",
                    )
                    st_shared_i32(
                        s_paged_kv_idx,
                        0,
                        ld_global_i32(
                            page_table, batch_idx[0] * pages_per_seq_w1 + kv_block_idx[0]
                        ),
                    )
                    mk.give(published, block, at=(0,), owns=W(s_paged_kv_idx[:]))
                    page.__exit__(None, None, None)

        # The metadata block's own fence and CTA barrier (:891-892) -- the second
        # of the two pairs. It orders the sRowMeta / sDiagQCount publish and the
        # K/V transaction counts against every consumer.
        txl.ptx.fence.mbarrier_init.release.cluster()
        # The Q ring's free slots: the MMA warp's commit after QK(qi) frees Q slot qi % 2 (handoff qi); the load of
        # group g takes handoff g - 2, the first two from the barrier's initial phase.
        q_empty_link = mk.link(mk.contracts.Mbarrier, bar_q_empty)
        for stage in range(Q_STAGE):
            mk.give(q_empty_link, stage - Q_STAGE, at=(stage, 1), completion="init", owns=q_ring_slot(stage))
        # The split words of group g travel with its Q tile to the MMA warp (handoff g: the load warpgroup's arrive
        # and its TMA boxes), on to the softmax warpgroup with S(g) (handoff g), back to the MMA warp when that
        # warpgroup frees S(g + 2) (handoff g + 2) and to the load warpgroup with Q slot (g + 4) % 2 (handoff g + 4),
        # which rewrites the slot for group g + 16 (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md). Tensor Memory stays with the Task.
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

        # The row metadata's readers, every thread at its role's start, and the softmax warpgroups' conversion of
        # the staged K and V (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md); each role works in a Task of its own.
        attention = mk.task("attention", block)
        attention.__enter__()
        mk.take(launcher, block, owns=(
            R(k_scale[:]), R(v_scale[:]), *((R(k_global_scale[:]),) if k_global else ()), W(s_k[:]), W(s_v[:]),
        ))
        # The source's second __syncthreads: thread 0's row metadata and warp 1's page to every thread (the page
        # only in CTAs of the work list, where warp 1 reads it).
        mk.take(published, block, at=(0,), owns=(R(s_row_meta[:]), R(s_diag_q_count[:])) + (
            (R(s_paged_kv_idx[0 : txl.if_then_else(cta_valid_work != 0, 1, 0)]),) if paged else ()))
        attention.__exit__(None, None, None)

        # -----------------------------------------------------------------------
        # Role dispatch. A flat sequence of independent `if` blocks, each ANDed
        # with `cta_valid_work` -- not an if/elif chain (:943-1191).
        # -----------------------------------------------------------------------
        with txl.if_(warp_idx == TOTAL_WARPS - 1), txl.then_():
            # Warp 15 is idle and is NOT gated on cta_valid_work (:991-992).
            # Port: gated like its warpgroup's other three warps; in a CTA past the work list it would be the only
            # warp of the warpgroup to execute setmaxnreg (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(NUM_REGS_OTHER))

        # -----------------------------------------------------------------------
        # ROLE: Q-load warpgroup, warps 8..11 (:1014-1047).
        # -----------------------------------------------------------------------
        with (
            txl.if_(txl.And(tidx >= Q_LOAD_WARP_BASE * WARP_SIZE, tidx < MMA_WARP_ID * WARP_SIZE)),
            txl.then_(),
        ):
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(num_regs_store))
                with mk.task("attention", block):
                    q_row_start = txl.local_scalar(
                        "int32", init=ld_shared_i32(s_row_meta, 2), name="q_row_start"
                    )
                    q_count_raw = txl.local_scalar(
                        "int32", init=ld_shared_i32(s_row_meta, 3), name="q_count_raw"
                    )
                    q_batch_off = txl.local_scalar(
                        "int32", init=ld_shared_i32(s_row_meta, 5), name="q_batch_off"
                    )
                q_load = mk.task("q_load", block)
                q_load.__enter__()
                mk.take(launcher, block, owns=(R(k2q_qsplit_indices[:]), W(s_q_load_m_idx[:]), W(s_qidx_meta[:])))
                # Deliberately NOT gated on KV validity: a sparse entry past the
                # sequence still runs the all-masked path so its partial is neutral
                # (:1007-1009).
                with txl.if_(q_count_raw > 0), txl.then_():
                    num_q_groups_load = txl.local_scalar(
                        "int32",
                        init=uceil_div_i32(q_count_raw, q_tokens_per_group),
                        name="num_q_groups_load",
                    )
                    warp_in_wg = txl.local_scalar(
                        "int32", init=warp_idx - Q_LOAD_WARP_BASE, name="warp_in_wg"
                    )
                    # `q_oob_m_idx = mQ_2d.shape[0] // qheadperkv` (:1855) -- one
                    # past the last Q *tile*, so an absent token gathers out of
                    # bounds and takes the descriptor's OOB fill. `total_q` alone
                    # would be an in-range row whenever num_heads_kv > 1.
                    q_oob_m_idx = txl.local_scalar(
                        "int32", init=total_q * num_heads_kv, name="q_oob_m_idx"
                    )

                    if not USE_GATHER4(qheadperkv):
                        with txl.serial(0, num_q_groups_load, unroll=False) as qi_group:
                            slot = txl.local_scalar("int32", init=qi_group % Q_STAGE, name="slot")
                            phase = txl.local_scalar(
                                "int32", init=udiv_i32(qi_group, Q_STAGE) & 1, name="phase"
                            )
                            with txl.if_(warp_in_wg == 0), txl.then_():
                                mk.take(q_empty_link, qi_group - Q_STAGE, at=(slot, phase ^ 1),
                                        owns=(q_ring_slot(slot), meta_slot(qi_group - 6, qi_group >= 6)))
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    mk.arm(q_full_link, qi_group, at=(slot,), tx=M_BLOCK * HEAD_DIM * q_bytes)
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)

                            load_meta_slot = txl.local_scalar(
                                "int32", init=slot * q_tokens_per_group, name="load_meta_slot"
                            )
                            qidx_meta_slot = txl.local_scalar(
                                "int32",
                                init=(qi_group & (QIDX_META_STAGES - 1)) * q_tokens_per_group,
                                name="qidx_meta_slot",
                            )
                            # One warp's low lanes publish the whole group: with
                            # qheadperkv >= 8 a group is at most 16 tokens
                            # (:1883-1898).
                            with (
                                txl.if_(txl.And(warp_in_wg == 0, lane_idx < q_tokens_per_group)),
                                txl.then_(),
                            ):
                                qi = txl.local_scalar(
                                    "int32",
                                    init=qi_group * q_tokens_per_group + lane_idx,
                                    name="qi",
                                )
                                with txl.if_(qi < q_count_raw):
                                    with txl.then_():
                                        word = txl.local_scalar(
                                            "int32",
                                            init=ld_global_i32(
                                                k2q_qsplit_indices,
                                                head_kv_idx[0] * nnz + q_row_start + qi,
                                            ),
                                            name="word",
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
                                tok = txl.local_scalar(
                                    "int32",
                                    init=warp_in_wg * TOKENS_PER_WARP(qheadperkv) + qi_slot,
                                    name="tok",
                                )
                                with txl.if_(tok < q_tokens_per_group), txl.then_():
                                    m_tile = txl.local_scalar(
                                        "int32",
                                        init=ld_shared_i32(s_q_load_m_idx, load_meta_slot + tok),
                                        name="m_tile",
                                    )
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
                                                _TMA_NO_POLICY,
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
                            slot = txl.local_scalar("int32", init=qi_group % Q_STAGE, name="slot")
                            phase = txl.local_scalar(
                                "int32", init=udiv_i32(qi_group, Q_STAGE) & 1, name="phase"
                            )
                            with txl.if_(warp_in_wg == 0), txl.then_():
                                mk.take(q_empty_link, qi_group - Q_STAGE, at=(slot, phase ^ 1),
                                        owns=(q_ring_slot(slot), meta_slot(qi_group - 6, qi_group >= 6)))
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    mk.arm(q_full_link, qi_group, at=(slot,), tx=M_BLOCK * HEAD_DIM * q_bytes)
                            # Issue the qsplit reads BEFORE the barrier and store
                            # them after it. The barrier only orders the shared
                            # writes against last iteration's readers; the reads
                            # themselves come from a read-only global input and have
                            # no ordering requirement, so their latency can be spent
                            # inside the wait instead of in front of the store.
                            # Leaving them where the reference puts them costs a
                            # dependent global load three instructions ahead of the
                            # store, and that store carries 517 stall samples -- the
                            # heaviest single STS site in this kernel.
                            qsplit_word = txl.alloc_local((meta_iters,), "int32")
                            with txl.unroll(meta_iters) as meta_iter:
                                tok_pre = txl.local_scalar(
                                    "int32",
                                    init=(meta_iter * NUM_Q_LOAD_WARPS + warp_in_wg) * WARP_SIZE
                                    + lane_idx,
                                    name="tok_pre",
                                )
                                txl.assign(qsplit_word[meta_iter], 0)
                                with txl.if_(tok_pre < q_tokens_per_group), txl.then_():
                                    qi_pre = txl.local_scalar(
                                        "int32",
                                        init=qi_group * q_tokens_per_group + tok_pre,
                                        name="qi_pre",
                                    )
                                    with txl.if_(qi_pre < q_count_raw), txl.then_():
                                        txl.assign(
                                            qsplit_word[meta_iter],
                                            ld_global_i32(
                                                k2q_qsplit_indices,
                                                head_kv_idx[0] * nnz + q_row_start + qi_pre,
                                            ),
                                        )
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)

                            qidx_meta_slot = txl.local_scalar(
                                "int32",
                                init=txl.bitwise_and(qi_group, QIDX_META_STAGES - 1)
                                * q_tokens_per_group,
                                name="qidx_meta_slot",
                            )
                            # This path's groups hold 32, 64 or 128 tokens, so the
                            # publish takes several sweeps of the whole warpgroup
                            # (:1671-1690).
                            with txl.unroll(meta_iters) as meta_iter:
                                tok_g4 = txl.local_scalar(
                                    "int32",
                                    init=(meta_iter * NUM_Q_LOAD_WARPS + warp_in_wg) * WARP_SIZE
                                    + lane_idx,
                                    name="tok_g4",
                                )
                                with txl.if_(tok_g4 < q_tokens_per_group), txl.then_():
                                    st_shared_i32(
                                        s_qidx_meta, qidx_meta_slot + tok_g4, qsplit_word[meta_iter]
                                    )
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)

                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                with txl.unroll(gathers_per_warp) as gather_slot:
                                    gather_idx = txl.local_scalar(
                                        "int32",
                                        init=gather_slot * NUM_Q_LOAD_WARPS + warp_in_wg,
                                        name="gather_idx",
                                    )
                                    tok_base = txl.local_scalar(
                                        "int32",
                                        init=gather_idx * tokens_per_gather4,
                                        name="tok_base",
                                    )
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
                                                _GATHER4_Q_CACHE_HINT,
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
                                            _GATHER4_Q_CACHE_HINT,
                                        )
                                        mk.give(q_full_link, qi_group, at=(slot,), completion="target",
                                                owns=q_box(slot, ks * M_BLOCK * q_load_tile * q_bytes
                                                           + gather_idx * 4 * q_load_tile * q_bytes, 4))
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)
                            # Port: the arrive follows the gathers, which read the split words it hands over
                            # (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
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
        # (:1064-1086, :1676-1777).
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
                    kv_block_load = txl.local_scalar(
                        "int32", init=ld_shared_i32(s_row_meta, 1), name="kv_block_load"
                    )
                    k_batch_off = txl.local_scalar(
                        "int32", init=ld_shared_i32(s_row_meta, 6), name="k_batch_off"
                    )
                    kv_has_work = txl.local_scalar(
                        "int32",
                        init=txl.cast(ld_shared_i32(s_row_meta, 3) > 0, "int32"),
                        name="kv_has_work",
                    )
                with txl.if_(kv_has_work != 0), txl.then_():
                    kv_row_start = txl.local_scalar(
                        "int32", init=k_batch_off + kv_block_load * N_BLOCK, name="kv_row_start"
                    )
                    with txl.if_(warp_idx == KV_LOAD_WARP_BASE), txl.then_():
                        # ONE issue per tile, not two: the packed row is 64 bytes,
                        # inside a single 128-byte box. The copy and the arrive sit
                        # in two separate `elect.sync` regions, as the export shows
                        # (:1734-1740).
                        # Read warp-wide in this warp's own arm, before the
                        # copy's elect.sync -- the export shows all 32 lanes
                        # executing it (:1709 for K, :1744 for V).
                        page_idx_k = txl.alloc_local((1,), "int32")
                        if paged:
                            with mk.task("attention", block):
                                txl.assign(page_idx_k[0], ld_shared_i32(s_paged_kv_idx, 0))
                        kv_load = mk.task("kv_load", block)
                        kv_load.__enter__()
                        # The packed K staging the copy writes.
                        mk.take(launcher, block, owns=W(s_k_fp4[:]))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            # The item's packed K block.
                            mk.take(launcher, block, owns=R(kv_box(k_map, page_idx_k[0], kv_row_start)))
                            if paged:
                                txl.ptx[_TMA_G2S_4D_CACHE](
                                    s_k_fp4.ptr_to([0, 0]),
                                    txl.address_of(k_map),
                                    txl.int32(0),
                                    txl.int32(0),
                                    head_kv_idx[0],
                                    page_idx_k[0],
                                    txl.cuda.cvta_generic_to_shared(bar_k_tma.ptr_to([0])),
                                    _TMA_NO_POLICY,
                                )
                            else:
                                txl.ptx[_TMA_G2S_3D_CACHE](
                                    s_k_fp4.ptr_to([0, 0]),
                                    txl.address_of(k_map),
                                    txl.int32(0),
                                    head_kv_idx[0],
                                    kv_row_start,
                                    txl.cuda.cvta_generic_to_shared(bar_k_tma.ptr_to([0])),
                                    _TMA_NO_POLICY,
                                )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            # The copy and the source's arrive.release.cta.
                            mk.give(k_tma_link, 0, at=(0,), completion="target", arrival_count=1,
                                    owns=W(s_k_fp4[:]))
                        kv_load.__exit__(None, None, None)
                    with txl.if_(warp_idx == KV_LOAD_WARP_BASE + 1), txl.then_():
                        # Read warp-wide in this warp's own arm, before the
                        # copy's elect.sync -- the export shows all 32 lanes
                        # executing it (:1709 for K, :1744 for V).
                        page_idx_v = txl.alloc_local((1,), "int32")
                        if paged:
                            with mk.task("attention", block):
                                txl.assign(page_idx_v[0], ld_shared_i32(s_paged_kv_idx, 0))
                        kv_load = mk.task("kv_load", block)
                        kv_load.__enter__()
                        # The packed V staging the copy writes.
                        mk.take(launcher, block, owns=W(s_v_fp4[:]))
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            # The item's packed V block.
                            mk.take(launcher, block, owns=R(kv_box(v_map, page_idx_v[0], kv_row_start)))
                            if paged:
                                txl.ptx[_TMA_G2S_4D_CACHE](
                                    s_v_fp4.ptr_to([0, 0]),
                                    txl.address_of(v_map),
                                    txl.int32(0),
                                    txl.int32(0),
                                    head_kv_idx[0],
                                    page_idx_v[0],
                                    txl.cuda.cvta_generic_to_shared(bar_v_tma.ptr_to([0])),
                                    _TMA_NO_POLICY,
                                )
                            else:
                                txl.ptx[_TMA_G2S_3D_CACHE](
                                    s_v_fp4.ptr_to([0, 0]),
                                    txl.address_of(v_map),
                                    txl.int32(0),
                                    head_kv_idx[0],
                                    kv_row_start,
                                    txl.cuda.cvta_generic_to_shared(bar_v_tma.ptr_to([0])),
                                    _TMA_NO_POLICY,
                                )
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            # The copy and the source's arrive.release.cta.
                            mk.give(v_tma_link, 0, at=(0,), completion="target", arrival_count=1,
                                    owns=W(s_v_fp4[:]))
                        kv_load.__exit__(None, None, None)
                    # Unconditional here: both tiles always need dequantizing, so
                    # the two load warps always close on this barrier (:1777).
                    bar_sync_named(BAR_KV_LOAD, WARP_SIZE * NUM_KV_LOAD_WARPS)

        # -----------------------------------------------------------------------
        # ROLE: the single MMA-issue warp, warp 12; also the TMEM allocator warp
        # (:1035-1057, :2189-2436).
        # -----------------------------------------------------------------------
        with txl.if_(warp_idx == MMA_WARP_ID), txl.then_():
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(NUM_REGS_OTHER))
                txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                    txl.address_of(tmem_start_addr[0]), txl.uint32(TMEM_TOTAL)
                )
                # The retrieve barrier spans both softmax warpgroups plus this warp
                # (:1041-1042). On the fp8 paths that also makes the first QK wait for
                # the shared-memory dequantization, without a separate edge.
                bar_sync_named(BAR_TMEM_ALLOC, WARP_SIZE * (WARPS_PER_GROUP * 2 + 1))

                with mk.task("attention", block):
                    mma_count_raw = txl.local_scalar(
                        "int32", init=ld_shared_i32(s_row_meta, 3), name="mma_count_raw"
                    )
                mma = mk.task("mma", block)
                mma.__enter__()
                mk.take(launcher, block, owns=tmem_cols(0, TMEM_TOTAL))
                with txl.if_(mma_count_raw > 0), txl.then_():
                    num_q_groups_mma = txl.local_scalar(
                        "int32",
                        init=uceil_div_i32(mma_count_raw, q_tokens_per_group),
                        name="num_q_groups_mma",
                    )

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

                    # The DEQUANT-ready barrier, not the TMA one: the MMA reads
                    # `s_k`, which a softmax warpgroup fills (:2321).
                    mk.take(k_link, 0, at=(0, 0), owns=W(s_k[:]))

                    # Issue order (:2352-2402): Q0K, Q1K, P0V, Q2K, P1V, ...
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
                        pv_qi = txl.local_scalar("int32", init=qi - 2, name="pv_qi")
                        pv_slot = txl.local_scalar(
                            "int32", init=txl.bitwise_and(pv_qi, 1), name="pv_slot"
                        )
                        pv_phase = txl.local_scalar(
                            "int32", init=udiv_i32(pv_qi, 2) & 1, name="pv_phase"
                        )
                        mk.take(p_full_link, pv_qi, at=(pv_slot, pv_phase), owns=p_head(pv_slot))
                        mk.take(o_empty_link, pv_qi - 2, at=(pv_slot, pv_phase ^ 1),
                                owns=o_cols(pv_slot, pv_qi >= 2))
                        # Port: P and the free O slot came from the softmax threads' tcgen05.st/ld (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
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

                        q_slot = txl.local_scalar("int32", init=qi % Q_STAGE, name="q_slot")
                        q_phase = txl.local_scalar(
                            "int32", init=udiv_i32(qi, Q_STAGE) & 1, name="q_phase"
                        )
                        s_slot = txl.local_scalar(
                            "int32", init=txl.bitwise_and(qi, 1), name="s_slot"
                        )
                        s_phase = txl.local_scalar(
                            "int32", init=udiv_i32(qi, 2) & 1, name="s_phase"
                        )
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
                    drain_begin = txl.local_scalar(
                        "int32",
                        init=txl.if_then_else(num_q_groups_mma == 1, 0, num_q_groups_mma - 2),
                        name="drain_begin",
                    )
                    with txl.serial(drain_begin, num_q_groups_mma, unroll=False) as pv_qi2:
                        pv_slot2 = txl.local_scalar(
                            "int32", init=txl.bitwise_and(pv_qi2, 1), name="pv_slot2"
                        )
                        pv_phase2 = txl.local_scalar(
                            "int32", init=udiv_i32(pv_qi2, 2) & 1, name="pv_phase2"
                        )
                        mk.take(p_full_link, pv_qi2, at=(pv_slot2, pv_phase2), owns=p_head(pv_slot2))
                        mk.take(o_empty_link, pv_qi2 - 2, at=(pv_slot2, pv_phase2 ^ 1),
                                owns=o_cols(pv_slot2, pv_qi2 >= 2))
                        # Port: P and the free O slot came from the softmax threads' tcgen05.st/ld (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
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
        # (:1113-1191, :2437-2616, :2927-3305).
        #
        # `stage` is a compile-time constant, so this body is emitted once per
        # warpgroup -- which is what the export shows, every single-site operation
        # inside it appearing exactly twice.
        # -----------------------------------------------------------------------
        def epilogue_step(
            stage, qi_group, qidx_meta_slot, group_tidx, count_raw, q_batch_off, scale_log2
        ):
            """Scale O by 1/row_sum and store it, then store LSE (:2927-3305).

            Two rolled column passes over the accumulator, each read with
            ``16x256b.x8`` and stored before the next pass runs. That read shape is
            what makes the stores contiguous: lanes 0-3 of a warp hold four columns
            of ONE row, so a store covers eight rows in whole 64-byte runs. The
            address goes through ``_fake_col`` -- ``O_partial`` is written in
            fake-column order, the combine kernel reads it back that way, and the
            permutation undoes the one the fragment already carries.
            """
            slot = txl.local_scalar("int32", init=txl.bitwise_and(qi_group, 1), name="slot")
            phase = txl.local_scalar("int32", init=udiv_i32(qi_group, 2) & 1, name="phase")
            mk.take(o_full_link, qi_group, at=(slot, phase), owns=o_cols(slot))
            # Port: O was written by the PV the commit tracks (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
            txl.ptx.tcgen05.fence__after_thread_sync()

            # Decode the packed qsplit once per group into the 2-deep caches; every
            # per-store read below comes out of these, never out of s_qidx_meta.
            with txl.if_(group_tidx < q_tokens_per_group), txl.then_():
                word = txl.local_scalar(
                    "int32",
                    init=ld_shared_i32(s_qidx_meta, qidx_meta_slot + group_tidx),
                    name="word",
                )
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
            warp_in_wg = txl.local_scalar("int32", init=group_tidx // WARP_SIZE, name="warp_in_wg")
            lane_in_warp = txl.local_scalar(
                "int32", init=group_tidx - warp_in_wg * WARP_SIZE, name="lane_in_warp"
            )
            row_of_lane = txl.local_scalar(
                "int32", init=warp_in_wg * 32 + lane_in_warp // 4, name="row_of_lane"
            )
            col_of_lane = txl.local_scalar("int32", init=(lane_in_warp % 4) * 2, name="col_of_lane")

            # One reciprocal per (lane_base, parity) for the whole epilogue -- four
            # per thread -- instead of one per 128-bit store.
            row_scale_cache = txl.alloc_local((4,), "float32")
            for lb in range(2):
                for par in range(2):
                    rs_row = txl.local_scalar(
                        "int32", init=row_of_lane + lb * 16 + 8 * par, name="rs_row"
                    )
                    rs_sum = txl.local_scalar(
                        "float32",
                        init=ld_shared_f32(s_scale, slot * M_BLOCK * 2 + rs_row),
                        name="rs_sum",
                    )
                    rs_safe = txl.local_scalar(
                        "float32",
                        init=txl.if_then_else(
                            txl.Or(rs_sum == txl.float32(0.0), rs_sum != rs_sum),
                            txl.float32(1.0),
                            rs_sum,
                        ),
                        name="rs_safe",
                    )
                    txl.ptx.rcp.approx.ftz.f32(row_scale_cache[lb * 2 + par], rs_safe)

            # `lane_base` stays a Python int through the inline call, keeping the
            # TMEM address's lane field constant; `col_base` is the rolled pass's
            # runtime column half.
            def load_o_pass(o_regs, lane_base, col_base):
                txl.ptx[_TMEM_LD_16](
                    *[o_regs[i] for i in range(32)],
                    txl.cast(tmem_o_col + slot * tmem_o_stage_stride + col_base, "uint32")
                    + txl.uint32(lane_base << 16),
                )

            def store_o_pass(o_regs, lane_base, col_base):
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
                    row = txl.local_scalar(
                        "int32", init=row_of_lane + lane_base + 8 * parity, name="row"
                    )
                    tok = txl.local_scalar("int32", init=udiv_i32(row, qheadperkv), name="tok")
                    row_in_tok = txl.local_scalar(
                        "int32", init=row - tok * qheadperkv, name="row_in_tok"
                    )
                    qi = txl.local_scalar(
                        "int32", init=qi_group * q_tokens_per_group + tok, name="qi"
                    )
                    with txl.if_(qi < count_raw), txl.then_():
                        # Re-read per store, as the reference does: nothing here is
                        # hoisted out of the column loop, the reciprocal included
                        # (:2785-2800, measured one of each per 128-bit store).
                        q_idx_e = txl.local_scalar(
                            "int32",
                            init=ld_shared_i32(s_q_idx, slot * q_tokens_per_group + tok),
                            name="q_idx_e",
                        )
                        split_e = txl.local_scalar(
                            "int32",
                            init=ld_shared_i32(s_split_idx, slot * q_tokens_per_group + tok),
                            name="split_e",
                        )
                        # The row scale comes from a register, not from shared.
                        #
                        # `row` depends only on `lane_base` and `parity`, never on
                        # the column group or the column pass, so each thread needs
                        # just FOUR of these for the whole epilogue. Read per store
                        # they were the kernel's worst shared access by a wide
                        # margin: ablating them removed 493,694 shared-load
                        # instructions and 1,129,247 bank conflicts -- 2.29 conflicts
                        # apiece, against a total excess over the source of 763,220.
                        # Hoisting inside a pass does not help; nvcc already CSEs
                        # that far. They have to be lifted clear of all four passes.
                        row_scale = txl.alloc_local((1,), "float32")
                        txl.assign(row_scale[0], row_scale_cache[(lane_base // 16) * 2 + parity])
                        q_abs_e = txl.local_scalar(
                            "int32", init=q_batch_off + q_idx_e, name="q_abs_e"
                        )
                        flat_row = txl.local_scalar(
                            "int64",
                            init=(
                                txl.cast(split_e, "int64")
                                * txl.cast(total_q, "int64")
                                * txl.cast(head_q, "int64")
                                + txl.cast(q_abs_e, "int64") * txl.cast(head_q, "int64")
                                + txl.cast(head_kv_idx[0] * qheadperkv + row_in_tok, "int64")
                            ),
                            name="flat_row",
                        )
                        # The group's first register sits at column
                        # `col_base + (lane%4)*2 + 8*kb`; the fake-column map turns
                        # that into the contiguous output address.
                        store_col = txl.local_scalar(
                            "int32",
                            init=_fake_col(partial_dtype, col_base + col_of_lane + 8 * kb),
                            name="store_col",
                        )
                        scaled = txl.alloc_local((_STORE_LANES[partial_dtype],), "float32")
                        _scale_gather(scaled, o_regs, regs, row_scale[0])
                        _store_o_partial(
                            o_partial,
                            flat_row * txl.int64(HEAD_DIM) + txl.cast(store_col, "int64"),
                            scaled,
                            partial_dtype,
                        )

            # TWO column passes, ROLLED (`unroll=1`, :3004): each pass reads its own
            # half of the accumulator and stores it before the next pass runs. The
            # loop variable is a TIR value, so the two `16x256b.x8` reads inside a
            # pass are the two row halves, reached through the LANE field of the
            # TMEM address.
            #
            # The TMEM-load fence sits AFTER the whole store loop (:3270), not
            # between the reads and the stores: it releases the O TMEM slot, and it
            # is the only TMEM-load wait in the kernel.
            # Two forms, chosen by a compile-time predicate rather than globally.
            #
            # Issuing all four TMEM reads before the single `wait::ld` lets them
            # overlap instead of draining one column pass at a time, and it is worth
            # a lot where it fits: measured against the rolled form, +0.075 on
            # varlen_b3_s4096_qh8, +0.026 on varlen_b3_s8192_qh4, +0.025 on
            # ring48k_bf16q, +0.010 on qh1_s8192.
            #
            # It does not fit everywhere. Holding four 32-register fragments live at
            # once instead of two crosses a ceiling on the FP8-Q TMA-Q dispatches,
            # where the same change measured -0.034 on ring48k_fp8q and -0.134 on
            # fp8q_partial_fp8. So the depth is bound to the dispatch, not to the
            # pass: FP8 Q reaching the epilogue through the TMA-Q program keeps the
            # source's rolled two-pass form (:3004); everything else overlaps.
            #
            # The mechanism behind the FP8-Q/TMA-Q boundary specifically is not
            # established -- the split is measured, not derived, and the full
            # required matrix is what separates the two groups.
            overlap_o = USE_GATHER4(qheadperkv) or q_dtype != "float8_e4m3"
            if overlap_o:
                o_regs_0 = txl.alloc_local((32,), "float32")
                o_regs_1 = txl.alloc_local((32,), "float32")
                o_regs_2 = txl.alloc_local((32,), "float32")
                o_regs_3 = txl.alloc_local((32,), "float32")
                load_o_pass(o_regs_0, 0, 0)
                load_o_pass(o_regs_1, 0, 64)
                load_o_pass(o_regs_2, 16, 0)
                load_o_pass(o_regs_3, 16, 64)
                txl.ptx.tcgen05.wait__ld.sync.aligned()
                store_o_pass(o_regs_0, 0, 0)
                store_o_pass(o_regs_1, 0, 64)
                store_o_pass(o_regs_2, 16, 0)
                store_o_pass(o_regs_3, 16, 64)
            else:
                o_regs_a = txl.alloc_local((32,), "float32")
                o_regs_b = txl.alloc_local((32,), "float32")
                with txl.serial(0, 2, unroll=False) as col_pass:
                    col_base_rt = txl.local_scalar("int32", init=col_pass * 64, name="col_base_rt")
                    load_o_pass(o_regs_a, 0, col_base_rt)
                    load_o_pass(o_regs_b, 16, col_base_rt)
                    store_o_pass(o_regs_a, 0, col_base_rt)
                    store_o_pass(o_regs_b, 16, col_base_rt)
                txl.ptx.tcgen05.wait__ld.sync.aligned()

            # LSE: one row per thread (:2987-3016).
            tok_l = txl.local_scalar("int32", init=udiv_i32(group_tidx, qheadperkv), name="tok_l")
            h_local = txl.local_scalar(
                "int32", init=group_tidx - tok_l * qheadperkv, name="h_local"
            )
            with txl.if_(qi_group * q_tokens_per_group + tok_l < count_raw), txl.then_():
                row_sum_l = txl.local_scalar(
                    "float32",
                    init=ld_shared_f32(s_scale, slot * M_BLOCK * 2 + group_tidx),
                    name="row_sum_l",
                )
                row_max_l = txl.local_scalar(
                    "float32",
                    init=ld_shared_f32(s_scale, slot * M_BLOCK * 2 + M_BLOCK + group_tidx),
                    name="row_max_l",
                )
                lg = txl.alloc_local((1,), "float32")
                txl.ptx.lg2.approx.ftz.f32(lg[0], row_sum_l)
                lse_val = txl.local_scalar(
                    "float32",
                    init=txl.if_then_else(
                        txl.Or(row_sum_l == txl.float32(0.0), row_sum_l != row_sum_l),
                        -txl.infinity(ty="float32"),
                        (row_max_l * scale_log2 + lg[0]) * txl.float32(LN_2),
                    ),
                    name="lse_val",
                )
                q_idx_l = txl.local_scalar(
                    "int32",
                    init=ld_shared_i32(s_q_idx, slot * q_tokens_per_group + tok_l),
                    name="q_idx_l",
                )
                split_l = txl.local_scalar(
                    "int32",
                    init=ld_shared_i32(s_split_idx, slot * q_tokens_per_group + tok_l),
                    name="split_l",
                )
                h_abs = txl.local_scalar(
                    "int32", init=head_kv_idx[0] * qheadperkv + h_local, name="h_abs"
                )
                lse_flat = txl.local_scalar(
                    "int64",
                    init=(
                        txl.cast(split_l, "int64")
                        * txl.cast(total_q, "int64")
                        * txl.cast(head_q, "int64")
                        + txl.cast(q_batch_off + q_idx_l, "int64") * txl.cast(head_q, "int64")
                        + txl.cast(h_abs, "int64")
                    ),
                    name="lse_flat",
                )
                txl.ptx.st.global_.f32(lse_partial.ptr_to([lse_flat]), lse_val)
                if temperature:
                    temp_sum = txl.local_scalar(
                        "float32",
                        init=ld_shared_f32(s_scale_temp, slot * M_BLOCK + group_tidx),
                        name="temp_sum",
                    )
                    lgt = txl.alloc_local((1,), "float32")
                    txl.ptx.lg2.approx.ftz.f32(lgt[0], temp_sum)
                    lse_t = txl.local_scalar(
                        "float32",
                        init=txl.if_then_else(
                            txl.Or(temp_sum == txl.float32(0.0), temp_sum != temp_sum),
                            NEG_INF,
                            (row_max_l * lse_temperature_scale_log2 + lgt[0]) * txl.float32(LN_2),
                        ),
                        name="lse_t",
                    )
                    txl.ptx.st.global_.f32(lse_temperature_partial.ptr_to([lse_flat]), lse_t)

            bar_sync_named(BAR_EPILOGUE + stage, SOFTMAX_THREADS)
            # Port: this thread's O loads are ordered before the free O slot is published (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
            txl.ptx.tcgen05.fence__before_thread_sync()
            # The release in a Task of its own: the warpgroup takes it two groups later (a give and its take belong
            # to different Tiles).
            softmax_task[stage].__exit__(None, None, None)
            with mk.task("stats_free", stage):
                mk.give(stats_empty_link, qi_group, at=(slot,), owns=())
            softmax_task[stage] = mk.task("softmax", stage)
            softmax_task[stage].__enter__()
            mk.give(o_empty_link, qi_group, at=(slot,), owns=o_cols(slot))

        def softmax_warpgroup(stage):
            group_tidx = txl.local_scalar(
                "int32", init=tidx - stage * SOFTMAX_THREADS, name="group_tidx"
            )
            prologue = mk.task("attention", block)
            prologue.__enter__()
            kv_block_sm = txl.local_scalar(
                "int32", init=ld_shared_i32(s_row_meta, 1), name="kv_block_sm"
            )
            count_raw_sm = txl.local_scalar(
                "int32", init=ld_shared_i32(s_row_meta, 3), name="count_raw_sm"
            )
            kv_valid_cols = txl.local_scalar(
                "int32", init=ld_shared_i32(s_row_meta, 4), name="kv_valid_cols"
            )
            q_batch_off_sm = txl.local_scalar(
                "int32", init=ld_shared_i32(s_row_meta, 5), name="q_batch_off_sm"
            )
            # Read unconditionally, as the source does (:1119-1127): both cells only
            # ever feed the diagonal mask, so a non-causal build leaves two dead
            # scalar loads behind rather than gating them away.
            causal_q_off = txl.local_scalar(
                "int32", init=ld_shared_i32(s_row_meta, 7), name="causal_q_off"
            )
            diag_q_count_sm = txl.local_scalar(
                "int32", init=ld_shared_i32(s_diag_q_count, 0), name="diag_q_count_sm"
            )

            # NVFP4 dequantization (:1779-1865). Unconditional and not in the load
            # warps: the TMA lands packed FP4 in the staging tile and a whole
            # softmax warpgroup converts it into the tile the MMA reads, before
            # entering its own loop. WG0 takes K, WG1 takes V.
            k_batch_off_sm = txl.local_scalar(
                "int32", init=ld_shared_i32(s_row_meta, 6), name="k_batch_off_sm"
            )
            token_base_sm = txl.local_scalar(
                "int32", init=k_batch_off_sm + kv_block_sm * N_BLOCK, name="token_base_sm"
            )
            if stage == 0:
                _dequant_kv_fp4(
                    s_k_fp4,
                    s_k,
                    k_scale,
                    lambda: mk.take(k_tma_link, 0, at=(0, 0), owns=W(s_k_fp4[:])),
                    lambda: mk.give(k_link, 0, at=(0,), owns=W(s_k[:])),
                    BAR_KV_DEQUANT_K,
                    count_raw_sm,
                    group_tidx,
                    token_base_sm,
                    num_heads_kv,
                    head_kv_idx[0],
                    k_global_scale if k_global else None,
                    mma_dtype,
                    fold_k_global,
                    paged,
                    s_paged_kv_idx,
                )
            if stage == 1:
                # V never carries a tensor scale into this kernel: the interface
                # pins `has_v_global_scale` off and applies it in the combine
                # kernel, so the fold is False on both Q dtypes.
                _dequant_kv_fp4(
                    s_v_fp4,
                    s_v,
                    v_scale,
                    lambda: mk.take(v_tma_link, 0, at=(0, 0), owns=W(s_v_fp4[:])),
                    lambda: mk.give(v_link, 0, at=(0,), owns=W(s_v[:])),
                    BAR_KV_DEQUANT_V,
                    count_raw_sm,
                    group_tidx,
                    token_base_sm,
                    num_heads_kv,
                    head_kv_idx[0],
                    None,
                    mma_dtype,
                    False,
                    paged,
                    s_paged_kv_idx,
                )

            prologue.__exit__(None, None, None)
            softmax_task[stage] = mk.task("softmax", stage)
            softmax_task[stage].__enter__()
            # The warpgroup's halves of the statistics and the epilogue caches, and K's tensor scale (its scores).
            mk.take(launcher, block, owns=(
                W(s_scale[stage * M_BLOCK * 2 : (stage + 1) * M_BLOCK * 2]),
                *((W(s_scale_temp[stage * M_BLOCK : (stage + 1) * M_BLOCK]),) if temperature else ()),
                W(s_split_idx[stage * q_tokens_per_group : (stage + 1) * q_tokens_per_group]),
                W(s_q_idx[stage * q_tokens_per_group : (stage + 1) * q_tokens_per_group]),
                *((R(k_global_scale[:]),) if k_global else ()),
            ))
            bar_sync_named(BAR_TMEM_ALLOC, WARP_SIZE * (WARPS_PER_GROUP * 2 + 1))

            # Each group re-enters the Task; its epilogue leaves it for the statistics' release.
            softmax_task[stage].__exit__(None, None, None)
            with txl.if_(count_raw_sm > 0), txl.then_():
                num_q_groups_sm = txl.local_scalar(
                    "int32",
                    init=uceil_div_i32(count_raw_sm, q_tokens_per_group),
                    name="num_q_groups_sm",
                )
                # Zero unless causal (:2461-2463); it only ever offsets the
                # diagonal column limit, which a non-causal build never computes.
                if causal:
                    kv_block_col_start = txl.local_scalar(
                        "int32", init=kv_block_sm * N_BLOCK, name="kv_block_col_start"
                    )
                else:
                    kv_block_col_start = txl.local_scalar(
                        "int32", init=txl.int32(0), name="kv_block_col_start"
                    )
                # WG0 takes the even Q groups, WG1 the odd ones (:2465-2468).
                num_stage_groups = txl.local_scalar(
                    "int32",
                    init=udiv_i32(num_q_groups_sm + (1 - stage), 2),
                    name="num_stage_groups",
                )

                with txl.serial(0, num_stage_groups, unroll=False) as qi_iter:
                    softmax_task[stage] = mk.task("softmax", stage)
                    softmax_task[stage].__enter__()
                    qi_group = txl.local_scalar("int32", init=qi_iter * 2 + stage, name="qi_group")
                    phase = txl.local_scalar(
                        "int32", init=txl.bitwise_and(qi_iter, 1), name="phase"
                    )
                    producer_phase = txl.local_scalar(
                        "int32", init=phase ^ 1, name="producer_phase"
                    )
                    qidx_meta_slot = txl.local_scalar(
                        "int32",
                        init=txl.bitwise_and(qi_group, QIDX_META_STAGES - 1) * q_tokens_per_group,
                        name="qidx_meta_slot",
                    )

                    # ---------------- softmax step (:2437-2616) ----------------
                    mk.take(s_full_link, qi_group, at=(stage, phase), owns=(meta_slot(qi_group), s_cols(stage)))
                    # Port: S was written by the QK the commit tracks (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    s_regs = txl.alloc_local((128,), "float32")
                    with txl.unroll(4) as chunk:
                        txl.ptx[_TMEM_LD_32](
                            *[s_regs[chunk * 32 + i] for i in range(32)],
                            txl.cuda.get_tmem_addr(
                                tmem_s_col + stage * tmem_stage_stride + chunk * 32, 0, 0
                            ),
                        )
                    # NOTE: no `tcgen05.wait::ld` here. The export's only two are in
                    # the epilogue; the S read is consumed without a TMEM-load fence
                    # (:2475-2480).

                    if s_hook_k_global:
                        # THE FP8-Q-ONLY HOOK (:2482-2491). Under FP8 Q the K tensor
                        # scale cannot fold into E4M3 values, so it multiplies the
                        # FP32 S accumulator instead -- emitted between the
                        # tcgen05.ld and the mask, so it feeds row-max and every
                        # exp2. Its placement is bitwise-load-bearing, not a rescale
                        # that commutes. On the BF16 path this multiply does not
                        # exist and the fold happens in the dequantization.
                        kg = txl.alloc_local((1,), "float32")
                        txl.ptx.ld.global_.f32(kg[0], k_global_scale.ptr_to([0]))
                        with txl.unroll(N_BLOCK // 2) as ii:
                            i = ii * 2
                            _packed_f32x2(
                                "mul.rn.f32x2",
                                s_regs,
                                i,
                                i + 1,
                                s_regs[i],
                                s_regs[i + 1],
                                kg[0],
                                kg[0],
                            )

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
                        qi_group_start = txl.local_scalar(
                            "int32", init=qi_group * q_tokens_per_group, name="qi_group_start"
                        )
                        masked_tok_count = txl.local_scalar(
                            "int32",
                            init=txl.max(
                                0, txl.min(q_tokens_per_group, diag_q_count_sm - qi_group_start)
                            ),
                            name="masked_tok_count",
                        )
                        with txl.if_(masked_tok_count > 0), txl.then_():
                            tok_of_row = txl.local_scalar(
                                "int32", init=udiv_i32(group_tidx, qheadperkv), name="tok_of_row"
                            )
                            q_idx_mask = txl.local_scalar(
                                "int32",
                                init=txl.bitwise_and(
                                    ld_shared_i32(s_qidx_meta, qidx_meta_slot + tok_of_row),
                                    Q_IDX_MASK,
                                ),
                                name="q_idx_mask",
                            )
                            causal_col_limit = txl.local_scalar(
                                "int32",
                                init=q_idx_mask + causal_q_off - kv_block_col_start + 1,
                                name="causal_col_limit",
                            )
                            txl.assign(col_limit[0], txl.min(kv_valid_cols, causal_col_limit))
                    with txl.if_(col_limit[0] < N_BLOCK), txl.then_():
                        with txl.unroll(N_BLOCK // MASK_R2P_CHUNK) as chunk:
                            shift = txl.local_scalar(
                                "int32",
                                init=txl.max((chunk + 1) * MASK_R2P_CHUNK - col_limit[0], 0),
                                name="shift",
                            )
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
                            bits = txl.local_scalar("uint32", init=bits_reg[0], name="bits")
                            # `txl.unroll`, not `range`: a `range` here lowers to a
                            # runtime 32-trip loop, and this body runs once per
                            # element, per softmax step, per Q group, in both
                            # warpgroups. Unrolled, `1 << i` and the element index
                            # both fold to constants, so each element costs one
                            # `and` against an immediate and a predicated write --
                            # which is what `mask_r2p_lambda` (mask.py:36-46) emits.
                            #
                            # The bit is tested UNSIGNED. Testing it signed needs a
                            # special case at i == 31, where `1 << 31` overflows an
                            # int32 literal, and that special case is what forced a
                            # per-element select.
                            with txl.unroll(MASK_R2P_CHUNK) as i:
                                with (
                                    txl.if_(
                                        txl.bitwise_and(
                                            bits,
                                            txl.shift_left(txl.uint32(1), txl.cast(i, "uint32")),
                                        )
                                        == txl.uint32(0)
                                    ),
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
                    scale_log2 = txl.local_scalar(
                        "float32", init=softmax_scale_log2, name="scale_log2"
                    )
                    neg_max_scaled = txl.local_scalar(
                        "float32", init=-(row_max[0] * scale_log2), name="neg_max_scaled"
                    )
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
                    # Preserve the parser kernel's trace-time expansion. The
                    # zero-frequency specialization is also decided while tracing,
                    # so the modulo-by-zero expression is never constructed.
                    for j in range(EX2_FRG_CNT):
                        for k in range(0, EX2_FRG_TILE, 2):
                            if ex2_emu_freq == 0:
                                txl.ptx.ex2.approx.ftz.f32(s_regs[j * 32 + k], s_regs[j * 32 + k])
                                txl.ptx.ex2.approx.ftz.f32(
                                    s_regs[j * 32 + k + 1], s_regs[j * 32 + k + 1]
                                )
                            else:
                                use_mufu = txl.Or(
                                    (k % ex2_emu_freq) < (ex2_emu_freq - EX2_EMU_RES),
                                    txl.Or(j >= EX2_FRG_CNT - 1, j < EX2_EMU_START_FRG),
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
                            # Port: the S loads complete before S is handed back to the MMA warp (the S columns are
                            # rewritten by QK(qi + 2)); their values are already consumed here (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            # Port: the stores are ordered before P is published (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(p_full_link, qi_group, at=(stage,), owns=p_head(stage))
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    # Port: likewise for the last quarter; it also covers the bar_s_empty arrive below (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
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

                    # ---------------- epilogue (:2927-3305) ----------------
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

            bar_arrive_named(BAR_TMEM_ALLOC, WARP_SIZE * (WARPS_PER_GROUP * 2 + 1))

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


    _shape_head_q = txl.Var("head_q", "int32")
    _shape_nnz = txl.Var("nnz", "int32")
    _shape_num_batches = txl.Var("num_batches", "int32")
    _shape_num_heads_kv = txl.Var("num_heads_kv", "int32")
    _shape_scale_numel = txl.Var("scale_numel", "int32")
    _shape_topk = txl.Var("topk", "int32")
    _shape_total_k = txl.Var("total_k", "int32")
    _shape_total_q = txl.Var("total_q", "int32")
    _shape_total_rows = txl.Var("total_rows", "int32")
    _shape_work_capacity = txl.Var("work_capacity", "int32")

    parameters = [
        # K/V keep their three logical axes because the host-side TensorMap
        # encoding consumes that tensor ABI.  Paged storage is reshaped to the
        # same contiguous rank-3 view by tirx_args; no match_buffer is needed.
        ("k", txl.Tensor((_shape_total_k, _shape_num_heads_kv, PACKED_HEAD_DIM), "uint8")),
        ("v", txl.Tensor((_shape_total_k, _shape_num_heads_kv, PACKED_HEAD_DIM), "uint8")),
        ("k_scale", txl.Tensor((_shape_scale_numel,), "uint8")),
        ("v_scale", txl.Tensor((_shape_scale_numel,), "uint8")),
    ]
    if k_global:
        parameters.append(("k_global_scale", txl.Tensor((1,), "float32")))
    parameters.extend(
        [
            ("k2q_q_indices", txl.Tensor((_shape_num_heads_kv * _shape_nnz,), "int32")),
            ("k2q_qsplit_indices", txl.Tensor((_shape_num_heads_kv * _shape_nnz,), "int32")),
            ("k2q_row_ptr", txl.Tensor((_shape_num_heads_kv * (_shape_total_rows + 1),), "int32")),
            ("scheduler_metadata", txl.Tensor((_shape_work_capacity * WORK_FIELDS,), "int32")),
            ("work_count", txl.Tensor((1,), "int32")),
            (
                "o_partial",
                txl.Tensor((_shape_topk * _shape_total_q * _shape_head_q * HEAD_DIM,), partial_ty),
            ),
            ("lse_partial", txl.Tensor((_shape_topk * _shape_total_q * _shape_head_q,), "float32")),
        ]
    )
    if temperature:
        parameters.append(
            (
                "lse_temperature_partial",
                txl.Tensor((_shape_topk * _shape_total_q * _shape_head_q,), "float32"),
            )
        )
    # Q is flattened only across token/head; HEAD_DIM remains the descriptor's
    # contiguous axis, so the launch argument is a rank-2 tensor.
    parameters.append(("q_flat", txl.Tensor((_shape_total_q * _shape_head_q, HEAD_DIM), q_ty)))
    if paged:
        parameters.append(("page_table", txl.Tensor((_shape_total_k // N_BLOCK,), "int32")))
    if seqused:
        parameters.append(("seqused_k", txl.Tensor((_shape_num_batches,), "int32")))
    parameters.extend(
        [
            ("cu_seqlens_q", txl.Tensor((_shape_num_batches + 1,), "int32")),
            ("cu_seqlens_k", txl.Tensor((_shape_num_batches + 1,), "int32")),
            ("softmax_scale_log2", "float32"),
            ("lse_temperature_scale_log2", "float32"),
            ("lse_temperature_inv_scale", "float32"),
            ("num_kv_blocks", "int32"),
            ("num_heads_kv", _shape_num_heads_kv),
            ("seq_len_q", "int32"),
            ("work_capacity", _shape_work_capacity),
            ("total_k", _shape_total_k),
            ("total_q", _shape_total_q),
            ("head_q", _shape_head_q),
            ("nnz", _shape_nnz),
            ("total_rows", _shape_total_rows),
            ("num_batches", _shape_num_batches),
            ("topk", _shape_topk),
            ("scale_numel", _shape_scale_numel),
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
