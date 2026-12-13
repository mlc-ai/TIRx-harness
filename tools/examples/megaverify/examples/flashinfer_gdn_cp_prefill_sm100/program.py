# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400).
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer SM100 chunk-parallel delta-rule prefill: the original's four-launch chain (T precompute, M/N
precompute, chunk-state fixup, CP prefill), its synchronization declared as tasks and links (records/flashinfer_gdn_cp_prefill_sm100/plan.md). Constants,
device helpers without synchronization and the host code are the original's."""

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_harness.megaverify.permission import R, W, tensor_map

from tirx_kernels.ported.flashinfer.gdn_prefill.gdn_cp_prefill_sm100 import (
    D_HEAD,
    DESCRIPTOR_SLOT_BYTES,
    DESCRIPTOR_SLOTS,
    PREFILL_OPT_INITIAL_STATE_BARRIER,
    PREFILL_OPT_T_STORE_BARRIER,
    PREFILL_OPT_TMEM_ALLOC_BARRIER,
    PREFILL_OPT_TMEM_CG0_ACC_COL,
    PREFILL_OPT_TMEM_CG1_ACC_COL,
    PREFILL_OPT_TMEM_DEALLOC_BARRIER,
    PREFILL_OPT_TMEM_Q_STATE_COL,
    PREFILL_OPT_TMEM_SHARED_INPUT_COL,
    PREFILL_OPT_TMEM_STATE_COL,
    PREFILL_OPT_TMEM_STATE_INPUT_COL,
    _PREFILL_OPT_MMA_CHAIN,
    _PREFILL_OPT_TMA_G2S,
    _PREFILL_OPT_TMA_S2G_4D,
    _PREFILL_OPT_ZERO_MASKS,
    _mn_opt_pack_iox2,
    _mn_opt_smem_desc_k,
    _mn_opt_tmem_ld_128x64,
    _mn_opt_tmem_ld_matrix_sub,
    _mn_opt_tmem_st_128x64_io,
    _mn_opt_tmem_st_128x64_io_half,
    _mn_opt_tmem_st_matrix_io_sub,
    _mn_opt_tmem_st_matrix_sub,
    _prefill_opt_cg0_tmem_ld,
    _prefill_opt_load_v_fragment,
    _prefill_opt_mma_descriptor,
    _prefill_opt_mma_ts_128x64_k64,
    _prefill_opt_store_o_fragment,
    _prefill_opt_store_qk_fragment,
    _prefill_opt_sub_iox2,
    _prefill_opt_transform_t,
    _prefill_predicated_gamma,
    _prefill_tmem_st_128x64_f32,
    MN_OPT_TMEM_ALLOC_BARRIER,
    MN_OPT_TMEM_DEALLOC_BARRIER,
    MN_OPT_TMEM_M_COL,
    MN_OPT_TMEM_M_INPUT_COL,
    MN_OPT_TMEM_N_COL,
    MN_OPT_TMEM_N_INPUT_COL,
    MN_OPT_TMEM_SCRATCH_COL,
    MN_OPT_TMEM_XY_COL,
    TMEM_COLUMNS,
    _MN_OPT_MMA_CHAIN,
    _MN_OPT_TMA_G2S_4D,
    _MN_OPT_ZERO_MASKS,
    _ex2_approx_ftz,
    _lg2_approx_ftz,
    _mn_opt_initialize_matrix,
    _mn_opt_materialize_x,
    _mn_opt_matrix_to_io_input,
    _mn_opt_mma_descriptor,
    _mn_opt_process_y,
    _mn_opt_scale_matrix,
    _mn_opt_scratch_to_io_input,
    _mn_opt_smem_desc_mn,
    _mn_opt_store_matrix_global,
    _shfl_up_f32,
    T_BLOCK,
    _FIXUP_MMA_TF32,
    _FIXUP_TMA_G2S_4D,
    _FIXUP_TMEM_ACC_COL,
    _FIXUP_TMEM_ALLOC_BARRIER,
    _FIXUP_TMEM_COLUMNS,
    _FIXUP_TMEM_OPERAND_COL,
    _FIXUP_ZERO_MASKS,
    _MN_OPT_TMA_G2S_3D,
    _fixup_acc_to_tf32,
    _fixup_load_initial_to_tmem,
    _fixup_load_n_to_tmem,
    _fixup_smem_desc_m,
    _fixup_store_f32,
    _fixup_store_state,
    _fixup_tmem_ld,
    _warp_uniform_i32,
    _cfg,
    _device_chunk_bound,
    _load_global_as_f32,
    _load_sequence_bounds,
    _store_global_from_f32,
    _shfl_idx_f32,
    _specialization,
    _t_inverse_8_to_16,
    _t_inverse_16_to_32,
    _t_inverse_32_to_64,
    _t_ldmatrix_x4,
    _t_ldmatrix_x4_k_a,
    _t_ldmatrix_x4_k_b,
    _t_mma_m16n8k16_bf16_acc,
    _t_mma_m16n8k16_bf16_zero,
    _t_mma_m16n8k16_f16_acc,
    _t_mma_m16n8k16_f16_zero,
    _t_pack_f16x2,
    _t_stmatrix_x4,
    _t_store_t_fragment,
)

# The compute warps' join before the fixup's deallocation (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 3); the source uses barrier 1 only.
_FIXUP_TMEM_DEALLOC_BARRIER = 2

MK_FACTORIES = (
    "_make_t_precompute",
    "_make_mn_precompute",
    "_make_fixup_simt",
    "_make_fixup_utcmma",
    "_make_prefill",
)


def _make_t_precompute(spec, *, backend_config=None):
    io_dtype = spec["IO_DTYPE"]
    cu_dtype = spec["CU_DTYPE"]
    num_sequences = spec["NUM_SEQUENCES"]
    k_heads = spec["K_HEADS"]
    state_heads = spec["STATE_HEADS"]
    max_t_blocks = spec["MAX_T_BLOCKS"]
    grid_x = state_heads * max_t_blocks

    @txl.kernel()
    def t_precompute(
        k: txl.Tensor((txl.int64(),), io_dtype),
        beta: txl.Tensor((txl.int64(),), "float32"),
        t: txl.Tensor((txl.int64(),), io_dtype),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_dtype),
        k_map: txl.Ptr(txl.TensorMap),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(grid_x, num_sequences), block=4 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=8),
            backend_config=backend_config,
        )

        bx, seq_idx = txl.cta_id()
        roles = txl.specialize()
        compute = roles.role("compute", warps=range(4))
        smem = txl.smem_pool()
        k_ready = txl.TMABar(smem, 1)
        beta_ready = txl.MBarrier(smem, 1)
        k_ready.init(1)
        beta_ready.init(32)
        s_k = smem.alloc((T_BLOCK, D_HEAD), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_inv = smem.alloc((T_BLOCK, T_BLOCK), "float16", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_beta = smem.alloc((T_BLOCK,), "float32", align=16)
        launcher = mk.link()
        beta_rows = txl.decl_tensor((spec["TOTAL_TOKENS"], state_heads), "float32", data=beta.data)
        links = {"k_ready": mk.link(mk.contracts.Mbarrier, k_ready),
                 "beta_ready": mk.link(mk.contracts.Mbarrier, beta_ready)}
        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        with compute:
            tid = txl.thread_id()
            lane = txl.lane_id()
            warp = txl.warp_id_in_role()
            state_head = bx % state_heads
            block_in_seq = bx // state_heads
            k_head = state_head * k_heads // state_heads
            sequence_bounds = txl.alloc_local((2,), "int32")
            _load_sequence_bounds(cu_seqlens, seq_idx, sequence_bounds, cu_dtype)
            seq_start = sequence_bounds[0]
            seq_end = sequence_bounds[1]
            num_blocks = (seq_end - seq_start + T_BLOCK - 1) // T_BLOCK

            with txl.if_(block_in_seq < num_blocks), txl.then_():
                token_start = seq_start + block_in_seq * T_BLOCK
                valid_len = txl.min(T_BLOCK, seq_end - token_start)
                t_block = _device_chunk_bound(seq_idx, seq_start, T_BLOCK) + block_in_seq
                item = t_block * state_heads + state_head
                k_box = R(tensor_map(txl.address_of(k_map), (0, D_HEAD), (token_start, token_start + T_BLOCK),
                                     (k_head, k_head + 1)))

                with txl.if_(warp == 1):
                    with txl.then_(), txl.if_(txl.cuda.elect_sync()), txl.then_():
                        with mk.task("load_k", item):
                            mk.take(launcher, item, owns=(W(s_k), k_box))
                            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
                            mk.give(links["k_ready"], 0, at=(0,), owns=(), completion="target", tx=16384)
                            for d_coord in range(0, D_HEAD, 64):
                                txl.ptx[_MN_OPT_TMA_G2S_3D](
                                    s_k.ptr_to(0, d_coord),
                                    txl.address_of(k_map),
                                    txl.int32(d_coord),
                                    txl.cast(token_start, "int32"),
                                    k_head,
                                    k_ready.ptr_to([0]),
                                    txl.uint64(0),
                                )
                            mk.give(links["k_ready"], 0, at=(0,), owns=(W(s_k), k_box),
                                    completion="target")
                    with txl.else_(), txl.if_(warp == 2), txl.then_():
                        with mk.task("load_beta", item):
                            mk.take(launcher, item, owns=(
                                W(s_beta[0:T_BLOCK]), R(beta_rows[token_start : token_start + valid_len, state_head])))
                            with txl.unroll(2) as beta_half:
                                beta_row = lane + beta_half * 32
                                beta_value = txl.alloc_local((1,), "float32")
                                txl.assign(beta_value[0], 0.0)
                                with txl.if_(beta_row < valid_len), txl.then_():
                                    txl.ptx.ld.global_.nc.f32(
                                        beta_value[0],
                                        beta.ptr_to(
                                            [(token_start + beta_row) * state_heads + state_head]
                                        ),
                                    )
                                txl.ptx.st.shared.f32(s_beta.ptr_to([beta_row]), beta_value[0])
                            txl.ptx.fence.proxy.async_.shared__cta()
                            mk.give(links["beta_ready"], 0, at=(0,), owns=W(s_beta[0:T_BLOCK]))

                t_base = txl.cast((t_block * state_heads + state_head) * T_BLOCK * T_BLOCK, "int64")
                with mk.task("invert_t", item):
                    mk.take(links["k_ready"], 0, at=(0, 0), owns=R(s_k))
                    mk.take(links["beta_ready"], 0, at=(0, 0), owns=R(s_beta[0:T_BLOCK]))
                    mk.take(launcher, item, owns=(W(s_inv),
                                                  W(t[t_base : t_base + T_BLOCK * T_BLOCK])))
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.cuda.cta_sync()

                    a_regs = txl.alloc_local((4,), "uint32")
                    b_regs = txl.alloc_local((4,), "uint32")
                    kk_acc = txl.alloc_local((32,), "float32")
                    packed_kk = txl.alloc_local((4,), "uint32")
                    with txl.unroll(32) as acc_idx:
                        txl.ptx.mov.b32(kk_acc[acc_idx], txl.float32(0.0))
                    with txl.unroll(D_HEAD // 16) as k_tile:
                        _t_ldmatrix_x4_k_a(s_k, warp * 16, k_tile * 16, lane, a_regs)
                        with txl.unroll(T_BLOCK // 16) as n_group:
                            _t_ldmatrix_x4_k_b(s_k, n_group * 16, k_tile * 16, lane, b_regs)
                            if io_dtype == "float16":
                                with txl.if_(k_tile == 0):
                                    with txl.then_():
                                        _t_mma_m16n8k16_f16_zero(kk_acc, a_regs, b_regs, n_group * 8, 0)
                                        _t_mma_m16n8k16_f16_zero(
                                            kk_acc, a_regs, b_regs, n_group * 8 + 4, 2
                                        )
                                    with txl.else_():
                                        _t_mma_m16n8k16_f16_acc(kk_acc, a_regs, b_regs, n_group * 8, 0)
                                        _t_mma_m16n8k16_f16_acc(
                                            kk_acc, a_regs, b_regs, n_group * 8 + 4, 2
                                        )
                            else:
                                with txl.if_(k_tile == 0):
                                    with txl.then_():
                                        _t_mma_m16n8k16_bf16_zero(
                                            kk_acc, a_regs, b_regs, n_group * 8, 0
                                        )
                                        _t_mma_m16n8k16_bf16_zero(
                                            kk_acc, a_regs, b_regs, n_group * 8 + 4, 2
                                        )
                                    with txl.else_():
                                        _t_mma_m16n8k16_bf16_acc(kk_acc, a_regs, b_regs, n_group * 8, 0)
                                        _t_mma_m16n8k16_bf16_acc(
                                            kk_acc, a_regs, b_regs, n_group * 8 + 4, 2
                                        )
                    txl.cuda.cta_sync()

                    with txl.unroll(T_BLOCK // 16) as n_group:
                        with txl.unroll(8) as element:
                            within_mma = element & 3
                            row_kk = warp * 16 + (lane >> 2) + (within_mma >> 1) * 8
                            col_kk = (
                                n_group * 16 + (element >> 2) * 8 + (lane & 3) * 2 + (within_mma & 1)
                            )
                            value_kk = txl.local_scalar("float32", init=0.0)
                            with txl.if_(row_kk > col_kk), txl.then_():
                                beta_value = txl.alloc_local((1,), "float32")
                                txl.ptx.ld.shared.f32(beta_value[0], s_beta.ptr_to([row_kk]))
                                txl.assign(value_kk, kk_acc[n_group * 8 + element] * beta_value[0])
                            txl.ptx.mov.b32(kk_acc[n_group * 8 + element], value_kk)
                        with txl.unroll(4) as pair:
                            txl.ptx.mov.b32(
                                packed_kk[pair],
                                _t_pack_f16x2(
                                    kk_acc[n_group * 8 + pair * 2], kk_acc[n_group * 8 + pair * 2 + 1]
                                ),
                            )
                        _t_stmatrix_x4(s_inv, warp * 16, n_group * 16, lane, packed_kk)
                    txl.cuda.cta_sync()

                    with txl.if_(tid < 64), txl.then_():
                        block8 = (tid >> 3) * 8
                        row8 = tid & 7
                        inverse_words = txl.alloc_local((4,), "uint32")
                        inverse_row = txl.alloc_local((8,), "float32")
                        txl.ptx.ld.shared.v4.u32(
                            inverse_words[0],
                            inverse_words[1],
                            inverse_words[2],
                            inverse_words[3],
                            s_inv.ptr_to(block8 + row8, block8),
                        )
                        with txl.unroll(4) as pair8:
                            txl.ptx.mov.b32(
                                inverse_row[pair8 * 2],
                                txl.cast(
                                    txl.reinterpret(
                                        txl.cast(inverse_words[pair8] & txl.uint32(0xFFFF), "uint16"),
                                        ty="float16",
                                    ),
                                    "float32",
                                ),
                            )
                            txl.ptx.mov.b32(
                                inverse_row[pair8 * 2 + 1],
                                txl.cast(
                                    txl.reinterpret(
                                        txl.cast(inverse_words[pair8] >> 16, "uint16"), ty="float16"
                                    ),
                                    "float32",
                                ),
                            )
                        with txl.unroll(8) as col8:
                            raw_value = inverse_row[col8]
                            with txl.if_(row8 == col8):
                                with txl.then_():
                                    txl.ptx.mov.b32(inverse_row[col8], txl.float32(1.0))
                                with txl.else_(), txl.if_(row8 < col8):
                                    with txl.then_():
                                        txl.ptx.mov.b32(inverse_row[col8], txl.float32(0.0))
                                    with txl.else_():
                                        txl.ptx.mov.b32(inverse_row[col8], raw_value)
                        with txl.unroll(7) as src_row:
                            row_scale = txl.local_scalar("float32")
                            txl.ptx.neg.f32(row_scale, inverse_row[src_row])
                            with txl.unroll(7) as inverse_col:
                                with txl.if_(inverse_col < src_row), txl.then_():
                                    pivot = txl.local_scalar("float32")
                                    txl.assign(
                                        pivot, _shfl_idx_f32(inverse_row[inverse_col], src_row, width=8)
                                    )
                                    with txl.if_(row8 > src_row), txl.then_():
                                        txl.ptx.mov.b32(
                                            inverse_row[inverse_col],
                                            (inverse_row[inverse_col] + row_scale * pivot),
                                        )
                            with txl.if_(row8 > src_row), txl.then_():
                                txl.ptx.mov.b32(inverse_row[src_row], row_scale)
                        with txl.unroll(4) as pair8:
                            txl.ptx.mov.b32(
                                inverse_words[pair8],
                                _t_pack_f16x2(inverse_row[pair8 * 2], inverse_row[pair8 * 2 + 1]),
                            )
                        txl.ptx.st.shared.v4.u32(
                            s_inv.ptr_to(block8 + row8, block8),
                            inverse_words[0],
                            inverse_words[1],
                            inverse_words[2],
                            inverse_words[3],
                        )
                    txl.cuda.cta_sync()
                    _t_inverse_8_to_16(s_inv, warp * 16, lane)
                    txl.cuda.cta_sync()
                    with txl.if_(tid < 64), txl.then_():
                        _t_inverse_16_to_32(s_inv, warp * 32, lane)
                    txl.cuda.cta_sync()
                    _t_inverse_32_to_64(s_inv, warp, lane)
                    txl.cuda.cta_sync()

                    inverse_t0 = txl.alloc_local((4,), "uint32")
                    inverse_t1 = txl.alloc_local((4,), "uint32")
                    inverse_t2 = txl.alloc_local((4,), "uint32")
                    inverse_t3 = txl.alloc_local((4,), "uint32")
                    _t_ldmatrix_x4(s_inv, warp * 16, 0, lane, False, inverse_t0)
                    _t_ldmatrix_x4(s_inv, warp * 16, 16, lane, False, inverse_t1)
                    _t_ldmatrix_x4(s_inv, warp * 16, 32, lane, False, inverse_t2)
                    _t_ldmatrix_x4(s_inv, warp * 16, 48, lane, False, inverse_t3)
                    _t_store_t_fragment(
                        inverse_t0, s_beta, t, t_base, valid_len, warp, lane, 0, io_dtype
                    )
                    _t_store_t_fragment(
                        inverse_t1, s_beta, t, t_base, valid_len, warp, lane, 1, io_dtype
                    )
                    _t_store_t_fragment(
                        inverse_t2, s_beta, t, t_base, valid_len, warp, lane, 2, io_dtype
                    )
                    _t_store_t_fragment(
                        inverse_t3, s_beta, t, t_base, valid_len, warp, lane, 3, io_dtype
                    )

    return t_precompute


def _make_fixup_simt(spec, *, backend_config=None):
    cu_dtype = spec["CU_DTYPE"]
    state_dtype = spec["STATE_DTYPE"]
    num_sequences = spec["NUM_SEQUENCES"]
    state_heads = spec["STATE_HEADS"]
    total_cp_chunks = spec["TOTAL_CP_CHUNKS"]
    cp_chunk_len = spec["CP_CHUNK_LEN"]
    rows_per_cta = spec["FIXUP_SIMT_ROWS"]
    needs_initial_state = spec["NEEDS_INITIAL_STATE"]
    store_final_state = spec["STORE_FINAL_STATE"]
    use_state_indices = spec["USE_STATE_INDICES"]
    row_ctas = D_HEAD // rows_per_cta
    state_pool = spec["STATE_POOL"]

    @txl.kernel()
    def fixup_simt(
        transfer: txl.Tensor((txl.int64(),), "float32"),
        local_state: txl.Tensor((txl.int64(),), "float32"),
        initial_state: txl.Tensor((txl.int64(),), state_dtype),
        initial_state_workspace: txl.Tensor((txl.int64(),), "float32"),
        fixed_state: txl.Tensor((txl.int64(),), "float32"),
        final_state: txl.Tensor((txl.int64(),), state_dtype),
        state_indices: txl.Tensor((txl.int64(),), "int32"),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_dtype),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_sequences * state_heads * row_ctas, block=4 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=2),
            backend_config=backend_config,
        )

        roles = txl.specialize()
        compute = roles.role("compute", warps=range(4), regs=256)
        smem = txl.smem_pool()
        shared_state = smem.alloc((rows_per_cta, D_HEAD), "float32", align=128)
        launcher = mk.link()

        with compute:
            block = txl.cta_id()
            col = txl.thread_id()
            row_cta = block % row_ctas
            head_seq = block // row_ctas
            state_head = head_seq % state_heads
            seq_idx = head_seq // state_heads
            row_start = row_cta * rows_per_cta
            sequence_bounds = txl.alloc_local((2,), "int32")
            _load_sequence_bounds(cu_seqlens, seq_idx, sequence_bounds, cu_dtype)
            seq_start = sequence_bounds[0]
            seq_end = sequence_bounds[1]
            seq_len = seq_end - seq_start
            num_chunks = (seq_len + cp_chunk_len - 1) // cp_chunk_len
            chunk_start = _device_chunk_bound(seq_idx, seq_start, cp_chunk_len)
            gap_start = chunk_start + num_chunks
            gap_end = txl.local_scalar("int32", init=total_cp_chunks)
            with txl.if_(seq_idx + 1 < num_sequences), txl.then_():
                txl.assign(gap_end, _device_chunk_bound(seq_idx + 1, seq_end, cp_chunk_len))
            state_slot = txl.local_scalar("int32", init=seq_idx)
            if use_state_indices:
                txl.ptx.ld.global_.nc.b32(state_slot, state_indices.ptr_to([seq_idx]))

            states = txl.decl_tensor((total_cp_chunks, state_heads, D_HEAD, D_HEAD), "float32", data=fixed_state.data)
            locals_ = txl.decl_tensor((total_cp_chunks, state_heads, D_HEAD, D_HEAD), "float32", data=local_state.data)
            transfers = txl.decl_tensor((total_cp_chunks, state_heads, D_HEAD, D_HEAD), "float32", data=transfer.data)
            pool = txl.decl_tensor((state_pool, state_heads, D_HEAD, D_HEAD), state_dtype, data=initial_state.data)
            final_pool = txl.decl_tensor((state_pool, state_heads, D_HEAD, D_HEAD), state_dtype, data=final_state.data)
            seeds = txl.decl_tensor((num_sequences, state_heads, D_HEAD, D_HEAD), "float32", data=initial_state_workspace.data)
            rows = (row_start, row_start + rows_per_cta)
            with mk.task("fixup_rows", block):
                owned = (
                    W(shared_state[0:rows_per_cta, 0:D_HEAD]),
                    R(locals_[chunk_start : chunk_start + num_chunks, state_head, rows[0] : rows[1], :]),
                    R(transfers[chunk_start : chunk_start + num_chunks, state_head, :, :]),
                    W(states[chunk_start : gap_end, state_head, rows[0] : rows[1], :]),
                )
                if needs_initial_state:
                    owned += (R(pool[state_slot, state_head, rows[0] : rows[1], :]),
                              W(seeds[seq_idx, state_head, rows[0] : rows[1], :]))
                if store_final_state:
                    owned += (W(final_pool[state_slot, state_head, rows[0] : rows[1], :]),)
                mk.take(launcher, block, owns=owned)
                with txl.if_(num_chunks > 0), txl.then_():
                    start = 0
                    if needs_initial_state:
                        initial_values = txl.alloc_local((rows_per_cta,), "float32")
                        with txl.unroll(rows_per_cta) as local_row:
                            initial_index = (
                                (state_slot * state_heads + state_head) * D_HEAD + row_start + local_row
                            ) * D_HEAD + col
                            _load_global_as_f32(
                                initial_values, local_row, initial_state, initial_index, state_dtype
                            )
                            txl.ptx.st.shared.f32(
                                shared_state.ptr_to([local_row, col]), initial_values[local_row]
                            )
                            workspace_index = (
                                (seq_idx * state_heads + state_head) * D_HEAD + row_start + local_row
                            ) * D_HEAD + col
                            txl.ptx.st.global_.f32(
                                initial_state_workspace.ptr_to([workspace_index]),
                                initial_values[local_row],
                            )
                    else:
                        start = 1
                        first_slot = chunk_start
                        with txl.unroll(rows_per_cta) as local_row:
                            first_index = (
                                (first_slot * state_heads + state_head) * D_HEAD + row_start + local_row
                            ) * D_HEAD + col
                            first_value = txl.local_scalar("float32")
                            txl.ptx.ld.global_.nc.f32(first_value, local_state.ptr_to([first_index]))
                            txl.ptx.st.shared.f32(shared_state.ptr_to([local_row, col]), first_value)
                            txl.ptx.st.global_.f32(fixed_state.ptr_to([first_index]), first_value)
                    txl.cuda.cta_sync()

                    accum = txl.alloc_local((rows_per_cta,), "float32")
                    accum_next = txl.alloc_local((rows_per_cta,), "float32")
                    m_values = txl.alloc_local((16,), "float32")
                    m_next = txl.alloc_local((16,), "float32")
                    with txl.if_(start < num_chunks), txl.then_():
                        first_work_slot = chunk_start + start
                        with txl.unroll(rows_per_cta) as local_row:
                            first_work_index = (
                                (first_work_slot * state_heads + state_head) * D_HEAD
                                + row_start
                                + local_row
                            ) * D_HEAD + col
                            txl.ptx.ld.global_.nc.f32(
                                accum[local_row], local_state.ptr_to([first_work_index])
                            )
                        with txl.unroll(16) as inner:
                            transfer_index = (
                                (first_work_slot * state_heads + state_head) * D_HEAD + inner
                            ) * D_HEAD + col
                            txl.ptx.ld.global_.nc.f32(
                                m_values[inner], transfer.ptr_to([transfer_index])
                            )

                    with txl.serial(start, num_chunks) as chunk:
                        cp_slot = chunk_start + chunk
                        next_chunk = chunk + 1
                        with txl.unroll(7) as k_tile:
                            with txl.unroll(16) as inner:
                                transfer_next_index = (
                                    (cp_slot * state_heads + state_head) * D_HEAD
                                    + (k_tile + 1) * 16
                                    + inner
                                ) * D_HEAD + col
                                txl.ptx.ld.global_.nc.f32(
                                    m_next[inner], transfer.ptr_to([transfer_next_index])
                                )
                            with txl.unroll(rows_per_cta) as local_row:
                                with txl.unroll(16) as inner:
                                    shared_value = txl.alloc_local((1,), "float32")
                                    txl.ptx.ld.shared.f32(
                                        shared_value[0],
                                        shared_state.ptr_to([local_row, k_tile * 16 + inner]),
                                    )
                                    txl.ptx.fma.rn.f32(
                                        accum[local_row],
                                        shared_value[0],
                                        m_values[inner],
                                        accum[local_row],
                                    )
                            with txl.unroll(16) as inner:
                                txl.ptx.mov.b32(m_values[inner], m_next[inner])

                        with txl.if_(next_chunk < num_chunks), txl.then_():
                            next_slot = chunk_start + next_chunk
                            with txl.unroll(rows_per_cta) as local_row:
                                next_state_index = (
                                    (next_slot * state_heads + state_head) * D_HEAD
                                    + row_start
                                    + local_row
                                ) * D_HEAD + col
                                txl.ptx.ld.global_.nc.f32(
                                    accum_next[local_row], local_state.ptr_to([next_state_index])
                                )
                            with txl.unroll(16) as inner:
                                next_transfer_index = (
                                    (next_slot * state_heads + state_head) * D_HEAD + inner
                                ) * D_HEAD + col
                                txl.ptx.ld.global_.nc.f32(
                                    m_next[inner], transfer.ptr_to([next_transfer_index])
                                )
                        with txl.unroll(rows_per_cta) as local_row:
                            with txl.unroll(16) as inner:
                                shared_value = txl.alloc_local((1,), "float32")
                                txl.ptx.ld.shared.f32(
                                    shared_value[0], shared_state.ptr_to([local_row, 112 + inner])
                                )
                                txl.ptx.fma.rn.f32(
                                    accum[local_row], shared_value[0], m_values[inner], accum[local_row]
                                )
                        txl.cuda.cta_sync()
                        with txl.unroll(rows_per_cta) as local_row:
                            txl.ptx.st.shared.f32(
                                shared_state.ptr_to([local_row, col]), accum[local_row]
                            )
                            fixed_index = (
                                (cp_slot * state_heads + state_head) * D_HEAD + row_start + local_row
                            ) * D_HEAD + col
                            txl.ptx.st.global_.f32(fixed_state.ptr_to([fixed_index]), accum[local_row])
                        txl.cuda.cta_sync()
                        with txl.if_(next_chunk < num_chunks), txl.then_():
                            with txl.unroll(rows_per_cta) as local_row:
                                txl.ptx.mov.b32(accum[local_row], accum_next[local_row])
                            with txl.unroll(16) as inner:
                                txl.ptx.mov.b32(m_values[inner], m_next[inner])

                    if store_final_state:
                        with txl.unroll(rows_per_cta) as local_row:
                            final_index = (
                                (state_slot * state_heads + state_head) * D_HEAD + row_start + local_row
                            ) * D_HEAD + col
                            final_value = txl.local_scalar("float32")
                            txl.ptx.ld.shared.f32(final_value, shared_state.ptr_to([local_row, col]))
                            _store_global_from_f32(final_state, final_index, final_value, state_dtype)

                with txl.serial(gap_start, gap_end) as gap_slot:
                    with txl.unroll(rows_per_cta) as local_row:
                        gap_index = (
                            (gap_slot * state_heads + state_head) * D_HEAD + row_start + local_row
                        ) * D_HEAD + col
                        txl.ptx.st.global_.f32(fixed_state.ptr_to([gap_index]), txl.float32(0.0))

    return fixup_simt



def _fixup_mma_issue(tmem_base, m_desc, m_stage, ROWS):
    """The original's ``_fixup_mma`` without its three commits (the links' gives issue them)."""
    instr_desc = txl.local_scalar(
        "uint32", init=txl.uint32(txl.if_then_else(ROWS == 128, 0x08110910, 0x04110910))
    )
    for kphase in range(16):
        for n_half in range(2):
            txl.ptx[_FIXUP_MMA_TF32](
                txl.cast(tmem_base + n_half * 64, "uint32"),
                txl.cast(tmem_base + _FIXUP_TMEM_OPERAND_COL + kphase * 8, "uint32"),
                m_desc + txl.uint64(m_stage * 4096 + kphase * 64 + n_half * 2048),
                instr_desc,
                *_FIXUP_ZERO_MASKS,
                True,
                pred=txl.cuda.elect_sync(),
            )


def _make_fixup_utcmma(spec, rows, m_stages, compute_regs, *, backend_config=None):
    cu_dtype = spec["CU_DTYPE"]
    state_dtype = spec["STATE_DTYPE"]
    num_sequences = spec["NUM_SEQUENCES"]
    state_heads = spec["STATE_HEADS"]
    cp_chunk_len = spec["CP_CHUNK_LEN"]
    needs_initial_state = spec["NEEDS_INITIAL_STATE"]
    store_final_state = spec["STORE_FINAL_STATE"]
    use_state_indices = spec["USE_STATE_INDICES"]
    row_ctas = D_HEAD // rows
    total_cp_chunks = spec["TOTAL_CP_CHUNKS"]
    state_pool = spec["STATE_POOL"]

    @txl.kernel()
    def fixup_utcmma(
        transfer: txl.Tensor((txl.int64(),), "float32"),
        local_state: txl.Tensor((txl.int64(),), "float32"),
        initial_state: txl.Tensor((txl.int64(),), state_dtype),
        initial_state_workspace: txl.Tensor((txl.int64(),), "float32"),
        fixed_state: txl.Tensor((txl.int64(),), "float32"),
        final_state: txl.Tensor((txl.int64(),), state_dtype),
        state_indices: txl.Tensor((txl.int64(),), "int32"),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_dtype),
        transfer_map: txl.Ptr(txl.TensorMap),
        local_state_map: txl.Ptr(txl.TensorMap),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=num_sequences * state_heads * row_ctas, block=8 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        roles = txl.specialize()
        compute = roles.role("compute", warps=range(4))
        mma = roles.role("mma", warps=[4], regs=32)
        tma = roles.role("tma", warps=[5], regs=32)
        idle = roles.role("idle", warps=[6, 7], regs=32)
        empty_sequence_regs = roles.register_scope("empty_sequence_regs", warps=range(8), regs=32)
        smem = txl.smem_pool()
        p_m = txl.Pipeline(smem, m_stages, full="tma", empty="tcgen05")
        p_n = txl.Pipeline(smem, 1, full="tma", empty="mbar", init_empty=4)
        p_ready = txl.Pipeline(smem, 1, full="mbar", empty="tcgen05", init_full=128)
        p_done = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=128)
        tmem_holding = smem.alloc((1,), "int32", align=4)
        s_m = smem.alloc((m_stages * 4, D_HEAD, 32), "float32", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_n = smem.alloc((4, rows, 32), "float32", swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)

        launcher = mk.link()
        links = {}
        for name, pipe in (("m", p_m), ("n", p_n), ("ready", p_ready), ("done", p_done)):
            for side in ("full", "empty"):
                links[f"{name}_{side}"] = mk.link(mk.contracts.Mbarrier, getattr(pipe, side))
        states = txl.decl_tensor((total_cp_chunks, state_heads, D_HEAD, D_HEAD), "float32", data=fixed_state.data)
        seeds = txl.decl_tensor((num_sequences, state_heads, D_HEAD, D_HEAD), "float32",
                                data=initial_state_workspace.data)
        pool = txl.decl_tensor((state_pool, state_heads, D_HEAD, D_HEAD), state_dtype, data=initial_state.data)
        final_pool = txl.decl_tensor((state_pool, state_heads, D_HEAD, D_HEAD), state_dtype, data=final_state.data)

        def tmem(lo, hi, kind=W):
            return kind((tmem_holding, 0, 128, lo, hi))

        def m_stage(stage, kind=W):
            return tuple(kind(s_m[stage * 4 + part]) for part in range(4))

        def n_tile(kind=W):
            return tuple(kind(s_n[part]) for part in range(4))

        for stage in range(m_stages):
            mk.give(links["m_empty"], stage, at=(stage, 1), completion="init", owns=m_stage(stage))
        mk.give(links["n_empty"], 0, at=(0, 1), completion="init", owns=n_tile())
        mk.give(links["ready_empty"], 0, at=(0, 1), completion="init", owns=())
        mk.give(links["done_empty"], 0, at=(0, 1), completion="init", owns=())
        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        block = txl.cta_id()
        row_cta = block % row_ctas
        head_seq = block // row_ctas
        state_head = head_seq % state_heads
        seq_idx = head_seq // state_heads
        row_start = row_cta * rows
        sequence_bounds = txl.alloc_local((2,), "int32")
        _load_sequence_bounds(cu_seqlens, seq_idx, sequence_bounds, cu_dtype)
        seq_start = sequence_bounds[0]
        seq_end = sequence_bounds[1]
        num_chunks = (seq_end - seq_start + cp_chunk_len - 1) // cp_chunk_len
        chunk_start = _device_chunk_bound(seq_idx, seq_start, cp_chunk_len)
        start = 0 if needs_initial_state else 1
        state_slot = txl.local_scalar("int32", init=seq_idx)
        if use_state_indices:
            txl.ptx.ld.global_.nc.b32(state_slot, state_indices.ptr_to([seq_idx]))

        with txl.if_(num_chunks == 0):
            with txl.then_():
                warp = _warp_uniform_i32(txl.thread_id() >> 5)
                empty_sequence_regs.emit()
                with txl.if_(warp == 0), txl.then_():
                    txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                        txl.address_of(tmem_holding[0]), txl.uint32(_FIXUP_TMEM_COLUMNS)
                    )
                tmem_base_invalid = txl.local_scalar("int32", init=0)
                with txl.if_(warp <= 4), txl.then_():
                    txl.ptx.bar.sync(txl.uint32(_FIXUP_TMEM_ALLOC_BARRIER), txl.uint32(160))
                    txl.ptx.ld.volatile.shared.s32(
                        tmem_base_invalid, txl.address_of(tmem_holding[0])
                    )
                with txl.if_(warp == 0), txl.then_():
                    txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
                    txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                        txl.cast(tmem_base_invalid, "uint32"), txl.uint32(_FIXUP_TMEM_COLUMNS)
                    )
            with txl.else_():
                with compute:
                    txl.ptx.setmaxnreg.inc.sync.aligned.u32(compute_regs)
                    compute_thread = txl.tid_in_role()
                    lane = txl.lane_id()
                    with txl.if_(txl.warp_id_in_role() == 0), txl.then_():
                        txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                            txl.address_of(tmem_holding[0]), txl.uint32(_FIXUP_TMEM_COLUMNS)
                        )
                    txl.ptx.bar.sync(txl.uint32(_FIXUP_TMEM_ALLOC_BARRIER), txl.uint32(160))
                    tmem_base = txl.alloc_local((1,), "int32")
                    txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
                    n_state = txl.PipelineState(1, phase=0)
                    ready_state = txl.PipelineState(1, phase=1)
                    done_state = txl.PipelineState(1, phase=0)
                    state_base = (
                        txl.cast(state_slot * state_heads + state_head, "int64") * D_HEAD * D_HEAD
                        + row_start * D_HEAD
                    )
                    workspace_base = (
                        txl.cast(seq_idx * state_heads + state_head, "int64") * D_HEAD * D_HEAD
                        + row_start * D_HEAD
                    )
                    fixed_base = (
                        txl.cast(chunk_start * state_heads + state_head, "int64") * D_HEAD * D_HEAD
                        + row_start * D_HEAD
                    )
                    values = txl.alloc_local((128,), "float32")
                    words = values.view("uint32")

                    # A compute warp's TMEM quadrant; a thread's own rows of a 128 x 128 state.
                    quadrant = txl.warp_id_in_role() * 32

                    def tq(lo, hi, kind=W):
                        return kind((tmem_holding, quadrant, quadrant + 32, lo, hi))

                    def own_rows(view, index, kind=W):
                        if rows == 128:
                            return kind(view[index, state_head, row_start + compute_thread, :])
                        local_row = (compute_thread >> 5) * 16 + (compute_thread & 15)
                        half = (compute_thread >> 4) & 1
                        return tuple(
                            kind(view[index, state_head, row_start + local_row, sub * 32 + half * 16 :
                                      sub * 32 + half * 16 + 16])
                            for sub in range(4)
                        )

                    def pieces(*values):
                        out = ()
                        for value in values:
                            out += value if isinstance(value, tuple) else (value,)
                        return out

                    held = pieces(tq(_FIXUP_TMEM_ACC_COL, _FIXUP_TMEM_OPERAND_COL),
                                  tq(_FIXUP_TMEM_OPERAND_COL, _FIXUP_TMEM_COLUMNS))

                    if needs_initial_state:
                        with mk.task("seed_state", block):
                            mk.take(launcher, block, owns=pieces(
                                held, own_rows(pool, state_slot, R), own_rows(seeds, seq_idx)))
                            _fixup_load_initial_to_tmem(
                                tmem_base[0],
                                initial_state,
                                state_base,
                                compute_thread,
                                rows,
                                state_dtype,
                            )
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            _fixup_tmem_ld(
                                tmem_base[0], _FIXUP_TMEM_ACC_COL, compute_thread, words, rows
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            _fixup_store_f32(
                                words, initial_state_workspace, workspace_base, compute_thread, rows
                            )
                            mk.give(launcher, block, owns=held)
                    else:
                        with mk.task("seed_state", block):
                            mk.take(launcher, block, owns=pieces(held, own_rows(states, chunk_start)))
                            mk.take(links["n_full"], 0, at=(n_state.stage, n_state.phase), owns=n_tile(R))
                            _fixup_load_n_to_tmem(tmem_base[0], s_n, compute_thread, rows)
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            _fixup_tmem_ld(
                                tmem_base[0], _FIXUP_TMEM_ACC_COL, compute_thread, words, rows
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            _fixup_store_f32(words, fixed_state, fixed_base, compute_thread, rows)
                            # Repair: every lane read the N tile, which the next TMA load rewrites through the
                            # async proxy after lane 0's release (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 2).
                            txl.cuda.warp_sync()
                            txl.ptx.fence.proxy.async_.shared__cta()
                            with txl.if_(lane == 0), txl.then_():
                                mk.give(links["n_empty"], 0, at=(n_state.stage,), owns=n_tile(R))
                            mk.give(launcher, block, owns=pieces(held, own_rows(states, chunk_start)))
                        n_state.advance()

                    with txl.serial(start, num_chunks) as chunk:
                        with mk.task("compose_chunk", (block, chunk)):
                            mk.take(launcher, block, owns=pieces(held, own_rows(states, chunk_start + chunk)))
                            _fixup_acc_to_tf32(tmem_base[0], compute_thread, rows)
                            mk.take(links["n_full"], 0, at=(n_state.stage, n_state.phase), owns=n_tile(R))
                            mk.take(links["ready_empty"], 0, at=(ready_state.stage, ready_state.phase), owns=())
                            _fixup_load_n_to_tmem(tmem_base[0], s_n, compute_thread, rows)
                            txl.ptx.tcgen05.wait__st.sync.aligned()
                            # Repair: the stores completed; fenced before the release (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 1).
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(links["ready_full"], 0, at=(ready_state.stage,), owns=pieces(
                                tq(_FIXUP_TMEM_ACC_COL, _FIXUP_TMEM_OPERAND_COL),
                                tq(_FIXUP_TMEM_OPERAND_COL, _FIXUP_TMEM_COLUMNS)))
                            # Repair: every lane read the N tile, which the next TMA load rewrites through the
                            # async proxy after lane 0's release (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 2).
                            txl.cuda.warp_sync()
                            txl.ptx.fence.proxy.async_.shared__cta()
                            with txl.if_(lane == 0), txl.then_():
                                mk.give(links["n_empty"], 0, at=(n_state.stage,), owns=n_tile(R))
                            n_state.advance()
                            ready_state.advance()

                            mk.take(links["done_full"], 0, at=(done_state.stage, done_state.phase), owns=held)
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            _fixup_tmem_ld(
                                tmem_base[0], _FIXUP_TMEM_ACC_COL, compute_thread, words, rows
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            chunk_base = (
                                txl.cast((chunk_start + chunk) * state_heads + state_head, "int64")
                                * D_HEAD
                                * D_HEAD
                                + row_start * D_HEAD
                            )
                            _fixup_store_f32(words, fixed_state, chunk_base, compute_thread, rows)
                            mk.give(links["done_empty"], 0, at=(done_state.stage,), owns=())
                            done_state.advance()
                            mk.give(launcher, block, owns=pieces(held, own_rows(states, chunk_start + chunk)))

                    if store_final_state:
                        with mk.task("store_final_state", block):
                            last = chunk_start + num_chunks - 1
                            mk.take(launcher, block, owns=pieces(
                                held, own_rows(states, last), own_rows(final_pool, state_slot)))
                            _fixup_tmem_ld(
                                tmem_base[0], _FIXUP_TMEM_ACC_COL, compute_thread, words, rows
                            )
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            last_fixed_base = (
                                txl.cast(
                                    (chunk_start + num_chunks - 1) * state_heads + state_head, "int64"
                                )
                                * D_HEAD
                                * D_HEAD
                                + row_start * D_HEAD
                            )
                            _fixup_store_f32(words, fixed_state, last_fixed_base, compute_thread, rows)
                            _fixup_store_state(
                                values, final_state, state_base, compute_thread, rows, state_dtype
                            )

                    # Repair: every compute warp's Tensor Memory accesses end before warp 0 deallocates it
                    # (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 3).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.cuda.warpgroup_sync(_FIXUP_TMEM_DEALLOC_BARRIER)
                    with txl.if_(txl.warp_id_in_role() == 0), txl.then_():
                        txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
                        txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                            txl.cast(tmem_base[0], "uint32"), txl.uint32(_FIXUP_TMEM_COLUMNS)
                        )

                with mma:
                    txl.ptx.bar.sync(txl.uint32(_FIXUP_TMEM_ALLOC_BARRIER), txl.uint32(160))
                    tmem_base = txl.alloc_local((1,), "int32")
                    txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
                    m_state = txl.PipelineState(m_stages, phase=0)
                    ready_state = txl.PipelineState(1, phase=0)
                    done_state = txl.PipelineState(1, phase=1)
                    with txl.serial(num_chunks - start) as step:
                        with mk.task("compose", (block, step + start)):
                            mk.take(links["m_full"], m_state.stage, at=(m_state.stage, m_state.phase),
                                    owns=m_stage(m_state.stage, R))
                            mk.take(links["ready_full"], 0, at=(ready_state.stage, ready_state.phase), owns=(
                                tmem(_FIXUP_TMEM_ACC_COL, _FIXUP_TMEM_OPERAND_COL),
                                tmem(_FIXUP_TMEM_OPERAND_COL, _FIXUP_TMEM_COLUMNS, R)))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            mk.take(links["done_empty"], 0, at=(done_state.stage, done_state.phase), owns=())
                            m_desc = _fixup_smem_desc_m(
                                txl.cuda.cvta_generic_to_shared(s_m[m_state.stage * 4].ptr_to(0, 0)), 0
                            )
                            _fixup_mma_issue(tmem_base[0], m_desc, 0, rows)
                            mk.give(links["done_full"], 0, at=(done_state.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=(
                                        tmem(_FIXUP_TMEM_ACC_COL, _FIXUP_TMEM_OPERAND_COL),
                                        tmem(_FIXUP_TMEM_OPERAND_COL, _FIXUP_TMEM_COLUMNS, R)))
                            mk.give(links["ready_empty"], 0, at=(ready_state.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=())
                            mk.give(links["m_empty"], m_state.stage, at=(m_state.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=m_stage(m_state.stage, R))
                        m_state.advance()
                        ready_state.advance()
                        done_state.advance()

                with tma:
                    txl.ptx.prefetch.tensormap(txl.address_of(transfer_map))
                    txl.ptx.prefetch.tensormap(txl.address_of(local_state_map))
                    n_state = txl.PipelineState(1, phase=1)
                    m_state = txl.PipelineState(m_stages, phase=1)
                    with txl.serial(num_chunks) as chunk:
                        cp_slot = chunk_start + chunk
                        n_box = R(tensor_map(txl.address_of(local_state_map), (0, D_HEAD),
                                             (row_start, row_start + rows), (state_head, state_head + 1),
                                             (cp_slot, cp_slot + 1)))
                        with mk.task("load_local_state", (block, chunk)):
                            mk.take(links["n_empty"], 0, at=(n_state.stage, n_state.phase), owns=n_tile())
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                mk.take(launcher, block, owns=n_box)
                                mk.give(links["n_full"], 0, at=(n_state.stage,), owns=(), completion="target",
                                        tx=rows * D_HEAD * 4)
                                for part in range(4):
                                    txl.ptx[_FIXUP_TMA_G2S_4D](
                                        s_n[part].ptr_to(0, 0),
                                        txl.address_of(local_state_map),
                                        txl.int32(part * 32),
                                        txl.cast(row_start, "int32"),
                                        state_head,
                                        cp_slot,
                                        p_n.full.ptr_to([n_state.stage]),
                                        txl.uint64(0),
                                    )
                                mk.give(links["n_full"], 0, at=(n_state.stage,), owns=n_tile() + (n_box,),
                                        completion="target")
                        n_state.advance()
                        with txl.if_(chunk >= start), txl.then_():
                            m_box = R(tensor_map(txl.address_of(transfer_map), (0, D_HEAD), (0, D_HEAD),
                                                 (state_head, state_head + 1), (cp_slot, cp_slot + 1)))
                            with mk.task("load_transfer", (block, chunk)):
                                mk.take(links["m_empty"], m_state.stage, at=(m_state.stage, m_state.phase),
                                        owns=m_stage(m_state.stage))
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    mk.take(launcher, block, owns=m_box)
                                    mk.give(links["m_full"], m_state.stage, at=(m_state.stage,), owns=(),
                                            completion="target", tx=D_HEAD * D_HEAD * 4)
                                    for part in range(4):
                                        txl.ptx[_FIXUP_TMA_G2S_4D](
                                            s_m[m_state.stage * 4 + part].ptr_to(0, 0),
                                            txl.address_of(transfer_map),
                                            txl.int32(part * 32),
                                            txl.int32(0),
                                            state_head,
                                            cp_slot,
                                            p_m.full.ptr_to([m_state.stage]),
                                            txl.uint64(0),
                                        )
                                    mk.give(links["m_full"], m_state.stage, at=(m_state.stage,),
                                            owns=m_stage(m_state.stage) + (m_box,), completion="target")
                            m_state.advance()

                with idle:
                    pass

    return fixup_utcmma


# The original's MMA helpers without their trailing commit (the links' gives issue it).
def _mn_issue_ss_128x64_k64(tmem_d, a_desc_base, b_desc_base, IO_DTYPE):
    descriptor = txl.local_scalar("uint32")
    txl.assign(descriptor, _mn_opt_mma_descriptor(0x08108010, IO_DTYPE))
    for kphase in range(4):
        txl.ptx[_MN_OPT_MMA_CHAIN](
            txl.cast(tmem_d, "uint32"),
            a_desc_base + txl.uint64(kphase * 128),
            b_desc_base + txl.uint64(kphase * 2),
            descriptor,
            *_MN_OPT_ZERO_MASKS,
            txl.ptx.pred(txl.if_then_else(kphase == 0, 0, 1)),
            pred=txl.cuda.elect_sync(),
        )


def _mn_issue_ts_128x64_k128(tmem_d, tmem_a, b_desc_base, IO_DTYPE):
    descriptor = txl.local_scalar("uint32")
    txl.assign(descriptor, _mn_opt_mma_descriptor(0x08100010, IO_DTYPE))
    for kphase in range(8):
        phase_off = txl.local_scalar(
            "uint64", init=txl.uint64((kphase % 4) * 2 + (kphase // 4) * 512)
        )
        txl.ptx[_MN_OPT_MMA_CHAIN](
            txl.cast(tmem_d, "uint32"),
            txl.cast(tmem_a + kphase * 8, "uint32"),
            b_desc_base + phase_off,
            descriptor,
            *_MN_OPT_ZERO_MASKS,
            txl.ptx.pred(txl.if_then_else(kphase == 0, 0, 1)),
            pred=txl.cuda.elect_sync(),
        )


def _mn_issue_ss_128x128_k64(tmem_d, a_desc_base, b_desc_base, IO_DTYPE):
    descriptor = txl.local_scalar("uint32")
    txl.assign(descriptor, _mn_opt_mma_descriptor(0x08218010, IO_DTYPE))
    for kphase in range(4):
        txl.ptx[_MN_OPT_MMA_CHAIN](
            txl.cast(tmem_d, "uint32"),
            a_desc_base + txl.uint64(kphase * 128),
            b_desc_base + txl.uint64(kphase * 128),
            descriptor,
            *_MN_OPT_ZERO_MASKS,
            True,
            pred=txl.cuda.elect_sync(),
        )


def _mn_issue_ts_128x128_k64(tmem_d, tmem_a, b_desc_base, IO_DTYPE):
    descriptor = txl.local_scalar("uint32")
    txl.assign(descriptor, _mn_opt_mma_descriptor(0x08210010, IO_DTYPE))
    for kphase in range(4):
        txl.ptx[_MN_OPT_MMA_CHAIN](
            txl.cast(tmem_d, "uint32"),
            txl.cast(tmem_a + kphase * 8, "uint32"),
            b_desc_base + txl.uint64(kphase * 128),
            descriptor,
            *_MN_OPT_ZERO_MASKS,
            True,
            pred=txl.cuda.elect_sync(),
        )


def _make_mn_precompute(spec, *, backend_config=None):
    io_dtype = spec["IO_DTYPE"]
    cu_dtype = spec["CU_DTYPE"]
    num_sequences = spec["NUM_SEQUENCES"]
    k_heads = spec["K_HEADS"]
    v_heads = spec["V_HEADS"]
    state_heads = spec["STATE_HEADS"]
    max_cp_chunks = spec["MAX_CP_CHUNKS"]
    cp_chunk_len = spec["CP_CHUNK_LEN"]
    grid_x = state_heads * max_cp_chunks
    total_cp_chunks = spec["TOTAL_CP_CHUNKS"]

    @txl.kernel()
    def mn_precompute(
        k: txl.Tensor((txl.int64(),), io_dtype),
        v: txl.Tensor((txl.int64(),), io_dtype),
        t: txl.Tensor((txl.int64(),), io_dtype),
        alpha: txl.Tensor((txl.int64(),), "float32"),
        transfer: txl.Tensor((txl.int64(),), "float32"),
        local_state: txl.Tensor((txl.int64(),), "float32"),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_dtype),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        t_map: txl.Ptr(txl.TensorMap),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(grid_x, num_sequences), block=12 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        bx, seq_idx = txl.cta_id()
        roles = txl.specialize()
        cg0 = roles.role("cg0", warps=range(4), regs=216)
        cg1 = roles.role("cg1", warps=range(4, 8), regs=216)
        mma_m = roles.role("mma_m", warps=[8], regs=72)
        tma = roles.role("tma", warps=[9], regs=72)
        alpha_role = roles.role("alpha", warps=[10], regs=72)
        mma_n = roles.role("mma_n", warps=[11], regs=72)
        invalid_chunk_regs = roles.register_scope("invalid_chunk_regs", warps=range(12), regs=24)
        smem = txl.smem_pool()
        p_k = txl.Pipeline(smem, 3, full="tma", empty="tcgen05", init_empty=2)
        p_v = txl.Pipeline(smem, 3, full="tma", empty="mbar", init_empty=4)
        p_t = txl.Pipeline(smem, 3, full="tma", empty="tcgen05")
        p_alpha = txl.Pipeline(smem, 4, full="mbar", empty="mbar", init_full=32, init_empty=256)
        p_m_init = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=128)
        p_n_init = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=128)
        p_x_acc = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=128)
        p_x_ready = txl.Pipeline(smem, 2, full="mbar", empty="tcgen05", init_full=128, init_empty=2)
        p_m_input = txl.Pipeline(smem, 1, full="mbar", empty="tcgen05", init_full=128)
        p_n_input = txl.Pipeline(smem, 1, full="mbar", empty="tcgen05", init_full=128)
        p_z_acc = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=128)
        p_z_ready = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=128)
        p_m_acc = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=128)
        p_y_acc = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=128)
        p_y_ready = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=128)
        p_n_acc = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=128)
        p_done = txl.Pipeline(smem, 1, full="mbar", empty="mbar", init_full=128, init_empty=128)
        tmem_holding = smem.alloc((1,), "int32", align=4)
        s_k = smem.alloc((3, D_HEAD, T_BLOCK), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_v = smem.alloc((3, D_HEAD, T_BLOCK), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_t = smem.alloc((3, T_BLOCK, T_BLOCK), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_x = smem.alloc((2, D_HEAD, T_BLOCK), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_alpha = smem.alloc((4, 3, T_BLOCK), "float32", align=4)

        launcher = mk.link()
        tmem_links = {"m_init_full", "x_acc_full", "x_ready_full", "m_input_full", "z_acc_full", "z_ready_full",
                      "m_acc_full", "n_input_full", "y_acc_full", "y_ready_full", "n_acc_full", "z_acc_empty"}
        links = {}
        for name, pipe in (("k", p_k), ("v", p_v), ("t", p_t), ("alpha", p_alpha), ("m_init", p_m_init),
                           ("n_init", p_n_init), ("x_acc", p_x_acc), ("x_ready", p_x_ready),
                           ("m_input", p_m_input), ("n_input", p_n_input), ("z_acc", p_z_acc),
                           ("z_ready", p_z_ready), ("m_acc", p_m_acc), ("y_acc", p_y_acc),
                           ("y_ready", p_y_ready), ("n_acc", p_n_acc), ("done", p_done)):
            for side in ("full", "empty"):
                links[f"{name}_{side}"] = mk.link(mk.contracts.Mbarrier, getattr(pipe, side))
        transfers = txl.decl_tensor((total_cp_chunks, state_heads, D_HEAD, D_HEAD), "float32", data=transfer.data)
        locals_ = txl.decl_tensor((total_cp_chunks, state_heads, D_HEAD, D_HEAD), "float32",
                                  data=local_state.data)
        alpha_rows = txl.decl_tensor((spec["TOTAL_TOKENS"], state_heads), "float32", data=alpha.data)

        # Tensor Memory columns: M, N, the Z scratch, M and N inputs, and X/Y (the original's constants).
        M_ = (MN_OPT_TMEM_M_COL, 128)
        N_ = (MN_OPT_TMEM_N_COL, 128)
        SC = (MN_OPT_TMEM_SCRATCH_COL, 64)
        MI = (MN_OPT_TMEM_M_INPUT_COL, 64)
        NI = (MN_OPT_TMEM_N_INPUT_COL, 64)
        XY = (MN_OPT_TMEM_XY_COL, 64)

        def tm(column, width, kind=W, when=True, lanes=(0, 128)):
            if when is False:
                return ()
            if when is not True:
                width = txl.if_then_else(when, width, 0)
            return (kind((tmem_holding, lanes[0], lanes[1], column, column + width)),)

        def stage(tile, index, kind=W):
            return (kind(tile[index]),)

        def alpha_stage(index, kind=W):
            return (kind(s_alpha[index, 0:3, 0:T_BLOCK]),)

        for index in range(3):
            mk.give(links["k_empty"], index, at=(index, 1), completion="init", owns=stage(s_k, index))
            mk.give(links["v_empty"], index, at=(index, 1), completion="init", owns=stage(s_v, index))
            mk.give(links["t_empty"], index, at=(index, 1), completion="init", owns=stage(s_t, index))
        for index in range(4):
            mk.give(links["alpha_empty"], index, at=(index, 1), completion="init", owns=alpha_stage(index))
        for index in range(2):
            mk.give(links["x_ready_empty"], index, at=(index, 1), completion="init", owns=stage(s_x, index))
        for name in ("m_init", "n_init", "x_acc", "m_input", "n_input", "z_ready", "m_acc", "y_acc", "y_ready",
                     "n_acc", "done"):
            mk.give(links[f"{name}_empty"], 0, at=(0, 1), completion="init", owns=())
        mk.give(links["z_acc_empty"], 0, at=(0, 1), completion="init", owns=tm(*SC))
        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        tid = txl.thread_id()
        lane = txl.lane_id()
        warp = _warp_uniform_i32(tid >> 5)
        state_head = bx % state_heads
        chunk_in_seq = bx // state_heads
        k_head = state_head * k_heads // state_heads
        v_head = state_head * v_heads // state_heads
        sequence_bounds = txl.alloc_local((2,), "int32")
        _load_sequence_bounds(cu_seqlens, seq_idx, sequence_bounds, cu_dtype)
        seq_start = sequence_bounds[0]
        seq_end = sequence_bounds[1]
        seq_len = seq_end - seq_start
        num_chunks = (seq_len + cp_chunk_len - 1) // cp_chunk_len
        valid_chunk = txl.cast(chunk_in_seq < num_chunks, "int32")
        token_start = seq_start + chunk_in_seq * cp_chunk_len
        valid_len = txl.min(cp_chunk_len, seq_end - token_start)
        num_blocks = (valid_len + T_BLOCK - 1) // T_BLOCK
        t_block_start = _device_chunk_bound(seq_idx, seq_start, T_BLOCK) + chunk_in_seq * (
            cp_chunk_len // T_BLOCK
        )
        item = seq_idx * grid_x + bx

        with txl.if_(valid_chunk == 0):
            with txl.then_():
                invalid_chunk_regs.emit()
                with txl.if_(warp == 4), txl.then_():
                    txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                        txl.address_of(tmem_holding[0]), txl.uint32(TMEM_COLUMNS)
                    )
                tmem_base_invalid = txl.local_scalar("int32", init=0)
                with txl.if_((warp <= 8) | (warp == 11)), txl.then_():
                    txl.ptx.bar.sync(txl.uint32(MN_OPT_TMEM_ALLOC_BARRIER), txl.uint32(320))
                    txl.ptx.ld.volatile.shared.s32(
                        tmem_base_invalid, txl.address_of(tmem_holding[0])
                    )
                with txl.if_(warp == 4), txl.then_():
                    txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
                    txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                        txl.cast(tmem_base_invalid, "uint32"), txl.uint32(TMEM_COLUMNS)
                    )
            with txl.else_():
                with cg0:
                    txl.ptx.barrier.sync(txl.uint32(MN_OPT_TMEM_ALLOC_BARRIER), txl.uint32(320))
                    tmem_base = txl.alloc_local((1,), "int32")
                    txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
                    thread = txl.tid_in_role()
                    quadrant = (txl.warp_id_in_role() * 32, txl.warp_id_in_role() * 32 + 32)

                    def tq(column, width, kind=W, when=True):
                        return tm(column, width, kind, when, lanes=quadrant)

                    st_alpha = txl.PipelineState(4, phase=0)
                    st_x_acc = txl.PipelineState(1, phase=0)
                    st_x_ready = txl.PipelineState(2, phase=1)
                    st_m_input = txl.PipelineState(1, phase=1)
                    st_z_acc = txl.PipelineState(1, phase=0)
                    st_z_ready = txl.PipelineState(1, phase=1)
                    st_m_acc = txl.PipelineState(1, phase=0)
                    st_m_init = txl.PipelineState(1, phase=1)
                    st_done = txl.PipelineState(1, phase=1)
                    with mk.task("initialize_m", item):
                        mk.take(launcher, item, owns=tq(*M_))
                        _mn_opt_initialize_matrix(tmem_base[0], MN_OPT_TMEM_M_COL, thread, True)
                        mk.take(links["m_init_empty"], 0, at=(st_m_init.stage, st_m_init.phase), owns=())
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["m_init_full"], 0, at=(st_m_init.stage,), owns=tq(*M_))
                    st_m_init.advance()

                    with txl.serial(num_blocks) as block:
                        with mk.task("transfer_block", (item, block)):
                            later = block > 0
                            mk.take(launcher, item, owns=tq(*M_, when=later) + tq(*MI, when=later))
                            mk.take(links["alpha_full"], st_alpha.stage, at=(st_alpha.stage, st_alpha.phase),
                                    owns=alpha_stage(st_alpha.stage, R))
                            mk.take(links["x_acc_full"], 0, at=(st_x_acc.stage, st_x_acc.phase), owns=tq(*XY, R))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            mk.take(links["x_ready_empty"], st_x_ready.stage,
                                    at=(st_x_ready.stage, st_x_ready.phase), owns=stage(s_x, st_x_ready.stage))
                            _mn_opt_materialize_x(tmem_base[0], s_x, st_x_ready.stage, thread, io_dtype)
                            mk.give(links["x_acc_empty"], 0, at=(st_x_acc.stage,), owns=())
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(links["x_ready_full"], st_x_ready.stage, at=(st_x_ready.stage,),
                                    owns=stage(s_x, st_x_ready.stage) + tq(*XY, R))
                            st_x_acc.advance()
                            st_x_ready.advance()

                            with txl.if_(block > 0), txl.then_():
                                mk.take(links["m_input_empty"], 0, at=(st_m_input.stage, st_m_input.phase),
                                        owns=())
                                _mn_opt_matrix_to_io_input(
                                    tmem_base[0],
                                    MN_OPT_TMEM_M_COL,
                                    MN_OPT_TMEM_M_INPUT_COL,
                                    thread,
                                    io_dtype,
                                )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(links["m_input_full"], 0, at=(st_m_input.stage,), owns=tq(*M_) + tq(*MI))
                                mk.take(links["z_acc_full"], 0, at=(st_z_acc.stage, st_z_acc.phase),
                                        owns=tq(*SC, R) + tq(*MI))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                _mn_opt_scratch_to_io_input(
                                    tmem_base[0], MN_OPT_TMEM_M_INPUT_COL, thread, io_dtype
                                )
                                txl.ptx.tcgen05.wait__ld.sync.aligned()
                                txl.ptx.tcgen05.fence__before_thread_sync()
                                mk.give(links["z_acc_empty"], 0, at=(st_z_acc.stage,), owns=tq(*SC, R))
                                mk.take(links["z_ready_empty"], 0, at=(st_z_ready.stage, st_z_ready.phase),
                                        owns=())
                                mk.give(links["z_ready_full"], 0, at=(st_z_ready.stage,), owns=tq(*MI))
                                st_m_input.advance()
                                st_z_acc.advance()
                                st_z_ready.advance()

                            block_coeff = txl.alloc_local((1,), "float32")
                            txl.ptx.ld.shared.f32(
                                block_coeff[0], s_alpha.ptr_to([st_alpha.stage, 1, T_BLOCK - 1])
                            )
                            mk.take(links["m_acc_full"], 0, at=(st_m_acc.stage, st_m_acc.phase),
                                    owns=tq(*M_) + tq(*MI, when=later))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            _mn_opt_scale_matrix(
                                tmem_base[0], MN_OPT_TMEM_M_COL, thread, block_coeff[0]
                            )
                            mk.give(links["m_acc_empty"], 0, at=(st_m_acc.stage,), owns=())
                            mk.give(links["alpha_empty"], st_alpha.stage, at=(st_alpha.stage,),
                                    owns=alpha_stage(st_alpha.stage, R))
                            mk.give(launcher, item, owns=tq(*M_) + tq(*MI, when=later))
                        st_m_acc.advance()
                        st_alpha.advance()

                    cp_slot = _device_chunk_bound(seq_idx, seq_start, cp_chunk_len) + chunk_in_seq
                    output_base = (
                        txl.cast(cp_slot * state_heads + state_head, "int64") * D_HEAD * D_HEAD
                    )
                    with mk.task("store_transfer", item):
                        mk.take(launcher, item, owns=tq(*M_) + tq(*MI, when=num_blocks > 1) + (
                            W(transfers[cp_slot, state_head, thread, :]),))
                        _mn_opt_store_matrix_global(
                            tmem_base[0], MN_OPT_TMEM_M_COL, transfer, output_base, thread
                        )
                        # Repair: the last Tensor Memory loads complete and are fenced before the deallocation's
                        # synchronization (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 3).
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.take(links["done_empty"], 0, at=(st_done.stage, st_done.phase), owns=())
                        mk.give(links["done_full"], 0, at=(st_done.stage,), owns=())
                    st_done.advance()

                with cg1:
                    with txl.if_(txl.warp_id_in_role() == 0), txl.then_():
                        txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                            txl.address_of(tmem_holding[0]), txl.uint32(TMEM_COLUMNS)
                        )
                    txl.ptx.barrier.sync(txl.uint32(MN_OPT_TMEM_ALLOC_BARRIER), txl.uint32(320))
                    tmem_base = txl.alloc_local((1,), "int32")
                    txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
                    thread = txl.tid_in_role()
                    quadrant = (txl.warp_id_in_role() * 32, txl.warp_id_in_role() * 32 + 32)

                    def tq(column, width, kind=W, when=True):
                        return tm(column, width, kind, when, lanes=quadrant)

                    st_v = txl.PipelineState(3, phase=0)
                    st_alpha = txl.PipelineState(4, phase=0)
                    st_n_input = txl.PipelineState(1, phase=1)
                    st_y_acc = txl.PipelineState(1, phase=0)
                    st_y_ready = txl.PipelineState(1, phase=1)
                    st_n_acc = txl.PipelineState(1, phase=0)
                    st_n_init = txl.PipelineState(1, phase=1)
                    st_done = txl.PipelineState(1, phase=0)
                    with mk.task("initialize_n", item):
                        mk.take(launcher, item, owns=tq(*N_) + tq(*NI))
                        _mn_opt_initialize_matrix(tmem_base[0], MN_OPT_TMEM_N_COL, thread, False)
                        mk.take(links["n_init_empty"], 0, at=(st_n_init.stage, st_n_init.phase), owns=())
                        mk.give(links["n_init_full"], 0, at=(st_n_init.stage,), owns=())
                        mk.give(launcher, item, owns=tq(*N_) + tq(*NI))
                    st_n_init.advance()

                    with txl.serial(num_blocks) as block:
                        with mk.task("state_block", (item, block)):
                            mk.take(launcher, item, owns=tq(*N_) + tq(*NI))
                            mk.take(links["v_full"], st_v.stage, at=(st_v.stage, st_v.phase),
                                    owns=stage(s_v, st_v.stage, R))
                            mk.take(links["alpha_full"], st_alpha.stage, at=(st_alpha.stage, st_alpha.phase),
                                    owns=alpha_stage(st_alpha.stage, R))
                            _mn_opt_matrix_to_io_input(
                                tmem_base[0],
                                MN_OPT_TMEM_N_COL,
                                MN_OPT_TMEM_N_INPUT_COL,
                                thread,
                                io_dtype,
                            )
                            mk.take(links["n_input_empty"], 0, at=(st_n_input.stage, st_n_input.phase), owns=())
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(links["n_input_full"], 0, at=(st_n_input.stage,), owns=tq(*NI))
                            mk.take(links["y_acc_full"], 0, at=(st_y_acc.stage, st_y_acc.phase),
                                    owns=tq(*XY, R) + tq(*NI))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            block_coeff = txl.alloc_local((1,), "float32")
                            txl.ptx.ld.shared.f32(
                                block_coeff[0], s_alpha.ptr_to([st_alpha.stage, 1, T_BLOCK - 1])
                            )
                            _mn_opt_process_y(
                                tmem_base[0],
                                s_v,
                                s_alpha,
                                st_v.stage,
                                st_alpha.stage,
                                block_coeff[0],
                                thread,
                                io_dtype,
                            )
                            mk.give(links["y_acc_empty"], 0, at=(st_y_acc.stage,), owns=())
                            _mn_opt_scale_matrix(
                                tmem_base[0], MN_OPT_TMEM_N_COL, thread, block_coeff[0]
                            )
                            mk.take(links["y_ready_empty"], 0, at=(st_y_ready.stage, st_y_ready.phase), owns=())
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
                            txl.ptx.tcgen05.fence__before_thread_sync()
                            mk.give(links["y_ready_full"], 0, at=(st_y_ready.stage,),
                                    owns=tq(*N_) + tq(*NI) + tq(*XY, R))
                            mk.take(links["n_acc_full"], 0, at=(st_n_acc.stage, st_n_acc.phase),
                                    owns=tq(*N_) + tq(*NI))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            mk.give(links["n_acc_empty"], 0, at=(st_n_acc.stage,), owns=())
                            # Repair: the next TMA load of this V stage writes it through the async proxy
                            # (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 4).
                            txl.ptx.fence.proxy.async_.shared__cta()
                            with txl.if_(lane == 0), txl.then_():
                                mk.give(links["v_empty"], st_v.stage, at=(st_v.stage,),
                                        owns=stage(s_v, st_v.stage, R))
                            mk.give(links["alpha_empty"], st_alpha.stage, at=(st_alpha.stage,),
                                    owns=alpha_stage(st_alpha.stage, R))
                            mk.give(launcher, item, owns=tq(*N_) + tq(*NI))
                        st_v.advance()
                        st_alpha.advance()
                        st_n_input.advance()
                        st_y_acc.advance()
                        st_y_ready.advance()
                        st_n_acc.advance()

                    cp_slot = _device_chunk_bound(seq_idx, seq_start, cp_chunk_len) + chunk_in_seq
                    output_base = (
                        txl.cast(cp_slot * state_heads + state_head, "int64") * D_HEAD * D_HEAD
                    )
                    with mk.task("store_local_state", item):
                        mk.take(launcher, item, owns=tq(*N_) + tq(*NI) + (
                            W(locals_[cp_slot, state_head, thread, :]),))
                        _mn_opt_store_matrix_global(
                            tmem_base[0], MN_OPT_TMEM_N_COL, local_state, output_base, thread
                        )
                        # Repair: the last Tensor Memory loads complete and are fenced before the deallocation's
                        # synchronization (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 3).
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.take(links["done_full"], 0, at=(st_done.stage, st_done.phase), owns=())
                        mk.give(links["done_empty"], 0, at=(st_done.stage,), owns=())
                    txl.cuda.warpgroup_sync(MN_OPT_TMEM_DEALLOC_BARRIER)
                    with txl.if_(txl.warp_id_in_role() == 0), txl.then_():
                        txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
                        txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                            txl.cast(tmem_base[0], "uint32"), txl.uint32(TMEM_COLUMNS)
                        )

                with mma_m:
                    txl.ptx.prefetch.tensormap(txl.address_of(k_map))
                    txl.ptx.prefetch.tensormap(txl.address_of(v_map))
                    txl.ptx.prefetch.tensormap(txl.address_of(t_map))
                    txl.ptx.barrier.sync(txl.uint32(MN_OPT_TMEM_ALLOC_BARRIER), txl.uint32(320))
                    tmem_base = txl.alloc_local((1,), "int32")
                    txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
                    st_m_init = txl.PipelineState(1, phase=0)
                    st_k = txl.PipelineState(3, phase=0)
                    st_m_input = txl.PipelineState(1, phase=0)
                    st_z_acc = txl.PipelineState(1, phase=1)
                    st_z_ready = txl.PipelineState(1, phase=0)
                    st_x_ready = txl.PipelineState(2, phase=0)
                    st_m_acc = txl.PipelineState(1, phase=1)
                    with mk.task("accept_m", item):
                        mk.take(links["m_init_full"], 0, at=(st_m_init.stage, st_m_init.phase), owns=tm(*M_))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(links["m_init_empty"], 0, at=(st_m_init.stage,), owns=())
                        mk.give(launcher, item, owns=tm(*M_))
                    st_m_init.advance()

                    with txl.serial(num_blocks) as block:
                        with mk.task("update_m", (item, block)):
                            first = block == 0
                            mk.take(launcher, item, owns=tm(*M_, when=first))
                            mk.take(links["k_full"], st_k.stage, at=(st_k.stage, st_k.phase),
                                    owns=stage(s_k, st_k.stage, R))
                            k_desc = s_k[st_k.stage].mma_desc(major="k").value
                            k_desc_mn = _mn_opt_smem_desc_mn(
                                txl.cuda.cvta_generic_to_shared(s_k[st_k.stage].ptr_to(0, 0))
                            )
                            with txl.if_(block > 0), txl.then_():
                                mk.take(links["m_input_full"], 0, at=(st_m_input.stage, st_m_input.phase),
                                        owns=tm(*M_) + tm(*MI, R))
                                mk.take(links["z_acc_empty"], 0, at=(st_z_acc.stage, st_z_acc.phase),
                                        owns=tm(*SC))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                _mn_issue_ts_128x64_k128(
                                    tmem_base[0] + MN_OPT_TMEM_SCRATCH_COL,
                                    tmem_base[0] + MN_OPT_TMEM_M_INPUT_COL,
                                    k_desc,
                                    io_dtype,
                                )
                                mk.give(links["z_acc_full"], 0, at=(st_z_acc.stage,), completion="tcgen05",
                                        pred=txl.cuda.elect_sync(), owns=tm(*SC) + tm(*MI, R))
                                mk.take(links["z_ready_full"], 0, at=(st_z_ready.stage, st_z_ready.phase),
                                        owns=tm(*MI, R))
                                txl.ptx.tcgen05.fence__after_thread_sync()
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    mk.give(links["z_ready_empty"], 0, at=(st_z_ready.stage,), owns=())
                                mk.give(links["m_input_empty"], 0, at=(st_m_input.stage,), completion="tcgen05",
                                        pred=txl.cuda.elect_sync(), owns=())
                                st_m_input.advance()
                                st_z_acc.advance()
                                st_z_ready.advance()

                            mk.take(links["x_ready_full"], st_x_ready.stage, at=(st_x_ready.stage, st_x_ready.phase),
                                    owns=stage(s_x, st_x_ready.stage, R))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            mk.take(links["m_acc_empty"], 0, at=(st_m_acc.stage, st_m_acc.phase), owns=())
                            x_desc = _mn_opt_smem_desc_mn(
                                txl.cuda.cvta_generic_to_shared(s_x[st_x_ready.stage].ptr_to(0, 0))
                            )
                            with txl.if_(block == 0):
                                with txl.then_():
                                    _mn_issue_ss_128x128_k64(
                                        tmem_base[0] + MN_OPT_TMEM_M_COL,
                                        k_desc_mn,
                                        x_desc,
                                        io_dtype,
                                    )
                                    mk.give(links["m_acc_full"], 0, at=(st_m_acc.stage,), completion="tcgen05",
                                            pred=txl.cuda.elect_sync(), owns=tm(*M_))
                                with txl.else_():
                                    _mn_issue_ts_128x128_k64(
                                        tmem_base[0] + MN_OPT_TMEM_M_COL,
                                        tmem_base[0] + MN_OPT_TMEM_M_INPUT_COL,
                                        x_desc,
                                        io_dtype,
                                    )
                                    mk.give(links["m_acc_full"], 0, at=(st_m_acc.stage,), completion="tcgen05",
                                            pred=txl.cuda.elect_sync(), owns=tm(*M_) + tm(*MI, R))
                            mk.give(links["x_ready_empty"], st_x_ready.stage, at=(st_x_ready.stage,),
                                    completion="tcgen05", pred=txl.cuda.elect_sync(),
                                    owns=stage(s_x, st_x_ready.stage, R))
                            mk.give(links["k_empty"], st_k.stage, at=(st_k.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=stage(s_k, st_k.stage, R))
                        st_k.advance()
                        st_x_ready.advance()
                        st_m_acc.advance()

                with mma_n:
                    txl.ptx.barrier.sync(txl.uint32(MN_OPT_TMEM_ALLOC_BARRIER), txl.uint32(320))
                    tmem_base = txl.alloc_local((1,), "int32")
                    txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
                    st_n_init = txl.PipelineState(1, phase=0)
                    st_k = txl.PipelineState(3, phase=0)
                    st_t = txl.PipelineState(3, phase=0)
                    st_x_acc = txl.PipelineState(1, phase=1)
                    st_x_ready = txl.PipelineState(2, phase=0)
                    st_n_input = txl.PipelineState(1, phase=0)
                    st_y_acc = txl.PipelineState(1, phase=1)
                    st_y_ready = txl.PipelineState(1, phase=0)
                    st_n_acc = txl.PipelineState(1, phase=1)
                    with mk.task("accept_n", item):
                        mk.take(links["n_init_full"], 0, at=(st_n_init.stage, st_n_init.phase), owns=())
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(links["n_init_empty"], 0, at=(st_n_init.stage,), owns=())
                    st_n_init.advance()

                    with txl.serial(num_blocks) as block:
                        with mk.task("update_n", (item, block)):
                            mk.take(launcher, item, owns=tm(*XY))
                            mk.take(links["k_full"], st_k.stage, at=(st_k.stage, st_k.phase),
                                    owns=stage(s_k, st_k.stage, R))
                            mk.take(links["t_full"], st_t.stage, at=(st_t.stage, st_t.phase),
                                    owns=stage(s_t, st_t.stage, R))
                            mk.take(links["x_acc_empty"], 0, at=(st_x_acc.stage, st_x_acc.phase), owns=())
                            k_desc = s_k[st_k.stage].mma_desc(major="k").value
                            k_desc_mn = _mn_opt_smem_desc_mn(
                                txl.cuda.cvta_generic_to_shared(s_k[st_k.stage].ptr_to(0, 0))
                            )
                            t_desc = s_t[st_t.stage].mma_desc(major="k").value
                            _mn_issue_ss_128x64_k64(
                                tmem_base[0] + MN_OPT_TMEM_XY_COL,
                                k_desc_mn,
                                t_desc,
                                io_dtype,
                            )
                            mk.give(links["x_acc_full"], 0, at=(st_x_acc.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=tm(*XY))
                            mk.give(links["t_empty"], st_t.stage, at=(st_t.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=stage(s_t, st_t.stage, R))
                            mk.take(links["x_ready_full"], st_x_ready.stage, at=(st_x_ready.stage, st_x_ready.phase),
                                    owns=stage(s_x, st_x_ready.stage, R) + tm(*XY))
                            mk.take(links["n_input_full"], 0, at=(st_n_input.stage, st_n_input.phase),
                                    owns=tm(*NI, R))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            mk.take(links["y_acc_empty"], 0, at=(st_y_acc.stage, st_y_acc.phase), owns=())
                            _mn_issue_ts_128x64_k128(
                                tmem_base[0] + MN_OPT_TMEM_XY_COL,
                                tmem_base[0] + MN_OPT_TMEM_N_INPUT_COL,
                                k_desc,
                                io_dtype,
                            )
                            mk.give(links["y_acc_full"], 0, at=(st_y_acc.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=tm(*XY) + tm(*NI, R))
                            mk.give(links["n_input_empty"], 0, at=(st_n_input.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=())
                            mk.give(links["k_empty"], st_k.stage, at=(st_k.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=stage(s_k, st_k.stage, R))
                            mk.take(links["y_ready_full"], 0, at=(st_y_ready.stage, st_y_ready.phase),
                                    owns=tm(*N_) + tm(*NI, R) + tm(*XY))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                mk.give(links["y_ready_empty"], 0, at=(st_y_ready.stage,), owns=())
                            mk.take(links["n_acc_empty"], 0, at=(st_n_acc.stage, st_n_acc.phase), owns=())
                            x_desc = _mn_opt_smem_desc_mn(
                                txl.cuda.cvta_generic_to_shared(s_x[st_x_ready.stage].ptr_to(0, 0))
                            )
                            _mn_issue_ts_128x128_k64(
                                tmem_base[0] + MN_OPT_TMEM_N_COL,
                                tmem_base[0] + MN_OPT_TMEM_N_INPUT_COL,
                                x_desc,
                                io_dtype,
                            )
                            mk.give(links["n_acc_full"], 0, at=(st_n_acc.stage,), completion="tcgen05",
                                    pred=txl.cuda.elect_sync(), owns=tm(*N_) + tm(*NI, R))
                            mk.give(links["x_ready_empty"], st_x_ready.stage, at=(st_x_ready.stage,),
                                    completion="tcgen05", pred=txl.cuda.elect_sync(),
                                    owns=stage(s_x, st_x_ready.stage, R))
                            mk.give(launcher, item, owns=tm(*XY))
                        st_k.advance()
                        st_t.advance()
                        st_x_acc.advance()
                        st_x_ready.advance()
                        st_n_input.advance()
                        st_y_acc.advance()
                        st_y_ready.advance()
                        st_n_acc.advance()

                with tma:
                    st_k = txl.PipelineState(3, phase=1)
                    st_v = txl.PipelineState(3, phase=1)
                    st_t = txl.PipelineState(3, phase=1)
                    with txl.serial(num_blocks) as block:
                        token = token_start + block * T_BLOCK
                        k_box = R(tensor_map(txl.address_of(k_map), (0, D_HEAD), (token, token + T_BLOCK),
                                             (k_head, k_head + 1)))
                        v_box = R(tensor_map(txl.address_of(v_map), (0, D_HEAD), (token, token + T_BLOCK),
                                             (v_head, v_head + 1)))
                        t_box = R(tensor_map(txl.address_of(t_map), (0, T_BLOCK), (0, T_BLOCK),
                                             (state_head, state_head + 1),
                                             (t_block_start + block, t_block_start + block + 1)))
                        with mk.task("load_block", (item, block)):
                            mk.take(links["k_empty"], st_k.stage, at=(st_k.stage, st_k.phase),
                                    owns=stage(s_k, st_k.stage))
                            mk.take(links["v_empty"], st_v.stage, at=(st_v.stage, st_v.phase),
                                    owns=stage(s_v, st_v.stage))
                            mk.take(links["t_empty"], st_t.stage, at=(st_t.stage, st_t.phase),
                                    owns=stage(s_t, st_t.stage))
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                mk.take(launcher, item, owns=(k_box, v_box, t_box))
                                mk.give(links["k_full"], st_k.stage, at=(st_k.stage,), owns=(), completion="target",
                                        tx=16384)
                                mk.give(links["v_full"], st_v.stage, at=(st_v.stage,), owns=(), completion="target",
                                        tx=16384)
                                mk.give(links["t_full"], st_t.stage, at=(st_t.stage,), owns=(), completion="target",
                                        tx=8192)
                                for d_coord in range(0, D_HEAD, 64):
                                    txl.ptx[_MN_OPT_TMA_G2S_3D](
                                        s_k[st_k.stage].ptr_to(d_coord, 0),
                                        txl.address_of(k_map),
                                        txl.int32(d_coord),
                                        txl.cast(token_start + block * T_BLOCK, "int32"),
                                        k_head,
                                        p_k.full.ptr_to([st_k.stage]),
                                        txl.uint64(0),
                                    )
                                    txl.ptx[_MN_OPT_TMA_G2S_3D](
                                        s_v[st_v.stage].ptr_to(d_coord, 0),
                                        txl.address_of(v_map),
                                        txl.int32(d_coord),
                                        txl.cast(token_start + block * T_BLOCK, "int32"),
                                        v_head,
                                        p_v.full.ptr_to([st_v.stage]),
                                        txl.uint64(0),
                                    )
                                txl.ptx[_MN_OPT_TMA_G2S_4D](
                                    s_t[st_t.stage].ptr_to(0, 0),
                                    txl.address_of(t_map),
                                    txl.int32(0),
                                    txl.int32(0),
                                    state_head,
                                    t_block_start + block,
                                    p_t.full.ptr_to([st_t.stage]),
                                    txl.uint64(0),
                                )
                                mk.give(links["k_full"], st_k.stage, at=(st_k.stage,), completion="target",
                                        owns=stage(s_k, st_k.stage) + (k_box,))
                                mk.give(links["v_full"], st_v.stage, at=(st_v.stage,), completion="target",
                                        owns=stage(s_v, st_v.stage) + (v_box,))
                                mk.give(links["t_full"], st_t.stage, at=(st_t.stage,), completion="target",
                                        owns=stage(s_t, st_t.stage) + (t_box,))
                        st_k.advance()
                        st_v.advance()
                        st_t.advance()

                with alpha_role:
                    st_alpha = txl.PipelineState(4, phase=1)
                    with txl.serial(num_blocks) as block:
                        with mk.task("scan_alpha", (item, block)):
                            mk.take(links["alpha_empty"], st_alpha.stage, at=(st_alpha.stage, st_alpha.phase),
                                    owns=alpha_stage(st_alpha.stage))
                            first_token = token_start + block * T_BLOCK
                            mk.take(launcher, item, owns=R(alpha_rows[
                                first_token : txl.min(first_token + T_BLOCK, token_start + valid_len), state_head]))
                            token0 = block * T_BLOCK + lane
                            token1 = token0 + 32
                            alpha_values = txl.alloc_local((2,), "float32")
                            txl.ptx.mov.b32(alpha_values[0], txl.float32(1.0))
                            txl.ptx.mov.b32(alpha_values[1], txl.float32(1.0))
                            with txl.if_(token0 < valid_len), txl.then_():
                                txl.ptx.ld.global_.f32(
                                    alpha_values[0],
                                    alpha.ptr_to(
                                        [
                                            txl.cast(token_start + token0, "int64") * state_heads
                                            + state_head
                                        ]
                                    ),
                                )
                            with txl.if_(token1 < valid_len), txl.then_():
                                txl.ptx.ld.global_.f32(
                                    alpha_values[1],
                                    alpha.ptr_to(
                                        [
                                            txl.cast(token_start + token1, "int64") * state_heads
                                            + state_head
                                        ]
                                    ),
                                )
                            logs = txl.alloc_local((2,), "float32")
                            txl.ptx.mov.b32(
                                logs[0], _lg2_approx_ftz(alpha_values[0] + txl.float32(1.0e-10))
                            )
                            txl.ptx.mov.b32(
                                logs[1], _lg2_approx_ftz(alpha_values[1] + txl.float32(1.0e-10))
                            )
                            with txl.unroll(5) as scan_step:
                                scan_offset = 1 << scan_step
                                prior = txl.alloc_local((2,), "float32")
                                txl.ptx.mov.b32(prior[0], _shfl_up_f32(logs[0], scan_offset))
                                txl.ptx.mov.b32(prior[1], _shfl_up_f32(logs[1], scan_offset))
                                with txl.if_(lane >= scan_offset), txl.then_():
                                    txl.ptx.mov.b32(logs[0], logs[0] + prior[0])
                                    txl.ptx.mov.b32(logs[1], logs[1] + prior[1])
                            txl.ptx.mov.b32(logs[1], logs[1] + _shfl_idx_f32(logs[0], txl.int32(31)))
                            end_log = txl.local_scalar("float32")
                            txl.assign(end_log, _shfl_idx_f32(logs[1], txl.int32(31)))
                            cumprod0 = _ex2_approx_ftz(logs[0])
                            cumprod1 = _ex2_approx_ftz(logs[1])
                            neg = txl.alloc_local((2,), "float32")
                            txl.ptx.neg.f32(neg[0], _ex2_approx_ftz(end_log - logs[0]))
                            txl.ptx.neg.f32(neg[1], _ex2_approx_ftz(end_log - logs[1]))
                            with txl.if_(token0 >= valid_len), txl.then_():
                                txl.ptx.mov.b32(neg[0], txl.float32(0.0))
                            with txl.if_(token1 >= valid_len), txl.then_():
                                txl.ptx.mov.b32(neg[1], txl.float32(0.0))
                            txl.ptx.st.shared.f32(s_alpha.ptr_to([st_alpha.stage, 0, lane]), logs[0])
                            txl.ptx.st.shared.f32(
                                s_alpha.ptr_to([st_alpha.stage, 0, lane + 32]), logs[1]
                            )
                            txl.ptx.st.shared.f32(s_alpha.ptr_to([st_alpha.stage, 1, lane]), cumprod0)
                            txl.ptx.st.shared.f32(
                                s_alpha.ptr_to([st_alpha.stage, 1, lane + 32]), cumprod1
                            )
                            txl.ptx.st.shared.f32(s_alpha.ptr_to([st_alpha.stage, 2, lane]), neg[0])
                            txl.ptx.st.shared.f32(
                                s_alpha.ptr_to([st_alpha.stage, 2, lane + 32]), neg[1]
                            )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            mk.give(links["alpha_full"], st_alpha.stage, at=(st_alpha.stage,),
                                    owns=alpha_stage(st_alpha.stage))
                        st_alpha.advance()

    return mn_precompute


def _prefill_issue_ss_64x64_k128(tmem_d, a_desc_base, b_desc_base, IO_DTYPE):
    descriptor = txl.local_scalar("uint32")
    txl.assign(descriptor, _prefill_opt_mma_descriptor(0x04100010, IO_DTYPE))
    for kphase in range(8):
        phase_off = txl.local_scalar(
            "uint64", init=txl.uint64((kphase % 4) * 2 + (kphase // 4) * 512)
        )
        txl.ptx[_PREFILL_OPT_MMA_CHAIN](
            txl.cast(tmem_d, "uint32"),
            a_desc_base + phase_off,
            b_desc_base + phase_off,
            descriptor,
            *_PREFILL_OPT_ZERO_MASKS,
            txl.ptx.pred(txl.if_then_else(kphase == 0, 0, 1)),
            pred=txl.cuda.elect_sync(),
        )


def _prefill_issue_ts_128x64_k128(tmem_d, tmem_a, b_desc_base, IO_DTYPE):
    descriptor = txl.local_scalar("uint32")
    txl.assign(descriptor, _prefill_opt_mma_descriptor(0x08100010, IO_DTYPE))
    for kphase in range(8):
        phase_off = txl.local_scalar(
            "uint64", init=txl.uint64((kphase % 4) * 2 + (kphase // 4) * 512)
        )
        txl.ptx[_PREFILL_OPT_MMA_CHAIN](
            txl.cast(tmem_d, "uint32"),
            txl.cast(tmem_a + kphase * 8, "uint32"),
            b_desc_base + phase_off,
            descriptor,
            *_PREFILL_OPT_ZERO_MASKS,
            txl.ptx.pred(txl.if_then_else(kphase == 0, 0, 1)),
            pred=txl.cuda.elect_sync(),
        )


def _prefill_issue_ts_128x128_k64(tmem_d, tmem_a, b_desc_base, IO_DTYPE):
    descriptor = txl.local_scalar("uint32")
    txl.assign(descriptor, _prefill_opt_mma_descriptor(0x08210010, IO_DTYPE))
    for kphase in range(4):
        txl.ptx[_PREFILL_OPT_MMA_CHAIN](
            txl.cast(tmem_d, "uint32"),
            txl.cast(tmem_a + kphase * 8, "uint32"),
            b_desc_base + txl.uint64(kphase * 128),
            descriptor,
            *_PREFILL_OPT_ZERO_MASKS,
            True,
            pred=txl.cuda.elect_sync(),
        )


def _make_prefill(spec, *, backend_config=None):
    io_dtype = spec["IO_DTYPE"]
    cu_dtype = spec["CU_DTYPE"]
    num_sequences = spec["NUM_SEQUENCES"]
    q_heads = spec["Q_HEADS"]
    k_heads = spec["K_HEADS"]
    v_heads = spec["V_HEADS"]
    state_heads = spec["STATE_HEADS"]
    max_cp_chunks = spec["MAX_CP_CHUNKS"]
    cp_chunk_len = spec["CP_CHUNK_LEN"]
    needs_initial_state = spec["NEEDS_INITIAL_STATE"]
    is_gqa = spec["IS_GQA"]
    head_base = spec["HEAD_BASE"]
    head_ratio = spec["HEAD_RATIO"]
    grid_x = state_heads * max_cp_chunks
    total_tokens = spec["TOTAL_TOKENS"]
    total_cp_chunks = spec["TOTAL_CP_CHUNKS"]

    def copy_descriptor(src_map, dst):
        payload = txl.alloc_local((4,), "uint64")
        src_u64: txl.uint64 = txl.reinterpret(txl.address_of(src_map), ty="uint64")
        dst_u64: txl.uint64 = txl.reinterpret(dst, ty="uint64")
        for word_half in range(2):
            off: txl.uint64 = txl.uint64(word_half * 32)
            txl.ptx.ld.global_.v4.b64(
                payload[0],
                payload[1],
                payload[2],
                payload[3],
                txl.reinterpret(src_u64 + off, ty="handle"),
            )
            txl.ptx.st.global_.v4.b64(
                txl.reinterpret(dst_u64 + off, ty="handle"),
                payload[0],
                payload[1],
                payload[2],
                payload[3],
            )

    def replace_descriptor(desc, address, dim1, dim2, dim3, stride0, stride1, stride2):
        txl.ptx.tensormap_replace.tile.global_address.global_.b1024.b64(
            desc, txl.reinterpret(address, ty="uint64")
        )
        txl.ptx.tensormap_replace.tile.global_dim.global_.b1024.b32(desc, 0, txl.uint32(128))
        txl.ptx.tensormap_replace.tile.global_dim.global_.b1024.b32(
            desc, 1, txl.cast(dim1, "uint32")
        )
        txl.ptx.tensormap_replace.tile.global_stride.global_.b1024.b64(
            desc, 0, txl.cast(stride0, "uint64")
        )
        txl.ptx.tensormap_replace.tile.global_dim.global_.b1024.b32(
            desc, 2, txl.cast(dim2, "uint32")
        )
        txl.ptx.tensormap_replace.tile.global_stride.global_.b1024.b64(
            desc, 1, txl.cast(stride1, "uint64")
        )
        txl.ptx.tensormap_replace.tile.global_dim.global_.b1024.b32(
            desc, 3, txl.cast(dim3, "uint32")
        )
        txl.ptx.tensormap_replace.tile.global_stride.global_.b1024.b64(
            desc, 2, txl.cast(stride2, "uint64")
        )
        txl.ptx.tensormap_replace.tile.global_dim.global_.b1024.b32(desc, 4, txl.uint32(1))
        txl.ptx.tensormap_replace.tile.global_stride.global_.b1024.b64(desc, 3, txl.uint64(0))

    @txl.kernel()
    def prefill(
        q: txl.Tensor((txl.int64(),), io_dtype),
        k: txl.Tensor((txl.int64(),), io_dtype),
        v: txl.Tensor((txl.int64(),), io_dtype),
        alpha: txl.Tensor((txl.int64(),), "float32"),
        t: txl.Tensor((txl.int64(),), io_dtype),
        fixed_state: txl.Tensor((txl.int64(),), "float32"),
        initial_state_workspace: txl.Tensor((txl.int64(),), "float32"),
        o: txl.Tensor((txl.int64(),), io_dtype),
        cu_seqlens: txl.Tensor((txl.int64(),), cu_dtype),
        scale: "float32",
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        t_map: txl.Ptr(txl.TensorMap),
        o_map: txl.Ptr(txl.TensorMap),
        descriptor_workspace: txl.Tensor((txl.int64(),), "int8"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(grid=(grid_x, num_sequences), block=12 * 32),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        bx, seq_idx = txl.cta_id()
        roles = txl.specialize()
        cg0 = roles.role("cg0", warps=range(4), regs=224)
        cg1 = roles.role("cg1", warps=range(4, 8), regs=256)
        mma0 = roles.role("mma0", warps=[8], regs=24)
        tma = roles.role("tma", warps=[9], regs=24)
        mma1 = roles.role("mma1", warps=[10], regs=24)
        aux = roles.role("aux", warps=[11], regs=24)
        smem = txl.smem_pool()
        p_k = txl.Pipeline(smem, 3, full="tma", empty="tcgen05", init_empty=2)
        p_q = txl.Pipeline(smem, 2, full="tma", empty="tcgen05", init_empty=2)
        p_v = txl.Pipeline(smem, 3, full="tma", empty="mbar", init_empty=4)
        p_gate = txl.Pipeline(smem, 5, full="mbar", empty="mbar", init_full=32, init_empty=256)
        p_t = txl.Pipeline(smem, 2, full="tma", empty="mbar", init_empty=4)
        p_qstate = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=128)
        p_kv = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=128)
        p_cg0 = txl.Pipeline(smem, 2, full="tcgen05", empty="mbar", init_empty=128)
        p_cg1 = txl.Pipeline(smem, 1, full="tcgen05", empty="mbar", init_empty=128)
        p_ainv = txl.Pipeline(smem, 3, full="mbar", empty="tcgen05", init_full=128)
        p_qk = txl.Pipeline(smem, 2, full="mbar", empty="tcgen05", init_full=128)
        p_state_input = txl.Pipeline(smem, 1, full="mbar", empty="tcgen05", init_full=128)
        m_vks = txl.MBarrier(smem, 1)
        m_nv = txl.MBarrier(smem, 1)
        m_decay = txl.MBarrier(smem, 1)
        m_vks.init(128)
        m_nv.init(128)
        m_decay.init(128)
        p_o = txl.Pipeline(smem, 2, full="mbar", empty="mbar", init_full=128, init_empty=32)
        tmem_holding = smem.alloc((1,), "int32", align=4)
        s_q = smem.alloc((2, T_BLOCK, D_HEAD), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_k = smem.alloc((3, T_BLOCK, D_HEAD), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_v = smem.alloc((3, D_HEAD, T_BLOCK), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_t = smem.alloc((2, T_BLOCK, T_BLOCK), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_ainv = smem.alloc((3, T_BLOCK, T_BLOCK), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_qk = smem.alloc((2, T_BLOCK, T_BLOCK), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_o = smem.alloc((2, D_HEAD, T_BLOCK), io_dtype, swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM)
        s_cumsumlog = smem.alloc((5, T_BLOCK), "float32", align=16)
        s_cumprod = smem.alloc((5, T_BLOCK), "float32", align=16)

        launcher = mk.link()
        tmem_pipes = {"qstate", "kv", "cg0", "cg1", "state_input"}
        links = {}
        for name, pipe in (("k", p_k), ("q", p_q), ("v", p_v), ("gate", p_gate), ("t", p_t),
                           ("qstate", p_qstate), ("kv", p_kv), ("cg0", p_cg0), ("cg1", p_cg1),
                           ("ainv", p_ainv), ("qk", p_qk), ("state_input", p_state_input), ("o", p_o)):
            for side in ("full", "empty"):
                links[f"{name}_{side}"] = mk.link(mk.contracts.Mbarrier, getattr(pipe, side))
        links["vks"] = mk.link(mk.contracts.Mbarrier, m_vks)
        links["nv"] = mk.link(mk.contracts.Mbarrier, m_nv)
        links["decay"] = mk.link(mk.contracts.Mbarrier, m_decay)
        q_rows = txl.decl_tensor((total_tokens, q_heads, D_HEAD), io_dtype, data=q.data)
        k_rows = txl.decl_tensor((total_tokens, k_heads, D_HEAD), io_dtype, data=k.data)
        v_rows = txl.decl_tensor((total_tokens, v_heads, D_HEAD), io_dtype, data=v.data)
        o_rows = txl.decl_tensor((total_tokens, state_heads, D_HEAD), io_dtype, data=o.data)
        alpha_rows = txl.decl_tensor((total_tokens, state_heads), "float32", data=alpha.data)
        fixed = txl.decl_tensor((total_cp_chunks, state_heads, D_HEAD, D_HEAD), "float32", data=fixed_state.data)
        seeds = txl.decl_tensor((num_sequences, state_heads, D_HEAD, D_HEAD), "float32",
                                data=initial_state_workspace.data)

        def image(tensor_map):
            return txl.decl_tensor(
                (128,), "uint8", data=txl.reinterpret(txl.address_of(tensor_map), ty=txl.Ptr(txl.uint8))
            )

        # Tensor Memory columns (the original's constants): the state, Q*S, the state input, the two QK stages,
        # the CG1 accumulator, VKS/NV and the decayed V.
        STATE_ = (PREFILL_OPT_TMEM_STATE_COL, 128)
        QS = (PREFILL_OPT_TMEM_Q_STATE_COL, 64)
        SIN = (PREFILL_OPT_TMEM_STATE_INPUT_COL, 64)
        CG1A = (PREFILL_OPT_TMEM_CG1_ACC_COL, 64)
        SH = (PREFILL_OPT_TMEM_SHARED_INPUT_COL, 32)
        DC = (PREFILL_OPT_TMEM_SHARED_INPUT_COL + 32, 32)

        def tm(column, width, kind=W, lanes=(0, 128)):
            return (kind((tmem_holding, lanes[0], lanes[1], column, column + width)),)

        def cg0_acc(index, kind=W):
            """A QK accumulator stage: the 64-row MMA writes lanes 0-15 of each warp's quarter."""
            return tuple(kind((tmem_holding, 32 * w, 32 * w + 16, PREFILL_OPT_TMEM_CG0_ACC_COL + index * 64,
                               PREFILL_OPT_TMEM_CG0_ACC_COL + index * 64 + 64)) for w in range(4))

        def stage(tile, index, kind=W):
            return (kind(tile[index]),)

        def gate_stage(index, kind=W, cumprod=True):
            return (kind(s_cumsumlog[index, 0:T_BLOCK]),) + (
                (kind(s_cumprod[index, 0:T_BLOCK]),) if cumprod else ())

        for index in range(3):
            mk.give(links["k_empty"], index, at=(index, 1), completion="init", owns=stage(s_k, index))
            mk.give(links["v_empty"], index, at=(index, 1), completion="init", owns=stage(s_v, index))
            mk.give(links["ainv_empty"], index, at=(index, 1), completion="init", owns=stage(s_ainv, index))
        for index in range(2):
            mk.give(links["q_empty"], index, at=(index, 1), completion="init", owns=stage(s_q, index))
            mk.give(links["t_empty"], index, at=(index, 1), completion="init", owns=stage(s_t, index))
            mk.give(links["qk_empty"], index, at=(index, 1), completion="init", owns=stage(s_qk, index))
            mk.give(links["o_empty"], index, at=(index, 1), completion="init", owns=stage(s_o, index))
            mk.give(links["cg0_empty"], index, at=(index, 1), completion="init", owns=cg0_acc(index))
        for index in range(5):
            mk.give(links["gate_empty"], index, at=(index, 1), completion="init", owns=gate_stage(index))
        mk.give(links["qstate_empty"], 0, at=(0, 1), completion="init", owns=tm(*QS))
        mk.give(links["kv_empty"], 0, at=(0, 1), completion="init", owns=tm(*STATE_) + tm(*DC))
        mk.give(links["cg1_empty"], 0, at=(0, 1), completion="init", owns=tm(*CG1A))
        mk.give(links["state_input_empty"], 0, at=(0, 1), completion="init", owns=tm(*SIN))
        with txl.if_(txl.thread_id() == 0), txl.then_():
            txl.ptx.fence.mbarrier_init.release.cluster()
        txl.cuda.cta_sync()

        thread = txl.thread_id()
        lane = txl.lane_id()
        state_head = bx % state_heads
        chunk_in_seq = bx // state_heads
        sequence_bounds = txl.alloc_local((2,), "int32")
        _load_sequence_bounds(cu_seqlens, seq_idx, sequence_bounds, cu_dtype)
        seq_start = sequence_bounds[0]
        seq_end = sequence_bounds[1]
        seq_len = seq_end - seq_start
        num_cp_chunks = (seq_len + cp_chunk_len - 1) // cp_chunk_len
        chunk_len = txl.local_scalar("int32", init=0)
        with txl.if_(chunk_in_seq < num_cp_chunks), txl.then_():
            txl.assign(chunk_len, txl.min(cp_chunk_len, seq_len - chunk_in_seq * cp_chunk_len))
        chunk_start = seq_start + chunk_in_seq * cp_chunk_len
        chunk_end = chunk_start + chunk_len
        cp_slot = _device_chunk_bound(seq_idx, seq_start, cp_chunk_len) + chunk_in_seq
        t_block_start = _device_chunk_bound(seq_idx, seq_start, T_BLOCK) + chunk_in_seq * (
            cp_chunk_len // T_BLOCK
        )
        num_valid_chunks = (chunk_len + T_BLOCK - 1) // T_BLOCK
        padded_chunks = ((chunk_len + 2 * T_BLOCK - 1) // (2 * T_BLOCK)) * 2
        subhead = state_head % head_ratio
        base_head = state_head // head_ratio
        k_head = state_head * k_heads // state_heads
        descriptor_base = txl.cast(seq_idx * grid_x + bx, "int64") * txl.int64(
            DESCRIPTOR_SLOTS * DESCRIPTOR_SLOT_BYTES
        )
        descriptor_q = descriptor_workspace.ptr_to([descriptor_base])
        descriptor_k = descriptor_workspace.ptr_to([descriptor_base + 128])
        descriptor_v = descriptor_workspace.ptr_to([descriptor_base + 256])
        descriptor_o = descriptor_workspace.ptr_to([descriptor_base + 512])
        item = seq_idx * grid_x + bx

        def slot(offset):
            return descriptor_workspace[descriptor_base + offset : descriptor_base + offset + 128]

        def token_rows(rows, token, head):
            """The rows a 64-token box at ``token`` reads or writes: the descriptor's second dimension ends at
            ``chunk_end``."""
            lo = txl.min(token, chunk_end)
            return rows[lo : txl.min(token + T_BLOCK, chunk_end), head, :]

        with cg0:
            txl.ptx.barrier.sync(txl.uint32(PREFILL_OPT_TMEM_ALLOC_BARRIER), txl.uint32(320))
            tmem_base = txl.alloc_local((1,), "int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
            st_gate = txl.PipelineState(5, phase=0)
            st_t = txl.PipelineState(2, phase=0)
            st_acc = txl.PipelineState(2, phase=0)
            st_ainv = txl.PipelineState(3, phase=1)
            st_qk = txl.PipelineState(2, phase=1)
            quarter = txl.warp_id_in_role() * 32

            def own_acc(index, kind=W):
                return (kind((tmem_holding, quarter, quarter + 16, PREFILL_OPT_TMEM_CG0_ACC_COL + index * 64,
                              PREFILL_OPT_TMEM_CG0_ACC_COL + index * 64 + 64)),)

            with txl.serial(padded_chunks) as chunk:
                with mk.task("transform_chunk", (item, chunk)):
                    mk.take(links["gate_full"], st_gate.stage, at=(st_gate.stage, st_gate.phase),
                            owns=gate_stage(st_gate.stage, R, cumprod=False))
                    mk.take(links["t_full"], st_t.stage, at=(st_t.stage, st_t.phase), owns=stage(s_t, st_t.stage, R))
                    mk.take(links["ainv_empty"], st_ainv.stage, at=(st_ainv.stage, st_ainv.phase),
                            owns=stage(s_ainv, st_ainv.stage))
                    _prefill_opt_transform_t(
                        s_t,
                        s_ainv,
                        s_cumsumlog,
                        st_t.stage,
                        st_ainv.stage,
                        st_gate.stage,
                        thread,
                        chunk >= num_valid_chunks - 1,
                        chunk_len - chunk * T_BLOCK,
                        io_dtype,
                    )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.bar.sync(txl.uint32(PREFILL_OPT_T_STORE_BARRIER), txl.uint32(128))
                    with txl.if_(lane == 0), txl.then_():
                        mk.give(links["t_empty"], st_t.stage, at=(st_t.stage,), owns=stage(s_t, st_t.stage, R))
                    mk.give(links["ainv_full"], st_ainv.stage, at=(st_ainv.stage,), owns=stage(s_ainv, st_ainv.stage))

                    mk.take(links["qk_empty"], st_qk.stage, at=(st_qk.stage, st_qk.phase), owns=stage(s_qk, st_qk.stage))
                    mk.take(links["cg0_full"], st_acc.stage, at=(st_acc.stage, st_acc.phase),
                            owns=own_acc(st_acc.stage, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    qk_values = txl.alloc_local((32,), "float32")
                    _prefill_opt_cg0_tmem_ld(tmem_base[0], st_acc.stage, thread, qk_values)
                    row_base = txl.bitwise_or(
                        txl.bitwise_and(thread >> 2, txl.int32(7)),
                        txl.bitwise_and(thread >> 1, txl.int32(48)),
                    )
                    col_base = txl.bitwise_and(thread << 1, txl.int32(6))
                    with txl.unroll(32) as frag:
                        score_s = row_base + txl.bitwise_and(frag >> 1, txl.int32(1)) * 8
                        score_t = (
                            col_base
                            + txl.bitwise_and(frag, txl.int32(1))
                            + txl.bitwise_and(frag >> 2, txl.int32(1)) * 8
                            + (frag >> 3) * 16
                        )
                        valid = txl.local_scalar("bool", init=score_s >= score_t)
                        with txl.if_(chunk >= num_valid_chunks - 1), txl.then_():
                            txl.assign(
                                valid,
                                (
                                    valid
                                    & (score_s < chunk_len - chunk * T_BLOCK)
                                    & (score_t < chunk_len - chunk * T_BLOCK)
                                ),
                            )
                        gamma = _prefill_predicated_gamma(
                            txl.cuda.cvta_generic_to_shared(
                                s_cumsumlog.ptr_to([st_gate.stage, score_s])
                            ),
                            txl.cuda.cvta_generic_to_shared(
                                s_cumsumlog.ptr_to([st_gate.stage, score_t])
                            ),
                            valid,
                        )
                        txl.ptx.mov.b32(qk_values[frag], qk_values[frag] * gamma * scale)
                    _prefill_opt_store_qk_fragment(s_qk, st_qk.stage, thread, qk_values, io_dtype)
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["cg0_empty"], st_acc.stage, at=(st_acc.stage,), owns=own_acc(st_acc.stage, R))
                    mk.give(links["qk_full"], st_qk.stage, at=(st_qk.stage,), owns=stage(s_qk, st_qk.stage))
                    mk.give(links["gate_empty"], st_gate.stage, at=(st_gate.stage,),
                            owns=gate_stage(st_gate.stage, R, cumprod=False))
                st_gate.advance()
                st_t.advance()
                st_acc.advance()
                st_ainv.advance()
                st_qk.advance()
            for _ in range(3):
                p_ainv.empty.wait(st_ainv.stage, st_ainv.phase)
                st_ainv.advance()
            for _ in range(2):
                p_qk.empty.wait(st_qk.stage, st_qk.phase)
                st_qk.advance()

        with cg1:
            with txl.if_(txl.warp_id_in_role() == 0), txl.then_():
                txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                    txl.address_of(tmem_holding[0]), txl.uint32(TMEM_COLUMNS)
                )
            txl.ptx.barrier.sync(txl.uint32(PREFILL_OPT_TMEM_ALLOC_BARRIER), txl.uint32(320))
            tmem_base = txl.alloc_local((1,), "int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
            st_v = txl.PipelineState(3, phase=0)
            st_gate = txl.PipelineState(5, phase=0)
            st_shared = txl.PipelineState(1, phase=0)
            st_kv_c = txl.PipelineState(1, phase=0)
            st_qstate_c = txl.PipelineState(1, phase=0)
            st_kv_p = txl.PipelineState(1, phase=1)
            st_state_input = txl.PipelineState(1, phase=1)
            st_vks = txl.PipelineState(1, phase=1)
            st_nv = txl.PipelineState(1, phase=1)
            st_decay = txl.PipelineState(1, phase=1)
            st_o = txl.PipelineState(2, phase=1)
            quarter = (txl.warp_id_in_role() * 32, txl.warp_id_in_role() * 32 + 32)

            def tq(column, width, kind=W):
                return tm(column, width, kind, lanes=quarter)

            def tqw(column, width, when):
                """``tq`` where ``when`` holds, nothing otherwise."""
                return tm(column, txl.if_then_else(when, width, 0), W, lanes=quarter)

            with txl.if_(chunk_len > 0), txl.then_():
                cg1_thread = txl.tid_in_role()
                prior = chunk_in_seq > 0
                with mk.task("seed_state", item):
                    mk.take(links["kv_empty"], 0, at=(st_kv_p.stage, st_kv_p.phase), owns=tq(*STATE_) + tq(*DC))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    seed_rows = (R(fixed[txl.max(cp_slot - 1, 0), state_head, cg1_thread,
                                         0 : txl.if_then_else(prior, D_HEAD, 0)]),)
                    if needs_initial_state:
                        seed_rows += (R(seeds[seq_idx, state_head, cg1_thread,
                                              0 : txl.if_then_else(prior, 0, D_HEAD)]),)
                    mk.take(launcher, item, owns=seed_rows)
                    state_words = txl.alloc_local((32,), "uint32")
                    for state_sub in range(4):
                        for vector in range(8):
                            word_offset = state_sub * 32 + vector * 4
                            with txl.if_(chunk_in_seq > 0):
                                with txl.then_():
                                    base = (
                                        txl.cast((cp_slot - 1) * state_heads + state_head, "int64")
                                        * D_HEAD
                                        + txl.cast(cg1_thread, "int64")
                                    ) * D_HEAD + word_offset
                                    txl.ptx["ld.global.L1::no_allocate.v4.b32"](
                                        state_words[vector * 4],
                                        state_words[vector * 4 + 1],
                                        state_words[vector * 4 + 2],
                                        state_words[vector * 4 + 3],
                                        fixed_state.ptr_to([base]),
                                    )
                                with txl.else_():
                                    if needs_initial_state:
                                        base = (
                                            txl.cast(seq_idx * state_heads + state_head, "int64")
                                            * D_HEAD
                                            + txl.cast(cg1_thread, "int64")
                                        ) * D_HEAD + word_offset
                                        txl.ptx["ld.global.L1::no_allocate.v4.b32"](
                                            state_words[vector * 4],
                                            state_words[vector * 4 + 1],
                                            state_words[vector * 4 + 2],
                                            state_words[vector * 4 + 3],
                                            initial_state_workspace.ptr_to([base]),
                                        )
                                    else:
                                        txl.ptx.mov.b32(state_words[vector * 4], txl.uint32(0))
                                        txl.ptx.mov.b32(state_words[vector * 4 + 1], txl.uint32(0))
                                        txl.ptx.mov.b32(state_words[vector * 4 + 2], txl.uint32(0))
                                        txl.ptx.mov.b32(state_words[vector * 4 + 3], txl.uint32(0))
                        _mn_opt_tmem_st_matrix_sub(
                            tmem_base[0],
                            PREFILL_OPT_TMEM_STATE_COL,
                            cg1_thread,
                            state_sub,
                            state_words,
                            0,
                        )
                    txl.ptx.tcgen05.wait__st.sync.aligned()
                    txl.ptx.bar.sync(txl.uint32(PREFILL_OPT_INITIAL_STATE_BARRIER), txl.uint32(128))
                    # The source's TCGen05Bar arrive: a tcgen05.commit by thread 0 with no tcgen05 work to track.
                    # The seeded state stays with the threads that wrote it (through the launch); the first
                    # generation hands over nothing.
                    with txl.if_(cg1_thread == 0), txl.then_():
                        mk.give(links["kv_full"], 0, at=(st_kv_p.stage,), owns=(), completion="tcgen05")
                    mk.give(launcher, item, owns=tq(*STATE_) + tq(*DC))
                st_kv_p.advance()

                with txl.serial(padded_chunks) as chunk:
                    with txl.if_((chunk & 1) == 0), txl.then_():
                        st_kv_p.advance()
                        st_kv_p.advance()
                    with mk.task("state_chunk", (item, chunk)):
                        mk.take(launcher, item, owns=tq(*SH))
                        mk.take(links["gate_full"], st_gate.stage, at=(st_gate.stage, st_gate.phase),
                                owns=gate_stage(st_gate.stage, R))
                        cumprod_total = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            cumprod_total, s_cumprod.ptr_to([st_gate.stage, T_BLOCK - 1])
                        )

                        seeded = chunk == 0
                        mk.take(launcher, item, owns=tqw(*STATE_, seeded) + tqw(*DC, seeded))
                        mk.take(links["kv_full"], 0, at=(st_kv_c.stage, st_kv_c.phase),
                                owns=tqw(*STATE_, txl.Not(seeded)) + tqw(*DC, txl.Not(seeded)))
                        mk.take(links["state_input_empty"], 0, at=(st_state_input.stage, st_state_input.phase),
                                owns=tq(*SIN))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        state_values = txl.alloc_local((128,), "float32")
                        state_input_words = txl.alloc_local((64,), "uint32")
                        for state_sub in range(4):
                            _mn_opt_tmem_ld_matrix_sub(
                                tmem_base[0],
                                PREFILL_OPT_TMEM_STATE_COL,
                                cg1_thread,
                                state_sub,
                                state_values,
                                state_sub * 32,
                            )
                        with txl.unroll(64) as pair:
                            txl.ptx.mov.b32(
                                state_input_words[pair],
                                _mn_opt_pack_iox2(
                                    state_values[pair * 2], state_values[pair * 2 + 1], io_dtype
                                ),
                            )
                        for state_sub in range(4):
                            _mn_opt_tmem_st_matrix_io_sub(
                                tmem_base[0],
                                PREFILL_OPT_TMEM_STATE_INPUT_COL,
                                cg1_thread,
                                state_sub,
                                state_input_words,
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["state_input_full"], 0, at=(st_state_input.stage,), owns=tq(*SIN))
                        with txl.unroll(64) as pair:
                            state_mul = txl.local_scalar("uint64")
                            txl.ptx.mul.rn.f32x2(
                                state_mul,
                                txl.cuda.make_float2(
                                    state_values[pair * 2], state_values[pair * 2 + 1]
                                ),
                                txl.cuda.make_float2(cumprod_total, cumprod_total),
                            )
                            txl.ptx.mov.b32(state_values[pair * 2], txl.cuda.float2_x(state_mul))
                            txl.ptx.mov.b32(state_values[pair * 2 + 1], txl.cuda.float2_y(state_mul))
                        for state_sub in range(4):
                            _mn_opt_tmem_st_matrix_sub(
                                tmem_base[0],
                                PREFILL_OPT_TMEM_STATE_COL,
                                cg1_thread,
                                state_sub,
                                state_values,
                                state_sub * 32,
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["kv_empty"], 0, at=(st_kv_c.stage,), owns=tq(*STATE_))

                        cumprod_factor = txl.alloc_local((16,), "float32")
                        decay_factor = txl.alloc_local((16,), "float32")
                        factor_col_base = txl.bitwise_and(cg1_thread << 1, txl.int32(6))
                        last_log = txl.local_scalar("float32")
                        txl.ptx.ld.shared.f32(
                            last_log, s_cumsumlog.ptr_to([st_gate.stage, T_BLOCK - 1])
                        )
                        with txl.unroll(8) as factor_group:
                            factor_col = factor_col_base + factor_group * 8
                            txl.ptx.ld.shared.v2.f32(
                                cumprod_factor[factor_group * 2],
                                cumprod_factor[factor_group * 2 + 1],
                                s_cumprod.ptr_to([st_gate.stage, factor_col]),
                            )
                            log_pair = txl.alloc_local((2,), "float32")
                            txl.ptx.ld.shared.v2.f32(
                                log_pair[0],
                                log_pair[1],
                                s_cumsumlog.ptr_to([st_gate.stage, factor_col]),
                            )
                            diff = txl.local_scalar("uint64")
                            txl.ptx.sub.rn.f32x2(
                                diff,
                                txl.cuda.make_float2(last_log, last_log),
                                txl.cuda.make_float2(log_pair[0], log_pair[1]),
                            )
                            txl.ptx.ex2.approx.ftz.f32(
                                decay_factor[factor_group * 2], txl.cuda.float2_x(diff)
                            )
                            txl.ptx.ex2.approx.ftz.f32(
                                decay_factor[factor_group * 2 + 1], txl.cuda.float2_y(diff)
                            )
                        mk.give(links["gate_empty"], st_gate.stage, at=(st_gate.stage,),
                                owns=gate_stage(st_gate.stage, R))

                        mk.take(links["v_full"], st_v.stage, at=(st_v.stage, st_v.phase), owns=stage(s_v, st_v.stage, R))
                        v_words = txl.alloc_local((32,), "uint32")
                        _prefill_opt_load_v_fragment(s_v, st_v.stage, cg1_thread, v_words)
                        mk.take(links["cg1_full"], 0, at=(st_shared.stage, st_shared.phase), owns=tq(*CG1A, R))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        fragment = txl.alloc_local((64,), "float32")
                        _mn_opt_tmem_ld_128x64(
                            tmem_base[0], PREFILL_OPT_TMEM_CG1_ACC_COL, cg1_thread, fragment
                        )
                        with txl.unroll(2) as row_half:
                            with txl.unroll(8) as factor_group:
                                with txl.unroll(2) as factor_repeat:
                                    pair = row_half * 16 + factor_group * 2 + factor_repeat
                                    mul = txl.alloc_local((1,), "uint64")
                                    txl.ptx.mul.rn.f32x2(
                                        mul[0],
                                        txl.cuda.make_float2(
                                            fragment[pair * 2], fragment[pair * 2 + 1]
                                        ),
                                        txl.cuda.make_float2(
                                            cumprod_factor[factor_group * 2],
                                            cumprod_factor[factor_group * 2 + 1],
                                        ),
                                    )
                                    txl.ptx.mov.b32(fragment[pair * 2], txl.cuda.float2_x(mul[0]))
                                    txl.ptx.mov.b32(fragment[pair * 2 + 1], txl.cuda.float2_y(mul[0]))
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["cg1_empty"], 0, at=(st_shared.stage,), owns=tq(*CG1A, R))
                        st_shared.advance()
                        with txl.unroll(32) as pair:
                            ks_word = _mn_opt_pack_iox2(
                                fragment[pair * 2], fragment[pair * 2 + 1], io_dtype
                            )
                            txl.ptx.mov.b32(
                                v_words[pair], _prefill_opt_sub_iox2(v_words[pair], ks_word, io_dtype)
                            )
                        _mn_opt_tmem_st_128x64_io(
                            tmem_base[0], PREFILL_OPT_TMEM_SHARED_INPUT_COL, cg1_thread, v_words
                        )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["vks"], 0, at=(st_vks.stage,), owns=tq(*SH))

                        mk.take(links["qstate_full"], 0, at=(st_qstate_c.stage, st_qstate_c.phase), owns=tq(*QS))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        _mn_opt_tmem_ld_128x64(
                            tmem_base[0], PREFILL_OPT_TMEM_Q_STATE_COL, cg1_thread, fragment
                        )
                        with txl.unroll(2) as row_half:
                            with txl.unroll(8) as factor_group:
                                with txl.unroll(2) as factor_repeat:
                                    pair = row_half * 16 + factor_group * 2 + factor_repeat
                                    mul = txl.alloc_local((1,), "uint64")
                                    txl.ptx.mul.rn.f32x2(
                                        mul[0],
                                        txl.cuda.make_float2(
                                            fragment[pair * 2], fragment[pair * 2 + 1]
                                        ),
                                        txl.cuda.make_float2(
                                            cumprod_factor[factor_group * 2],
                                            cumprod_factor[factor_group * 2 + 1],
                                        ),
                                    )
                                    txl.ptx.mul.rn.f32x2(
                                        mul[0], mul[0], txl.cuda.make_float2(scale, scale)
                                    )
                                    txl.ptx.mov.b32(fragment[pair * 2], txl.cuda.float2_x(mul[0]))
                                    txl.ptx.mov.b32(fragment[pair * 2 + 1], txl.cuda.float2_y(mul[0]))
                        _prefill_tmem_st_128x64_f32(
                            tmem_base[0], PREFILL_OPT_TMEM_Q_STATE_COL, cg1_thread, fragment
                        )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["qstate_empty"], 0, at=(st_qstate_c.stage,), owns=tq(*QS))
                        st_qstate_c.advance()

                        mk.take(links["cg1_full"], 0, at=(st_shared.stage, st_shared.phase),
                                owns=tq(*CG1A, R) + tq(*SH))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        # Repair: the next TMA load of this V stage writes it through the async proxy
                        # (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 4).
                        txl.ptx.fence.proxy.async_.shared__cta()
                        with txl.if_(lane == 0), txl.then_():
                            mk.give(links["v_empty"], st_v.stage, at=(st_v.stage,), owns=stage(s_v, st_v.stage, R))
                        _mn_opt_tmem_ld_128x64(
                            tmem_base[0], PREFILL_OPT_TMEM_CG1_ACC_COL, cg1_thread, fragment
                        )
                        nv_words = txl.alloc_local((32,), "uint32")
                        with txl.unroll(32) as pair:
                            txl.ptx.mov.b32(
                                nv_words[pair],
                                _mn_opt_pack_iox2(fragment[pair * 2], fragment[pair * 2 + 1], io_dtype),
                            )
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["cg1_empty"], 0, at=(st_shared.stage,), owns=tq(*CG1A, R))
                        st_shared.advance()
                        with txl.unroll(2) as row_half:
                            with txl.unroll(8) as factor_group:
                                with txl.unroll(2) as factor_repeat:
                                    pair = row_half * 16 + factor_group * 2 + factor_repeat
                                    mul = txl.alloc_local((1,), "uint64")
                                    txl.ptx.mul.rn.f32x2(
                                        mul[0],
                                        txl.cuda.make_float2(
                                            fragment[pair * 2], fragment[pair * 2 + 1]
                                        ),
                                        txl.cuda.make_float2(
                                            decay_factor[factor_group * 2],
                                            decay_factor[factor_group * 2 + 1],
                                        ),
                                    )
                                    txl.ptx.mov.b32(fragment[pair * 2], txl.cuda.float2_x(mul[0]))
                                    txl.ptx.mov.b32(fragment[pair * 2 + 1], txl.cuda.float2_y(mul[0]))
                        decay_words = txl.alloc_local((32,), "uint32")
                        for row_half in range(2):
                            _mn_opt_tmem_st_128x64_io_half(
                                tmem_base[0],
                                PREFILL_OPT_TMEM_SHARED_INPUT_COL,
                                cg1_thread,
                                row_half,
                                nv_words,
                            )
                            with txl.unroll(16) as pair_in_half:
                                pair = row_half * 16 + pair_in_half
                                txl.ptx.mov.b32(
                                    decay_words[pair],
                                    _mn_opt_pack_iox2(
                                        fragment[pair * 2], fragment[pair * 2 + 1], io_dtype
                                    ),
                                )
                            _mn_opt_tmem_st_128x64_io_half(
                                tmem_base[0],
                                PREFILL_OPT_TMEM_SHARED_INPUT_COL + 32,
                                cg1_thread,
                                row_half,
                                decay_words,
                            )
                        txl.ptx.tcgen05.wait__st.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["nv"], 0, at=(st_nv.stage,), owns=tq(*SH))
                        mk.give(links["decay"], 0, at=(st_decay.stage,), owns=tq(*DC))

                        mk.take(links["o_empty"], st_o.stage, at=(st_o.stage, st_o.phase), owns=stage(s_o, st_o.stage))
                        mk.take(links["qstate_full"], 0, at=(st_qstate_c.stage, st_qstate_c.phase),
                                owns=tq(*QS) + tq(*SH))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        _mn_opt_tmem_ld_128x64(
                            tmem_base[0], PREFILL_OPT_TMEM_Q_STATE_COL, cg1_thread, fragment
                        )
                        o_words = txl.alloc_local((32,), "uint32")
                        with txl.unroll(32) as pair:
                            txl.ptx.mov.b32(
                                o_words[pair],
                                _mn_opt_pack_iox2(fragment[pair * 2], fragment[pair * 2 + 1], io_dtype),
                            )
                        _prefill_opt_store_o_fragment(s_o, st_o.stage, cg1_thread, o_words)
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.tcgen05.wait__ld.sync.aligned()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(links["qstate_empty"], 0, at=(st_qstate_c.stage,), owns=tq(*QS))
                        st_qstate_c.advance()
                        mk.give(links["o_full"], st_o.stage, at=(st_o.stage,), owns=stage(s_o, st_o.stage))
                        mk.give(launcher, item, owns=tq(*SH))

                    st_gate.advance()
                    st_v.advance()
                    st_kv_c.advance()
                    st_state_input.advance()
                    st_vks.advance()
                    st_nv.advance()
                    st_decay.advance()
                    st_o.advance()

                with mk.task("drain_state", item):
                    mk.take(links["kv_full"], 0, at=(st_kv_c.stage, st_kv_c.phase), owns=tq(*STATE_) + tq(*DC))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    final_state_drain = txl.alloc_local((128,), "float32")
                    for state_sub in range(4):
                        _mn_opt_tmem_ld_matrix_sub(
                            tmem_base[0],
                            PREFILL_OPT_TMEM_STATE_COL,
                            cg1_thread,
                            state_sub,
                            final_state_drain,
                            state_sub * 32,
                        )
                    # Repair: the drain's loads complete and are fenced before the deallocation's
                    # synchronization (records/flashinfer_gdn_cp_prefill_sm100/plan.md, change 3).
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    mk.give(links["kv_empty"], 0, at=(st_kv_c.stage,), owns=tq(*STATE_))

            txl.cuda.warpgroup_sync(PREFILL_OPT_TMEM_DEALLOC_BARRIER)
            with txl.if_(txl.warp_id_in_role() == 0), txl.then_():
                txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                    txl.cast(tmem_base[0], "uint32"), txl.uint32(TMEM_COLUMNS)
                )
            for _ in range(2):
                p_o.empty.wait(st_o.stage, st_o.phase)
                st_o.advance()
            p_state_input.empty.wait(st_state_input.stage, st_state_input.phase)

        with mma0:
            txl.ptx.prefetch.tensormap(txl.address_of(q_map))
            txl.ptx.prefetch.tensormap(txl.address_of(k_map))
            txl.ptx.prefetch.tensormap(txl.address_of(v_map))
            txl.ptx.prefetch.tensormap(txl.address_of(t_map))
            txl.ptx.prefetch.tensormap(txl.address_of(o_map))
            txl.ptx.barrier.sync(txl.uint32(PREFILL_OPT_TMEM_ALLOC_BARRIER), txl.uint32(320))
            tmem_base = txl.alloc_local((1,), "int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
            st_acc = txl.PipelineState(2, phase=1)
            st_k = txl.PipelineState(3, phase=0)
            st_q = txl.PipelineState(2, phase=0)
            with txl.serial(padded_chunks) as chunk:
                with mk.task("form_qk", (item, chunk)):
                    mk.take(links["cg0_empty"], st_acc.stage, at=(st_acc.stage, st_acc.phase),
                            owns=cg0_acc(st_acc.stage))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.take(links["k_full"], st_k.stage, at=(st_k.stage, st_k.phase), owns=stage(s_k, st_k.stage, R))
                    mk.take(links["q_full"], st_q.stage, at=(st_q.stage, st_q.phase), owns=stage(s_q, st_q.stage, R))
                    k_desc = _mn_opt_smem_desc_k(
                        txl.cuda.cvta_generic_to_shared(s_k[st_k.stage].ptr_to(0, 0))
                    )
                    q_desc = _mn_opt_smem_desc_k(
                        txl.cuda.cvta_generic_to_shared(s_q[st_q.stage].ptr_to(0, 0))
                    )
                    _prefill_issue_ss_64x64_k128(
                        tmem_base[0] + PREFILL_OPT_TMEM_CG0_ACC_COL + st_acc.stage * 64,
                        q_desc,
                        k_desc,
                        io_dtype,
                    )
                    mk.give(links["cg0_full"], st_acc.stage, at=(st_acc.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=cg0_acc(st_acc.stage))
                    mk.give(links["q_empty"], st_q.stage, at=(st_q.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=stage(s_q, st_q.stage, R))
                    mk.give(links["k_empty"], st_k.stage, at=(st_k.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=stage(s_k, st_k.stage, R))
                st_acc.advance()
                st_k.advance()
                st_q.advance()
            for _ in range(2):
                p_cg0.empty.wait(st_acc.stage, st_acc.phase)
                st_acc.advance()

        with mma1:
            txl.ptx.barrier.sync(txl.uint32(PREFILL_OPT_TMEM_ALLOC_BARRIER), txl.uint32(320))
            tmem_base = txl.alloc_local((1,), "int32")
            txl.ptx.ld.volatile.shared.s32(tmem_base[0], txl.address_of(tmem_holding[0]))
            st_cg1 = txl.PipelineState(1, phase=1)
            st_qstate = txl.PipelineState(1, phase=1)
            st_kv = txl.PipelineState(1, phase=1)
            st_k = txl.PipelineState(3, phase=0)
            st_q = txl.PipelineState(2, phase=0)
            st_ainv = txl.PipelineState(3, phase=0)
            st_qk = txl.PipelineState(2, phase=0)
            st_state_input = txl.PipelineState(1, phase=0)
            st_vks = txl.PipelineState(1, phase=0)
            st_nv = txl.PipelineState(1, phase=0)
            st_decay = txl.PipelineState(1, phase=0)
            with txl.serial(padded_chunks) as chunk:
                with mk.task("update_chunk", (item, chunk)):
                    mk.take(links["k_full"], st_k.stage, at=(st_k.stage, st_k.phase), owns=stage(s_k, st_k.stage, R))
                    mk.take(links["q_full"], st_q.stage, at=(st_q.stage, st_q.phase), owns=stage(s_q, st_q.stage, R))
                    k_desc = _mn_opt_smem_desc_k(
                        txl.cuda.cvta_generic_to_shared(s_k[st_k.stage].ptr_to(0, 0))
                    )
                    q_desc = _mn_opt_smem_desc_k(
                        txl.cuda.cvta_generic_to_shared(s_q[st_q.stage].ptr_to(0, 0))
                    )

                    mk.take(links["cg1_empty"], 0, at=(st_cg1.stage, st_cg1.phase), owns=tm(*CG1A))
                    mk.take(links["state_input_full"], 0, at=(st_state_input.stage, st_state_input.phase),
                            owns=tm(*SIN, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    _prefill_issue_ts_128x64_k128(
                        tmem_base[0] + PREFILL_OPT_TMEM_CG1_ACC_COL,
                        tmem_base[0] + PREFILL_OPT_TMEM_STATE_INPUT_COL,
                        k_desc,
                        io_dtype,
                    )
                    mk.give(links["cg1_full"], 0, at=(st_cg1.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=tm(*CG1A))
                    st_cg1.advance()

                    mk.take(links["qstate_empty"], 0, at=(st_qstate.stage, st_qstate.phase), owns=tm(*QS))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    _prefill_issue_ts_128x64_k128(
                        tmem_base[0] + PREFILL_OPT_TMEM_Q_STATE_COL,
                        tmem_base[0] + PREFILL_OPT_TMEM_STATE_INPUT_COL,
                        q_desc,
                        io_dtype,
                    )
                    mk.give(links["qstate_full"], 0, at=(st_qstate.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=tm(*QS))
                    mk.give(links["state_input_empty"], 0, at=(st_state_input.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=tm(*SIN, R))
                    mk.give(links["q_empty"], st_q.stage, at=(st_q.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=stage(s_q, st_q.stage, R))
                    st_qstate.advance()
                    st_state_input.advance()

                    mk.take(links["cg1_empty"], 0, at=(st_cg1.stage, st_cg1.phase), owns=tm(*CG1A))
                    mk.take(links["vks"], 0, at=(st_vks.stage, st_vks.phase), owns=tm(*SH, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.take(links["ainv_full"], st_ainv.stage, at=(st_ainv.stage, st_ainv.phase),
                            owns=stage(s_ainv, st_ainv.stage, R))
                    ainv_desc = _mn_opt_smem_desc_k(
                        txl.cuda.cvta_generic_to_shared(s_ainv[st_ainv.stage].ptr_to(0, 0))
                    )
                    _prefill_opt_mma_ts_128x64_k64(
                        tmem_base[0] + PREFILL_OPT_TMEM_CG1_ACC_COL,
                        tmem_base[0] + PREFILL_OPT_TMEM_SHARED_INPUT_COL,
                        ainv_desc,
                        0,
                        io_dtype,
                    )
                    mk.give(links["cg1_full"], 0, at=(st_cg1.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=tm(*CG1A) + tm(*SH, R))
                    mk.give(links["ainv_empty"], st_ainv.stage, at=(st_ainv.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=stage(s_ainv, st_ainv.stage, R))
                    st_cg1.advance()
                    st_vks.advance()
                    st_ainv.advance()

                    mk.take(links["qstate_empty"], 0, at=(st_qstate.stage, st_qstate.phase), owns=tm(*QS))
                    mk.take(links["qk_full"], st_qk.stage, at=(st_qk.stage, st_qk.phase),
                            owns=stage(s_qk, st_qk.stage, R))
                    mk.take(links["nv"], 0, at=(st_nv.stage, st_nv.phase), owns=tm(*SH, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    qk_desc = _mn_opt_smem_desc_k(
                        txl.cuda.cvta_generic_to_shared(s_qk[st_qk.stage].ptr_to(0, 0))
                    )
                    _prefill_opt_mma_ts_128x64_k64(
                        tmem_base[0] + PREFILL_OPT_TMEM_Q_STATE_COL,
                        tmem_base[0] + PREFILL_OPT_TMEM_SHARED_INPUT_COL,
                        qk_desc,
                        1,
                        io_dtype,
                    )
                    mk.give(links["qk_empty"], st_qk.stage, at=(st_qk.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=stage(s_qk, st_qk.stage, R))
                    mk.give(links["qstate_full"], 0, at=(st_qstate.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=tm(*QS) + tm(*SH, R))
                    st_qstate.advance()
                    st_qk.advance()
                    st_nv.advance()

                    with txl.if_(chunk == 0), txl.then_():
                        st_kv.advance()
                    mk.take(links["kv_empty"], 0, at=(st_kv.stage, st_kv.phase), owns=tm(*STATE_))
                    mk.take(links["decay"], 0, at=(st_decay.stage, st_decay.phase), owns=tm(*DC, R))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    k_desc_mn = _mn_opt_smem_desc_mn(
                        txl.cuda.cvta_generic_to_shared(s_k[st_k.stage].ptr_to(0, 0))
                    )
                    _prefill_issue_ts_128x128_k64(
                        tmem_base[0] + PREFILL_OPT_TMEM_STATE_COL,
                        tmem_base[0] + PREFILL_OPT_TMEM_SHARED_INPUT_COL + 32,
                        k_desc_mn,
                        io_dtype,
                    )
                    mk.give(links["kv_full"], 0, at=(st_kv.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=tm(*STATE_) + tm(*DC, R))
                    mk.give(links["k_empty"], st_k.stage, at=(st_k.stage,), completion="tcgen05",
                            pred=txl.cuda.elect_sync(), owns=stage(s_k, st_k.stage, R))
                st_kv.advance()
                st_k.advance()
                st_q.advance()
                st_decay.advance()
            p_cg1.empty.wait(st_cg1.stage, st_cg1.phase)
            p_qstate.empty.wait(st_qstate.stage, st_qstate.phase)
            p_kv.empty.wait(st_kv.stage, st_kv.phase)

        with tma:
            st_q = txl.PipelineState(2, phase=1)
            st_k = txl.PipelineState(3, phase=1)
            st_v = txl.PipelineState(3, phase=1)
            st_t = txl.PipelineState(2, phase=1)
            images = (R(image(q_map)[0:64]), R(image(k_map)[0:64]), R(image(v_map)[0:64]))
            slots = W(descriptor_workspace[descriptor_base : descriptor_base + 384])
            with mk.task("prepare_descriptors", item):
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    mk.take(launcher, item, owns=images + (slots,))
                    copy_descriptor(q_map, descriptor_q)
                txl.cuda.warp_sync()
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    copy_descriptor(k_map, descriptor_k)
                txl.cuda.warp_sync()
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    copy_descriptor(v_map, descriptor_v)
                txl.cuda.warp_sync()
                txl.ptx.fence.acq_rel.cta()
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    txl.ptx.cp.async_.bulk.commit_group()
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                txl.cuda.warp_sync()
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    if is_gqa:
                        replace_descriptor(
                            descriptor_q,
                            txl.address_of(q[0]),
                            chunk_end,
                            head_ratio,
                            head_base,
                            2 * D_HEAD * q_heads,
                            2 * D_HEAD,
                            2 * D_HEAD * head_ratio,
                        )
                        replace_descriptor(
                            descriptor_k,
                            txl.address_of(k[0]),
                            chunk_end,
                            k_heads,
                            1,
                            2 * D_HEAD * k_heads,
                            2 * D_HEAD,
                            0,
                        )
                        replace_descriptor(
                            descriptor_v,
                            txl.address_of(v[0]),
                            chunk_end,
                            head_base,
                            1,
                            2 * D_HEAD * v_heads,
                            2 * D_HEAD,
                            0,
                        )
                    else:
                        replace_descriptor(
                            descriptor_q,
                            txl.address_of(q[0]),
                            chunk_end,
                            head_base,
                            1,
                            2 * D_HEAD * q_heads,
                            2 * D_HEAD,
                            0,
                        )
                        replace_descriptor(
                            descriptor_k,
                            txl.address_of(k[0]),
                            chunk_end,
                            k_heads,
                            1,
                            2 * D_HEAD * k_heads,
                            2 * D_HEAD,
                            0,
                        )
                        replace_descriptor(
                            descriptor_v,
                            txl.address_of(v[0]),
                            chunk_end,
                            head_ratio,
                            head_base,
                            2 * D_HEAD * v_heads,
                            2 * D_HEAD,
                            2 * D_HEAD * head_ratio,
                        )
                    mk.give(launcher, item, owns=images + (slots,))
                txl.cuda.warp_sync()
                txl.ptx.fence.proxy.tensormap__generic.release.gpu()

            q_head = state_head if is_gqa else base_head
            v_head = base_head if is_gqa else state_head
            with txl.serial(padded_chunks) as chunk:
                token = chunk_start + chunk * T_BLOCK
                with mk.task("load_k", (item, chunk)):
                    mk.take(links["k_empty"], st_k.stage, at=(st_k.stage, st_k.phase), owns=stage(s_k, st_k.stage))
                    with txl.if_(chunk == 0), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(descriptor_k)
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        source = (R(token_rows(k_rows, token, k_head)),)
                        mk.take(launcher, item, owns=source + (R(slot(128)),))
                        mk.give(links["k_full"], st_k.stage, at=(st_k.stage,), owns=(), completion="target",
                                tx=16384)
                        for d_coord in range(0, D_HEAD, 64):
                            txl.ptx[_PREFILL_OPT_TMA_G2S[3]](
                                s_k[st_k.stage].ptr_to(0, d_coord),
                                descriptor_k,
                                txl.int32(d_coord),
                                txl.cast(token, "int32"),
                                k_head,
                                p_k.full.ptr_to([st_k.stage]),
                                txl.uint64(0),
                            )
                        mk.give(links["k_full"], st_k.stage, at=(st_k.stage,), completion="target",
                                owns=stage(s_k, st_k.stage) + source)
                st_k.advance()

                with mk.task("load_q", (item, chunk)):
                    mk.take(links["q_empty"], st_q.stage, at=(st_q.stage, st_q.phase), owns=stage(s_q, st_q.stage))
                    with txl.if_(chunk == 0), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(descriptor_q)
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        source = (R(token_rows(q_rows, token, q_head)),)
                        mk.take(launcher, item, owns=source + (R(slot(0)),))
                        mk.give(links["q_full"], st_q.stage, at=(st_q.stage,), owns=(), completion="target",
                                tx=16384)
                        for d_coord in range(0, D_HEAD, 64):
                            if is_gqa:
                                txl.ptx[_PREFILL_OPT_TMA_G2S[4]](
                                    s_q[st_q.stage].ptr_to(0, d_coord),
                                    descriptor_q,
                                    txl.int32(d_coord),
                                    txl.cast(token, "int32"),
                                    subhead,
                                    base_head,
                                    p_q.full.ptr_to([st_q.stage]),
                                    txl.uint64(0),
                                )
                            else:
                                txl.ptx[_PREFILL_OPT_TMA_G2S[3]](
                                    s_q[st_q.stage].ptr_to(0, d_coord),
                                    descriptor_q,
                                    txl.int32(d_coord),
                                    txl.cast(token, "int32"),
                                    base_head,
                                    p_q.full.ptr_to([st_q.stage]),
                                    txl.uint64(0),
                                )
                        mk.give(links["q_full"], st_q.stage, at=(st_q.stage,), completion="target",
                                owns=stage(s_q, st_q.stage) + source)
                st_q.advance()

                with mk.task("load_v", (item, chunk)):
                    mk.take(links["v_empty"], st_v.stage, at=(st_v.stage, st_v.phase), owns=stage(s_v, st_v.stage))
                    with txl.if_(chunk == 0), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(descriptor_v)
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        source = (R(token_rows(v_rows, token, v_head)),)
                        mk.take(launcher, item, owns=source + (R(slot(256)),))
                        mk.give(links["v_full"], st_v.stage, at=(st_v.stage,), owns=(), completion="target",
                                tx=16384)
                        for d_coord in range(0, D_HEAD, 64):
                            if is_gqa:
                                txl.ptx[_PREFILL_OPT_TMA_G2S[3]](
                                    s_v[st_v.stage].ptr_to(d_coord, 0),
                                    descriptor_v,
                                    txl.int32(d_coord),
                                    txl.cast(token, "int32"),
                                    base_head,
                                    p_v.full.ptr_to([st_v.stage]),
                                    txl.uint64(0),
                                )
                            else:
                                txl.ptx[_PREFILL_OPT_TMA_G2S[4]](
                                    s_v[st_v.stage].ptr_to(d_coord, 0),
                                    descriptor_v,
                                    txl.int32(d_coord),
                                    txl.cast(token, "int32"),
                                    subhead,
                                    base_head,
                                    p_v.full.ptr_to([st_v.stage]),
                                    txl.uint64(0),
                                )
                        mk.give(links["v_full"], st_v.stage, at=(st_v.stage,), completion="target",
                                owns=stage(s_v, st_v.stage) + source)
                st_v.advance()

                with mk.task("load_t", (item, chunk)):
                    mk.take(links["t_empty"], st_t.stage, at=(st_t.stage, st_t.phase), owns=stage(s_t, st_t.stage))
                    t_chunk = txl.local_scalar("int32", init=chunk)
                    with txl.if_(chunk >= num_valid_chunks), txl.then_():
                        txl.assign(t_chunk, num_valid_chunks - 1)
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        t_box = R(tensor_map(txl.address_of(t_map), (0, T_BLOCK), (0, T_BLOCK),
                                             (subhead, subhead + 1), (base_head, base_head + 1),
                                             (t_block_start + t_chunk, t_block_start + t_chunk + 1)))
                        mk.take(launcher, item, owns=t_box)
                        mk.give(links["t_full"], st_t.stage, at=(st_t.stage,), owns=(), completion="target",
                                tx=8192)
                        txl.ptx[_PREFILL_OPT_TMA_G2S[5]](
                            s_t[st_t.stage].ptr_to(0, 0),
                            txl.address_of(t_map),
                            txl.int32(0),
                            txl.int32(0),
                            subhead,
                            base_head,
                            t_block_start + t_chunk,
                            p_t.full.ptr_to([st_t.stage]),
                            txl.uint64(0),
                        )
                        mk.give(links["t_full"], st_t.stage, at=(st_t.stage,), completion="target",
                                owns=stage(s_t, st_t.stage) + (t_box,))
                st_t.advance()
            for _ in range(2):
                p_q.empty.wait(st_q.stage, st_q.phase)
                st_q.advance()
            for _ in range(3):
                p_k.empty.wait(st_k.stage, st_k.phase)
                st_k.advance()
            for _ in range(3):
                p_v.empty.wait(st_v.stage, st_v.phase)
                st_v.advance()
            for _ in range(2):
                p_t.empty.wait(st_t.stage, st_t.phase)
                st_t.advance()

        with aux:
            st_gate = txl.PipelineState(5, phase=1)
            st_o = txl.PipelineState(2, phase=0)

            def load_gate(index, chunk_offset, is_last_tile):
                with mk.task("load_gate", (item, index)):
                    lo = txl.min(chunk_offset, chunk_end)
                    mk.take(launcher, item, owns=R(alpha_rows[
                        txl.cast(lo, "int32") : txl.cast(txl.min(chunk_offset + T_BLOCK, chunk_end), "int32"),
                        state_head]))
                    pos0 = txl.cast(chunk_offset, "int64") + txl.cast(lane, "int64")
                    pos1 = txl.cast(chunk_offset, "int64") + txl.cast(lane + 32, "int64")
                    gate = txl.alloc_local((2,), "float32")
                    txl.ptx.mov.b32(gate[0], txl.float32(1.0))
                    txl.ptx.mov.b32(gate[1], txl.float32(1.0))
                    with txl.if_(is_last_tile):
                        with txl.then_():
                            with txl.if_(pos0 < txl.cast(chunk_end, "int64")), txl.then_():
                                txl.ptx.ld.global_.f32(
                                    gate[0],
                                    alpha.ptr_to([pos0 * txl.cast(state_heads, "int64") + state_head]),
                                )
                            with txl.if_(pos1 < txl.cast(chunk_end, "int64")), txl.then_():
                                txl.ptx.ld.global_.f32(
                                    gate[1],
                                    alpha.ptr_to([pos1 * txl.cast(state_heads, "int64") + state_head]),
                                )
                        with txl.else_():
                            txl.ptx.ld.global_.f32(
                                gate[0],
                                alpha.ptr_to([pos0 * txl.cast(state_heads, "int64") + state_head]),
                            )
                            txl.ptx.ld.global_.f32(
                                gate[1],
                                alpha.ptr_to([pos1 * txl.cast(state_heads, "int64") + state_head]),
                            )
                    txl.ptx.lg2.approx.ftz.f32(gate[0], gate[0] + txl.float32(1.0e-10))
                    txl.ptx.lg2.approx.ftz.f32(gate[1], gate[1] + txl.float32(1.0e-10))
                    with txl.unroll(5) as scan_step:
                        scan_offset = 1 << scan_step
                        prior = txl.alloc_local((2,), "float32")
                        txl.ptx.mov.b32(
                            prior[0],
                            txl.gpu_warp_shuffle_up(
                                txl.uint32(0xFFFFFFFF), gate[0], scan_offset, 32, 32
                            ),
                        )
                        txl.ptx.mov.b32(
                            prior[1],
                            txl.gpu_warp_shuffle_up(
                                txl.uint32(0xFFFFFFFF), gate[1], scan_offset, 32, 32
                            ),
                        )
                        with txl.if_(lane >= scan_offset), txl.then_():
                            txl.ptx.mov.b32(gate[0], gate[0] + prior[0])
                            txl.ptx.mov.b32(gate[1], gate[1] + prior[1])
                    txl.ptx.mov.b32(gate[1], gate[1] + _shfl_idx_f32(gate[0], txl.int32(31)))
                    cumprod = txl.alloc_local((2,), "float32")
                    txl.ptx.ex2.approx.ftz.f32(cumprod[0], gate[0])
                    txl.ptx.ex2.approx.ftz.f32(cumprod[1], gate[1])
                    mk.take(links["gate_empty"], st_gate.stage, at=(st_gate.stage, st_gate.phase),
                            owns=gate_stage(st_gate.stage))
                    txl.ptx.st.shared.f32(s_cumsumlog.ptr_to([st_gate.stage, lane]), gate[0])
                    txl.ptx.st.shared.f32(s_cumsumlog.ptr_to([st_gate.stage, lane + 32]), gate[1])
                    txl.ptx.st.shared.f32(s_cumprod.ptr_to([st_gate.stage, lane]), cumprod[0])
                    txl.ptx.st.shared.f32(s_cumprod.ptr_to([st_gate.stage, lane + 32]), cumprod[1])
                    mk.give(links["gate_full"], st_gate.stage, at=(st_gate.stage,), owns=gate_stage(st_gate.stage))
                st_gate.advance()

            def store_o(index, chunk_offset):
                with mk.task("store_o", (item, index)):
                    mk.take(links["o_full"], st_o.stage, at=(st_o.stage, st_o.phase), owns=stage(s_o, st_o.stage, R))
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        mk.take(launcher, item, owns=(W(token_rows(o_rows, chunk_offset, state_head)), R(slot(512))))
                        for d_coord in range(0, D_HEAD, 64):
                            txl.ptx[_PREFILL_OPT_TMA_S2G_4D](
                                descriptor_o,
                                txl.int32(d_coord),
                                txl.cast(chunk_offset, "int32"),
                                subhead,
                                base_head,
                                s_o[st_o.stage].ptr_to(d_coord, 0),
                                txl.uint64(0),
                            )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group.read(0)
                    mk.give(links["o_empty"], st_o.stage, at=(st_o.stage,), owns=stage(s_o, st_o.stage, R))
                st_o.advance()

            o_image = (R(image(o_map)[0:64]), W(slot(512)))
            with mk.task("prepare_output_descriptor", item):
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    mk.take(launcher, item, owns=o_image)
                    copy_descriptor(o_map, descriptor_o)
                txl.cuda.warp_sync()
                txl.ptx.fence.acq_rel.cta()
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    txl.ptx.cp.async_.bulk.commit_group()
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                txl.cuda.warp_sync()
                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                    replace_descriptor(
                        descriptor_o,
                        txl.address_of(o[0]),
                        chunk_end,
                        head_ratio,
                        head_base,
                        2 * D_HEAD * state_heads,
                        2 * D_HEAD,
                        2 * D_HEAD * head_ratio,
                    )
                    mk.give(launcher, item, owns=o_image)
                txl.cuda.warp_sync()
                txl.ptx.fence.proxy.tensormap__generic.release.gpu()
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(descriptor_o)
            with txl.if_(chunk_len > 0), txl.then_():
                with txl.unroll(2) as prefetch:
                    load_gate(prefetch, chunk_start + prefetch * T_BLOCK, prefetch >= num_valid_chunks - 1)
                with txl.if_(padded_chunks > 2), txl.then_():
                    with txl.unroll(2, 4) as prefetch:
                        load_gate(
                            prefetch, chunk_start + prefetch * T_BLOCK, prefetch >= num_valid_chunks - 1
                        )
                with txl.serial(padded_chunks) as chunk:
                    future = chunk + 4
                    with txl.if_(future < padded_chunks), txl.then_():
                        load_gate(future, chunk_start + future * T_BLOCK, future >= num_valid_chunks - 1)
                    store_o(chunk, chunk_start + chunk * T_BLOCK)
            for _ in range(5):
                p_gate.empty.wait(st_gate.stage, st_gate.phase)
                st_gate.advance()

    return prefill
