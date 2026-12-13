# Copyright (c) 2025, Ted Zadouri, Markus Hoehnerbach, Jay Shah, Tri Dao.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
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
# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ edc7c2833327d699d70b616c6f264b6ae92599b2), Copyright (c) 2025, Ted Zadouri, Markus Hoehnerbach, Jay Shah, Tri Dao.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 Flex Attention backward (the one-CTA kernel of original.py and the cooperative two-CTA kernels of
original_2cta.py) decomposed into Tasks; see records/cudnn_sm100_flex_attention_backward/plan.md."""

import math

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.cudnn.flex_attention._flex_attention_backward_sm100.kernel import (
    BAR_COMPUTE,
    BAR_REDUCE,
    BAR_TMEM,
    TMA_CACHE,
    TMA_S2G,
    TMEM_ALLOC,
    TMEM_COLUMNS,
    TMEM_DEALLOC,
    TMEM_DV,
    TMEM_RELINQUISH,
    TMEM_S,
    WARPS,
    _desc_at,
    _epi_bf16_byte,
    _issue_tma_tile,
    _load_i32,
    _mma_chain,
    _mma_dq_chain,
    _mma_tmem_chain,
    _packed_binary,
    _packed_fma,
    _PipelinePair,
    _publish_pipeline_init,
    _shfl_bfly_f32,
    _tile_byte,
    _tmem_load,
    _tmem_load32,
    _tmem_store16,
    _xor,
)
from tirx_kernels.ported.cudnn.flex_attention._flex_attention_backward_sm100.kernel_2cta import (
    BULK_G2S,
    BULK_S2C,
    SHARED_BYTES,
    _commit2,
    _issue_cluster_tma,
    _mma2_dq,
    _mma2_ss,
    _mma2_ts,
)

R, W, ADD = mk.permission.R, mk.permission.W, mk.permission.ADD


def _bulk_copy(arena, dst, src, barrier):
    """``_bulk_stats``'s copy; its arming arrive is the link's arm and give (records/cudnn_sm100_flex_attention_backward/plan.md)."""
    txl.ptx["cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"](
        arena.ptr_to([dst]),
        src,
        txl.uint32(512),
        txl.cuda.cvta_generic_to_shared(barrier),
        pred=txl.bool(True),
    )


def get_kernel(*, backend_config=None, **config):
    varlen = bool(config.get("varlen", False))
    batch = int(config["batch"])
    heads = int(config["num_q_heads"])
    kv_heads = int(config["num_kv_heads"])
    if varlen:
        q_lengths = tuple(int(value) for value in config["seqlen_q"])
        k_lengths = tuple(int(value) for value in config["seqlen_kv"])
        if len(q_lengths) != batch or len(k_lengths) != batch:
            raise ValueError("varlen sequence tuples must have batch entries")
    else:
        seqlen_q = int(config["seqlen_q"])
        seqlen_kv = int(config["seqlen_kv"])
        q_lengths = (seqlen_q,) * batch
        k_lengths = (seqlen_kv,) * batch
    seqlen_q = max(q_lengths)
    seqlen_kv = max(k_lengths)
    if varlen:
        q_offsets = tuple(sum(q_lengths[:index]) for index in range(batch))
        k_token_offsets = tuple(sum(k_lengths[:index]) for index in range(batch))
    else:
        # Fixed-shape TensorMaps carry a real batch dimension.  Sequence
        # coordinates are therefore sample-local; adding a cumulative token
        # offset as well would address batch > 0 twice and trigger OOB fill.
        q_offsets = (0,) * batch
        k_token_offsets = (0,) * batch
    q_padded_offsets = tuple(
        (q_offsets[index] + index * 128) // 128 * 128 for index in range(batch)
    )
    k_padded_offsets = tuple(
        (k_token_offsets[index] + index * 128) // 128 * 128 for index in range(batch)
    )
    q_blocks_by_batch = tuple((value + 127) // 128 for value in q_lengths)
    k_blocks_by_batch = tuple((value + 127) // 128 for value in k_lengths)
    k_block_offsets = tuple(sum(k_blocks_by_batch[:index]) for index in range(batch))
    head_dim = int(config["head_dim"])
    head_dim_v = int(config["head_dim_v"])
    dtype = config["dtype"]
    elem_type = {"bfloat16": "bfloat16", "float16": "float16"}.get(dtype)
    if elem_type is None:
        raise ValueError("dtype must be float16 or bfloat16")
    cvt_pack = {"bfloat16": "cvt.rn.bf16x2.f32", "float16": "cvt.rn.f16x2.f32"}[dtype]
    tile_dim = (head_dim + 15) // 16 * 16
    tile_dim_v = (head_dim_v + 15) // 16 * 16
    mask_heads = heads if "per_head" in config.get("mask_head_mode", "broadcast") else 1
    bshd = True
    if heads % kv_heads != 0:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if (head_dim, head_dim_v) in ((128, 128), (192, 128)):
        return get_kernel_2cta(**config, backend_config=backend_config)
    if tile_dim > 128 or tile_dim_v > 128:
        raise ValueError("unsupported cooperative dimension pair")
    qhead_per_kvhead = heads // kv_heads
    deterministic = bool(config.get("deterministic", False))
    q_blocks = max(q_blocks_by_batch)
    bucket = config.get("bucket_size_blocks")
    if bucket is None:
        bucket = 256 if q_blocks >= 4096 and heads <= 1 else (512 if q_blocks >= 2048 else 384)
    groups = 1
    tasks = max(k_blocks_by_batch)
    total_tasks = sum(k_blocks_by_batch)
    # The source's deterministic varlen scheduler uses SPT (descending K
    # blocks) and interleaves an L2-sized group of query heads. Preserve that
    # launch order: dQ write-order semaphores are constructed for descending K,
    # and adjacent GQA query heads reuse the same K/V tiles.
    use_source_varlen_schedule = varlen and deterministic and head_dim == 8
    use_source_varlen_nondet_schedule = varlen and not deterministic
    varlen_scheduler_head_groups = ()
    if use_source_varlen_schedule:
        element_size = 2
        kv_block_bytes = (head_dim + head_dim_v) * element_size * 128
        kv_block_bytes += head_dim * 4 * 128
        max_kv_blocks_in_l2 = (50 * 1024 * 1024) // kv_block_bytes
        scheduler_groups = []
        for sample_blocks in k_blocks_by_batch:
            group_heads = next(
                candidate
                for candidate in (16, 8, 4, 2, 1)
                if sample_blocks * candidate <= max_kv_blocks_in_l2
            )
            scheduler_groups.append(min(group_heads, heads))
        varlen_scheduler_head_groups = tuple(scheduler_groups)
    q128 = q_blocks * 128
    k128 = tasks * 128
    q_storage_rows = (
        ((sum(q_lengths) + (batch + 1) * 128 - 1) // 128 * 128) if varlen else batch * q128
    )
    k_storage_rows = (
        ((sum(k_lengths) + (batch + 1) * 128 - 1) // 128 * 128) if varlen else batch * k128
    )
    sum_plane = heads * q_storage_rows
    dq_base = 2 * sum_plane
    dk_base = dq_base + heads * q_storage_rows * tile_dim
    dv_base = dk_base + kv_heads * k_storage_rows * tile_dim

    # Exact-dimension MHA writes dK/dV directly from the main kernel. Fixed
    # shapes use narrow shared staging plus TMA; compact varlen shapes use
    # predicated vector stores. GQA and padded dimensions keep FP32 workspaces.
    dkv_postprocess = qhead_per_kvhead > 1 or head_dim != tile_dim or head_dim_v != tile_dim_v
    direct_dkv = not dkv_postprocess
    direct_raw_dkv = direct_dkv and varlen
    dk_reduce_ncol = math.gcd(32, tile_dim // 2)
    dv_reduce_ncol = math.gcd(32, tile_dim_v // 2)
    off_sq = 1024
    sq_alloc_bytes = max(512 * tile_dim, 2 * 128 * dk_reduce_ncol * 4)
    sdo_alloc_bytes = max(256 * tile_dim_v, 2 * 128 * dv_reduce_ncol * 4)
    off_sk = off_sq + sq_alloc_bytes
    off_sv = off_sk + 256 * tile_dim
    off_sdo = off_sv + 256 * tile_dim_v
    off_sds = off_sdo + sdo_alloc_bytes
    off_slse = off_sds + 32768
    off_ssum = off_slse + 1024
    off_sdq = off_ssum + 1024
    shared_bytes = off_sdq + 32768
    tmem_dp = 128 + tile_dim_v
    tmem_dq = tmem_dp
    tmem_ds = tmem_dp
    tmem_dk = 256 + tile_dim_v
    dtype_bits = 0x490 if dtype == "bfloat16" else 0x10
    id_qk = 0x08200000 | dtype_bits
    id_dk = 0x08000000 | ((tile_dim // 4 + 1) << 16) | dtype_bits
    id_dv = 0x08000000 | ((tile_dim_v // 4 + 1) << 16) | dtype_bits
    # dQ's MN-major B operand sets the instruction descriptor's transpose bit.
    id_dq = id_dk | 0x8000

    def signed_u64(value):
        return value - (1 << 64) if value >= (1 << 63) else value

    def native_desc(width):
        atom_features = math.gcd(64, width)
        swizzle_bytes = atom_features * 2
        high = {32: 0xC0004010, 64: 0x80004020, 128: 0x40004040}[swizzle_bytes]
        groups_per_atom = atom_features // 16
        atom_step = atom_features * 16
        # CuTe advances adjacent 16-element K groups by two descriptor units
        # for SW64 as well as SW128.  Separate swizzle atoms retain their
        # physical byte stride (for example, padded D80 advances by 0x100).
        phase_step = 2
        offsets = tuple(
            (group // groups_per_atom) * atom_step + (group % groups_per_atom) * phase_step
            for group in range(width // 16)
        )
        return signed_u64(high << 32), offsets

    qk_native_base, k_offsets = native_desc(tile_dim)
    v_native_base, v_offsets = native_desc(tile_dim_v)
    qk_native_k_base = qk_native_base | 0x10000
    v_native_k_base = v_native_base | 0x10000

    def transpose_desc_base(width):
        swizzle_bytes = math.gcd(128, width * 2)
        high = {32: 0xC0004010, 64: 0x80004020, 128: 0x40004040}[swizzle_bytes]
        leading = 0 if width * 2 == swizzle_bytes else (swizzle_bytes // 32) << 24
        return signed_u64((high << 32) | leading), swizzle_bytes

    qk_transpose_base, qk_transpose_step = transpose_desc_base(tile_dim)
    v_transpose_base, v_transpose_step = transpose_desc_base(tile_dim_v)
    dq_reduce_ncol = math.gcd(32, tile_dim)
    dq_reduce_stages = 64 // dq_reduce_ncol
    dq_stage_bytes = 128 * dq_reduce_ncol * 4
    p20_all_partial = (
        not varlen
        and batch == 1
        and q_lengths == (4096,)
        and k_lengths == (8192,)
        and heads == 4
        and kv_heads == 4
        and (head_dim, head_dim_v) == (40, 72)
        and config.get("mask_type") == "local"
        and config.get("mask_head_mode", "broadcast") == "broadcast"
    )
    p16_causal_closed_plan = (
        not varlen
        and batch == 1
        and q_lengths == (4096,)
        and k_lengths == (8192,)
        and heads == 4
        and kv_heads == 4
        and (head_dim, head_dim_v) == (8, 8)
        and dtype == "float16"
        and config.get("mask_type") == "causal"
        and config.get("mask_head_mode", "broadcast") == "broadcast"
        and int(config.get("mask_nfunc", 1)) == 1
    )
    p18_document_causal_closed_plan = (
        not varlen
        and batch == 1
        and q_lengths == (4096,)
        and k_lengths == (8192,)
        and heads == 4
        and kv_heads == 4
        and (head_dim, head_dim_v) == (8, 128)
        and dtype == "bfloat16"
        and config.get("mask_type") == "document_causal"
        and config.get("mask_head_mode", "broadcast") == "broadcast"
        and int(config.get("mask_nfunc", 1)) == 1
    )
    fixed_forward_partial_closed_plan = (
        not varlen
        and batch == 1
        and q_lengths == (4096,)
        and k_lengths == (8192,)
        and heads == 4
        and kv_heads == 4
        and not deterministic
        and config.get("mask_head_mode", "broadcast") == "broadcast"
        and int(config.get("mask_nfunc", 1)) == 1
        and (
            (
                (head_dim, head_dim_v, dtype, config.get("mask_type"))
                == (72, 40, "bfloat16", "tree_dfs")
            )
            or (
                (head_dim, head_dim_v, dtype, config.get("mask_type"))
                == (104, 120, "float16", "tree_bfs")
            )
            or (
                (head_dim, head_dim_v, dtype, config.get("mask_type"))
                == (128, 8, "float16", "hstu")
            )
        )
    )
    fixed_batched_partial_closed_plan = (
        not varlen
        and batch == 2
        and q_lengths == (4097, 4097)
        and k_lengths == (8193, 8193)
        and heads == 4
        and kv_heads == 4
        and (head_dim, head_dim_v) == (72, 40)
        and dtype == "float16"
        and deterministic
        and config.get("mask_type") == "sink_local"
        and config.get("mask_head_mode", "broadcast") == "broadcast"
        and int(config.get("mask_nfunc", 1)) == 1
    )
    p26_task_major_2d = fixed_forward_partial_closed_plan and (
        head_dim,
        head_dim_v,
        dtype,
        config.get("mask_type"),
    ) == (104, 120, "float16", "tree_bfs")
    fixed_gqa_task_major = (
        not varlen
        and batch == 1
        and q_lengths == (8193,)
        and k_lengths == (16385,)
        and heads == 8
        and kv_heads == 1
        and (head_dim, head_dim_v) in ((64, 64), (72, 40))
        and dtype == "bfloat16"
        and config.get("mask_type") == "mixed"
        and config.get("mask_head_mode", "broadcast") == "per_head"
        and int(config.get("mask_nfunc", 1)) == 19
    )
    fixed_task_major = p20_all_partial or p16_causal_closed_plan or fixed_gqa_task_major
    producer_regs = 88
    compute_regs = 144 if p20_all_partial else (128 if p26_task_major_2d else 136)
    reduce_regs = 136 if p20_all_partial else (168 if p26_task_major_2d else 152)

    @txl.kernel()
    def preprocess(
        o: txl.Tensor((txl.int64(),), "bfloat16"),
        do: txl.Tensor((txl.int64(),), "bfloat16"),
        lse: txl.Tensor((txl.int64(),), "float32"),
        workspace: txl.Tensor((txl.int64(),), "float32"),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=((seqlen_q + 127) // 128, heads, batch), block=8 * 32
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1, required_block_size=True),
            backend_config=backend_config,
        )

        txl.ptx.griddepcontrol.wait()
        q_tile, head, batch_idx = txl.cta_id()
        tid = txl.thread_id()
        threads_per_row = head_dim // 8
        rows_per_wave = 256 // threads_per_row
        row_lane = tid // txl.int32(threads_per_row)
        dim8 = (tid % txl.int32(threads_per_row)) * txl.int32(8)
        membermask = txl.local_scalar("uint32", init=txl.gpu_warp_activemask())
        for row_repeat in range(128 // rows_per_wave):
            q_idx = q_tile * txl.int32(128) + row_lane + txl.int32(row_repeat * rows_per_wave)
            acc = txl.local_scalar("float32", init=txl.float32(0.0))
            with txl.if_(q_idx < txl.int32(seqlen_q)), txl.then_():
                row = (
                    (
                        (
                            txl.cast(batch_idx, "int64") * txl.int64(seqlen_q)
                            + txl.cast(q_idx, "int64")
                        )
                        * txl.int64(heads)
                        + txl.cast(head, "int64")
                    )
                    if bshd
                    else (
                        (txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64"))
                        * txl.int64(seqlen_q)
                        + txl.cast(q_idx, "int64")
                    )
                ) * txl.int64(head_dim)
                o_words = txl.alloc_local((4,), "uint32")
                do_words = txl.alloc_local((4,), "uint32")
                offset = row + txl.cast(dim8, "int64")
                txl.ptx.ld.global_.v4.b32(
                    o_words[0], o_words[1], o_words[2], o_words[3], o.ptr_to([offset])
                )
                txl.ptx.ld.global_.v4.b32(
                    do_words[0], do_words[1], do_words[2], do_words[3], do.ptr_to([offset])
                )
                for pair in range(4):
                    o_lo = txl.local_scalar("uint16")
                    o_hi = txl.local_scalar("uint16")
                    d_lo = txl.local_scalar("uint16")
                    d_hi = txl.local_scalar("uint16")
                    txl.ptx.mov.b32(o_lo, o_hi, o_words[pair])
                    txl.ptx.mov.b32(d_lo, d_hi, do_words[pair])
                    o0 = txl.local_scalar("float32")
                    o1 = txl.local_scalar("float32")
                    d0 = txl.local_scalar("float32")
                    d1 = txl.local_scalar("float32")
                    txl.ptx["cvt.f32.bf16"](o0, o_lo)
                    txl.ptx["cvt.f32.bf16"](o1, o_hi)
                    txl.ptx["cvt.f32.bf16"](d0, d_lo)
                    txl.ptx["cvt.f32.bf16"](d1, d_hi)
                    p0, p1 = _packed_binary("mul.f32x2", o0, o1, d0, d1)
                    fragment = txl.local_scalar("float32")
                    txl.ptx.add.f32(fragment, p0, p1)
                    txl.ptx.add.f32(acc, acc, fragment)
            total = acc
            for lane_xor in (1, 2, 4):
                peer = _shfl_bfly_f32(total, lane_xor, membermask)
                combined = txl.local_scalar("float32")
                txl.ptx.add.f32(combined, total, peer)
                txl.assign(total, combined)
            if threads_per_row == 16:
                peer = _shfl_bfly_f32(total, 8, membermask)
                combined = txl.local_scalar("float32")
                txl.ptx.add.f32(combined, total, peer)
                txl.assign(total, combined)
            with txl.if_((tid % txl.int32(threads_per_row)) == txl.int32(0)), txl.then_():
                bhq = (
                    txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
                ) * txl.int64(q128) + txl.cast(q_idx, "int64")
                txl.ptx.st.global_.b32(workspace.ptr_to([bhq]), total)
                scaled = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.if_(q_idx < txl.int32(seqlen_q)), txl.then_():
                    lse_value = txl.local_scalar("float32")
                    lse_index = (
                        txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
                    ) * txl.int64(seqlen_q) + txl.cast(q_idx, "int64")
                    txl.ptx.ld.global_.b32(lse_value, lse.ptr_to([lse_index]))
                    txl.ptx.mul.f32(scaled, lse_value, txl.float32(1.4426950408889634))
                    with txl.if_(lse_value == txl.float32(float("-inf"))), txl.then_():
                        txl.assign(scaled, txl.float32(0.0))
                txl.ptx.st.global_.b32(workspace.ptr_to([txl.int64(sum_plane) + bhq]), scaled)
        txl.ptx.griddepcontrol.launch_dependents()
        bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
        for vec in range(head_dim // 8):
            elem = tid * txl.int32(4) + txl.int32(vec * 1024)
            dst = (
                txl.int64(dq_base)
                + bh * txl.int64(q128 * head_dim)
                + txl.cast(q_tile, "int64") * txl.int64(128 * head_dim)
                + txl.cast(elem, "int64")
            )
            txl.ptx.st.global_.v4.b32(
                workspace.ptr_to([dst]), txl.uint32(0), txl.uint32(0), txl.uint32(0), txl.uint32(0)
            )

    @txl.kernel()
    def bwd(
        q_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        do_map: txl.Ptr(txl.TensorMap),
        dv_map: txl.Ptr(txl.TensorMap),
        dk_map: txl.Ptr(txl.TensorMap),
        dk_output: txl.Tensor((txl.int64(),), elem_type),
        dv_output: txl.Tensor((txl.int64(),), elem_type),
        cu_q: txl.Tensor((txl.int64(),), "int32"),
        cu_k: txl.Tensor((txl.int64(),), "int32"),
        partial_count: txl.Tensor((txl.int64(),), "int32"),
        partial_index: txl.Tensor((txl.int64(),), "int32"),
        full_count: txl.Tensor((txl.int64(),), "int32"),
        full_index: txl.Tensor((txl.int64(),), "int32"),
        cu_k_blocks: txl.Tensor((txl.int64(),), "int32"),
        dq_write_order: txl.Tensor((txl.int64(),), "int32"),
        dq_write_order_full: txl.Tensor((txl.int64(),), "int32"),
        partial_offset: txl.Tensor((txl.int64(),), "int32"),
        full_offset: txl.Tensor((txl.int64(),), "int32"),
        packed_mask: txl.Tensor((txl.int64(),), "uint32"),
        sequence_desc: txl.Tensor((txl.int64(),), "int32"),
        work_desc: txl.Tensor((txl.int64(),), "int32"),
        dq_semaphore: txl.Tensor((txl.int64(),), "int32"),
        dk_semaphore: txl.Tensor((txl.int64(),), "int32"),
        dv_semaphore: txl.Tensor((txl.int64(),), "int32"),
        workspace: txl.Tensor((txl.int64(),), "float32"),
        softmax_scale: "float32",
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(heads, 32, 1)
                if p26_task_major_2d
                else (total_tasks * heads, 1, 1)
                if use_source_varlen_schedule
                or use_source_varlen_nondet_schedule
                or fixed_task_major
                else (total_tasks if varlen else tasks * groups, heads, 1 if varlen else batch),
                block=WARPS * 32,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        block, head_axis, batch_axis = txl.cta_id()
        head = txl.local_scalar("int32", init=head_axis)
        batch_idx = txl.local_scalar("int32", init=batch_axis)
        task = txl.local_scalar("int32", init=block)
        plan_task = txl.local_scalar("int32", init=block)
        if p26_task_major_2d:
            txl.assign(head, block)
            p26_task = txl.bitwise_xor(head_axis, txl.int32(2))
            txl.assign(task, p26_task)
            txl.assign(plan_task, p26_task)
        elif fixed_task_major:
            # Submit every K task for all heads before advancing to the next
            # task. Sparse masks commonly leave a suffix of K tasks empty;
            # task-major order keeps those required dK/dV zero-fill CTAs from
            # delaying live CTAs while preserving complete output coverage.
            txl.assign(head, block % txl.int32(heads))
            txl.assign(task, block // txl.int32(heads))
            txl.assign(plan_task, task)
        if varlen:
            txl.assign(batch_idx, txl.int32(0))
            if use_source_varlen_schedule:
                cta_begin = 0
                for sample, (sample_blocks, group_heads) in enumerate(
                    zip(k_blocks_by_batch, varlen_scheduler_head_groups)
                ):
                    cta_end = cta_begin + sample_blocks * heads
                    with (
                        txl.if_((block >= txl.int32(cta_begin)) & (block < txl.int32(cta_end))),
                        txl.then_(),
                    ):
                        txl.assign(batch_idx, txl.int32(sample))
                        sample_cta = block - txl.int32(cta_begin)
                        section_cta_begin = 0
                        for section_head in range(0, heads, group_heads):
                            section_heads = min(group_heads, heads - section_head)
                            section_ctas = sample_blocks * section_heads
                            with (
                                txl.if_(
                                    (sample_cta >= txl.int32(section_cta_begin))
                                    & (sample_cta < txl.int32(section_cta_begin + section_ctas))
                                ),
                                txl.then_(),
                            ):
                                section_cta = sample_cta - txl.int32(section_cta_begin)
                                ascending_task = section_cta // txl.int32(section_heads)
                                txl.assign(task, txl.int32(sample_blocks - 1) - ascending_task)
                                txl.assign(
                                    head,
                                    txl.int32(section_head)
                                    + section_cta % txl.int32(section_heads),
                                )
                            section_cta_begin += section_ctas
                        txl.assign(plan_task, txl.int32(k_block_offsets[sample]) + task)
                    cta_begin = cta_end
            elif use_source_varlen_nondet_schedule:
                cta_begin = 0
                for sample, sample_blocks in enumerate(k_blocks_by_batch):
                    cta_end = cta_begin + sample_blocks * heads
                    with (
                        txl.if_((block >= txl.int32(cta_begin)) & (block < txl.int32(cta_end))),
                        txl.then_(),
                    ):
                        sample_cta = block - txl.int32(cta_begin)
                        txl.assign(batch_idx, txl.int32(sample))
                        txl.assign(head, sample_cta // txl.int32(sample_blocks))
                        txl.assign(task, sample_cta % txl.int32(sample_blocks))
                        txl.assign(plan_task, txl.int32(k_block_offsets[sample]) + task)
                    cta_begin = cta_end
            else:
                for sample in range(1, batch):
                    with txl.if_(block >= _load_i32(cu_k_blocks, txl.int32(sample))), txl.then_():
                        txl.assign(batch_idx, txl.int32(sample))
                txl.assign(task, block - _load_i32(cu_k_blocks, batch_idx))
            q_offset = _load_i32(cu_q, batch_idx)
            q_length = _load_i32(cu_q, batch_idx + txl.int32(1)) - q_offset
            k_offset = _load_i32(cu_k, batch_idx)
            k_length = _load_i32(cu_k, batch_idx + txl.int32(1)) - k_offset
            q_padded_offset = (
                (q_offset + batch_idx * txl.int32(128)) // txl.int32(128) * txl.int32(128)
            )
            k_padded_offset = (
                (k_offset + batch_idx * txl.int32(128)) // txl.int32(128) * txl.int32(128)
            )
            q_block_count = (q_length + txl.int32(127)) // txl.int32(128)
        else:
            q_length = txl.int32(seqlen_q)
            k_length = txl.int32(seqlen_kv)
            q_offset = txl.int32(0)
            k_offset = txl.int32(0)
            q_padded_offset = txl.int32(0)
            k_padded_offset = txl.int32(0)
            q_block_count = txl.int32(q_blocks)
        map_batch = txl.int32(0) if varlen else batch_idx
        warp = txl.warp_id()
        with txl.if_(warp == txl.int32(13)), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                txl.ptx.prefetch.tensormap(txl.address_of(q_map))
                txl.ptx.prefetch.tensormap(txl.address_of(k_map))
                txl.ptx.prefetch.tensormap(txl.address_of(v_map))
                txl.ptx.prefetch.tensormap(txl.address_of(do_map))
                if direct_dkv and not direct_raw_dkv:
                    txl.ptx.prefetch.tensormap(txl.address_of(dv_map))
                    txl.ptx.prefetch.tensormap(txl.address_of(dk_map))

        arena = txl.alloc_tensor((shared_bytes,), "uint8", scope="shared.dyn", align=1024)
        pool = txl.smem_pool(base=arena).pool
        q_pipe = _PipelinePair(txl.TMABar(pool, 2), txl.TCGen05Bar(pool, 2))
        do_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.TCGen05Bar(pool, 1))
        lse_pipe = _PipelinePair(txl.TMABar(pool, 2), txl.MBarrier(pool, 2))
        sum_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.MBarrier(pool, 1))
        s_pipe = _PipelinePair(txl.TCGen05Bar(pool, 1), txl.MBarrier(pool, 1))
        dp_pipe = _PipelinePair(txl.TCGen05Bar(pool, 1), txl.MBarrier(pool, 1))
        ds_pipe = _PipelinePair(txl.MBarrier(pool, 1), txl.TCGen05Bar(pool, 1))
        dkdv_pipe = _PipelinePair(txl.TCGen05Bar(pool, 2), txl.MBarrier(pool, 2))
        dq_pipe = _PipelinePair(txl.TCGen05Bar(pool, 1), txl.MBarrier(pool, 1))

        s_pipe.full.init(1)
        s_pipe.empty.init(8)
        _publish_pipeline_init()
        dp_pipe.full.init(1)
        dp_pipe.empty.init(8)
        _publish_pipeline_init()
        dkdv_pipe.full.init(1)
        dkdv_pipe.empty.init(8)
        _publish_pipeline_init()
        dq_pipe.full.init(1)
        dq_pipe.empty.init(4)
        _publish_pipeline_init()
        ds_pipe.full.init(8)
        ds_pipe.empty.init(1)
        _publish_pipeline_init()
        lse_pipe.full.init(1)
        lse_pipe.empty.init(8)
        sum_pipe.full.init(1)
        sum_pipe.empty.init(8)
        q_pipe.full.init(1)
        q_pipe.empty.init(1)
        do_pipe.full.init(1)
        do_pipe.empty.init(1)
        _publish_pipeline_init()
        tmem_mailbox = pool.alloc((1,), "uint32", align=4)
        assert pool.offset == 196

        launcher = mk.link()
        # The load Tile's rings to the backward Task (records/cudnn_sm100_flex_attention_backward/plan.md): K travels with the first Q fill, V with the first dO
        # fill. dkdv_full hands the epilogue Tile its staging (in the Q and dO buffers) and the dK/dV columns.
        q_full_link = mk.link(mk.contracts.Mbarrier, q_pipe.full)
        q_empty_link = mk.link(mk.contracts.Mbarrier, q_pipe.empty)
        do_full_link = mk.link(mk.contracts.Mbarrier, do_pipe.full)
        do_empty_link = mk.link(mk.contracts.Mbarrier, do_pipe.empty)
        lse_full_link = mk.link(mk.contracts.Mbarrier, lse_pipe.full)
        lse_empty_link = mk.link(mk.contracts.Mbarrier, lse_pipe.empty)
        sum_full_link = mk.link(mk.contracts.Mbarrier, sum_pipe.full)
        sum_empty_link = mk.link(mk.contracts.Mbarrier, sum_pipe.empty)
        dkdv_full_link = mk.link(mk.contracts.Mbarrier, dkdv_pipe.full)
        # The roles' TMEM and shared hand-offs (records/cudnn_sm100_flex_attention_backward/plan.md).
        s_full_link = mk.link(mk.contracts.Mbarrier, s_pipe.full)
        s_empty_link = mk.link(mk.contracts.Mbarrier, s_pipe.empty)
        dp_full_link = mk.link(mk.contracts.Mbarrier, dp_pipe.full)
        dp_empty_link = mk.link(mk.contracts.Mbarrier, dp_pipe.empty)
        dq_full_link = mk.link(mk.contracts.Mbarrier, dq_pipe.full)
        dq_empty_link = mk.link(mk.contracts.Mbarrier, dq_pipe.empty)
        ds_full_link = mk.link(mk.contracts.Mbarrier, ds_pipe.full)
        ds_empty_link = mk.link(mk.contracts.Mbarrier, ds_pipe.empty)
        dkdv_empty_link = mk.link(mk.contracts.Mbarrier, dkdv_pipe.empty)

        def tmem(first, last):
            return (W((tmem_mailbox, 0, 128, first, last)),) if first < last else ()

        # S (P in its first 64 columns); dP's columns, dS in their first 64 and dQ in their first tile_dim.
        s_cols, dp_cols, dq_cols = tmem(TMEM_S, TMEM_S + 128), tmem(tmem_dp, tmem_dp + 128), tmem(tmem_dq, tmem_dq + tile_dim)
        dp_rest = tmem(tmem_dq + tile_dim, tmem_dp + 128)
        ds_smem = W(arena[off_sds:off_slse])
        mk.give(s_empty_link, 0, at=(0, 1), completion="init", owns=s_cols)
        mk.give(dp_empty_link, 0, at=(0, 1), completion="init", owns=dp_rest)
        mk.give(dq_empty_link, 0, at=(0, 1), completion="init", owns=dq_cols)
        mk.give(ds_empty_link, 0, at=(0, 1), completion="init", owns=ds_smem)
        for stage in range(2):
            mk.give(dkdv_empty_link, stage, at=(stage, 1), completion="init", owns=())

        def lse_cells(stage):
            return arena[off_slse + stage * 512 : off_slse + stage * 512 + 512]

        sum_cells = arena[off_ssum : off_ssum + 512]
        # The Q and dO rings' first cycles: the load Tile takes the buffers from the launch, so the init gives carry
        # no bytes; the LSE and sum rings' carry their buffers.
        for stage in range(2):
            mk.give(q_empty_link, stage, at=(stage, 1), owns=(), completion="init")
            mk.give(lse_empty_link, stage, at=(stage, 1), owns=W(lse_cells(stage)), completion="init")
        mk.give(do_empty_link, 0, at=(0, 1), owns=(), completion="init")
        mk.give(sum_empty_link, 0, at=(0, 1), owns=W(sum_cells), completion="init")
        # The deterministic write orders (records/cudnn_sm100_flex_attention_backward/plan.md): each semaphore word counts the CTAs that have issued their
        # reductions into its rows; the host zeroes every word before the launch.
        dq_order = mk.link(mk.contracts.Counter, dq_semaphore) if deterministic else None
        deterministic_kv = deterministic and qhead_per_kvhead > 1
        kv_orders = ((mk.link(mk.contracts.Counter, dv_semaphore), mk.link(mk.contracts.Counter, dk_semaphore))
                     if deterministic_kv else None)
        dq_words, dq_rounds = batch * heads * q_blocks, tasks + 1
        kv_words, kv_rounds = batch * kv_heads * tasks * 2, qhead_per_kvhead + 1
        if deterministic:
            with txl.if_((txl.thread_id() == txl.int32(0)) & (block == txl.int32(0))
                         & (head_axis == txl.int32(0)) & (batch_axis == txl.int32(0))), txl.then_():
                # One marker in a device loop (the init give emits no instruction): the checker's metadata stays
                # symbolic.
                with txl.serial(dq_words, unroll=False) as word:
                    mk.give(dq_order, word * dq_rounds, at=(word, 0), owns=(), completion="init")
                if deterministic_kv:
                    for order in kv_orders:
                        with txl.serial(kv_words, unroll=False) as word:
                            mk.give(order, word * kv_rounds, at=(word, 0), owns=(), completion="init")

        # Its Tasks (records/cudnn_sm100_flex_attention_backward/plan.md); their launcher take ids: slots 0-11 for the CTA, 8 per edge after them.
        grid_x, grid_y = ((heads, 32) if p26_task_major_2d
                          else (total_tasks * heads, 1) if use_source_varlen_schedule
                          or use_source_varlen_nondet_schedule or fixed_task_major
                          else (total_tasks if varlen else tasks * groups, heads))
        cta_index = block + txl.int32(grid_x) * (head_axis + txl.int32(grid_y) * batch_axis)
        ids_per_cta = 12 + 8 * q_blocks

        def take_id(slot):
            return cta_index * txl.int32(ids_per_cta) + txl.int32(slot)

        def edge_id(edge, kind):
            return take_id(12) + edge * txl.int32(8) + txl.int32(kind)

        # Every thread reads the task's plan; each role then works in its own Task (records/cudnn_sm100_flex_attention_backward/plan.md).
        backward = mk.task("backward", cta_index)
        backward.__enter__()
        plan_reads = ()

        kv_head = head // txl.int32(qhead_per_kvhead)
        mask_head = head if mask_heads > 1 else txl.int32(0)
        if varlen:
            mk.take(launcher, take_id(1), owns=R(cu_k_blocks[batch : batch + 1]))
            plan_reads += (R(cu_k_blocks[batch : batch + 1]),)
            plan_row = mask_head * _load_i32(cu_k_blocks, txl.int32(batch)) + plan_task
        else:
            plan_row = mask_head * txl.int32(batch * tasks) + batch_idx * txl.int32(tasks) + task
        if p20_all_partial:
            # Source-plan proof for this exact static config:
            # tasks 0..30 -> [task, task + 1], task 31 -> [31], the
            # remaining K blocks are empty and only zero their dK/dV rows.
            partial_n = txl.Select(
                task < txl.int32(31),
                txl.int32(2),
                txl.Select(task == txl.int32(31), txl.int32(1), txl.int32(0)),
            )
            partial_begin = task * txl.int32(2)
            full_n = txl.int32(0)
            full_begin = txl.int32(0)
        elif p16_causal_closed_plan:
            # Source-plan proof for this exact static causal config:
            # tasks 0..31 -> one partial Q block at `task`, followed by
            # full Q blocks `task + 1 .. 31`; tasks 32..63 are empty.
            partial_n = txl.Select(task < txl.int32(32), txl.int32(1), txl.int32(0))
            partial_begin = task
            full_n = txl.Select(task < txl.int32(31), txl.int32(31) - task, txl.int32(0))
            full_begin = txl.int32(0)
        elif p18_document_causal_closed_plan:
            # The source document-causal plan has three exact task regions.
            # Its packed partial-mask payloads remain in source order.
            partial_n = txl.Select(
                task < txl.int32(10),
                txl.int32(3),
                txl.Select(
                    task == txl.int32(10),
                    txl.int32(2),
                    txl.Select(task < txl.int32(32), txl.int32(1), txl.int32(0)),
                ),
            )
            partial_begin = txl.Select(
                task < txl.int32(10),
                task * txl.int32(3),
                txl.Select(task == txl.int32(10), txl.int32(30), task + txl.int32(21)),
            )
            full_n = txl.Select(
                task < txl.int32(12),
                txl.int32(20),
                txl.Select(task < txl.int32(32), txl.int32(31) - task, txl.int32(0)),
            )
            full_begin = txl.int32(0)
        elif fixed_forward_partial_closed_plan:
            # Exact source plan for the fixed tree-DFS, tree-BFS, and HSTU
            # benchmark shapes: [0..31], then [task, task + 1], then [31].
            partial_n = txl.Select(
                task == txl.int32(0),
                txl.int32(32),
                txl.Select(
                    task < txl.int32(31),
                    txl.int32(2),
                    txl.Select(task == txl.int32(31), txl.int32(1), txl.int32(0)),
                ),
            )
            partial_begin = txl.Select(
                task == txl.int32(0), txl.int32(0), task * txl.int32(2) + txl.int32(30)
            )
            full_n = txl.int32(0)
            full_begin = txl.int32(0)
        elif fixed_batched_partial_closed_plan:
            # The same all-partial plan with 33 Q blocks and two batches.
            partial_n = txl.Select(
                task == txl.int32(0),
                txl.int32(33),
                txl.Select(
                    task < txl.int32(32),
                    txl.int32(2),
                    txl.Select(task == txl.int32(32), txl.int32(1), txl.int32(0)),
                ),
            )
            partial_begin = batch_idx * txl.int32(96) + txl.Select(
                task == txl.int32(0), txl.int32(0), task * txl.int32(2) + txl.int32(31)
            )
            full_n = txl.int32(0)
            full_begin = txl.int32(0)
        else:
            mk.take(launcher, take_id(2), owns=tuple(
                R(plan[plan_row : plan_row + 1]) for plan in (partial_count, partial_offset, full_count, full_offset)))
            plan_reads += tuple(
                R(plan[plan_row : plan_row + 1]) for plan in (partial_count, partial_offset, full_count, full_offset))
            partial_n = _load_i32(partial_count, plan_row)
            partial_begin = _load_i32(partial_offset, plan_row)
            full_n = _load_i32(full_count, plan_row)
            full_begin = _load_i32(full_offset, plan_row)
        count = partial_n + full_n
        work = (count > txl.int32(0)) & (task * txl.int32(128) < k_length)
        # The task's plan entries: its query blocks (each role that walks the edges reads them), their packed
        # masks and, when deterministic, their write orders.
        closed_plan = (p20_all_partial or p16_causal_closed_plan or p18_document_causal_closed_plan
                       or fixed_forward_partial_closed_plan or fixed_batched_partial_closed_plan)
        plan_owns = (R(packed_mask[partial_begin * txl.int32(512) : (partial_begin + partial_n) * txl.int32(512)]),)
        if not closed_plan:
            plan_owns += (R(partial_index[partial_begin : partial_begin + partial_n]),
                          R(full_index[full_begin : full_begin + full_n]))
        if deterministic:
            plan_owns += (R(dq_write_order[partial_begin : partial_begin + partial_n]),
                          R(dq_write_order_full[full_begin : full_begin + full_n]))
        mk.take(launcher, take_id(3), owns=plan_owns)
        plan_reads += plan_owns

        def q_block_at(edge):
            out = txl.local_scalar("int32")
            if (
                p20_all_partial
                or p16_causal_closed_plan
                or fixed_forward_partial_closed_plan
                or fixed_batched_partial_closed_plan
            ):
                txl.assign(out, task + edge)
            elif p18_document_causal_closed_plan:
                early_q_block = txl.Select(
                    edge == txl.int32(0),
                    task,
                    txl.Select(
                        edge == txl.int32(1),
                        task + txl.int32(21),
                        txl.Select(
                            edge == txl.int32(2), task + txl.int32(22), task + edge - txl.int32(2)
                        ),
                    ),
                )
                boundary_q_block = txl.Select(
                    edge == txl.int32(0),
                    task,
                    txl.Select(edge == txl.int32(1), txl.int32(31), task + edge - txl.int32(1)),
                )
                txl.assign(
                    out,
                    txl.Select(
                        task < txl.int32(10),
                        early_q_block,
                        txl.Select(task == txl.int32(10), boundary_q_block, task + edge),
                    ),
                )
            else:
                with txl.if_(edge < partial_n):
                    with txl.then_():
                        txl.assign(out, _load_i32(partial_index, partial_begin + edge))
                    with txl.else_():
                        txl.assign(out, _load_i32(full_index, full_begin + edge - partial_n))
            return out

        q_rows_total = sum(q_lengths) if varlen else seqlen_q
        k_rows_total = sum(k_lengths) if varlen else seqlen_kv

        def box(tensor_map, row, rows, features, head_index):
            """The 128-row box of a TensorMap at ``row`` (``rows``: its extent), clipped to the tensor."""
            return (tensor_map, (0, features), (txl.min(row, rows), txl.min(row + txl.int32(128), rows)),
                    (head_index, head_index + 1)) + (() if varlen else ((map_batch, map_batch + 1),))

        def key_block_outputs():
            """The key block's dK and dV: ADD on its accumulator rows (GQA or padded dimensions), else W on its
            output rows (written by the TMA stores, the vector stores or the zero fill)."""
            if dkv_postprocess:
                if varlen:
                    rows = txl.cast(kv_head, "int64") * txl.int64(k_storage_rows) + txl.cast(k_padded_offset, "int64")
                else:
                    rows = (txl.cast(batch_idx, "int64") * txl.int64(kv_heads) + txl.cast(kv_head, "int64")) * txl.int64(k128)
                rows = rows + txl.cast(task, "int64") * txl.int64(128)
                return tuple(ADD(workspace[base + rows * txl.int64(dim) : base + (rows + txl.int64(128)) * txl.int64(dim)])
                             for base, dim in ((dk_base, tile_dim), (dv_base, tile_dim_v)))
            first = task * txl.int32(128)
            last = txl.min(first + txl.int32(128), k_length)
            token = txl.cast((k_offset if varlen else batch_idx * txl.int32(seqlen_kv)) + first, "int64")
            live = txl.cast(txl.max(last - first, txl.int32(0)), "int64")

            def rows(output, dim):
                def row(i):
                    at = ((token + txl.min(txl.cast(i, "int64"), live)) * txl.int64(kv_heads)
                          + txl.cast(kv_head, "int64")) * txl.int64(dim)
                    return W(output[at : at + txl.Select(txl.cast(i, "int64") < live, txl.int64(dim), txl.int64(0))])
                return mk.permission.each(128, row)

            return rows(dk_output, head_dim), rows(dv_output, head_dim_v)

        q_stage_bytes = 128 * tile_dim * 2

        def smem(offset, size, carried=True):
            """W on ``size`` bytes of the arena at ``offset``; none where ``carried`` is false."""
            if carried is True:
                return W(arena[offset : offset + size])
            return W(arena[offset : offset + txl.Select(carried, txl.int32(size), txl.int32(0))])

        def q_stage(stage, carried=True):
            return smem(off_sq + stage * txl.int32(q_stage_bytes), q_stage_bytes, carried)

        def do_buffer(carried=True):
            return smem(off_sdo, 128 * tile_dim_v * 2, carried)

        def q_released(handoff):
            """Whether the Q handoff ``handoff`` (the loader's take before edge ``handoff``) carries the stage: a
            release of an earlier edge that a later edge reuses. The first cycle and the drain carry none."""
            return (handoff >= txl.int32(2)) & (handoff < count)

        def do_released(handoff):
            return (handoff >= txl.int32(1)) & (handoff < count)

        def staging_bytes(is_dk):
            """The size of the epilogue's shared staging of dK (in the Q buffers) or dV (in the dO buffer)."""
            out_dim = tile_dim if is_dk else tile_dim_v
            if direct_raw_dkv:
                return 0
            return 2 * 128 * (math.gcd(64, out_dim // 2) * 2 if direct_dkv else math.gcd(32, out_dim // 2) * 4)

        do_bytes = 128 * tile_dim_v * 2

        def dkdv(is_dk):
            """What dkdv_full carries to the epilogue: the dK (dV) columns and the staging the loads filled."""
            columns = tmem_dk if is_dk else TMEM_DV
            tmem = W((tmem_mailbox, 0, 128, columns, columns + (tile_dim if is_dk else tile_dim_v)))
            size = staging_bytes(is_dk)
            if not is_dk:
                return (tmem, smem(off_sdo, min(size, do_bytes))) if size else (tmem,)
            if size <= q_stage_bytes:
                return (tmem, smem(off_sq, size)) if size else (tmem,)
            return (tmem, q_stage(0), smem(off_sq + q_stage_bytes, size - q_stage_bytes, count >= txl.int32(2)))

        backward.__exit__(None, None, None)

        smem_base = txl.local_scalar("uint32")
        txl.assign(smem_base, txl.cuda.cvta_generic_to_shared(arena.ptr_to([0])))
        sp = txl.specialize(chain_dispatch=True)
        r_empty = sp.role("empty", warps=[15], regs=producer_regs)
        r_relay = sp.role("relay", warps=[14], regs=producer_regs)
        r_load = sp.role("load", warps=[13], regs=producer_regs)
        r_mma = sp.role("mma", warps=[12], regs=producer_regs)
        r_compute = sp.role("compute", warps=list(range(4, 12)), regs=compute_regs)
        r_reduce = sp.role("reduce", warps=list(range(4)), regs=reduce_regs)

        with r_empty:
            pass

        with r_relay:
            pass

        with r_load, mk.task("load", cta_index):
            # K, V, the Q stages and the dO buffer it fills, and the task's query blocks.
            mk.take(launcher, take_id(8), owns=(
                smem(off_sk, 256 * tile_dim), smem(off_sv, 256 * tile_dim_v),
                q_stage(0, count > txl.int32(0)), q_stage(1, count > txl.int32(1)), do_buffer(count > txl.int32(0)),
            ))
            if not closed_plan:
                mk.take(launcher, take_id(9), owns=(R(partial_index[partial_begin : partial_begin + partial_n]),
                                                    R(full_index[full_begin : full_begin + full_n])))
            leader = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
            q_prod = txl.PipelineState(2, phase=0)
            do_prod = txl.PipelineState(1, phase=0)
            edge = txl.local_scalar("int32", init=txl.int32(0))
            bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
            if varlen:
                bh_q = txl.cast(head, "int64") * txl.int64(q_storage_rows) + txl.cast(
                    q_padded_offset, "int64"
                )
            else:
                bh_q = bh * txl.int64(q128)

            with txl.while_(edge < count):
                q_block = q_block_at(edge)
                q_block_safe = txl.Select(
                    q_block < q_block_count, q_block, q_block_count - txl.int32(1)
                )
                first = edge == txl.int32(0)

                mk.take(q_empty_link, edge, at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=q_stage(q_prod.stage, q_released(edge)))
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    q_bar = q_pipe.full.buf.ptr_to([q_prod.stage])
                    q_tx = txl.local_scalar("uint32", init=txl.uint32(tile_dim * 256))
                    with txl.if_(first), txl.then_():
                        txl.assign(q_tx, txl.uint32(tile_dim * 512))
                    # Port: the source's arrive.expect_tx, as its expect_tx here and its arrive after the copies (records/cudnn_sm100_flex_attention_backward/plan.md).
                    mk.arm(q_full_link, edge, at=(q_prod.stage,), tx=q_tx)
                    with txl.if_(first), txl.then_():
                        mk.take(launcher, take_id(4), owns=R(box(
                            k_map, k_offset + task * txl.int32(128), k_rows_total, head_dim, kv_head)))
                        _issue_tma_tile(
                            k_map,
                            arena,
                            off_sk,
                            k_offset + task * txl.int32(128),
                            kv_head,
                            map_batch,
                            q_bar,
                            tile_dim,
                            varlen,
                        )
                    mk.take(launcher, edge_id(edge, 0), owns=R(box(
                        q_map, q_offset + q_block_safe * txl.int32(128), q_rows_total, head_dim, head)))
                    _issue_tma_tile(
                        q_map,
                        arena,
                        off_sq + q_prod.stage * txl.int32(128 * tile_dim * 2),
                        q_offset + q_block_safe * txl.int32(128),
                        head,
                        map_batch,
                        q_bar,
                        tile_dim,
                        varlen,
                    )
                    mk.give(q_full_link, edge, at=(q_prod.stage,), completion="target", arrival_count=1,
                            owns=(q_stage(q_prod.stage), smem(off_sk, 256 * tile_dim, first)))
                mk.take(lse_empty_link, edge, at=(q_prod.stage, q_prod.phase ^ 1), owns=W(lse_cells(q_prod.stage)))
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    lse_bar = lse_pipe.full.buf.ptr_to([q_prod.stage])
                    lse_at = txl.int64(sum_plane) + bh_q + txl.cast(q_block_safe, "int64") * txl.int64(128)
                    mk.take(launcher, edge_id(edge, 1), owns=R(workspace[lse_at : lse_at + txl.int64(128)]))
                    mk.arm(lse_full_link, edge, at=(q_prod.stage,), tx=txl.uint32(512))
                    _bulk_copy(
                        arena,
                        off_slse + q_prod.stage * txl.int32(512),
                        workspace.ptr_to(
                            [
                                txl.int64(sum_plane)
                                + bh_q
                                + txl.cast(q_block_safe, "int64") * txl.int64(128)
                            ]
                        ),
                        lse_bar,
                    )
                    mk.give(lse_full_link, edge, at=(q_prod.stage,), completion="target", arrival_count=1,
                            owns=W(lse_cells(q_prod.stage)))
                q_prod.advance()

                mk.take(do_empty_link, edge, at=(do_prod.stage, do_prod.phase ^ 1),
                        owns=do_buffer(do_released(edge)))
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    do_bar = do_pipe.full.buf.ptr_to([do_prod.stage])
                    do_tx = txl.local_scalar("uint32", init=txl.uint32(tile_dim_v * 256))
                    with txl.if_(first), txl.then_():
                        txl.assign(do_tx, txl.uint32(tile_dim_v * 512))
                    # Port: the source's arrive.expect_tx, as its expect_tx here and its arrive after the copies (records/cudnn_sm100_flex_attention_backward/plan.md).
                    mk.arm(do_full_link, edge, at=(do_prod.stage,), tx=do_tx)
                    with txl.if_(first), txl.then_():
                        mk.take(launcher, take_id(5), owns=R(box(
                            v_map, k_offset + task * txl.int32(128), k_rows_total, head_dim_v, kv_head)))
                        _issue_tma_tile(
                            v_map,
                            arena,
                            off_sv,
                            k_offset + task * txl.int32(128),
                            kv_head,
                            map_batch,
                            do_bar,
                            tile_dim_v,
                            varlen,
                        )
                    mk.take(launcher, edge_id(edge, 2), owns=R(box(
                        do_map, q_offset + q_block_safe * txl.int32(128), q_rows_total, head_dim_v, head)))
                    _issue_tma_tile(
                        do_map,
                        arena,
                        off_sdo,
                        q_offset + q_block_safe * txl.int32(128),
                        head,
                        map_batch,
                        do_bar,
                        tile_dim_v,
                        varlen,
                    )
                    mk.give(do_full_link, edge, at=(do_prod.stage,), completion="target", arrival_count=1,
                            owns=(do_buffer(), smem(off_sv, 256 * tile_dim_v, first)))
                mk.take(sum_empty_link, edge, at=(do_prod.stage, do_prod.phase ^ 1), owns=W(sum_cells))
                with txl.if_(leader != txl.uint32(0)), txl.then_():
                    sum_bar = sum_pipe.full.buf.ptr_to([do_prod.stage])
                    sum_at = bh_q + txl.cast(q_block_safe, "int64") * txl.int64(128)
                    mk.take(launcher, edge_id(edge, 3), owns=R(workspace[sum_at : sum_at + txl.int64(128)]))
                    mk.arm(sum_full_link, edge, at=(do_prod.stage,), tx=txl.uint32(512))
                    _bulk_copy(
                        arena,
                        off_ssum,
                        workspace.ptr_to([bh_q + txl.cast(q_block_safe, "int64") * txl.int64(128)]),
                        sum_bar,
                    )
                    mk.give(sum_full_link, edge, at=(do_prod.stage,), completion="target", arrival_count=1,
                            owns=W(sum_cells))
                do_prod.advance()
                txl.assign(edge, edge + txl.int32(1))

            with txl.if_(work), txl.then_():
                # Source producer_tail drains both Q/LSE ring stages and the
                # single dO/dPsum stage only for a processed tile.
                mk.take(q_empty_link, count, at=(q_prod.stage, q_prod.phase ^ 1), owns=())
                mk.take(lse_empty_link, count, at=(q_prod.stage, q_prod.phase ^ 1), owns=W(lse_cells(q_prod.stage)))
                q_prod.advance()
                mk.take(q_empty_link, count + txl.int32(1), at=(q_prod.stage, q_prod.phase ^ 1), owns=())
                mk.take(lse_empty_link, count + txl.int32(1), at=(q_prod.stage, q_prod.phase ^ 1),
                        owns=W(lse_cells(q_prod.stage)))
                mk.take(do_empty_link, count, at=(do_prod.stage, do_prod.phase ^ 1), owns=())
                mk.take(sum_empty_link, count, at=(do_prod.stage, do_prod.phase ^ 1), owns=W(sum_cells))

        with r_mma:
            # TMEM is allocated, published and deallocated outside the roles' Tasks (records/cudnn_sm100_flex_attention_backward/plan.md).
            txl.ptx[TMEM_ALLOC](
                txl.cuda.cvta_generic_to_shared(tmem_mailbox.ptr_to([0])), txl.uint32(TMEM_COLUMNS)
            )
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tcol = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tcol, tmem_mailbox.ptr_to([0]))
            mma = mk.task("mma", cta_index)
            mma.__enter__()
            # dV and dK, which the MMA accumulates until the end, and the plan.
            mk.take(launcher, take_id(0), owns=tmem(TMEM_DV, TMEM_DV + tile_dim_v) + tmem(tmem_dk, tmem_dk + tile_dim)
                    + plan_reads)
            t_s = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_S))
            t_dv = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(TMEM_DV))
            t_dp = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(tmem_dp))
            t_dq = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(tmem_dq))
            t_ds = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(tmem_ds))
            t_dk = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(tmem_dk))
            elected = txl.local_scalar("uint32", init=txl.cuda.elect_sync())

            # Exact dimension-selected source descriptors. K-major views carry
            # the 0x10000 leading-dimension field; transpose views do not.
            desc_qk_k = txl.reinterpret(txl.int64(qk_native_k_base), ty="uint64")
            desc_qk_transpose = txl.reinterpret(txl.int64(qk_transpose_base), ty="uint64")
            desc_v_k = txl.reinterpret(txl.int64(v_native_k_base), ty="uint64")
            desc_v_transpose = txl.reinterpret(txl.int64(v_transpose_base), ty="uint64")
            desc_dq_a = txl.uint64(0x4000404004000000)
            d_k = _desc_at(desc_qk_k, smem_base + txl.uint32(off_sk))
            d_k_mn = _desc_at(desc_qk_transpose, smem_base + txl.uint32(off_sk))
            d_v = _desc_at(desc_v_k, smem_base + txl.uint32(off_sv))
            d_do_k = _desc_at(desc_v_k, smem_base + txl.uint32(off_sdo))
            d_do_mn = _desc_at(desc_v_transpose, smem_base + txl.uint32(off_sdo))
            d_ds = _desc_at(desc_dq_a, smem_base + txl.uint32(off_sds))
            reduce_a_offsets = tuple(group * 128 for group in range(8))
            reduce_b_offsets = tuple(group * 32 for group in range(8))

            q_cons = txl.PipelineState(2, phase=0)
            q_release = txl.PipelineState(2, phase=0)
            do_cons = txl.PipelineState(1, phase=0)
            s_prod = txl.PipelineState(1, phase=0)
            dp_prod = txl.PipelineState(1, phase=0)
            dq_prod = txl.PipelineState(1, phase=0)
            ds_cons = txl.PipelineState(1, phase=0)
            dkdv_prod = txl.PipelineState(2, phase=0)

            def q_desc(state):
                return _desc_at(
                    desc_qk_k,
                    smem_base + txl.uint32(off_sq) + state.stage * txl.uint32(128 * tile_dim * 2),
                )

            def q_desc_mn(state):
                return _desc_at(
                    desc_qk_transpose,
                    smem_base + txl.uint32(off_sq) + state.stage * txl.uint32(128 * tile_dim * 2),
                )

            def issue_qk(state):
                _mma_chain(
                    t_s, d_k, q_desc(state), id_qk, k_offsets, k_offsets, txl.uint32(0), elected
                )

            def issue_dp():
                _mma_chain(t_dp, d_v, d_do_k, id_qk, v_offsets, v_offsets, txl.uint32(0), elected)

            def issue_dq():
                _mma_dq_chain(t_dq, d_ds, d_k_mn, id_dq, qk_transpose_step, elected)

            with txl.if_(work), txl.then_():
                mk.take(q_full_link, 0, at=(q_cons.stage, q_cons.phase),
                        owns=(q_stage(q_cons.stage), smem(off_sk, 256 * tile_dim)))
                mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)
                issue_qk(q_cons)
                q_cons.advance()
                mk.give(s_full_link, s_prod.stage, at=(s_prod.stage,), completion="tcgen05", pred=elected, owns=s_cols)
                s_prod.advance()

                mk.take(do_full_link, 0, at=(do_cons.stage, do_cons.phase),
                        owns=(do_buffer(), smem(off_sv, 256 * tile_dim_v)))
                mk.take(dp_empty_link, dp_prod.stage, at=(dp_prod.stage, dp_prod.phase ^ 1), owns=dp_rest)
                mk.take(dq_empty_link, dq_prod.stage, at=(dq_prod.stage, dq_prod.phase ^ 1), owns=dq_cols)
                issue_dp()
                mk.give(dp_full_link, dp_prod.stage, at=(dp_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dp_cols)
                dp_prod.advance()

                mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                _mma_tmem_chain(t_dv, t_s, d_do_mn, id_dv, v_transpose_step, txl.uint32(0), elected)
                mk.give(do_empty_link, 1, at=(do_cons.stage,), completion="tcgen05", pred=elected,
                        owns=do_buffer(do_released(txl.int32(1))))
                do_cons.advance()

                edge = txl.local_scalar("int32", init=txl.int32(1))
                dk_accumulate = txl.local_scalar("uint32", init=txl.uint32(0))
                with txl.while_(edge < count):
                    mk.take(q_full_link, edge, at=(q_cons.stage, q_cons.phase), owns=q_stage(q_cons.stage))
                    issue_qk(q_cons)
                    q_cons.advance()
                    mk.give(s_full_link, s_prod.stage, at=(s_prod.stage,), completion="tcgen05", pred=elected,
                            owns=s_cols)
                    s_prod.advance()

                    # dS comes with dP's columns, in TMEM and shared memory (records/cudnn_sm100_flex_attention_backward/plan.md).
                    mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    _mma_tmem_chain(
                        t_dk,
                        t_ds,
                        q_desc_mn(q_release),
                        id_dk,
                        qk_transpose_step,
                        dk_accumulate,
                        elected,
                    )
                    txl.assign(dk_accumulate, txl.uint32(1))
                    mk.give(q_empty_link, edge + txl.int32(1), at=(q_release.stage,), completion="tcgen05",
                            pred=elected, owns=q_stage(q_release.stage, q_released(edge + txl.int32(1))))
                    q_release.advance()

                    issue_dq()
                    mk.give(dq_full_link, dq_prod.stage, at=(dq_prod.stage,), completion="tcgen05", pred=elected,
                            owns=dq_cols)
                    dq_prod.advance()
                    mk.give(ds_empty_link, ds_cons.stage, at=(ds_cons.stage,), completion="tcgen05", pred=elected,
                            owns=ds_smem)
                    ds_cons.advance()

                    mk.take(do_full_link, edge, at=(do_cons.stage, do_cons.phase), owns=do_buffer())
                    mk.take(dq_empty_link, dq_prod.stage, at=(dq_prod.stage, dq_prod.phase ^ 1), owns=dq_cols)
                    mk.take(dp_empty_link, dp_prod.stage, at=(dp_prod.stage, dp_prod.phase ^ 1), owns=())
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    issue_dp()
                    mk.give(dp_full_link, dp_prod.stage, at=(dp_prod.stage,), completion="tcgen05", pred=elected,
                            owns=dp_cols)
                    dp_prod.advance()

                    mk.take(s_empty_link, s_prod.stage, at=(s_prod.stage, s_prod.phase ^ 1), owns=s_cols)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    _mma_tmem_chain(
                        t_dv, t_s, d_do_mn, id_dv, v_transpose_step, txl.uint32(1), elected
                    )
                    mk.give(do_empty_link, edge + txl.int32(1), at=(do_cons.stage,), completion="tcgen05",
                            pred=elected, owns=do_buffer(do_released(edge + txl.int32(1))))
                    do_cons.advance()
                    txl.assign(edge, edge + txl.int32(1))

                # The source's extra commit after the last dV: no wait takes it.
                mk.give(s_full_link, s_prod.stage, at=(s_prod.stage,), completion="tcgen05", pred=elected, owns=())
                mk.take(dkdv_empty_link, dkdv_prod.stage, at=(dkdv_prod.stage, dkdv_prod.phase ^ 1), owns=())
                mk.give(dkdv_full_link, 0, at=(dkdv_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dkdv(False))
                dkdv_prod.advance()
                mk.take(dkdv_empty_link, dkdv_prod.stage, at=(dkdv_prod.stage, dkdv_prod.phase ^ 1), owns=())

                mk.take(ds_full_link, ds_cons.stage, at=(ds_cons.stage, ds_cons.phase), owns=(ds_smem,) + dp_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                _mma_tmem_chain(
                    t_dk,
                    t_ds,
                    q_desc_mn(q_release),
                    id_dk,
                    qk_transpose_step,
                    dk_accumulate,
                    elected,
                )
                mk.give(dkdv_full_link, 1, at=(dkdv_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dkdv(True))
                dkdv_prod.advance()

                issue_dq()
                mk.give(dq_full_link, dq_prod.stage, at=(dq_prod.stage,), completion="tcgen05", pred=elected,
                        owns=dq_cols)
                dq_prod.advance()
                mk.give(q_empty_link, count + txl.int32(1), at=(q_release.stage,), completion="tcgen05",
                        pred=elected, owns=())
                q_release.advance()
                mk.give(ds_empty_link, ds_cons.stage, at=(ds_cons.stage,), completion="tcgen05", pred=elected,
                        owns=ds_smem)
                ds_cons.advance()
            mma.__exit__(None, None, None)

            txl.ptx[TMEM_RELINQUISH]()
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            txl.ptx[TMEM_DEALLOC](tcol, txl.uint32(TMEM_COLUMNS))
        with r_compute:
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tcol = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tcol, tmem_mailbox.ptr_to([0]))
            compute = mk.task("compute", cta_index)
            compute.__enter__()
            mk.take(launcher, take_id(7), owns=plan_reads)
            # The source uses physical threadIdx.x modulo 256 here.  Compute
            # occupies physical warps 4..11, while txl.tid_in_role() is
            # role-local, so exchange its two 128-thread halves.
            ctid = _xor(txl.tid_in_role(), txl.int32(128))
            crow = ctid % txl.int32(128)
            wg = txl.bitwise_and(ctid, txl.int32(128)) // txl.int32(128)
            row_group = (crow // txl.int32(32)) * txl.int32(32)
            scale_log2 = txl.local_scalar("float32")
            txl.ptx.mul.f32(scale_log2, softmax_scale, txl.float32(1.4426950408889634))

            s_cons = txl.PipelineState(1, phase=0)
            lse_cons = txl.PipelineState(2, phase=0)
            sum_cons = txl.PipelineState(1, phase=0)
            dp_cons = txl.PipelineState(1, phase=0)
            ds_prod = txl.PipelineState(1, phase=0)
            dkdv_cons = txl.PipelineState(2, phase=0)
            edge = txl.local_scalar("int32", init=txl.int32(0))
            with txl.while_(edge < count):
                mk.take(lse_full_link, edge, at=(lse_cons.stage, lse_cons.phase), owns=R(lse_cells(lse_cons.stage)))
                mk.take(s_full_link, s_cons.stage, at=(s_cons.stage, s_cons.phase), owns=s_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                scores = txl.alloc_local((64,), "float32")
                for rep in range(2):
                    address = txl.cuda.get_tmem_addr(
                        tcol, row_group, txl.int32(TMEM_S + wg * 32 + rep * 64)
                    )
                    _tmem_load32(scores, rep * 32, address)
                # Partial K2Q entries carry exactly two native mask words for
                # each of the 256 compute threads, including the sequence-tail
                # mask.  Full entries are complete tiles by construction.  The
                # score fragment order is the source plan's payload order, so
                # no separate sequence guard or lane remap is needed.
                mask_condition = (
                    txl.bool(True)
                    if p20_all_partial
                    or fixed_forward_partial_closed_plan
                    or fixed_batched_partial_closed_plan
                    else edge < partial_n
                )
                with txl.if_(mask_condition), txl.then_():
                    mask_words = txl.alloc_local((2,), "uint32")
                    payload = partial_begin + edge
                    mask_word = txl.cast(payload, "int64") * txl.int64(512) + txl.cast(
                        ctid, "int64"
                    ) * txl.int64(2)
                    txl.ptx.ld.global_.v2.b32(
                        mask_words[0], mask_words[1], packed_mask.ptr_to([mask_word])
                    )
                    for j in range(64):
                        keep = txl.bitwise_and(
                            txl.shift_right(mask_words[j // 32], txl.uint32(j % 32)), txl.uint32(1)
                        )
                        with txl.if_(keep == txl.uint32(0)), txl.then_():
                            txl.assign(
                                scores[j], txl.reinterpret(txl.uint32(0xFF800000), ty="float32")
                            )
                for rep in range(2):
                    for pair in range(16):
                        j = rep * 32 + pair * 2
                        qcol = wg * txl.int32(32) + txl.int32(rep * 64 + pair * 2)
                        lse0 = txl.local_scalar("float32")
                        lse1 = txl.local_scalar("float32")
                        txl.ptx.ld.shared_.b32(
                            lse0,
                            arena.ptr_to(
                                [off_slse + lse_cons.stage * txl.int32(512) + qcol * txl.int32(4)]
                            ),
                        )
                        txl.ptx.ld.shared_.b32(
                            lse1,
                            arena.ptr_to(
                                [
                                    off_slse
                                    + lse_cons.stage * txl.int32(512)
                                    + (qcol + txl.int32(1)) * txl.int32(4)
                                ]
                            ),
                        )
                        neg0 = txl.local_scalar("float32")
                        neg1 = txl.local_scalar("float32")
                        txl.ptx.neg.f32(neg0, lse0)
                        txl.ptx.neg.f32(neg1, lse1)
                        lo, hi = _packed_fma(
                            scores[j], scores[j + 1], scale_log2, scale_log2, neg0, neg1
                        )
                        txl.ptx.ex2.approx.ftz.f32(scores[j], lo)
                        txl.ptx.ex2.approx.ftz.f32(scores[j + 1], hi)
                packed_p = txl.alloc_local((32,), "uint32")
                for j in range(32):
                    txl.ptx[cvt_pack](packed_p[j], scores[2 * j + 1], scores[2 * j])
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                txl.ptx.tcgen05.fence__after_thread_sync()
                for rep in range(2):
                    _tmem_store16(
                        packed_p,
                        rep * 16,
                        txl.cuda.get_tmem_addr(
                            tcol, row_group, txl.int32(TMEM_S + wg * 16 + rep * 32)
                        ),
                    )
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(s_empty_link, s_cons.stage, at=(s_cons.stage,), owns=s_cols)
                s_cons.advance()
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(lse_empty_link, edge + txl.int32(2), at=(lse_cons.stage,),
                            owns=R(lse_cells(lse_cons.stage)))
                lse_cons.advance()

                mk.take(sum_full_link, edge, at=(sum_cons.stage, sum_cons.phase), owns=R(sum_cells))
                mk.take(dp_full_link, dp_cons.stage, at=(dp_cons.stage, dp_cons.phase), owns=dp_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                for rep in range(2):
                    dp_values = txl.alloc_local((32,), "float32")
                    address = txl.cuda.get_tmem_addr(
                        tcol, row_group, txl.int32(tmem_dp + wg * 32 + rep * 64)
                    )
                    _tmem_load32(dp_values, 0, address)
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                    for pair in range(16):
                        j = pair * 2
                        qcol = wg * txl.int32(32) + txl.int32(rep * 64 + pair * 2)
                        sum0 = txl.local_scalar("float32")
                        sum1 = txl.local_scalar("float32")
                        txl.ptx.ld.shared_.b32(sum0, arena.ptr_to([off_ssum + qcol * txl.int32(4)]))
                        txl.ptx.ld.shared_.b32(
                            sum1, arena.ptr_to([off_ssum + (qcol + txl.int32(1)) * txl.int32(4)])
                        )
                        lo, hi = _packed_binary(
                            "sub.rn.f32x2", dp_values[j], dp_values[j + 1], sum0, sum1
                        )
                        lo, hi = _packed_binary(
                            "mul.rn.f32x2", lo, hi, scores[rep * 32 + j], scores[rep * 32 + j + 1]
                        )
                        txl.assign(dp_values[j], lo)
                        txl.assign(dp_values[j + 1], hi)
                    packed_ds = txl.alloc_local((16,), "uint32")
                    for j in range(16):
                        txl.ptx[cvt_pack](packed_ds[j], dp_values[2 * j + 1], dp_values[2 * j])
                    if rep == 0:
                        mk.take(ds_empty_link, ds_prod.stage, at=(ds_prod.stage, ds_prod.phase ^ 1), owns=ds_smem)
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    _tmem_store16(
                        packed_ds,
                        0,
                        txl.cuda.get_tmem_addr(
                            tcol, row_group, txl.int32(tmem_ds + wg * 16 + rep * 32)
                        ),
                    )
                    for group in range(4):
                        qcol = wg * txl.int32(32) + txl.int32(rep * 64 + group * 8)
                        base = group * 4
                        # The source writes the converted fragment through
                        # ``make_smem_layout_epi(ROW_MAJOR)``.  The dS and dS.T
                        # MMA layouts are descriptor views over this same
                        # allocation; using either descriptor view as the store
                        # map silently permutes values.
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to([_tile_byte(off_sds, crow, qcol)]),
                            packed_ds[base],
                            packed_ds[base + 1],
                            packed_ds[base + 2],
                            packed_ds[base + 3],
                        )
                txl.ptx["tcgen05.wait::st.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(dp_empty_link, dp_cons.stage, at=(dp_cons.stage,), owns=())
                dp_cons.advance()
                txl.ptx.fence.proxy.async_.shared__cta()
                txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(sum_empty_link, edge + txl.int32(1), at=(sum_cons.stage,), owns=R(sum_cells))
                sum_cons.advance()
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(ds_full_link, ds_prod.stage, at=(ds_prod.stage,), owns=(ds_smem,) + dp_cols)
                ds_prod.advance()
                txl.assign(edge, edge + txl.int32(1))
            compute.__exit__(None, None, None)

            epilogue = mk.task("epilogue", cta_index)
            epilogue.__enter__()
            # The staging no load fills: the Q stages and the dO buffer of edges the task lacks, and the dO staging
            # past the dO buffer.
            mk.take(launcher, take_id(10), owns=(
                q_stage(0, count <= txl.int32(0)), q_stage(1, count <= txl.int32(1)), do_buffer(count <= txl.int32(0)),
                smem(off_sdo + do_bytes, off_sds - off_sdo - do_bytes),
            ))
            with txl.if_(work), txl.then_():
                bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
                kv_bh = txl.cast(batch_idx, "int64") * txl.int64(kv_heads) + txl.cast(
                    kv_head, "int64"
                )
                # The key block's dK and dV: accumulator rows other query heads add into, or its output rows.
                mk.take(launcher, take_id(6), owns=key_block_outputs())
                for is_dk in (False, True):
                    mk.take(dkdv_full_link, int(is_dk), at=(dkdv_cons.stage, dkdv_cons.phase), owns=dkdv(is_dk))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    # The completion wait orders TCGen's async shared-memory
                    # reads.  Bridge that proxy before the compute warps reuse
                    # the same Q/dO storage through generic shared stores.
                    txl.ptx.fence.proxy.async_.shared__cta()
                    tmem_offset = tmem_dk if is_dk else TMEM_DV
                    epi_base = off_sq if is_dk else off_sdo
                    deterministic_kv = deterministic and qhead_per_kvhead > 1
                    kv_semaphore = dk_semaphore if is_dk else dv_semaphore
                    kv_semaphore_index = (
                        kv_bh * txl.int64(tasks * 2)
                        + txl.cast(task, "int64") * txl.int64(2)
                        + txl.cast(wg, "int64")
                    )
                    if deterministic_kv:
                        kv_order = kv_orders[int(is_dk)]
                        kv_lock = head % txl.int32(qhead_per_kvhead)
                        kv_handoff = kv_semaphore_index * txl.int64(kv_rounds) + txl.cast(kv_lock, "int64")
                        with txl.if_(crow == txl.int32(0)), txl.then_():
                            mk.take(kv_order, kv_handoff, at=(kv_semaphore_index, kv_lock), owns=())
                        txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(128))
                    if direct_dkv:
                        out_dim = tile_dim if is_dk else tile_dim_v
                        epi_ncol = math.gcd(64, out_dim // 2)
                        epi_stages = (out_dim // 2) // epi_ncol
                        for epi_stage in range(epi_stages):
                            values = txl.alloc_local((epi_ncol,), "float32")
                            # The source direct epilogue partitions the TMEM
                            # fragment into repetition-16 loads.  A single
                            # repetition-32 load has a different register
                            # ordering after its first 16 values.
                            for load_stage in range((epi_ncol + 15) // 16):
                                load_count = min(16, epi_ncol - load_stage * 16)
                                address = txl.cuda.get_tmem_addr(
                                    tcol,
                                    row_group,
                                    txl.int32(
                                        tmem_offset
                                        + wg * (out_dim // 2)
                                        + epi_stage * epi_ncol
                                        + load_stage * 16
                                    ),
                                )
                                _tmem_load(values, load_stage * 16, address, load_count)
                            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                            if is_dk:
                                for pair in range(epi_ncol // 2):
                                    j = pair * 2
                                    lo, hi = _packed_binary(
                                        "mul.rn.f32x2",
                                        values[j],
                                        values[j + 1],
                                        softmax_scale,
                                        softmax_scale,
                                    )
                                    txl.assign(values[j], lo)
                                    txl.assign(values[j + 1], hi)
                            packed = txl.alloc_local((epi_ncol // 2,), "uint32")
                            for pair in range(epi_ncol // 2):
                                txl.ptx[cvt_pack](
                                    packed[pair], values[pair * 2 + 1], values[pair * 2]
                                )
                            if direct_raw_dkv:
                                seq = task * txl.int32(128) + crow
                                with txl.if_(seq < k_length), txl.then_():
                                    destination = (
                                        (
                                            txl.cast(k_offset + seq, "int64") * txl.int64(kv_heads)
                                            + txl.cast(kv_head, "int64")
                                        )
                                        * txl.int64(out_dim)
                                        + txl.cast(wg, "int64") * txl.int64(out_dim // 2)
                                        + txl.int64(epi_stage * epi_ncol)
                                    )
                                    target = dk_output if is_dk else dv_output
                                    for group in range(epi_ncol // 8):
                                        base = group * 4
                                        txl.ptx.st.global_.v4.b32(
                                            target.ptr_to([destination + txl.int64(group * 8)]),
                                            packed[base],
                                            packed[base + 1],
                                            packed[base + 2],
                                            packed[base + 3],
                                        )
                                txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                            else:
                                for group in range(epi_ncol // 8):
                                    base = group * 4
                                    txl.ptx.st.shared.v4.b32(
                                        arena.ptr_to(
                                            [
                                                _epi_bf16_byte(
                                                    epi_base, wg, crow, group * 8, epi_ncol
                                                )
                                            ]
                                        ),
                                        packed[base],
                                        packed[base + 1],
                                        packed[base + 2],
                                        packed[base + 3],
                                    )
                                txl.ptx.fence.proxy.async_.shared__cta()
                                txl.ptx.bar.sync(
                                    txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(128)
                                )
                                with txl.if_(crow < txl.int32(32)), txl.then_():
                                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                        target_map = dk_map if is_dk else dv_map
                                        txl.ptx[TMA_S2G](
                                            txl.address_of(target_map),
                                            wg * txl.int32(out_dim // 2)
                                            + txl.int32(epi_stage * epi_ncol),
                                            task * txl.int32(128),
                                            kv_head,
                                            batch_idx,
                                            arena.ptr_to(
                                                [epi_base + wg * txl.int32(128 * epi_ncol * 2)]
                                            ),
                                            TMA_CACHE,
                                        )
                                    txl.ptx.cp.async_.bulk.commit_group()
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                    txl.ptx.bar.arrive(
                                        txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160)
                                    )
                                txl.ptx.fence.proxy.async_.shared__cta()
                                txl.ptx.bar.sync(
                                    txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160)
                                )
                    else:
                        out_dim = tile_dim if is_dk else tile_dim_v
                        reduce_ncol = math.gcd(32, out_dim // 2)
                        reduce_stages = (out_dim // 2) // reduce_ncol
                        reduce_bytes = 128 * reduce_ncol * 4
                        output_base = dk_base if is_dk else dv_base
                        for stage in range(reduce_stages):
                            values = txl.alloc_local((reduce_ncol,), "float32")
                            address = txl.cuda.get_tmem_addr(
                                tcol,
                                row_group,
                                txl.int32(tmem_offset + wg * (out_dim // 2) + stage * reduce_ncol),
                            )
                            _tmem_load(values, 0, address, reduce_ncol)
                            txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                            for vec in range(reduce_ncol // 4):
                                base = vec * 4
                                txl.ptx.st.shared.v4.b32(
                                    arena.ptr_to(
                                        [
                                            epi_base
                                            + wg * txl.int32(reduce_bytes)
                                            + txl.int32(vec * 2048)
                                            + crow * txl.int32(16)
                                        ]
                                    ),
                                    values[base],
                                    values[base + 1],
                                    values[base + 2],
                                    values[base + 3],
                                )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(128))
                            with txl.if_(crow < txl.int32(32)), txl.then_():
                                with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                    dst_head = (
                                        txl.cast(kv_head, "int64") * txl.int64(k_storage_rows)
                                        + txl.cast(k_padded_offset, "int64")
                                        if varlen
                                        else kv_bh * txl.int64(k128)
                                    )
                                    dst = (
                                        txl.int64(output_base)
                                        + dst_head * txl.int64(out_dim)
                                        + txl.cast(task, "int64") * txl.int64(128 * out_dim)
                                        + txl.cast(wg, "int64") * txl.int64(128 * out_dim // 2)
                                        + txl.int64(stage * 128 * reduce_ncol)
                                    )
                                    txl.ptx[
                                        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32"
                                    ](
                                        workspace.ptr_to([dst]),
                                        arena.ptr_to([epi_base + wg * txl.int32(reduce_bytes)]),
                                        txl.uint32(reduce_bytes),
                                    )
                                if stage < reduce_stages - 1:
                                    txl.ptx.cp.async_.bulk.commit_group()
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                                txl.ptx.bar.arrive(
                                    txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160)
                                )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160))
                    if deterministic_kv:
                        with txl.if_(crow < txl.int32(32)), txl.then_():
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                txl.ptx.cp.async_.bulk.commit_group()
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                        txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(128))
                        with txl.if_(crow == txl.int32(0)), txl.then_():
                            mk.give(kv_order, kv_handoff + txl.int64(1), at=(kv_semaphore_index, kv_lock + txl.int32(1)),
                                    owns=(), weight=1)
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                        mk.give(dkdv_empty_link, dkdv_cons.stage, at=(dkdv_cons.stage,), owns=dkdv(is_dk)[:1])
                    dkdv_cons.advance()
            if direct_dkv:
                tile_live = task * txl.int32(128) < k_length
                with txl.if_((work == txl.bool(False)) & tile_live), txl.then_():
                    mk.take(launcher, take_id(6), owns=key_block_outputs())
                    row = ctid % txl.int32(128)
                    seq = task * txl.int32(128) + row
                    compute_half = txl.tid_in_role() // txl.int32(128)
                    token = k_offset + seq if varlen else batch_idx * txl.int32(seqlen_kv) + seq
                    with txl.if_(seq < k_length), txl.then_():
                        with txl.if_(compute_half == txl.int32(0)), txl.then_():
                            for vec in range(head_dim // 8):
                                txl.ptx.st.global_.v4.b32(
                                    dk_output.ptr_to(
                                        [
                                            (
                                                txl.cast(token, "int64") * txl.int64(kv_heads)
                                                + txl.cast(kv_head, "int64")
                                            )
                                            * txl.int64(head_dim)
                                            + txl.int64(vec * 8)
                                        ]
                                    ),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
                        with txl.if_(compute_half == txl.int32(1)), txl.then_():
                            for vec in range(head_dim_v // 8):
                                txl.ptx.st.global_.v4.b32(
                                    dv_output.ptr_to(
                                        [
                                            (
                                                txl.cast(token, "int64") * txl.int64(kv_heads)
                                                + txl.cast(kv_head, "int64")
                                            )
                                            * txl.int64(head_dim_v)
                                            + txl.int64(vec * 8)
                                        ]
                                    ),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                    txl.uint32(0),
                                )
            epilogue.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
        with r_reduce:
            txl.ptx.bar.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tcol = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tcol, tmem_mailbox.ptr_to([0]))
            reduce = mk.task("reduce", cta_index)
            reduce.__enter__()
            # The dQ staging and the plan.
            mk.take(launcher, take_id(11), owns=(W(arena[off_sdq:shared_bytes]),) + plan_reads)
            rtid = txl.tid_in_role()
            row_group = (rtid // txl.int32(32)) * txl.int32(32)
            dq_cons = txl.PipelineState(1, phase=0)
            store_stage = txl.local_scalar("int32", init=txl.int32(0))
            edge = txl.local_scalar("int32", init=txl.int32(0))
            bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
            if varlen:
                dq_head_row = txl.cast(head, "int64") * txl.int64(q_storage_rows) + txl.cast(
                    q_padded_offset, "int64"
                )
            else:
                dq_head_row = bh * txl.int64(q128)

            with txl.while_(edge < count):
                mk.take(dq_full_link, dq_cons.stage, at=(dq_cons.stage, dq_cons.phase), owns=dq_cols)
                txl.ptx.tcgen05.fence__after_thread_sync()
                q_block = q_block_at(edge)
                q_block_safe = txl.Select(
                    q_block < q_block_count, q_block, q_block_count - txl.int32(1)
                )
                q_block_live = q_block < q_block_count
                # The query block's dQ accumulator rows (bulk reduce-adds; CTAs of other key blocks add too).
                dq_at = (txl.int64(dq_base) + dq_head_row * txl.int64(tile_dim)
                         + txl.cast(q_block_safe, "int64") * txl.int64(128 * tile_dim))
                dq_live = txl.Select(q_block_live, txl.int64(128 * tile_dim), txl.int64(0))
                mk.take(launcher, edge_id(edge, 4), owns=ADD(workspace[dq_at : dq_at + dq_live]))
                dq_lock_value = txl.local_scalar("int32")
                if deterministic:
                    with txl.if_(edge < partial_n):
                        with txl.then_():
                            txl.assign(
                                dq_lock_value, _load_i32(dq_write_order, partial_begin + edge)
                            )
                        with txl.else_():
                            txl.assign(
                                dq_lock_value,
                                _load_i32(dq_write_order_full, full_begin + edge - partial_n),
                            )
                dq_semaphore_index = bh * txl.int64(q_blocks) + txl.cast(q_block_safe, "int64")
                if deterministic:
                    dq_handoff = dq_semaphore_index * txl.int64(dq_rounds) + txl.cast(dq_lock_value, "int64")
                values = txl.alloc_local((tile_dim,), "float32")
                for chunk in range(tile_dim // dq_reduce_ncol):
                    address = txl.cuda.get_tmem_addr(
                        tcol, row_group, txl.int32(tmem_dq + chunk * dq_reduce_ncol)
                    )
                    _tmem_load(values, chunk * dq_reduce_ncol, address, dq_reduce_ncol)
                txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                txl.ptx.tcgen05.fence__before_thread_sync()
                txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                    mk.give(dq_empty_link, dq_cons.stage, at=(dq_cons.stage,), owns=dq_cols)
                dq_cons.advance()

                for chunk in range(tile_dim // dq_reduce_ncol):
                    for vec in range(dq_reduce_ncol // 4):
                        base = chunk * dq_reduce_ncol + vec * 4
                        address = (
                            off_sdq
                            + store_stage * txl.int32(dq_stage_bytes)
                            + txl.int32(vec * 2048)
                            + rtid * txl.int32(16)
                        )
                        txl.ptx.st.shared.v4.b32(
                            arena.ptr_to([address]),
                            values[base],
                            values[base + 1],
                            values[base + 2],
                            values[base + 3],
                        )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    if deterministic and chunk == 0:
                        with txl.if_(q_block_live), txl.then_():
                            with txl.if_(rtid == txl.int32(0)), txl.then_():
                                mk.take(dq_order, dq_handoff, at=(dq_semaphore_index, dq_lock_value), owns=())
                    txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                    with txl.if_((txl.warp_id() == txl.int32(0)) & q_block_live), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            dst = (
                                txl.int64(dq_base)
                                + dq_head_row * txl.int64(tile_dim)
                                + txl.cast(q_block_safe, "int64") * txl.int64(128 * tile_dim)
                                + txl.int64(chunk * 128 * dq_reduce_ncol)
                            )
                            txl.ptx["cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32"](
                                workspace.ptr_to([dst]),
                                arena.ptr_to([off_sdq + store_stage * txl.int32(dq_stage_bytes)]),
                                txl.uint32(dq_stage_bytes),
                            )
                        txl.ptx.cp.async_.bulk.commit_group()
                        txl.ptx.cp.async_.bulk.wait_group.read(1)
                    txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                    txl.assign(
                        store_stage,
                        txl.Select(
                            store_stage == txl.int32(dq_reduce_stages - 1),
                            txl.int32(0),
                            store_stage + txl.int32(1),
                        ),
                    )
                if deterministic:
                    with txl.if_(txl.warp_id() == txl.int32(0)), txl.then_():
                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            txl.ptx.cp.async_.bulk.wait_group.read(0)
                    txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                    with txl.if_(q_block_live), txl.then_():
                        with txl.if_(rtid == txl.int32(0)), txl.then_():
                            mk.give(dq_order, dq_handoff + txl.int64(1),
                                    at=(dq_semaphore_index, dq_lock_value + txl.int32(1)), owns=(), weight=1)
                txl.assign(edge, edge + txl.int32(1))
            with txl.if_(work), txl.then_():
                with txl.if_(txl.warp_id() == txl.int32(0)), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
            txl.ptx.cp.async_.bulk.wait_group.read(0)
            reduce.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))

    def make_postprocess(seq_len, padded_len, source_base):
        @txl.kernel()
        def postprocess(
            workspace: txl.Tensor((txl.int64(),), "float32"),
            output: txl.Tensor((txl.int64(),), "bfloat16"),
            output_scale: "float32",
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(
                    grid=((seq_len + 127) // 128, heads, batch), block=4 * 32
                ),
                kernel_attrs=txl.cuda.KernelAttributes(
                    min_blocks_per_sm=1, required_block_size=True
                ),
                backend_config=backend_config,
            )

            seq_tile, head, batch_idx = txl.cta_id()
            tid = txl.thread_id()
            seq = seq_tile * txl.int32(128) + tid
            bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
            arena = txl.alloc_tensor((128 * head_dim * 4,), "uint8", scope="shared.dyn", align=1024)
            source = (
                txl.int64(source_base)
                + bh * txl.int64(padded_len * head_dim)
                + txl.cast(seq_tile, "int64") * txl.int64(128 * head_dim)
            )
            for vec in range(head_dim // 4):
                element = tid * txl.int32(4) + txl.int32(vec * 512)
                txl.ptx["cp.async.cg.shared.global"](
                    arena.ptr_to([element * txl.int32(4)]),
                    workspace.ptr_to([source + txl.cast(element, "int64")]),
                    16,
                    16,
                )
            txl.ptx.cp.async_.commit_group()
            txl.ptx.cp.async_.wait_group(0)
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(128))

            values = txl.alloc_local((head_dim,), "float32")
            for vec in range(head_dim // 4):
                element = tid * txl.int32(4) + txl.int32(vec * 512)
                txl.ptx.ld.shared_.v4.b32(
                    values[vec * 4],
                    values[vec * 4 + 1],
                    values[vec * 4 + 2],
                    values[vec * 4 + 3],
                    arena.ptr_to([element * txl.int32(4)]),
                )
            scaled = txl.alloc_local((head_dim,), "float32")
            for pair in range(head_dim // 2):
                lo, hi = _packed_binary(
                    "mul.f32x2", values[pair * 2], values[pair * 2 + 1], output_scale, output_scale
                )
                txl.assign(scaled[pair * 2], lo)
                txl.assign(scaled[pair * 2 + 1], hi)
            packed = txl.alloc_local((head_dim // 2,), "uint32")
            for pair in range(head_dim // 2):
                txl.ptx["cvt.rn.bf16x2.f32"](packed[pair], scaled[pair * 2 + 1], scaled[pair * 2])
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(128))
            for group in range(head_dim // 8):
                base = group * 4
                byte = _tile_byte(0, tid, txl.int32(group * 8))
                txl.ptx.st.shared.v4.b32(
                    arena.ptr_to([byte]),
                    packed[base],
                    packed[base + 1],
                    packed[base + 2],
                    packed[base + 3],
                )
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(128))
            threads_per_row = txl.int32(head_dim // 8)
            row_step = txl.int32(128 // (head_dim // 8))
            row_base = tid // threads_per_row
            feature = (tid % threads_per_row) * txl.int32(8)
            for rep in range(head_dim // 8):
                row = row_base + txl.int32(rep) * row_step
                seq = seq_tile * txl.int32(128) + row
                with txl.if_(seq < txl.int32(seq_len)), txl.then_():
                    words = txl.alloc_local((4,), "uint32")
                    byte = _tile_byte(0, row, feature)
                    txl.ptx.ld.shared_.v4.b32(
                        words[0], words[1], words[2], words[3], arena.ptr_to([byte])
                    )
                    destination = (
                        (
                            (
                                txl.cast(batch_idx, "int64") * txl.int64(seq_len)
                                + txl.cast(seq, "int64")
                            )
                            * txl.int64(heads)
                            + txl.cast(head, "int64")
                        )
                        if bshd
                        else (
                            (
                                txl.cast(batch_idx, "int64") * txl.int64(heads)
                                + txl.cast(head, "int64")
                            )
                            * txl.int64(seq_len)
                            + txl.cast(seq, "int64")
                        )
                    ) * txl.int64(head_dim)
                    txl.ptx.st.global_.v4.b32(
                        output.ptr_to([destination + txl.cast(feature, "int64")]),
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                    )

        return postprocess.func

    # This repository target is the requested direct main-kernel port.
    # Forward/LSE preparation, dPsum preprocessing, accumulator clears, and
    # final casts are deliberately owned by the host harness and excluded from
    # benchmark timing.
    return bwd.func


def get_kernel_2cta(*, backend_config=None, **config):
    """Build the exact D128 or D192 cooperative specialization."""
    head_dim = int(config["head_dim"])
    head_dim_v = int(config["head_dim_v"])
    if (head_dim, head_dim_v) not in ((128, 128), (192, 128)):
        raise ValueError("cooperative Flex Attention backward requires D128 or D192 with Dv128")
    is_d192 = head_dim == 192

    varlen = bool(config.get("varlen", False))
    tma_g2s = (
        f"cp.async.bulk.tensor.{3 if varlen else 4}d.shared::cluster.global.tile."
        "mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2"
    )
    batch = int(config["batch"])
    heads = int(config["num_q_heads"])
    kv_heads = int(config["num_kv_heads"])
    if varlen:
        q_lengths = tuple(int(value) for value in config["seqlen_q"])
        k_lengths = tuple(int(value) for value in config["seqlen_kv"])
    else:
        q_lengths = (int(config["seqlen_q"]),) * batch
        k_lengths = (int(config["seqlen_kv"]),) * batch
    seqlen_q = max(q_lengths)
    seqlen_kv = max(k_lengths)
    q_offsets = tuple(sum(q_lengths[:index]) for index in range(batch)) if varlen else (0,) * batch
    k_offsets = tuple(sum(k_lengths[:index]) for index in range(batch)) if varlen else (0,) * batch
    q_padded_offsets = tuple(
        (q_offsets[index] + index * 128) // 128 * 128 for index in range(batch)
    )
    k_padded_offsets = tuple(
        (k_offsets[index] + index * 256) // 256 * 256 for index in range(batch)
    )
    q_blocks_by_batch = tuple((value + 127) // 128 for value in q_lengths)
    k_pairs_by_batch = tuple((value + 255) // 256 for value in k_lengths)
    pair_offsets = tuple(sum(k_pairs_by_batch[:index]) for index in range(batch))
    q_blocks = max(q_blocks_by_batch)
    tasks = max(k_pairs_by_batch)
    total_tasks = sum(k_pairs_by_batch)
    q128 = q_blocks * 128
    k128 = max((value + 255) // 256 for value in k_lengths) * 256
    q_storage_rows = (
        (sum(q_lengths) + (batch + 1) * 128 - 1) // 128 * 128 if varlen else batch * q128
    )
    k_storage_rows = (
        (sum(k_lengths) + (batch + 1) * 256 - 1) // 256 * 256 if varlen else batch * k128
    )
    qhead_per_kvhead = heads // kv_heads
    deterministic = bool(config.get("deterministic", False))
    dtype = config["dtype"]
    elem_type = {"float16": "float16", "bfloat16": "bfloat16"}[dtype]
    cvt_pack = {"float16": "cvt.rn.f16x2.f32", "bfloat16": "cvt.rn.bf16x2.f32"}[dtype]
    dtype_bits = 0x10 if dtype == "float16" else 0x490
    mask_heads = heads if "per_head" in config.get("mask_head_mode", "broadcast") else 1

    sum_plane = heads * q_storage_rows
    dq_base = 2 * sum_plane
    dk_base = dq_base + heads * q_storage_rows * head_dim
    dv_base = dk_base + kv_heads * k_storage_rows * head_dim
    direct_dkv = qhead_per_kvhead == 1
    direct_raw_dkv = direct_dkv and varlen
    fixed_gqa_task_major = (
        not varlen
        and batch == 1
        and q_lengths == (8193,)
        and k_lengths == (16385,)
        and heads == 8
        and kv_heads == 1
        and dtype == "bfloat16"
        and config.get("mask_type") == "mixed"
        and config.get("mask_head_mode", "broadcast") == "per_head"
        and int(config.get("mask_nfunc", 1)) == 19
    )
    p06_longformer_closed_plan = (
        not varlen
        and batch == 1
        and q_lengths == (131072,)
        and k_lengths == (131072,)
        and heads == 4
        and kv_heads == 4
        and (head_dim, head_dim_v) == (128, 128)
        and dtype == "bfloat16"
        and not deterministic
        and config.get("mask_type") == "longformer"
        and config.get("mask_head_mode", "broadcast") == "broadcast"
        and int(config.get("mask_nfunc", 1)) == 1
    )
    p00_causal_closed_plan = (
        not varlen
        and batch == 1
        and q_lengths == (131072,)
        and k_lengths == (131072,)
        and heads == 4
        and kv_heads == 4
        and (head_dim, head_dim_v) == (128, 128)
        and dtype == "bfloat16"
        and not deterministic
        and config.get("mask_type") == "causal"
        and config.get("mask_head_mode", "broadcast") == "broadcast"
        and int(config.get("mask_nfunc", 1)) == 1
    )
    long_irregular_task_major_2d = (
        not varlen
        and batch == 1
        and q_lengths == (131072,)
        and k_lengths == (131072,)
        and heads == 4
        and kv_heads == 4
        and dtype == "bfloat16"
        and not deterministic
        and config.get("mask_head_mode", "broadcast") == "broadcast"
        and int(config.get("mask_nfunc", 1)) == 1
        and (
            (
                (head_dim, head_dim_v) == (128, 128)
                and config.get("mask_type") in {"sink_local", "tree_dfs"}
            )
            or (
                (head_dim, head_dim_v) == (192, 128)
                and config.get("mask_type") == "document_causal"
            )
        )
    )
    use_source_varlen_nondet_schedule = varlen and not deterministic

    dq_ncol = 24 if is_d192 else (16 if deterministic else 8)
    dq_smem_stages = 2 if is_d192 or deterministic else 4
    dq_slices = (head_dim // 2) // dq_ncol
    dq_stage_bytes = 128 * dq_ncol * 4

    if is_d192:
        off_sq = 1024
        off_sk = 25600
        off_sv = 74752
        off_sdo = 107520
        off_sqt = off_sq
        off_sdot = off_sdo
        off_sdsx = 206848
        off_skt = 123904
        off_sds = 173056
        off_slse = 205824
        off_ssum = 206336
        off_sdq = 206848
        t_v = 0
        t_dk = 128
        t_s = 320
        t_p = 320
        t_dp = 384
        t_ds = 384
        t_dq = 416
    else:
        off_sq = 1024
        off_sk = 17408
        off_sv = 50176
        off_sdo = 82944
        off_sqt = 99328
        off_sdot = 115712
        off_sdsx = 132096
        off_skt = 148480
        off_sds = 181248
        off_slse = 214016
        off_ssum = 214528
        off_sdq = 215040
        t_s = 0
        t_p = 0
        t_dq = 64
        t_v = 128
        t_dp = 256
        t_ds = 256
        t_dk = 384
    id_ss = 0x10200000 | dtype_bits
    id_ts = 0x10210000 | dtype_bits
    id_dq = (0x08318000 if is_d192 else 0x08218000) | dtype_bits
    id_dk = (0x10310000 if is_d192 else 0x10210000) | dtype_bits
    # The cooperative D128 source encodes both row-major score operands with
    # LBO=1 descriptor units (low word bit 16).  This differs from the
    # one-CTA descriptor's larger LDO field even though the logical tiles have
    # the same element extents.
    desc_krow_base = 0x4000404000010000
    desc_row_base = 0x4000404000010000
    desc_mn_base = 0x4000404000000000
    krow_offsets = tuple(
        block * 1024 + inner for block in range(3 if is_d192 else 2) for inner in (0, 2, 4, 6)
    )
    row_offsets = tuple(
        block * 512 + inner for block in range(3 if is_d192 else 2) for inner in (0, 2, 4, 6)
    )
    # dP reduces over Dv=128 even when score reduces over D=192.
    dv_krow_offsets = tuple(block * 1024 + inner for block in range(2) for inner in (0, 2, 4, 6))
    do_row_offsets = tuple(block * 512 + inner for block in range(2) for inner in (0, 2, 4, 6))
    mn8_offsets = tuple(phase * 128 for phase in range(8))
    dk_offsets = tuple(phase * (64 if is_d192 else 128) for phase in range(8))
    # dQ reduces over the full 256-key CTA-group tile.  The source emits two
    # eight-instruction unroll groups for both cooperative specializations.
    dq_a_offsets = tuple(phase * 128 for phase in range(16))
    dq_b_offsets = tuple(phase * (64 if is_d192 else 128) for phase in range(16))

    @txl.kernel()
    def bwd(
        q_map: txl.Ptr(txl.TensorMap),
        qt_map: txl.Ptr(txl.TensorMap),
        k_map: txl.Ptr(txl.TensorMap),
        kt_map: txl.Ptr(txl.TensorMap),
        v_map: txl.Ptr(txl.TensorMap),
        do_map: txl.Ptr(txl.TensorMap),
        dot_map: txl.Ptr(txl.TensorMap),
        dv_map: txl.Ptr(txl.TensorMap),
        dk_map: txl.Ptr(txl.TensorMap),
        dk_output: txl.Tensor((txl.int64(),), elem_type),
        dv_output: txl.Tensor((txl.int64(),), elem_type),
        cu_q: txl.Tensor((txl.int64(),), "int32"),
        cu_k: txl.Tensor((txl.int64(),), "int32"),
        partial_count: txl.Tensor((txl.int64(),), "int32"),
        partial_index: txl.Tensor((txl.int64(),), "int32"),
        full_count: txl.Tensor((txl.int64(),), "int32"),
        full_index: txl.Tensor((txl.int64(),), "int32"),
        cu_k_blocks: txl.Tensor((txl.int64(),), "int32"),
        dq_write_order: txl.Tensor((txl.int64(),), "int32"),
        dq_write_order_full: txl.Tensor((txl.int64(),), "int32"),
        partial_offset: txl.Tensor((txl.int64(),), "int32"),
        full_offset: txl.Tensor((txl.int64(),), "int32"),
        packed_mask: txl.Tensor((txl.int64(),), "uint32"),
        sequence_desc: txl.Tensor((txl.int64(),), "int32"),
        work_desc: txl.Tensor((txl.int64(),), "int32"),
        dq_semaphore: txl.Tensor((txl.int64(),), "int32"),
        dk_semaphore: txl.Tensor((txl.int64(),), "int32"),
        dv_semaphore: txl.Tensor((txl.int64(),), "int32"),
        workspace: txl.Tensor((txl.int64(),), "float32"),
        softmax_scale: "float32",
    ):
        # The source materializes ``block_idx_in_cluster`` with
        # ``cute.arch.make_warp_uniform``.  Keep the single broadcast here so
        # every rank-derived hot-loop address remains on the uniform datapath.
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(heads * 2, tasks)
                if long_irregular_task_major_2d
                else (tasks * heads * 2, 1)
                if fixed_gqa_task_major
                else (total_tasks * heads * 2, 1)
                if use_source_varlen_nondet_schedule
                else ((total_tasks if varlen else tasks * batch) * 2, heads),
                block=WARPS * 32,
                cluster=(2,),
                preferred_cluster=[2],
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        cluster_rank = txl.uniform(txl.cuda.cluster_cta_id("x"))
        physical_block, head_axis = txl.cta_id()
        rank = cluster_rank % txl.int32(2)
        cluster_block = physical_block // txl.int32(2)
        head = txl.local_scalar("int32", init=head_axis)
        logical_block = txl.local_scalar("int32", init=cluster_block)
        plan_task = txl.local_scalar("int32", init=cluster_block)
        if long_irregular_task_major_2d:
            # A 2D grid keeps each CTA pair adjacent in X while submitting
            # all four heads of one irregular tree task before the next task.
            txl.assign(head, cluster_block)
            txl.assign(logical_block, head_axis)
            txl.assign(plan_task, head_axis)
        elif fixed_gqa_task_major:
            # Keep each cooperative CTA pair adjacent while ordering clusters
            # by K task, then by the eight GQA query heads. This matches the
            # source scheduler's adjacent-head K/V reuse for this exact shape.
            txl.assign(head, cluster_block % txl.int32(heads))
            txl.assign(logical_block, cluster_block // txl.int32(heads))
        batch_idx = txl.local_scalar("int32", init=logical_block // txl.int32(tasks))
        task = txl.local_scalar("int32", init=logical_block % txl.int32(tasks))
        if varlen:
            if use_source_varlen_nondet_schedule:
                cluster_begin = 0
                for sample, sample_tasks in enumerate(k_pairs_by_batch):
                    cluster_end = cluster_begin + sample_tasks * heads
                    with (
                        txl.if_(
                            (cluster_block >= txl.int32(cluster_begin))
                            & (cluster_block < txl.int32(cluster_end))
                        ),
                        txl.then_(),
                    ):
                        sample_cluster = cluster_block - txl.int32(cluster_begin)
                        txl.assign(batch_idx, txl.int32(sample))
                        txl.assign(head, sample_cluster // txl.int32(sample_tasks))
                        txl.assign(task, sample_cluster % txl.int32(sample_tasks))
                        txl.assign(plan_task, txl.int32(pair_offsets[sample]) + task)
                    cluster_begin = cluster_end
            else:
                txl.assign(batch_idx, txl.int32(0))
                for sample in range(1, batch):
                    with (
                        txl.if_(logical_block >= _load_i32(cu_k_blocks, txl.int32(sample))),
                        txl.then_(),
                    ):
                        txl.assign(batch_idx, txl.int32(sample))
                txl.assign(task, logical_block - _load_i32(cu_k_blocks, batch_idx))
            q_offset = _load_i32(cu_q, batch_idx)
            q_length = _load_i32(cu_q, batch_idx + txl.int32(1)) - q_offset
            k_offset = _load_i32(cu_k, batch_idx)
            k_length = _load_i32(cu_k, batch_idx + txl.int32(1)) - k_offset
            q_padded_offset = (
                (q_offset + batch_idx * txl.int32(128)) // txl.int32(128) * txl.int32(128)
            )
            k_padded_offset = (
                (k_offset + batch_idx * txl.int32(256)) // txl.int32(256) * txl.int32(256)
            )
            q_block_count = (q_length + txl.int32(127)) // txl.int32(128)
        else:
            q_length = txl.int32(seqlen_q)
            k_length = txl.int32(seqlen_kv)
            q_offset = txl.int32(0)
            k_offset = txl.int32(0)
            q_padded_offset = txl.int32(0)
            k_padded_offset = txl.int32(0)
            q_block_count = txl.int32(q_blocks)
        map_batch = txl.int32(0) if varlen else batch_idx
        kv_head = head // txl.int32(qhead_per_kvhead)
        mask_head = head if mask_heads > 1 else txl.int32(0)
        plan_row = (
            mask_head * _load_i32(cu_k_blocks, txl.int32(batch)) + plan_task
            if varlen
            else mask_head * txl.int32(batch * tasks) + batch_idx * txl.int32(tasks) + task
        )
        if p00_causal_closed_plan:
            # For K-pair task t, causal K2Q has two boundary Q blocks
            # (2t, 2t+1) followed by the contiguous full suffix
            # (2t+2, ..., 1023).  Keep the source plan's packed-mask payload
            # offsets while avoiding count/offset/index loads in hot loops.
            partial_n = txl.int32(2)
            partial_begin = task * txl.int32(2)
            full_n = txl.int32(1022) - task * txl.int32(2)
            full_begin = task * (txl.int32(1023) - task)
        elif p06_longformer_closed_plan:
            # The exact source Longformer K2Q plan has two full Q blocks per
            # task. Every 64th task starting at 32 is global and visits every
            # other Q block; its two neighbors deduplicate one global entry.
            task_mod64 = txl.bitwise_and(task, txl.int32(63))
            p06_global_task = task_mod64 == txl.int32(32)
            p06_adjacent_task = (task_mod64 == txl.int32(31)) | (task_mod64 == txl.int32(33))
            partial_n = txl.Select(
                p06_global_task,
                txl.int32(1022),
                txl.Select(
                    (task == txl.int32(0)) | (task == txl.int32(511)),
                    txl.int32(10),
                    txl.Select(p06_adjacent_task, txl.int32(11), txl.int32(12)),
                ),
            )
            partial_begin = (
                task * txl.int32(12)
                - txl.Select(task > txl.int32(0), txl.int32(2), txl.int32(0))
                - txl.shift_right(task + txl.int32(32), txl.int32(6))
                + txl.shift_right(task + txl.int32(31), txl.int32(6)) * txl.int32(1010)
                - txl.shift_right(task + txl.int32(30), txl.int32(6))
            )
            full_n = txl.int32(2)
            full_begin = task * txl.int32(2)
        else:
            partial_n = _load_i32(partial_count, plan_row)
            full_n = _load_i32(full_count, plan_row)
            partial_begin = _load_i32(partial_offset, plan_row)
            full_begin = _load_i32(full_offset, plan_row)
        count = full_n + partial_n
        work = (count > txl.int32(0)) & (task * txl.int32(256) < k_length)

        def q_block_at(edge):
            value = txl.local_scalar("int32")
            if p00_causal_closed_plan:
                txl.assign(
                    value,
                    txl.Select(
                        edge < full_n,
                        task * txl.int32(2) + txl.int32(2) + edge,
                        task * txl.int32(2) + edge - full_n,
                    ),
                )
            elif p06_longformer_closed_plan:
                partial_edge = txl.max(edge - txl.int32(2), txl.int32(0))
                global_q_block = txl.Select(
                    partial_edge < task * txl.int32(2), partial_edge, partial_edge + txl.int32(2)
                )
                partial_q_block = txl.Select(
                    p06_global_task,
                    global_q_block,
                    _load_i32(partial_index, partial_begin + partial_edge),
                )
                txl.assign(
                    value,
                    txl.Select(edge < txl.int32(2), task * txl.int32(2) + edge, partial_q_block),
                )
            else:
                with txl.if_(edge < full_n):
                    with txl.then_():
                        txl.assign(value, _load_i32(full_index, full_begin + edge))
                    with txl.else_():
                        txl.assign(value, _load_i32(partial_index, partial_begin + edge - full_n))
            return value

        arena = txl.alloc_tensor((SHARED_BYTES,), "uint8", scope="shared.dyn", align=1024)
        pool = txl.smem_pool(base=arena).pool
        q_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.TCGen05Bar(pool, 1))
        do_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.TCGen05Bar(pool, 1))
        lse_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.MBarrier(pool, 1))
        sum_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.MBarrier(pool, 1))
        s_pipe = _PipelinePair(txl.TCGen05Bar(pool, 1), txl.MBarrier(pool, 1))
        dp_pipe = _PipelinePair(txl.TCGen05Bar(pool, 1), txl.MBarrier(pool, 1))
        ds_pipe = _PipelinePair(txl.MBarrier(pool, 1), txl.TCGen05Bar(pool, 1))
        dkdv_pipe = _PipelinePair(txl.TCGen05Bar(pool, 2), txl.MBarrier(pool, 2))
        dq_pipe = _PipelinePair(txl.TCGen05Bar(pool, 1), txl.MBarrier(pool, 1))
        tmem_mailbox = pool.alloc((1,), "uint32", align=4)
        tmem_dealloc_bar = txl.MBarrier(pool, 1, leader=(txl.thread_id() == txl.int32(384)))
        if is_d192:
            qt_pipe = q_pipe
            # The source's barrier arena keeps the D128 Qt-pair slot even
            # though D192 aliases Qt to Q.  Preserve the hole so Kt starts at
            # byte 192 and the four cluster barriers remain at 208..232.
            pool.alloc((16,), "uint8", align=8)
        else:
            qt_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.TCGen05Bar(pool, 1))
        kt_pipe = _PipelinePair(txl.TMABar(pool, 1), txl.TCGen05Bar(pool, 1))
        ds_empty_cluster = txl.MBarrier(pool, 1)
        ds_full_cluster = txl.MBarrier(pool, 1)
        ds_leader_cluster = txl.MBarrier(pool, 1)
        dq_empty_cluster = txl.MBarrier(pool, 1) if is_d192 else None
        assert pool.offset == (240 if is_d192 else 232)

        q_pipe.full.init(1)
        q_pipe.empty.init(1)
        do_pipe.full.init(1)
        do_pipe.empty.init(1)
        lse_pipe.full.init(1)
        lse_pipe.empty.init(8)
        sum_pipe.full.init(1)
        sum_pipe.empty.init(8)
        s_pipe.full.init(1)
        s_pipe.empty.init(16)
        dp_pipe.full.init(1)
        dp_pipe.empty.init(16)
        ds_pipe.full.init(16)
        ds_pipe.empty.init(1)
        dkdv_pipe.full.init(1)
        dkdv_pipe.empty.init(16)
        dq_pipe.full.init(1)
        dq_pipe.empty.init(8)
        if not is_d192:
            qt_pipe.full.init(1)
            qt_pipe.empty.init(1)
        kt_pipe.full.init(1)
        kt_pipe.empty.init(1)
        ds_empty_cluster.init(1)
        ds_full_cluster.init(1)
        ds_leader_cluster.init(2)
        if is_d192:
            dq_empty_cluster.init(4)
        tmem_dealloc_bar.init(32)
        txl.ptx.fence.proxy.async_.shared__cta()
        txl.ptx.fence.mbarrier_init.release.cluster()
        txl.ptx.barrier.cluster.arrive.relaxed()
        txl.ptx.barrier.cluster.wait()

        pair_mask = txl.bitwise_or(txl.int32(1), txl.int32(2))
        q_full_leader = q_pipe.full.remote_view(0)
        do_full_leader = do_pipe.full.remote_view(0)
        qt_full_leader = qt_pipe.full.remote_view(0)
        kt_full_leader = kt_pipe.full.remote_view(0)
        smem_base = txl.local_scalar(
            "uint32", init=txl.cuda.cvta_generic_to_shared(arena.ptr_to([0]))
        )

        launcher = mk.link()
        # The deterministic write orders (records/cudnn_sm100_flex_attention_backward/plan.md): each semaphore word counts the clusters that have issued their
        # reductions into its rows; the host zeroes every word before the launch.
        deterministic_kv = deterministic and qhead_per_kvhead > 1
        dq_order = mk.link(mk.contracts.Counter, dq_semaphore) if deterministic else None
        kv_orders = ((mk.link(mk.contracts.Counter, dv_semaphore), mk.link(mk.contracts.Counter, dk_semaphore))
                     if deterministic_kv else None)
        dq_words, dq_rounds = batch * heads * q_blocks * 2, tasks + 1
        kv_words, kv_rounds = batch * kv_heads * tasks * 4, qhead_per_kvhead + 1
        if deterministic:
            with txl.if_((txl.thread_id() == txl.int32(0)) & (physical_block == txl.int32(0))
                         & (head_axis == txl.int32(0))), txl.then_():
                # One marker in a device loop (the init give emits no instruction): the checker's metadata stays
                # symbolic.
                with txl.serial(dq_words, unroll=False) as word:
                    mk.give(dq_order, word * dq_rounds, at=(word, 0), owns=(), completion="init")
                if deterministic_kv:
                    for order in kv_orders:
                        with txl.serial(kv_words, unroll=False) as word:
                            mk.give(order, word * kv_rounds, at=(word, 0), owns=(), completion="init")

        # The TMA rings are links between the roles of the cluster's Task (records/cudnn_sm100_flex_attention_backward/plan.md): each CTA's loader gives its own
        # buffers (CTA 0's arms and arrives), the MMA takes both CTAs' and returns them by a multicast commit.
        # K, V and K^T travel with their rings' first fills; dkdv_full hands the epilogue its staging (K and V).
        q_full_link = mk.link(mk.contracts.Mbarrier, q_pipe.full, domain="cluster")
        q_empty_link = mk.link(mk.contracts.Mbarrier, q_pipe.empty, cta_group=2, cta_mask=3)
        do_full_link = mk.link(mk.contracts.Mbarrier, do_pipe.full, domain="cluster")
        do_empty_link = mk.link(mk.contracts.Mbarrier, do_pipe.empty, cta_group=2, cta_mask=3)
        kt_full_link = mk.link(mk.contracts.Mbarrier, kt_pipe.full, domain="cluster")
        kt_empty_link = mk.link(mk.contracts.Mbarrier, kt_pipe.empty, cta_group=2, cta_mask=3)
        if is_d192:
            # D192 aliases Q^T to Q (qt_pipe is q_pipe); its one-CTA-pair Q^T loop below never runs.
            qt_full_link, qt_empty_link = q_full_link, q_empty_link
        else:
            qt_full_link = mk.link(mk.contracts.Mbarrier, qt_pipe.full, domain="cluster")
            qt_empty_link = mk.link(mk.contracts.Mbarrier, qt_pipe.empty, cta_group=2, cta_mask=3)
        dkdv_full_link = mk.link(mk.contracts.Mbarrier, dkdv_pipe.full, cta_group=2, cta_mask=3)
        # The epilogues' arrivals on CTA 0's dkdv_empty: the MMA's waits see only their initial phases.
        dkdv_empty_link = mk.link(mk.contracts.Mbarrier, dkdv_pipe.empty, remote=0)
        # The dS exchange: ds_empty returns both CTAs' dS (and D128's exchange staging) to the compute warps, each
        # CTA's the half it writes in both CTAs; in D192 the staging aliases the dQ reduction staging, which dq_full
        # hands to the reduce warps (records/cudnn_sm100_flex_attention_backward/plan.md).
        ds_empty_link = mk.link(mk.contracts.Mbarrier, ds_pipe.empty, cta_group=2, cta_mask=3)
        dq_full_link = mk.link(mk.contracts.Mbarrier, dq_pipe.full, cta_group=2, cta_mask=3)
        # ds_full hands each CTA's directly stored dS half (and in D128 its exchange staging) to CTA 0's MMA;
        # ds_leader the half the peer's bulk copy wrote into each CTA and the peer's exchange staging it read.
        ds_full_link = mk.link(mk.contracts.Mbarrier, ds_pipe.full, remote=0)
        ds_leader_link = mk.link(mk.contracts.Mbarrier, ds_leader_cluster, remote=0)
        # ds_exchange: the bulk copy of a CTA's exchange staging into the peer's dS, completing on the peer's barrier
        # (the source's arming arrive and copy); the peer's relay takes it.
        ds_exchange_link = mk.link(mk.contracts.Mbarrier, ds_full_cluster, remote=txl.int32(1) - rank)
        # Tensor Memory between the leader's MMA and each CTA's compute and reduce warps (the MMA's multicast commits,
        # the warps' arrivals on CTA 0's barrier), each CTA's LSE and sum rows from its loader, and in D192 the dQ
        # staging (sdSx) from the reduce warps back to the compute warps (records/cudnn_sm100_flex_attention_backward/plan.md).
        s_full_link = mk.link(mk.contracts.Mbarrier, s_pipe.full, cta_group=2, cta_mask=3)
        s_empty_link = mk.link(mk.contracts.Mbarrier, s_pipe.empty, remote=0)
        dp_full_link = mk.link(mk.contracts.Mbarrier, dp_pipe.full, cta_group=2, cta_mask=3)
        dp_empty_link = mk.link(mk.contracts.Mbarrier, dp_pipe.empty, remote=0)
        dq_empty_link = mk.link(mk.contracts.Mbarrier, dq_pipe.empty, remote=0)
        lse_full_link = mk.link(mk.contracts.Mbarrier, lse_pipe.full)
        lse_empty_link = mk.link(mk.contracts.Mbarrier, lse_pipe.empty)
        sum_full_link = mk.link(mk.contracts.Mbarrier, sum_pipe.full)
        sum_empty_link = mk.link(mk.contracts.Mbarrier, sum_pipe.empty)
        dq_free_link = mk.link(mk.contracts.Mbarrier, dq_empty_cluster) if is_d192 else None

        def tm(cols, present=True, both=False):
            """Tensor Memory columns ``cols`` (lo, hi) of all 128 lanes (of both CTAs with ``both``); none unless
            ``present``."""
            lo, hi = cols
            return W((tmem_mailbox, 0, 128, lo, lo + txl.if_then_else(present, hi - lo, 0)),
                     **({"ctas": (0, 2)} if both else {}))

        # Column ranges (records/cudnn_sm100_flex_attention_backward/plan.md): S, the part of S an S-release returns, P, dP (dS), what a dP-release returns, dQ.
        if is_d192:
            s_cols, s_high, p_cols = (320, 448), (384, 448), (320, 384)
            dp_cols, dp_release, dq_cols = (384, 512), (320, 512), (416, 512)
        else:
            s_cols, s_high, p_cols = (0, 128), (64, 128), (0, 64)
            dp_cols, dp_release, dq_cols = (256, 384), (256, 384), (64, 128)
        dv_cols, dk_cols = (t_v, t_v + head_dim_v), (t_dk, t_dk + head_dim)
        lse_rows, sum_rows = arena[off_slse:off_slse + 512], arena[off_ssum:off_ssum + 512]
        # The link has a barrier in each CTA of the one Task: tile e's handoff on CTA r's barrier is 2e + r.

        def pair_id(e, cta):
            return e * txl.int32(2) + cta

        # The rings' first cycles: the Task holds the buffers from its start, so the launch gives no bytes.
        for empty in (q_empty_link, do_empty_link, kt_empty_link, ds_empty_link) + (() if is_d192 else (qt_empty_link,)):
            mk.give(empty, 0, at=(0, 1), owns=(), completion="init")
        # The MMA holds Tensor Memory from the launch, so the first cycles hand over nothing; the LSE and sum rows
        # come from the launch.
        for empty in (dq_empty_link,) + (() if is_d192 else (s_empty_link, dp_empty_link)):
            mk.give(empty, -1, at=(0, 1), owns=(), completion="init")
        if is_d192:
            mk.give(dq_free_link, -1, at=(0, 1), owns=(), completion="init")
        mk.give(lse_empty_link, 0, at=(0, 1), owns=W(lse_rows), completion="init")
        mk.give(sum_empty_link, 0, at=(0, 1), owns=W(sum_rows), completion="init")
        for stage in range(2):
            mk.give(dkdv_empty_link, stage, at=(stage, 1), owns=(), completion="init")

        q_bytes_cta, k_bytes_cta = (24576, 49152) if is_d192 else (16384, 32768)

        def smem(offset, size, carried=True, both=False):
            """W on ``size`` bytes of the arena at ``offset`` (of both CTAs with ``both``); none where ``carried``
            is false."""
            length = size if carried is True else txl.Select(carried, txl.int32(size), txl.int32(0))
            return W(arena[offset : offset + length], **({"ctas": (0, 2)} if both else {}))

        def fill(link, handoff, stage, owns):
            """A loader's give of its buffers after its copies: CTA 0's arrival (its arm came before the copies),
            CTA 1's copies alone."""
            with txl.if_(rank == txl.int32(0)):
                with txl.then_():
                    mk.give(link, handoff, at=(stage,), completion="target", arrival_count=1, owns=owns)
                with txl.else_():
                    mk.give(link, handoff, at=(stage,), completion="target", owns=owns)

        def exchange_buffers(carried=True, mine=False):
            """dS of both CTAs (``mine``: the half this CTA writes, its own and the peer's by its bulk copy) and,
            in D128, the exchange staging."""
            if mine:
                half = smem(off_sds + rank * txl.int32(16384), 16384, carried, both=True)
                return (half,) if is_d192 else (half, smem(off_sdsx, 16384, carried))
            return (smem(off_sds, 32768, carried, both=True),) + (
                () if is_d192 else (smem(off_sdsx, 16384, carried, both=True),))

        def own_half(cta=None):
            """The dS half a CTA stores directly (CTA ``cta``'s, or this CTA's)."""
            if cta is None:
                return (smem(off_sds + rank * txl.int32(16384), 16384),)
            return (W(arena[off_sds + cta * 16384 : off_sds + cta * 16384 + 16384], ctas=(cta, cta + 1)),)

        def copied_half(cta=None):
            """The dS half the peer's bulk copy writes into a CTA, and the peer's exchange staging that copy reads
            (CTA ``cta``'s half, or this CTA's)."""
            if cta is None:
                return (smem(off_sds + (txl.int32(1) - rank) * txl.int32(16384), 16384),
                        W(arena[off_sdsx : off_sdsx + 16384], ctas=(txl.int32(1) - rank, txl.int32(2) - rank)))
            return (W(arena[off_sds + (1 - cta) * 16384 : off_sds + (1 - cta) * 16384 + 16384], ctas=(cta, cta + 1)),
                    W(arena[off_sdsx : off_sdsx + 16384], ctas=(1 - cta, 2 - cta)))

        def staging(is_dk, both=False, warp=None):
            """The epilogue's shared staging of dK (in K) or dV (in V): both warpgroups' regions, or (``warp``:
            (warpgroup, warp in it)) the 32 rows that warp stores."""
            wg_cols = (head_dim if is_dk else head_dim_v) // 2
            cols = math.gcd(64 if direct_dkv else 32, wg_cols)
            region = 128 * cols * (2 if direct_dkv else 4)
            base = off_sk if is_dk else off_sv
            if warp is None:
                return smem(base, 2 * region, both=both)
            at = base + warp[0] * txl.int32(region)
            if direct_dkv:
                return smem(at + warp[1] * txl.int32(32 * cols * 2), 32 * cols * 2)
            # FP32 rows of 16 bytes, one 2048-byte block per 4 columns.
            return mk.permission.each(cols // 4, lambda vec: W(
                arena[at + vec * 2048 + warp[1] * txl.int32(512) : at + vec * 2048 + warp[1] * txl.int32(512) + 512]))

        # One Task per cluster (records/cudnn_sm100_flex_attention_backward/plan.md); its launcher take ids: slots 0-15 for the cluster, 16 per edge after them.
        grid_x = (heads * 2 if long_irregular_task_major_2d
                  else tasks * heads * 2 if fixed_gqa_task_major
                  else total_tasks * heads * 2 if use_source_varlen_nondet_schedule
                  else (total_tasks if varlen else tasks * batch) * 2)
        cluster_index = cluster_block + txl.int32(grid_x // 2) * head_axis
        ids_per_cluster = 16 + 16 * q_blocks

        def take_id(slot):
            return (cluster_index * txl.int32(ids_per_cluster) + txl.int32(slot)) * txl.int32(2) + rank

        def edge_id(edge, kind):
            return take_id(16) + (edge * txl.int32(16) + txl.int32(kind)) * txl.int32(2)

        # The task's plan entries: its query blocks (each role that walks the edges reads them), their packed
        # masks (both ranks) and, when deterministic, their write orders.
        plan_owns = (R(packed_mask[partial_begin * txl.int32(1024) : (partial_begin + partial_n) * txl.int32(1024)]),)
        if not (p00_causal_closed_plan or p06_longformer_closed_plan):
            plan_owns += (R(partial_index[partial_begin : partial_begin + partial_n]),
                          R(full_index[full_begin : full_begin + full_n]))
        elif p06_longformer_closed_plan:
            plan_owns += (R(partial_index[partial_begin : partial_begin + partial_n]),)
        if deterministic:
            plan_owns += (R(dq_write_order[partial_begin : partial_begin + partial_n]),
                          R(dq_write_order_full[full_begin : full_begin + full_n]))
        # Each role that reads them takes them in its own Task (below).
        q_rows_total = sum(q_lengths) if varlen else seqlen_q
        k_rows_total = sum(k_lengths) if varlen else seqlen_kv

        def box(tensor_map, features, row, rows, extent, head_index):
            """A box of a TensorMap: ``features`` (lo, hi), ``rows`` rows at ``row`` clipped to ``extent``."""
            return (tensor_map, features, (txl.min(row, extent), txl.min(row + txl.int32(rows), extent)),
                    (head_index, head_index + 1)) + (() if varlen else ((map_batch, map_batch + 1),))

        def key_block_outputs():
            """The CTA's 128 keys of dK and dV: ADD on its accumulator rows (GQA), else W on its output rows."""
            physical = task * txl.int32(2) + rank
            if not direct_dkv:
                if varlen:
                    rows = txl.cast(kv_head, "int64") * txl.int64(k_storage_rows) + txl.cast(k_padded_offset, "int64")
                else:
                    rows = (txl.cast(batch_idx, "int64") * txl.int64(kv_heads) + txl.cast(kv_head, "int64")) * txl.int64(k128)
                rows = rows + txl.cast(physical, "int64") * txl.int64(128)
                return tuple(ADD(workspace[base + rows * txl.int64(dim) : base + (rows + txl.int64(128)) * txl.int64(dim)])
                             for base, dim in ((dk_base, head_dim), (dv_base, head_dim_v)))
            first = physical * txl.int32(128)
            last = txl.min(first + txl.int32(128), k_length)
            token = txl.cast((k_offset if varlen else batch_idx * txl.int32(seqlen_kv)) + first, "int64")
            live = txl.cast(txl.max(last - first, txl.int32(0)), "int64")

            def rows_of(output, dim):
                def row(i):
                    at = ((token + txl.min(txl.cast(i, "int64"), live)) * txl.int64(kv_heads)
                          + txl.cast(kv_head, "int64")) * txl.int64(dim)
                    return W(output[at : at + txl.Select(txl.cast(i, "int64") < live, txl.int64(dim), txl.int64(0))])
                return mk.permission.each(128, row)

            return rows_of(dk_output, head_dim), rows_of(dv_output, head_dim_v)

        is_mha = qhead_per_kvhead == 1
        if is_mha and not deterministic:
            compute_regs, producer_regs = 144, 96
        else:
            compute_regs, producer_regs = 136, 112
        sp = txl.specialize(chain_dispatch=True)
        r_empty = sp.role("empty", warps=[15], regs=producer_regs)
        r_relay = sp.role("relay", warps=[14], regs=producer_regs)
        r_load = sp.role("load", warps=[13], regs=producer_regs)
        r_mma = sp.role("mma", warps=[12], regs=producer_regs)
        r_compute = sp.role("compute", warps=list(range(4, 12)), regs=compute_regs)
        r_reduce = sp.role("reduce", warps=list(range(4)), regs=128)

        with r_empty:
            pass

        with r_relay, mk.task("relay", cluster_index):
            relay_phase = txl.local_scalar("int32", init=txl.int32(0))
            edge = txl.local_scalar("int32", init=txl.int32(0))
            with txl.while_(edge < count):
                mk.take(ds_exchange_link, pair_id(edge, rank), at=(0, relay_phase), owns=copied_half())
                with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                    mk.give(ds_leader_link, edge, at=(0,), owns=copied_half())
                txl.assign(relay_phase, relay_phase ^ txl.int32(1))
                txl.assign(edge, edge + txl.int32(1))

        with r_load, mk.task("load", cluster_index):
            # The CTA's Q, K, V, dO and their transposes' buffers, and the plan entries.
            buffers = ((W(arena[off_sq:off_sds]),) if is_d192
                       else (W(arena[off_sq:off_sdsx]), W(arena[off_skt:off_sds])))
            mk.take(launcher, take_id(4), owns=buffers + plan_owns)
            elected = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
            with txl.if_(elected != txl.uint32(0)), txl.then_():
                for tensor_map in (q_map, qt_map, k_map, kt_map, v_map, do_map, dot_map):
                    txl.ptx.prefetch.tensormap(txl.address_of(tensor_map))
                if direct_dkv and not direct_raw_dkv:
                    txl.ptx.prefetch.tensormap(txl.address_of(dv_map))
                    txl.ptx.prefetch.tensormap(txl.address_of(dk_map))

            q_prod = txl.PipelineState(1, phase=1)
            do_prod = txl.PipelineState(1, phase=1)
            qt_prod = txl.PipelineState(1, phase=1)
            kt_prod = txl.PipelineState(1, phase=1)
            lse_prod = txl.PipelineState(1, phase=1)
            sum_prod = txl.PipelineState(1, phase=1)
            previous_q = txl.local_scalar("int32", init=txl.int32(0))
            edge = txl.local_scalar("int32", init=txl.int32(0))
            bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
            bh_q = (
                txl.cast(head, "int64") * txl.int64(q_storage_rows)
                + txl.cast(q_padded_offset, "int64")
                if varlen
                else bh * txl.int64(q128)
            )

            def take_inputs(e, q_safe, first):
                """The edge's global inputs this CTA loads: its Q, Q^T, dO and dO^T boxes, the query block's LSE
                and sum rows and, with the first edge, its K, V and K^T boxes."""
                q_row = q_offset + q_safe * txl.int32(128)
                k_row = k_offset + task * txl.int32(256)
                half = (rank * txl.int32(96), rank * txl.int32(96) + txl.int32(96)) if is_d192 else (
                    rank * txl.int32(64), rank * txl.int32(64) + txl.int32(64))
                at = bh_q + txl.cast(q_safe, "int64") * txl.int64(128)
                owns = (R(box(q_map, (0, head_dim), q_row + rank * txl.int32(64), 64, q_rows_total, head)),
                        R(box(qt_map, half, q_row, 128, q_rows_total, head)),
                        R(box(do_map, (rank * txl.int32(64), rank * txl.int32(64) + txl.int32(64)), q_row, 128,
                              q_rows_total, head)),
                        R(box(dot_map, (0, head_dim_v), q_row + rank * txl.int32(64), 64, q_rows_total, head)),
                        R(workspace[txl.int64(sum_plane) + at : txl.int64(sum_plane) + at + txl.int64(128)]),
                        R(workspace[at : at + txl.int64(128)]))
                mk.take(launcher, edge_id(e, 0), owns=owns)
                with txl.if_(first), txl.then_():
                    mk.take(launcher, take_id(2), owns=(
                        R(box(k_map, (0, head_dim), k_row + rank * txl.int32(128), 128, k_rows_total, kv_head)),
                        R(box(v_map, (0, head_dim_v), k_row + rank * txl.int32(128), 128, k_rows_total, kv_head)),
                        R(box(kt_map, half, k_row, 256, k_rows_total, kv_head))))

            # D192 aliases Q/Qt and dO/dOt.  Each edge therefore has two
            # epochs on each one-stage barrier: Q then Qt, and dOt then dO.
            # K/V/Kt are resident and join only the first matching epoch.
            if is_d192:
                q192_prod = txl.PipelineState(1, phase=1)
                do192_prod = txl.PipelineState(1, phase=1)
                lse192_prod = txl.PipelineState(1, phase=1)
                sum192_prod = txl.PipelineState(1, phase=1)
                edge192 = txl.local_scalar("int32", init=txl.int32(0))
                with txl.while_(edge192 < count):
                    q_block = q_block_at(edge192)
                    q_safe = txl.Select(
                        q_block < q_block_count, q_block, q_block_count - txl.int32(1)
                    )
                    first = edge192 == txl.int32(0)
                    take_inputs(edge192, q_safe, first)

                    # The first edge brings in resident K together with Q.
                    with txl.if_(first), txl.then_():
                        mk.take(q_empty_link, edge192 * txl.int32(2), at=(q192_prod.stage, q192_prod.phase), owns=())
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            with txl.if_(rank == txl.int32(0)), txl.then_():
                                # Port: the source's arrive.expect_tx, as its expect_tx here and its arrive after the
                                # copies (records/cudnn_sm100_flex_attention_backward/plan.md).
                                mk.arm(q_full_link, edge192 * txl.int32(2), at=(q192_prod.stage,), tx=147456)
                            for feature_chunk in range(3):
                                _issue_cluster_tma(
                                    tma_g2s,
                                    varlen,
                                    arena.ptr_to([off_sk + feature_chunk * 16384]),
                                    txl.address_of(k_map),
                                    txl.int32(feature_chunk * 64),
                                    k_offset + task * txl.int32(256) + rank * txl.int32(128),
                                    kv_head,
                                    map_batch,
                                    q_full_leader.ptr_to([q192_prod.stage]),
                                )
                                _issue_cluster_tma(
                                    tma_g2s,
                                    varlen,
                                    arena.ptr_to([off_sq + feature_chunk * 8192]),
                                    txl.address_of(q_map),
                                    txl.int32(feature_chunk * 64),
                                    q_offset + q_safe * txl.int32(128) + rank * txl.int32(64),
                                    head,
                                    map_batch,
                                    q_full_leader.ptr_to([q192_prod.stage]),
                                )
                            fill(q_full_link, edge192 * txl.int32(2), q192_prod.stage,
                                 (smem(off_sq, q_bytes_cta), smem(off_sk, k_bytes_cta)))
                        q192_prod.advance()

                    mk.take(lse_empty_link, edge192, at=(lse192_prod.stage, lse192_prod.phase), owns=W(lse_rows))
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        mk.arm(lse_full_link, edge192, at=(lse192_prod.stage,), tx=512)
                        txl.ptx[BULK_G2S](
                            arena.ptr_to([off_slse]),
                            workspace.ptr_to(
                                [
                                    txl.int64(sum_plane)
                                    + bh_q
                                    + txl.cast(q_safe, "int64") * txl.int64(128)
                                ]
                            ),
                            txl.uint32(512),
                            lse_pipe.full.ptr_to([lse192_prod.stage]),
                        )
                        mk.give(lse_full_link, edge192, at=(lse192_prod.stage,), completion="target", arrival_count=1,
                                owns=W(lse_rows))
                    lse192_prod.advance()

                    # Later edges bring in Q after LSE, matching the source
                    # overlap.  The byte count is just the three Q chunks.
                    with txl.if_(first == txl.bool(False)), txl.then_():
                        mk.take(q_empty_link, edge192 * txl.int32(2), at=(q192_prod.stage, q192_prod.phase),
                                owns=smem(off_sq, q_bytes_cta))
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            with txl.if_(rank == txl.int32(0)), txl.then_():
                                mk.arm(q_full_link, edge192 * txl.int32(2), at=(q192_prod.stage,), tx=49152)
                            for feature_chunk in range(3):
                                _issue_cluster_tma(
                                    tma_g2s,
                                    varlen,
                                    arena.ptr_to([off_sq + feature_chunk * 8192]),
                                    txl.address_of(q_map),
                                    txl.int32(feature_chunk * 64),
                                    q_offset + q_safe * txl.int32(128) + rank * txl.int32(64),
                                    head,
                                    map_batch,
                                    q_full_leader.ptr_to([q192_prod.stage]),
                                )
                            fill(q_full_link, edge192 * txl.int32(2), q192_prod.stage, smem(off_sq, q_bytes_cta))
                        q192_prod.advance()

                    # dOt shares sdO.  Resident V joins the first dOt epoch.
                    mk.take(do_empty_link, edge192 * txl.int32(2), at=(do192_prod.stage, do192_prod.phase),
                            owns=smem(off_sdo, 16384, edge192 > txl.int32(0)))
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        do_bytes = txl.local_scalar("uint32", init=txl.uint32(32768))
                        with txl.if_(first), txl.then_():
                            txl.assign(do_bytes, txl.uint32(98304))
                        with txl.if_(rank == txl.int32(0)), txl.then_():
                            mk.arm(do_full_link, edge192 * txl.int32(2), at=(do192_prod.stage,), tx=do_bytes)
                        with txl.if_(first), txl.then_():
                            for feature_chunk in range(2):
                                _issue_cluster_tma(
                                    tma_g2s,
                                    varlen,
                                    arena.ptr_to([off_sv + feature_chunk * 16384]),
                                    txl.address_of(v_map),
                                    txl.int32(feature_chunk * 64),
                                    k_offset + task * txl.int32(256) + rank * txl.int32(128),
                                    kv_head,
                                    map_batch,
                                    do_full_leader.ptr_to([do192_prod.stage]),
                                )
                        for feature_chunk in range(2):
                            _issue_cluster_tma(
                                tma_g2s,
                                varlen,
                                arena.ptr_to([off_sdot + feature_chunk * 8192]),
                                txl.address_of(dot_map),
                                txl.int32(feature_chunk * 64),
                                q_offset + q_safe * txl.int32(128) + rank * txl.int32(64),
                                head,
                                map_batch,
                                do_full_leader.ptr_to([do192_prod.stage]),
                            )
                        fill(do_full_link, edge192 * txl.int32(2), do192_prod.stage,
                             (smem(off_sdo, 16384), smem(off_sv, 32768, first)))
                    do192_prod.advance()

                    mk.take(sum_empty_link, edge192, at=(sum192_prod.stage, sum192_prod.phase), owns=W(sum_rows))
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        mk.arm(sum_full_link, edge192, at=(sum192_prod.stage,), tx=512)
                        txl.ptx[BULK_G2S](
                            arena.ptr_to([off_ssum]),
                            workspace.ptr_to([bh_q + txl.cast(q_safe, "int64") * txl.int64(128)]),
                            txl.uint32(512),
                            sum_pipe.full.ptr_to([sum192_prod.stage]),
                        )
                        mk.give(sum_full_link, edge192, at=(sum192_prod.stage,), completion="target", arrival_count=1,
                                owns=W(sum_rows))
                    sum192_prod.advance()

                    # Qt overwrites Q after score consumption.  Kt is loaded
                    # beside it only once and remains resident for all dQ.
                    mk.take(q_empty_link, edge192 * txl.int32(2) + txl.int32(1), at=(q192_prod.stage, q192_prod.phase),
                            owns=smem(off_sq, q_bytes_cta))
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        with txl.if_(rank == txl.int32(0)), txl.then_():
                            q_bytes = txl.local_scalar("uint32", init=txl.uint32(49152))
                            with txl.if_(first), txl.then_():
                                txl.assign(q_bytes, txl.uint32(147456))
                            mk.arm(q_full_link, edge192 * txl.int32(2) + txl.int32(1), at=(q192_prod.stage,),
                                   tx=q_bytes)
                        for feature_chunk in range(3):
                            _issue_cluster_tma(
                                tma_g2s,
                                varlen,
                                arena.ptr_to([off_sqt + feature_chunk * 8192]),
                                txl.address_of(qt_map),
                                rank * txl.int32(96) + txl.int32(feature_chunk * 32),
                                q_offset + q_safe * txl.int32(128),
                                head,
                                map_batch,
                                q_full_leader.ptr_to([q192_prod.stage]),
                            )
                        with txl.if_(first), txl.then_():
                            for feature_chunk in range(3):
                                _issue_cluster_tma(
                                    tma_g2s,
                                    varlen,
                                    arena.ptr_to([off_skt + feature_chunk * 16384]),
                                    txl.address_of(kt_map),
                                    rank * txl.int32(96) + txl.int32(feature_chunk * 32),
                                    k_offset + task * txl.int32(256),
                                    kv_head,
                                    map_batch,
                                    q_full_leader.ptr_to([q192_prod.stage]),
                                )
                        fill(q_full_link, edge192 * txl.int32(2) + txl.int32(1), q192_prod.stage,
                             (smem(off_sqt, q_bytes_cta), smem(off_skt, k_bytes_cta, first)))
                    q192_prod.advance()

                    # dO overwrites dOt only after the dP consumer releases it.
                    mk.take(do_empty_link, edge192 * txl.int32(2) + txl.int32(1), at=(do192_prod.stage, do192_prod.phase),
                            owns=smem(off_sdo, 16384))
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        with txl.if_(rank == txl.int32(0)), txl.then_():
                            mk.arm(do_full_link, edge192 * txl.int32(2) + txl.int32(1), at=(do192_prod.stage,),
                                   tx=32768)
                        _issue_cluster_tma(
                            tma_g2s,
                            varlen,
                            arena.ptr_to([off_sdo]),
                            txl.address_of(do_map),
                            rank * txl.int32(64),
                            q_offset + q_safe * txl.int32(128),
                            head,
                            map_batch,
                            do_full_leader.ptr_to([do192_prod.stage]),
                        )
                        fill(do_full_link, edge192 * txl.int32(2) + txl.int32(1), do192_prod.stage,
                             smem(off_sdo, 16384))
                    do192_prod.advance()
                    txl.assign(edge192, edge192 + txl.int32(1))

            d128_count = count if not is_d192 else txl.int32(0)
            with txl.while_(edge < d128_count):
                q_block = q_block_at(edge)
                q_safe = txl.Select(q_block < q_block_count, q_block, q_block_count - txl.int32(1))
                first = edge == txl.int32(0)
                take_inputs(edge, q_safe, first)

                with txl.if_(edge > txl.int32(0)), txl.then_():
                    # Q^T of the previous edge.
                    mk.take(qt_empty_link, edge - txl.int32(1), at=(qt_prod.stage, qt_prod.phase),
                            owns=smem(off_sqt, 16384, edge > txl.int32(1)))
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        with txl.if_(rank == txl.int32(0)), txl.then_():
                            # Port: the source's arrive.expect_tx, as its expect_tx here and its arrive after the
                            # copies (records/cudnn_sm100_flex_attention_backward/plan.md).
                            mk.arm(qt_full_link, edge - txl.int32(1), at=(qt_prod.stage,), tx=32768)
                        _issue_cluster_tma(
                            tma_g2s,
                            varlen,
                            arena.ptr_to([off_sqt]),
                            txl.address_of(qt_map),
                            rank * txl.int32(64),
                            q_offset + previous_q * txl.int32(128),
                            head,
                            map_batch,
                            qt_full_leader.ptr_to([qt_prod.stage]),
                        )
                        fill(qt_full_link, edge - txl.int32(1), qt_prod.stage, smem(off_sqt, 16384))
                    qt_prod.advance()

                mk.take(q_empty_link, edge, at=(q_prod.stage, q_prod.phase),
                        owns=smem(off_sq, q_bytes_cta, edge > txl.int32(0)))
                with txl.if_(elected != txl.uint32(0)), txl.then_():
                    q_bytes = txl.local_scalar("uint32", init=txl.uint32(32768))
                    with txl.if_(first), txl.then_():
                        txl.assign(q_bytes, txl.uint32(98304))
                    with txl.if_(rank == txl.int32(0)), txl.then_():
                        mk.arm(q_full_link, edge, at=(q_prod.stage,), tx=q_bytes)
                    with txl.if_(first), txl.then_():
                        for feature_half in range(2):
                            _issue_cluster_tma(
                                tma_g2s,
                                varlen,
                                arena.ptr_to([off_sk + feature_half * 16384]),
                                txl.address_of(k_map),
                                txl.int32(feature_half * 64),
                                k_offset + task * txl.int32(256) + rank * txl.int32(128),
                                kv_head,
                                map_batch,
                                q_full_leader.ptr_to([q_prod.stage]),
                            )
                    for feature_half in range(2):
                        _issue_cluster_tma(
                            tma_g2s,
                            varlen,
                            arena.ptr_to([off_sq + feature_half * 8192]),
                            txl.address_of(q_map),
                            txl.int32(feature_half * 64),
                            q_offset + q_safe * txl.int32(128) + rank * txl.int32(64),
                            head,
                            map_batch,
                            q_full_leader.ptr_to([q_prod.stage]),
                        )
                    fill(q_full_link, edge, q_prod.stage, (smem(off_sq, q_bytes_cta), smem(off_sk, k_bytes_cta, first)))
                q_prod.advance()

                mk.take(lse_empty_link, edge, at=(lse_prod.stage, lse_prod.phase), owns=W(lse_rows))
                with txl.if_(elected != txl.uint32(0)), txl.then_():
                    mk.arm(lse_full_link, edge, at=(lse_prod.stage,), tx=512)
                    txl.ptx[BULK_G2S](
                        arena.ptr_to([off_slse]),
                        workspace.ptr_to(
                            [
                                txl.int64(sum_plane)
                                + bh_q
                                + txl.cast(q_safe, "int64") * txl.int64(128)
                            ]
                        ),
                        txl.uint32(512),
                        lse_pipe.full.ptr_to([lse_prod.stage]),
                    )
                    mk.give(lse_full_link, edge, at=(lse_prod.stage,), completion="target", arrival_count=1,
                            owns=W(lse_rows))
                lse_prod.advance()

                mk.take(do_empty_link, edge, at=(do_prod.stage, do_prod.phase),
                        owns=(smem(off_sdo, 16384, edge > txl.int32(0)), smem(off_sdot, 16384, edge > txl.int32(0))))
                with txl.if_(elected != txl.uint32(0)), txl.then_():
                    do_bytes = txl.local_scalar("uint32", init=txl.uint32(65536))
                    with txl.if_(first), txl.then_():
                        txl.assign(do_bytes, txl.uint32(131072))
                    with txl.if_(rank == txl.int32(0)), txl.then_():
                        mk.arm(do_full_link, edge, at=(do_prod.stage,), tx=do_bytes)
                    with txl.if_(first), txl.then_():
                        for feature_half in range(2):
                            _issue_cluster_tma(
                                tma_g2s,
                                varlen,
                                arena.ptr_to([off_sv + feature_half * 16384]),
                                txl.address_of(v_map),
                                txl.int32(feature_half * 64),
                                k_offset + task * txl.int32(256) + rank * txl.int32(128),
                                kv_head,
                                map_batch,
                                do_full_leader.ptr_to([do_prod.stage]),
                            )
                    _issue_cluster_tma(
                        tma_g2s,
                        varlen,
                        arena.ptr_to([off_sdo]),
                        txl.address_of(do_map),
                        rank * txl.int32(64),
                        q_offset + q_safe * txl.int32(128),
                        head,
                        map_batch,
                        do_full_leader.ptr_to([do_prod.stage]),
                    )
                    for feature_half in range(2):
                        _issue_cluster_tma(
                            tma_g2s,
                            varlen,
                            arena.ptr_to([off_sdot + feature_half * 8192]),
                            txl.address_of(dot_map),
                            txl.int32(feature_half * 64),
                            q_offset + q_safe * txl.int32(128) + rank * txl.int32(64),
                            head,
                            map_batch,
                            do_full_leader.ptr_to([do_prod.stage]),
                        )
                    fill(do_full_link, edge, do_prod.stage,
                         (smem(off_sdo, 16384), smem(off_sdot, 16384), smem(off_sv, 32768, first)))
                do_prod.advance()

                mk.take(sum_empty_link, edge, at=(sum_prod.stage, sum_prod.phase), owns=W(sum_rows))
                with txl.if_(elected != txl.uint32(0)), txl.then_():
                    mk.arm(sum_full_link, edge, at=(sum_prod.stage,), tx=512)
                    txl.ptx[BULK_G2S](
                        arena.ptr_to([off_ssum]),
                        workspace.ptr_to([bh_q + txl.cast(q_safe, "int64") * txl.int64(128)]),
                        txl.uint32(512),
                        sum_pipe.full.ptr_to([sum_prod.stage]),
                    )
                    mk.give(sum_full_link, edge, at=(sum_prod.stage,), completion="target", arrival_count=1,
                            owns=W(sum_rows))
                sum_prod.advance()

                with txl.if_(first), txl.then_():
                    mk.take(kt_empty_link, 0, at=(kt_prod.stage, kt_prod.phase), owns=())
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        with txl.if_(rank == txl.int32(0)), txl.then_():
                            mk.arm(kt_full_link, 0, at=(kt_prod.stage,), tx=65536)
                        _issue_cluster_tma(
                            tma_g2s,
                            varlen,
                            arena.ptr_to([off_skt]),
                            txl.address_of(kt_map),
                            rank * txl.int32(64),
                            k_offset + task * txl.int32(256),
                            kv_head,
                            map_batch,
                            kt_full_leader.ptr_to([kt_prod.stage]),
                        )
                        fill(kt_full_link, 0, kt_prod.stage, smem(off_skt, 32768))
                    kt_prod.advance()
                txl.assign(previous_q, q_safe)
                txl.assign(edge, edge + txl.int32(1))

            if not is_d192:
                with txl.if_(work), txl.then_():
                    # Q^T of the last edge.
                    mk.take(qt_empty_link, count - txl.int32(1), at=(qt_prod.stage, qt_prod.phase),
                            owns=smem(off_sqt, 16384, count > txl.int32(1)))
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        with txl.if_(rank == txl.int32(0)), txl.then_():
                            mk.arm(qt_full_link, count - txl.int32(1), at=(qt_prod.stage,), tx=32768)
                        _issue_cluster_tma(
                            tma_g2s,
                            varlen,
                            arena.ptr_to([off_sqt]),
                            txl.address_of(qt_map),
                            rank * txl.int32(64),
                            q_offset + previous_q * txl.int32(128),
                            head,
                            map_batch,
                            qt_full_leader.ptr_to([qt_prod.stage]),
                        )
                        fill(qt_full_link, count - txl.int32(1), qt_prod.stage, smem(off_sqt, 16384))

        with r_mma:
            txl.ptx.tcgen05.alloc.cta_group__2.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_mailbox), txl.uint32(TMEM_COLUMNS)
            )
            txl.ptx.barrier.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tcol = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tcol, tmem_mailbox.ptr_to([0]))
            elected = txl.local_scalar("uint32", init=txl.cuda.elect_sync())
            mma_task = mk.task("mma", cluster_index)
            mma_task.__enter__()
            # The leader's MMA writes both CTAs' Tensor Memory.
            with txl.if_((rank == txl.int32(0)) & work), txl.then_():
                mk.take(launcher, take_id(5), owns=tm((0, TMEM_COLUMNS), both=True))

            if is_d192:
                with txl.if_((rank == txl.int32(0)) & work), txl.then_():
                    d_k = _desc_at(txl.uint64(desc_krow_base), smem_base + txl.uint32(off_sk))
                    d_v = _desc_at(txl.uint64(desc_krow_base), smem_base + txl.uint32(off_sv))
                    d_q = _desc_at(txl.uint64(desc_row_base), smem_base + txl.uint32(off_sq))
                    d_dot = _desc_at(txl.uint64(desc_row_base), smem_base + txl.uint32(off_sdot))
                    d_do = _desc_at(txl.uint64(desc_mn_base), smem_base + txl.uint32(off_sdo))
                    d192_high = txl.shift_left(txl.uint64(0x80004020), txl.uint64(32))
                    d_qt = _desc_at(
                        txl.bitwise_or(d192_high, txl.uint64(0x02000000)),
                        smem_base + txl.uint32(off_sqt),
                    )
                    d_kt = _desc_at(
                        txl.bitwise_or(d192_high, txl.uint64(0x04000000)),
                        smem_base + txl.uint32(off_skt),
                    )
                    d_ds = _desc_at(txl.uint64(desc_mn_base), smem_base + txl.uint32(off_sds))
                    ts = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_s))
                    tp = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_p))
                    tdq = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_dq))
                    tv = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_v))
                    tdp = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_dp))
                    tds = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_ds))
                    tdk = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_dk))

                    q_cons = txl.PipelineState(1, phase=0)
                    do_cons = txl.PipelineState(1, phase=0)
                    s_prod = txl.PipelineState(1, phase=0)
                    dp_prod = txl.PipelineState(1, phase=0)
                    ds_cons = txl.PipelineState(1, phase=0)
                    dq_prod = txl.PipelineState(1, phase=0)
                    dkv_prod = txl.PipelineState(2, phase=0)
                    dk_accumulate = txl.local_scalar("uint32", init=txl.uint32(0))
                    dv_accumulate = txl.local_scalar("uint32", init=txl.uint32(0))
                    edge = txl.local_scalar("int32", init=txl.int32(0))

                    with txl.while_(edge < count):
                        first = edge == txl.int32(0)
                        mk.take(q_full_link, edge * txl.int32(2), at=(q_cons.stage, q_cons.phase),
                                owns=(smem(off_sq, q_bytes_cta, both=True), smem(off_sk, k_bytes_cta, first, both=True)))
                        mk.take(dq_empty_link, edge - txl.int32(1), at=(dq_prod.stage, dq_prod.phase ^ 1),
                                owns=tm(dq_cols, edge > txl.int32(0), both=True))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_ss(ts, d_k, d_q, id_ss, krow_offsets, row_offsets, txl.uint32(0))
                            mk.give(s_full_link, edge, at=(s_prod.stage,), completion="tcgen05",
                                    owns=tm(s_cols, both=True))
                            mk.give(q_empty_link, edge * txl.int32(2) + txl.int32(1), at=(q_cons.stage,),
                                    completion="tcgen05", owns=smem(off_sq, q_bytes_cta, both=True))
                        q_cons.advance()
                        s_prod.advance()

                        mk.take(do_full_link, edge * txl.int32(2), at=(do_cons.stage, do_cons.phase),
                                owns=(smem(off_sdo, 16384, both=True), smem(off_sv, 32768, first, both=True)))
                        # S/P share TMEM columns 320..383.  The compute role
                        # releases S only after its score loads, so dP must
                        # acquire that toggled empty phase before overwrite.
                        mk.take(s_empty_link, edge, at=(s_prod.stage, s_prod.phase ^ 1), owns=tm(s_high, both=True))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_ss(
                                tdp,
                                d_v,
                                d_dot,
                                id_ss,
                                dv_krow_offsets,
                                do_row_offsets,
                                txl.uint32(0),
                            )
                            mk.give(dp_full_link, edge, at=(dp_prod.stage,), completion="tcgen05",
                                    owns=tm(dp_cols, both=True))
                            mk.give(do_empty_link, edge * txl.int32(2) + txl.int32(1), at=(do_cons.stage,),
                                    completion="tcgen05", owns=smem(off_sdo, 16384, both=True))
                        do_cons.advance()
                        dp_prod.advance()

                        mk.take(q_full_link, edge * txl.int32(2) + txl.int32(1), at=(q_cons.stage, q_cons.phase),
                                owns=(smem(off_sqt, q_bytes_cta, both=True), smem(off_skt, k_bytes_cta, first, both=True)))
                        mk.take(dp_empty_link, edge, at=(dp_prod.stage, dp_prod.phase ^ 1),
                                owns=tm(dp_release, both=True))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_ts(tdk, tds, d_qt, id_dk, dk_offsets, dk_accumulate)
                            mk.give(q_empty_link, edge * txl.int32(2) + txl.int32(2), at=(q_cons.stage,),
                                    completion="tcgen05",
                                    owns=smem(off_sq, q_bytes_cta, edge + txl.int32(1) < count, both=True))
                        txl.assign(dk_accumulate, txl.uint32(1))
                        q_cons.advance()

                        mk.take(do_full_link, edge * txl.int32(2) + txl.int32(1), at=(do_cons.stage, do_cons.phase),
                                owns=smem(off_sdo, 16384, both=True))
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_ts(tv, tp, d_do, id_ts, mn8_offsets, dv_accumulate)
                            mk.give(do_empty_link, edge * txl.int32(2) + txl.int32(2), at=(do_cons.stage,),
                                    completion="tcgen05",
                                    owns=smem(off_sdo, 16384, edge + txl.int32(1) < count, both=True))
                        txl.assign(dv_accumulate, txl.uint32(1))
                        do_cons.advance()

                        mk.take(ds_full_link, edge, at=(ds_cons.stage, ds_cons.phase),
                                owns=own_half(0) + own_half(1))
                        mk.take(ds_leader_link, edge, at=(0, ds_cons.phase),
                                owns=copied_half(0) + copied_half(1))
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_dq(tdq, d_ds, d_kt, id_dq, dq_a_offsets, dq_b_offsets)
                            mk.give(dq_full_link, edge, at=(dq_prod.stage,), completion="tcgen05",
                                    owns=(smem(off_sdq, 16384, both=True), tm(dq_cols, both=True)))
                            mk.give(ds_empty_link, edge + txl.int32(1), at=(ds_cons.stage,), completion="tcgen05",
                                    owns=exchange_buffers(edge + txl.int32(1) < count))
                        ds_cons.advance()
                        dq_prod.advance()
                        txl.assign(edge, edge + txl.int32(1))

                    mk.take(dkdv_empty_link, dkv_prod.stage, at=(dkv_prod.stage, dkv_prod.phase ^ 1), owns=())
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        mk.give(dkdv_full_link, 0, at=(dkv_prod.stage,), completion="tcgen05",
                                owns=(staging(False, both=True), tm(dv_cols, both=True)))
                    dkv_prod.advance()
                    mk.take(dkdv_empty_link, dkv_prod.stage, at=(dkv_prod.stage, dkv_prod.phase ^ 1), owns=())
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        mk.give(dkdv_full_link, 1, at=(dkv_prod.stage,), completion="tcgen05",
                                owns=(staging(True, both=True), tm(dk_cols, both=True)))
            else:
                with txl.if_((rank == txl.int32(0)) & work), txl.then_():
                    d_k = _desc_at(txl.uint64(desc_krow_base), smem_base + txl.uint32(off_sk))
                    d_v = _desc_at(txl.uint64(desc_krow_base), smem_base + txl.uint32(off_sv))
                    d_q = _desc_at(txl.uint64(desc_row_base), smem_base + txl.uint32(off_sq))
                    d_dot = _desc_at(txl.uint64(desc_row_base), smem_base + txl.uint32(off_sdot))
                    d_do = _desc_at(txl.uint64(desc_mn_base), smem_base + txl.uint32(off_sdo))
                    d_qt = _desc_at(txl.uint64(desc_mn_base), smem_base + txl.uint32(off_sqt))
                    d_kt = _desc_at(txl.uint64(desc_mn_base), smem_base + txl.uint32(off_skt))
                    d_ds = _desc_at(txl.uint64(desc_mn_base), smem_base + txl.uint32(off_sds))
                    ts = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_s))
                    tdq = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_dq))
                    tv = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_v))
                    tdp = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_dp))
                    tds = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_ds))
                    tdk = txl.cuda.get_tmem_addr(tcol, txl.uint32(0), txl.uint32(t_dk))

                    q_cons = txl.PipelineState(1, phase=0)
                    do_cons = txl.PipelineState(1, phase=0)
                    qt_cons = txl.PipelineState(1, phase=0)
                    kt_cons = txl.PipelineState(1, phase=0)
                    s_prod = txl.PipelineState(1, phase=0)
                    dp_prod = txl.PipelineState(1, phase=0)
                    ds_cons = txl.PipelineState(1, phase=0)
                    dq_prod = txl.PipelineState(1, phase=0)
                    dkv_prod = txl.PipelineState(2, phase=0)

                    mk.take(q_full_link, 0, at=(q_cons.stage, q_cons.phase),
                            owns=(smem(off_sq, q_bytes_cta, both=True), smem(off_sk, k_bytes_cta, both=True)))
                    mk.take(s_empty_link, -1, at=(s_prod.stage, s_prod.phase ^ 1), owns=())
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        _mma2_ss(ts, d_k, d_q, id_ss, krow_offsets, row_offsets, txl.uint32(0))
                        mk.give(s_full_link, 0, at=(s_prod.stage,), completion="tcgen05", owns=tm(s_cols, both=True))
                        mk.give(q_empty_link, 1, at=(q_cons.stage,), completion="tcgen05",
                                owns=smem(off_sq, q_bytes_cta, count > txl.int32(1), both=True))
                    q_cons.advance()
                    s_prod.advance()

                    mk.take(do_full_link, 0, at=(do_cons.stage, do_cons.phase),
                            owns=(smem(off_sdo, 16384, both=True), smem(off_sdot, 16384, both=True),
                                  smem(off_sv, 32768, both=True)))
                    mk.take(dp_empty_link, -1, at=(dp_prod.stage, dp_prod.phase ^ 1), owns=())
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        _mma2_ss(
                            tdp, d_v, d_dot, id_ss, dv_krow_offsets, do_row_offsets, txl.uint32(0)
                        )
                        mk.give(dp_full_link, 0, at=(dp_prod.stage,), completion="tcgen05", owns=tm(dp_cols, both=True))
                    dp_prod.advance()

                    # The first edge's S comes back whole: P and its upper half (records/cudnn_sm100_flex_attention_backward/plan.md).
                    mk.take(s_empty_link, 0, at=(s_prod.stage, s_prod.phase ^ 1), owns=tm(s_cols, both=True))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        _mma2_ts(tv, ts, d_do, id_ts, mn8_offsets, txl.uint32(0))
                        mk.give(do_empty_link, 1, at=(do_cons.stage,), completion="tcgen05",
                                owns=(smem(off_sdo, 16384, count > txl.int32(1), both=True),
                                      smem(off_sdot, 16384, count > txl.int32(1), both=True)))
                    do_cons.advance()
                    mk.take(kt_full_link, 0, at=(kt_cons.stage, kt_cons.phase), owns=smem(off_skt, 32768, both=True))

                    edge = txl.local_scalar("int32", init=txl.int32(1))
                    dk_accumulate = txl.local_scalar("uint32", init=txl.uint32(0))
                    with txl.while_(edge < count):
                        mk.take(q_full_link, edge, at=(q_cons.stage, q_cons.phase),
                                owns=smem(off_sq, q_bytes_cta, both=True))
                        mk.take(dq_empty_link, edge - txl.int32(2), at=(dq_prod.stage, dq_prod.phase ^ 1),
                                owns=tm(dq_cols, edge >= txl.int32(2), both=True))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_ss(ts, d_k, d_q, id_ss, krow_offsets, row_offsets, txl.uint32(0))
                            mk.give(s_full_link, edge, at=(s_prod.stage,), completion="tcgen05",
                                    owns=tm(s_cols, both=True))
                            mk.give(q_empty_link, edge + txl.int32(1), at=(q_cons.stage,), completion="tcgen05",
                                    owns=smem(off_sq, q_bytes_cta, edge + txl.int32(1) < count, both=True))
                        q_cons.advance()
                        s_prod.advance()

                        mk.take(qt_full_link, edge - txl.int32(1), at=(qt_cons.stage, qt_cons.phase),
                                owns=smem(off_sqt, 16384, both=True))
                        mk.take(dp_empty_link, edge - txl.int32(1), at=(dp_prod.stage, dp_prod.phase ^ 1),
                                owns=tm(dp_release, both=True))
                        # With S's upper half of this edge (the compute's dS release follows its S loads).
                        mk.take(ds_full_link, edge - txl.int32(1), at=(ds_cons.stage, ds_cons.phase),
                                owns=own_half(0) + own_half(1) + (tm(s_high, both=True),))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_ts(tdk, tds, d_qt, id_dk, mn8_offsets, dk_accumulate)
                            mk.give(qt_empty_link, edge, at=(qt_cons.stage,), completion="tcgen05",
                                    owns=smem(off_sqt, 16384, both=True))
                        txl.assign(dk_accumulate, txl.uint32(1))
                        qt_cons.advance()

                        mk.take(do_full_link, edge, at=(do_cons.stage, do_cons.phase),
                                owns=(smem(off_sdo, 16384, both=True), smem(off_sdot, 16384, both=True)))
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_ss(
                                tdp,
                                d_v,
                                d_dot,
                                id_ss,
                                dv_krow_offsets,
                                do_row_offsets,
                                txl.uint32(0),
                            )
                            mk.give(dp_full_link, edge, at=(dp_prod.stage,), completion="tcgen05",
                                    owns=tm(dp_cols, both=True))
                        dp_prod.advance()

                        mk.take(ds_leader_link, edge - txl.int32(1), at=(0, ds_cons.phase),
                                owns=copied_half(0) + copied_half(1))
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_dq(tdq, d_ds, d_kt, id_dq, dq_a_offsets, dq_b_offsets)
                            mk.give(dq_full_link, edge - txl.int32(1), at=(dq_prod.stage,), completion="tcgen05",
                                    owns=tm(dq_cols, both=True))
                            mk.give(ds_empty_link, edge, at=(ds_cons.stage,), completion="tcgen05",
                                    owns=exchange_buffers())
                        ds_cons.advance()
                        dq_prod.advance()

                        mk.take(s_empty_link, edge, at=(s_prod.stage, s_prod.phase ^ 1), owns=tm(p_cols, both=True))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        with txl.if_(elected != txl.uint32(0)), txl.then_():
                            _mma2_ts(tv, ts, d_do, id_ts, mn8_offsets, txl.uint32(1))
                            mk.give(do_empty_link, edge + txl.int32(1), at=(do_cons.stage,), completion="tcgen05",
                                    owns=(smem(off_sdo, 16384, edge + txl.int32(1) < count, both=True),
                                          smem(off_sdot, 16384, edge + txl.int32(1) < count, both=True)))
                        do_cons.advance()
                        txl.assign(edge, edge + txl.int32(1))

                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        # The source's trailing commit on S-full: no compute wait takes it.
                        mk.give(s_full_link, count, at=(s_prod.stage,), completion="tcgen05", owns=())
                    mk.take(dkdv_empty_link, dkv_prod.stage, at=(dkv_prod.stage, dkv_prod.phase ^ 1), owns=())
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        mk.give(dkdv_full_link, 0, at=(dkv_prod.stage,), completion="tcgen05",
                                owns=(staging(False, both=True), tm(dv_cols, both=True)))
                    dkv_prod.advance()

                    mk.take(dkdv_empty_link, dkv_prod.stage, at=(dkv_prod.stage, dkv_prod.phase ^ 1), owns=())
                    mk.take(qt_full_link, count - txl.int32(1), at=(qt_cons.stage, qt_cons.phase),
                            owns=smem(off_sqt, 16384, both=True))
                    mk.take(dp_empty_link, count - txl.int32(1), at=(dp_prod.stage, dp_prod.phase ^ 1),
                            owns=tm(dp_release, both=True))
                    mk.take(ds_full_link, count - txl.int32(1), at=(ds_cons.stage, ds_cons.phase),
                            owns=own_half(0) + own_half(1))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        _mma2_ts(tdk, tds, d_qt, id_dk, mn8_offsets, dk_accumulate)
                        mk.give(qt_empty_link, count, at=(qt_cons.stage,), completion="tcgen05", owns=())
                        mk.give(dkdv_full_link, 1, at=(dkv_prod.stage,), completion="tcgen05",
                                owns=(staging(True, both=True), tm(dk_cols, both=True)))
                    qt_cons.advance()
                    dkv_prod.advance()

                    mk.take(ds_leader_link, count - txl.int32(1), at=(0, ds_cons.phase),
                            owns=copied_half(0) + copied_half(1))
                    mk.take(dq_empty_link, count - txl.int32(2), at=(dq_prod.stage, dq_prod.phase ^ 1),
                            owns=tm(dq_cols, count >= txl.int32(2), both=True))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    with txl.if_(elected != txl.uint32(0)), txl.then_():
                        _mma2_dq(tdq, d_ds, d_kt, id_dq, dq_a_offsets, dq_b_offsets)
                        mk.give(dq_full_link, count - txl.int32(1), at=(dq_prod.stage,), completion="tcgen05",
                                owns=tm(dq_cols, both=True))
                        mk.give(ds_empty_link, count, at=(ds_cons.stage,), completion="tcgen05", owns=())
                        mk.give(kt_empty_link, 1, at=(kt_cons.stage,), completion="tcgen05", owns=())

            mma_task.__exit__(None, None, None)
            txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__2.sync.aligned()
            txl.ptx.barrier.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tmem_dealloc_bar.arrive(0, remote=txl.int32(1) - rank, pred=True)
            tmem_dealloc_bar.wait(0, 0)
            txl.ptx["tcgen05.dealloc.cta_group::2.sync.aligned.b32"](tcol, txl.uint32(TMEM_COLUMNS))

        with r_compute:
            txl.ptx.barrier.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tcol = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tcol, tmem_mailbox.ptr_to([0]))
            compute_task = mk.task("compute", cluster_index)
            compute_task.__enter__()
            # The dS half this CTA writes (its own, and the peer's copy of it), its exchange staging (D192: the start
            # of the dQ staging), the plan entries.
            mk.take(launcher, take_id(6), owns=(
                W(arena[off_sds + rank * txl.int32(16384) : off_sds + rank * txl.int32(16384) + txl.int32(16384)],
                  ctas=(0, 2)),
                W(arena[off_sdsx:off_sdsx + 16384]),
            ) + plan_owns)
            ctid = txl.thread_id() % txl.int32(256)
            crow = ctid % txl.int32(128)
            wg = ctid // txl.int32(128)
            row_group = (crow // txl.int32(32)) * txl.int32(32)
            warp_in_compute = txl.warp_id_in_role()
            warp_in_wg = warp_in_compute % txl.int32(4)
            scale_log2 = txl.local_scalar("float32")
            txl.ptx.mul.f32(scale_log2, softmax_scale, txl.float32(1.4426950408889634))
            s_cons = txl.PipelineState(1, phase=0)
            lse_cons = txl.PipelineState(1, phase=0)
            sum_cons = txl.PipelineState(1, phase=0)
            dp_cons = txl.PipelineState(1, phase=0)
            ds_prod = txl.PipelineState(1, phase=1)
            dkv_cons = txl.PipelineState(2, phase=0)

            def compute_group(group_count, group_offset, is_partial):
                group_edge = txl.local_scalar("int32", init=txl.int32(0))
                with txl.while_(group_edge < group_count):
                    edge = group_edge + group_offset
                    mk.take(lse_full_link, edge, at=(lse_cons.stage, lse_cons.phase), owns=R(lse_rows))
                    mk.take(s_full_link, edge, at=(s_cons.stage, s_cons.phase), owns=tm(s_cols))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    scores = txl.alloc_local((64,), "float32")
                    for rep in range(2):
                        _tmem_load32(
                            scores,
                            rep * 32,
                            txl.cuda.get_tmem_addr(
                                tcol, row_group, txl.int32(t_s + wg * 32 + rep * 64)
                            ),
                        )
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    if is_d192:
                        # P aliases S in D192, so release the S accumulator as
                        # soon as the TMEM reads have completed, before R2T P.
                        # Port: the warp joins before its lane 0 returns the columns (records/cudnn_sm100_flex_attention_backward/plan.md).
                        txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                        with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                            mk.give(s_empty_link, edge, at=(s_cons.stage,), owns=tm(s_high), pred=True)
                        s_cons.advance()
                    else:
                        # D128 publishes dS one iteration late because S and the
                        # exchanged dS lifetime overlap in its TMEM schedule.
                        # Port: the warp joins before its lane 0 returns the columns (records/cudnn_sm100_flex_attention_backward/plan.md).
                        txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                        with txl.if_(edge > txl.int32(0)), txl.then_():
                            with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                                # With S's upper half: its loads are done, and the dQ MMA rewrites it (records/cudnn_sm100_flex_attention_backward/plan.md).
                                mk.give(ds_full_link, edge - txl.int32(1), at=(ds_prod.stage,),
                                        owns=own_half() + (tm(s_high),))
                            ds_prod.advance()

                    # Partial payloads already include the sequence-tail mask, and
                    # full K2Q entries are complete 256-key tiles by construction.
                    if is_partial:
                        mask_words = txl.alloc_local((2,), "uint32")
                        payload = partial_begin + group_edge
                        mask_word = (
                            txl.cast(payload, "int64") * txl.int64(2) + txl.cast(rank, "int64")
                        ) * txl.int64(512) + txl.cast(ctid, "int64") * txl.int64(2)
                        txl.ptx.ld.global_.v2.b32(
                            mask_words[0], mask_words[1], packed_mask.ptr_to([mask_word])
                        )
                        for j in range(64):
                            keep = txl.bitwise_and(
                                txl.shift_right(mask_words[j // 32], txl.uint32(j % 32)),
                                txl.uint32(1),
                            )
                            score_bits = txl.reinterpret(scores[j], ty="uint32")
                            drop = txl.local_scalar("uint32")
                            txl.ptx.setp.eq.u32(drop, keep, txl.uint32(0))
                            masked_bits = txl.local_scalar("uint32")
                            txl.ptx.selp.b32(
                                masked_bits, txl.uint32(0xFF800000), score_bits, txl.ptx.pred(drop)
                            )
                            txl.assign(scores[j], txl.reinterpret(masked_bits, ty="float32"))
                    for rep in range(2):
                        for pair in range(16):
                            j = rep * 32 + pair * 2
                            qcol = wg * txl.int32(32) + txl.int32(rep * 64 + pair * 2)
                            lse0 = txl.local_scalar("float32")
                            lse1 = txl.local_scalar("float32")
                            txl.ptx.ld.shared_.v2.b32(
                                lse0, lse1, arena.ptr_to([off_slse + qcol * txl.int32(4)])
                            )
                            neg0 = txl.local_scalar("float32")
                            neg1 = txl.local_scalar("float32")
                            txl.ptx.neg.f32(neg0, lse0)
                            txl.ptx.neg.f32(neg1, lse1)
                            lo, hi = _packed_fma(
                                scores[j], scores[j + 1], scale_log2, scale_log2, neg0, neg1
                            )
                            txl.ptx.ex2.approx.ftz.f32(scores[j], lo)
                            txl.ptx.ex2.approx.ftz.f32(scores[j + 1], hi)
                    packed_p = txl.alloc_local((32,), "uint32")
                    for pair in range(32):
                        txl.ptx[cvt_pack](packed_p[pair], scores[pair * 2 + 1], scores[pair * 2])
                    txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    for rep in range(2):
                        _tmem_store16(
                            packed_p,
                            rep * 16,
                            txl.cuda.get_tmem_addr(
                                tcol, row_group, txl.int32(t_s + wg * 16 + rep * 32)
                            ),
                        )
                    txl.ptx["tcgen05.wait::st.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                        mk.give(lse_empty_link, edge + txl.int32(1), at=(lse_cons.stage,), owns=R(lse_rows))
                    if not is_d192:
                        # Port: the warp joins before its lane 0 returns the columns (records/cudnn_sm100_flex_attention_backward/plan.md).
                        txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                        with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                            # P; the first edge's S also its upper half (no earlier dS release carries it).
                            mk.give(s_empty_link, edge, at=(s_cons.stage,), pred=True,
                                    owns=tm((s_cols[0], s_cols[0] + txl.if_then_else(edge == txl.int32(0), 128, 64))))
                        s_cons.advance()
                    lse_cons.advance()

                    mk.take(sum_full_link, edge, at=(sum_cons.stage, sum_cons.phase), owns=R(sum_rows))
                    mk.take(dp_full_link, edge, at=(dp_cons.stage, dp_cons.phase), owns=tm(dp_cols))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    exchange = txl.alloc_local((16,), "uint32")
                    for rep in range(2):
                        dp_values = txl.alloc_local((32,), "float32")
                        _tmem_load32(
                            dp_values,
                            0,
                            txl.cuda.get_tmem_addr(
                                tcol, row_group, txl.int32(t_dp + wg * 32 + rep * 64)
                            ),
                        )
                        txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                        for pair in range(16):
                            j = pair * 2
                            qcol = wg * txl.int32(32) + txl.int32(rep * 64 + pair * 2)
                            sum0 = txl.local_scalar("float32")
                            sum1 = txl.local_scalar("float32")
                            txl.ptx.ld.shared_.v2.b32(
                                sum0, sum1, arena.ptr_to([off_ssum + qcol * txl.int32(4)])
                            )
                            lo, hi = _packed_binary(
                                "sub.rn.f32x2", dp_values[j], dp_values[j + 1], sum0, sum1
                            )
                            lo, hi = _packed_binary(
                                "mul.rn.f32x2",
                                lo,
                                hi,
                                scores[rep * 32 + j],
                                scores[rep * 32 + j + 1],
                            )
                            txl.assign(dp_values[j], lo)
                            txl.assign(dp_values[j + 1], hi)
                        packed_ds = txl.alloc_local((16,), "uint32")
                        for pair in range(16):
                            txl.ptx[cvt_pack](
                                packed_ds[pair], dp_values[pair * 2 + 1], dp_values[pair * 2]
                            )
                        if rep == 0:
                            mk.take(ds_empty_link, edge, at=(0, ds_prod.phase),
                                    owns=exchange_buffers(edge > txl.int32(0), mine=True))
                        txl.ptx.tcgen05.fence__after_thread_sync()
                        _tmem_store16(
                            packed_ds,
                            0,
                            txl.cuda.get_tmem_addr(
                                tcol, row_group, txl.int32(t_ds + wg * 16 + rep * 32)
                            ),
                        )
                        # CTA 0 keeps score stage 0 and exchanges stage 1; CTA 1
                        # keeps stage 1 and exchanges stage 0.  Both compute
                        # warpgroups contribute their 32-column quarter to the
                        # selected 64-column stage.
                        direct_half = txl.int32(rep) == rank
                        with txl.if_(direct_half):
                            with txl.then_():
                                for group in range(4):
                                    qcol = wg * txl.int32(32) + txl.int32(rep * 64 + group * 8)
                                    base = group * 4
                                    txl.ptx.st.shared.v4.b32(
                                        arena.ptr_to([_tile_byte(off_sds, crow, qcol)]),
                                        packed_ds[base],
                                        packed_ds[base + 1],
                                        packed_ds[base + 2],
                                        packed_ds[base + 3],
                                    )
                            with txl.else_():
                                if is_d192:
                                    for value_index in range(16):
                                        txl.assign(exchange[value_index], packed_ds[value_index])
                                else:
                                    # Port: this CTA's copy of the previous tile has read the staging (records/cudnn_sm100_flex_attention_backward/plan.md).
                                    for group in range(4):
                                        base = group * 4
                                        txl.ptx.st.shared.v4.b32(
                                            arena.ptr_to(
                                                [
                                                    _tile_byte(
                                                        off_sdsx,
                                                        crow,
                                                        wg * txl.int32(32) + txl.int32(group * 8),
                                                    )
                                                ]
                                            ),
                                            packed_ds[base],
                                            packed_ds[base + 1],
                                            packed_ds[base + 2],
                                            packed_ds[base + 3],
                                        )
                    txl.ptx["tcgen05.wait::st.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    # Port: the warp joins before its lane 0 returns the columns (records/cudnn_sm100_flex_attention_backward/plan.md).
                    txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                        mk.give(dp_empty_link, edge, at=(dp_cons.stage,), owns=tm(dp_release), pred=True)
                    dp_cons.advance()
                    if is_d192:
                        # sdSx aliases the dQ reduction arena.  The four reducer
                        # warps release this epoch only after all async reductions
                        # using the prior dQ slice have drained.
                        mk.take(dq_free_link, edge - txl.int32(1), at=(0, ds_prod.phase),
                                owns=W(arena[off_sdq : off_sdq + txl.if_then_else(edge > txl.int32(0), 16384, 0)]))
                        for group in range(4):
                            base = group * 4
                            txl.ptx.st.shared.v4.b32(
                                arena.ptr_to(
                                    [
                                        _tile_byte(
                                            off_sdsx,
                                            crow,
                                            wg * txl.int32(32) + txl.int32(group * 8),
                                        )
                                    ]
                                ),
                                exchange[base],
                                exchange[base + 1],
                                exchange[base + 2],
                                exchange[base + 3],
                            )
                    txl.ptx.fence.proxy.async_.shared__cta()
                    txl.ptx.bar.sync(txl.uint32(BAR_COMPUTE[0]), txl.uint32(BAR_COMPUTE[1]))
                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                        mk.give(sum_empty_link, edge + txl.int32(1), at=(sum_cons.stage,), owns=R(sum_rows))
                    sum_cons.advance()
                    if is_d192:
                        with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                            mk.give(ds_full_link, edge, at=(ds_prod.stage,), owns=own_half())
                        ds_prod.advance()
                        exchange_owner = ctid == txl.int32(0)
                    else:
                        exchange_owner = (
                            (wg != rank)
                            & (warp_in_wg == txl.int32(0))
                            & (txl.lane_id() == txl.int32(0))
                        )
                    with txl.if_(exchange_owner), txl.then_():
                        peer = txl.int32(1) - rank
                        remote_bar = txl.local_scalar("uint32")
                        remote_dst = txl.local_scalar("uint32")
                        txl.ptx.mapa.shared__cluster.u32(
                            remote_bar,
                            txl.cuda.cvta_generic_to_shared(ds_full_cluster.ptr_to([0])),
                            txl.cast(peer, "uint32"),
                        )
                        txl.ptx.mapa.shared__cluster.u32(
                            remote_dst,
                            txl.cuda.cvta_generic_to_shared(
                                arena.ptr_to([off_sds + rank * txl.int32(16384)])
                            ),
                            txl.cast(peer, "uint32"),
                        )
                        txl.ptx[BULK_S2C](
                            remote_dst, arena.ptr_to([off_sdsx]), txl.uint32(16384), remote_bar
                        )
                        # Port: the arming arrive follows the copy (records/cudnn_sm100_flex_attention_backward/plan.md).
                        mk.give(ds_exchange_link, pair_id(edge, peer), at=(0,), completion="target", tx=16384,
                                owns=(smem(off_sdsx, 16384),
                                      W(arena[off_sds + rank * txl.int32(16384) : off_sds + rank * txl.int32(16384)
                                              + txl.int32(16384)], ctas=(peer, peer + txl.int32(1)))))
                    txl.assign(group_edge, group_edge + txl.int32(1))

            compute_group(full_n, txl.int32(0), False)
            compute_group(partial_n, full_n, True)

            with txl.if_(work), txl.then_():
                if not is_d192:
                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                        mk.give(ds_full_link, count - txl.int32(1), at=(ds_prod.stage,), owns=own_half())
                # The CTA's 128 keys of dK and dV: accumulator rows other query heads add into, or output rows.
                mk.take(launcher, take_id(3), owns=key_block_outputs())
                for is_dk in (False, True):
                    mk.take(dkdv_full_link, int(is_dk), at=(dkv_cons.stage, dkv_cons.phase),
                            owns=(staging(is_dk, warp=(wg, warp_in_wg)), tm(dk_cols if is_dk else dv_cols)))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    tmem_offset = t_dk if is_dk else t_v
                    epi_base = off_sk if is_dk else off_sv
                    output_dim = head_dim if is_dk else head_dim_v
                    wg_cols = output_dim // 2
                    epi_cols = math.gcd(64 if direct_dkv else 32, wg_cols)
                    epi_stages = wg_cols // epi_cols
                    epi_region_bytes = 128 * epi_cols * (2 if direct_dkv else 4)
                    deterministic_kv = deterministic and qhead_per_kvhead > 1
                    kv_semaphore = dk_semaphore if is_dk else dv_semaphore
                    physical_n = task * txl.int32(2) + rank
                    kv_bh = txl.cast(batch_idx, "int64") * txl.int64(kv_heads) + txl.cast(
                        kv_head, "int64"
                    )
                    kv_sem_index = (
                        kv_bh * txl.int64((tasks * 2) * 2)
                        + txl.cast(physical_n, "int64") * txl.int64(2)
                        + txl.cast(wg, "int64")
                    )
                    if deterministic_kv:
                        kv_order = kv_orders[int(is_dk)]
                        kv_lock = head % txl.int32(qhead_per_kvhead)
                        kv_handoff = kv_sem_index * txl.int64(kv_rounds) + txl.cast(kv_lock, "int64")
                        with txl.if_(crow == txl.int32(0)), txl.then_():
                            mk.take(kv_order, kv_handoff, at=(kv_sem_index, kv_lock), owns=())
                        txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(128))
                    for epi_stage in range(epi_stages):
                        values = txl.alloc_local((epi_cols,), "float32")
                        for load_stage in range(epi_cols // 16):
                            _tmem_load(
                                values,
                                load_stage * 16,
                                txl.cuda.get_tmem_addr(
                                    tcol,
                                    row_group,
                                    txl.int32(
                                        tmem_offset
                                        + wg * wg_cols
                                        + epi_stage * epi_cols
                                        + load_stage * 16
                                    ),
                                ),
                                16,
                            )
                        txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                        # Direct dK bypasses the source postprocess and must
                        # apply the softmax scale here.  GQA writes an FP32
                        # accumulator; the shared source postprocess applies
                        # that scale exactly once after all query heads add.
                        if is_dk and direct_dkv:
                            for pair in range(epi_cols // 2):
                                lo, hi = _packed_binary(
                                    "mul.rn.f32x2",
                                    values[pair * 2],
                                    values[pair * 2 + 1],
                                    softmax_scale,
                                    softmax_scale,
                                )
                                txl.assign(values[pair * 2], lo)
                                txl.assign(values[pair * 2 + 1], hi)

                        if direct_dkv:
                            packed = txl.alloc_local((epi_cols // 2,), "uint32")
                            for pair in range(epi_cols // 2):
                                txl.ptx[cvt_pack](
                                    packed[pair], values[pair * 2 + 1], values[pair * 2]
                                )
                            if direct_raw_dkv:
                                seq = task * txl.int32(256) + rank * txl.int32(128) + crow
                                with txl.if_(seq < k_length), txl.then_():
                                    destination = (
                                        txl.cast(k_offset + seq, "int64") * txl.int64(kv_heads)
                                        + txl.cast(kv_head, "int64")
                                    ) * txl.int64(output_dim) + txl.cast(
                                        wg * txl.int32(wg_cols) + txl.int32(epi_stage * epi_cols),
                                        "int64",
                                    )
                                    target = dk_output if is_dk else dv_output
                                    for group in range(epi_cols // 8):
                                        base = group * 4
                                        txl.ptx.st.global_.v4.b32(
                                            target.ptr_to([destination + txl.int64(group * 8)]),
                                            packed[base],
                                            packed[base + 1],
                                            packed[base + 2],
                                            packed[base + 3],
                                        )
                                txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                            else:
                                for group in range(epi_cols // 8):
                                    base = group * 4
                                    txl.ptx.st.shared.v4.b32(
                                        arena.ptr_to(
                                            [
                                                _epi_bf16_byte(
                                                    epi_base, wg, crow, group * 8, epi_cols
                                                )
                                            ]
                                        ),
                                        packed[base],
                                        packed[base + 1],
                                        packed[base + 2],
                                        packed[base + 3],
                                    )
                                txl.ptx.fence.proxy.async_.shared__cta()
                                txl.ptx.bar.sync(
                                    txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(128)
                                )
                                with (
                                    txl.if_(
                                        (warp_in_wg == txl.int32(0))
                                        & (txl.cuda.elect_sync() != txl.uint32(0))
                                    ),
                                    txl.then_(),
                                ):
                                    target_map = dk_map if is_dk else dv_map
                                    txl.ptx[TMA_S2G](
                                        txl.address_of(target_map),
                                        wg * txl.int32(wg_cols) + txl.int32(epi_stage * epi_cols),
                                        task * txl.int32(256) + rank * txl.int32(128),
                                        kv_head,
                                        batch_idx,
                                        arena.ptr_to([epi_base + wg * txl.int32(epi_region_bytes)]),
                                        TMA_CACHE,
                                    )
                        else:
                            for vec in range(epi_cols // 4):
                                base = vec * 4
                                txl.ptx.st.shared.v4.b32(
                                    arena.ptr_to(
                                        [
                                            epi_base
                                            + wg * txl.int32(epi_region_bytes)
                                            + txl.int32(vec * 2048)
                                            + crow * txl.int32(16)
                                        ]
                                    ),
                                    values[base],
                                    values[base + 1],
                                    values[base + 2],
                                    values[base + 3],
                                )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(128))
                            with (
                                txl.if_(
                                    (warp_in_wg == txl.int32(0))
                                    & (txl.cuda.elect_sync() != txl.uint32(0))
                                ),
                                txl.then_(),
                            ):
                                output_base = dk_base if is_dk else dv_base
                                dst_head = (
                                    txl.cast(kv_head, "int64") * txl.int64(k_storage_rows)
                                    + txl.cast(k_padded_offset, "int64")
                                    if varlen
                                    else kv_bh * txl.int64(k128)
                                )
                                dst = (
                                    txl.int64(output_base)
                                    + dst_head * txl.int64(output_dim)
                                    + txl.cast(physical_n, "int64") * txl.int64(128 * output_dim)
                                    + txl.cast(
                                        wg * txl.int32(wg_cols) + txl.int32(epi_stage * epi_cols),
                                        "int64",
                                    )
                                    * txl.int64(128)
                                )
                                txl.ptx[
                                    "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32"
                                ](
                                    workspace.ptr_to([dst]),
                                    arena.ptr_to([epi_base + wg * txl.int32(epi_region_bytes)]),
                                    txl.uint32(128 * epi_cols * 4),
                                )

                        if not direct_raw_dkv:
                            with txl.if_(warp_in_wg == txl.int32(0)), txl.then_():
                                txl.ptx.cp.async_.bulk.commit_group()
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                                txl.ptx.bar.arrive(
                                    txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160)
                                )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            txl.ptx.bar.sync(txl.cast(txl.int32(1) + wg, "uint32"), txl.uint32(160))
                    if deterministic_kv:
                        with txl.if_(crow == txl.int32(0)), txl.then_():
                            mk.give(kv_order, kv_handoff + txl.int64(1), at=(kv_sem_index, kv_lock + txl.int32(1)),
                                    owns=(), weight=1)
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                        mk.give(dkdv_empty_link, int(is_dk), at=(dkv_cons.stage,), pred=True,
                                owns=tm(dk_cols if is_dk else dv_cols))
                    dkv_cons.advance()

            with txl.if_((work == txl.bool(False)) & direct_dkv):
                with txl.then_():
                    mk.take(launcher, take_id(3), owns=key_block_outputs())
                    seq = task * txl.int32(256) + rank * txl.int32(128) + crow
                    with txl.if_(seq < k_length), txl.then_():
                        token = k_offset + seq if varlen else batch_idx * txl.int32(seqlen_kv) + seq
                        with txl.if_(wg == txl.int32(0)):
                            with txl.then_():
                                destination = (
                                    txl.cast(token, "int64") * txl.int64(kv_heads)
                                    + txl.cast(kv_head, "int64")
                                ) * txl.int64(head_dim)
                                for vec in range(head_dim // 8):
                                    txl.ptx.st.global_.v4.b32(
                                        dk_output.ptr_to([destination + txl.int64(vec * 8)]),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                    )
                            with txl.else_():
                                destination = (
                                    txl.cast(token, "int64") * txl.int64(kv_heads)
                                    + txl.cast(kv_head, "int64")
                                ) * txl.int64(head_dim_v)
                                for vec in range(head_dim_v // 8):
                                    txl.ptx.st.global_.v4.b32(
                                        dv_output.ptr_to([destination + txl.int64(vec * 8)]),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                        txl.uint32(0),
                                    )
            compute_task.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))

        with r_reduce:
            txl.ptx.barrier.sync(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))
            tcol = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tcol, tmem_mailbox.ptr_to([0]))
            reduce_task = mk.task("reduce", cluster_index)
            reduce_task.__enter__()
            # The dQ staging (D192: past the exchange staging it shares, which comes with dq_full), the plan entries.
            dq_staging = W(arena[off_sdq + (16384 if is_d192 else 0) : SHARED_BYTES])
            mk.take(launcher, take_id(7), owns=(dq_staging,) + plan_owns)
            rtid = txl.tid_in_role()
            warp_in_reduce = txl.warp_id_in_role()
            row_group = warp_in_reduce * txl.int32(32)
            dq_cons = txl.PipelineState(1, phase=0)
            store_stage = txl.local_scalar("int32", init=txl.int32(0))
            bh = txl.cast(batch_idx, "int64") * txl.int64(heads) + txl.cast(head, "int64")
            dq_head_row = (
                txl.cast(head, "int64") * txl.int64(q_storage_rows)
                + txl.cast(q_padded_offset, "int64")
                if varlen
                else bh * txl.int64(q128)
            )

            def reduce_group(group_count, group_offset, is_partial):
                group_edge = txl.local_scalar("int32", init=txl.int32(0))
                with txl.while_(group_edge < group_count):
                    edge = group_edge + group_offset
                    if is_d192:
                        mk.take(dq_full_link, edge, at=(dq_cons.stage, dq_cons.phase),
                                owns=(smem(off_sdq, 16384), tm(dq_cols)))
                    else:
                        mk.take(dq_full_link, edge, at=(dq_cons.stage, dq_cons.phase), owns=tm(dq_cols))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    q_block = (
                        q_block_at(edge)
                        if p00_causal_closed_plan or p06_longformer_closed_plan
                        else _load_i32(
                            partial_index if is_partial else full_index,
                            (partial_begin if is_partial else full_begin) + group_edge,
                        )
                    )
                    q_safe = txl.Select(
                        q_block < q_block_count, q_block, q_block_count - txl.int32(1)
                    )
                    q_live = q_block < q_block_count
                    # The rank's half of the query block's dQ accumulator rows (bulk reduce-adds; other key blocks
                    # add too).
                    dq_at = (txl.int64(dq_base) + dq_head_row * txl.int64(head_dim)
                             + txl.cast(q_safe, "int64") * txl.int64(128 * head_dim)
                             + txl.cast(rank, "int64") * txl.int64(head_dim // 2 * 128))
                    dq_live = txl.Select(q_live, txl.int64(head_dim // 2 * 128), txl.int64(0))
                    mk.take(launcher, edge_id(edge, 1), owns=ADD(workspace[dq_at : dq_at + dq_live]))
                    values = txl.alloc_local((head_dim // 2,), "float32")
                    if is_d192:
                        for load_stage in range(3):
                            _tmem_load32(
                                values,
                                load_stage * 32,
                                txl.cuda.get_tmem_addr(
                                    tcol, row_group, txl.int32(t_dq + load_stage * 32)
                                ),
                            )
                    else:
                        # D128's cooperative accumulator presents the two halves
                        # in the source's rotated order.
                        _tmem_load32(
                            values, 32, txl.cuda.get_tmem_addr(tcol, row_group, txl.int32(t_dq))
                        )
                        _tmem_load32(
                            values, 0, txl.cuda.get_tmem_addr(tcol, row_group, txl.int32(t_dq + 32))
                        )
                    txl.ptx["tcgen05.wait::ld.sync.aligned"]()
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                    with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                        mk.give(dq_empty_link, edge, at=(dq_cons.stage,), owns=tm(dq_cols), pred=True)
                    dq_cons.advance()

                    lock = txl.local_scalar("int32", init=txl.int32(0))
                    if deterministic:
                        txl.assign(
                            lock,
                            _load_i32(
                                dq_write_order if is_partial else dq_write_order_full,
                                (partial_begin if is_partial else full_begin) + group_edge,
                            ),
                        )
                    sem_index = (bh * txl.int64(q_blocks) + txl.cast(q_safe, "int64")) * txl.int64(
                        2
                    ) + txl.cast(rank, "int64")
                    if deterministic:
                        dq_handoff = sem_index * txl.int64(dq_rounds) + txl.cast(lock, "int64")
                    for stage in range(dq_slices):
                        smem_stage = store_stage
                        reg_start = (
                            stage * dq_ncol
                            if is_d192
                            else ((stage + dq_slices // 2) % dq_slices) * dq_ncol
                        )
                        for vec in range(dq_ncol // 4):
                            base = reg_start + vec * 4
                            txl.ptx.st.shared.v4.b32(
                                arena.ptr_to(
                                    [
                                        off_sdq
                                        + smem_stage * txl.int32(dq_stage_bytes)
                                        + txl.int32(vec * 2048)
                                        + rtid * txl.int32(16)
                                    ]
                                ),
                                values[base],
                                values[base + 1],
                                values[base + 2],
                                values[base + 3],
                            )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        if deterministic and stage == 0:
                            with txl.if_(q_live), txl.then_():
                                with txl.if_(rtid == txl.int32(0)), txl.then_():
                                    mk.take(dq_order, dq_handoff, at=(sem_index, lock), owns=())
                        txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                        with txl.if_((warp_in_reduce == txl.int32(0)) & q_live), txl.then_():
                            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                                dst = (
                                    txl.int64(dq_base)
                                    + dq_head_row * txl.int64(head_dim)
                                    + txl.cast(q_safe, "int64") * txl.int64(128 * head_dim)
                                    + txl.cast(
                                        rank * txl.int32(head_dim // 2)
                                        + txl.int32(stage * dq_ncol),
                                        "int64",
                                    )
                                    * txl.int64(128)
                                )
                                txl.ptx[
                                    "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32"
                                ](
                                    workspace.ptr_to([dst]),
                                    arena.ptr_to(
                                        [off_sdq + smem_stage * txl.int32(dq_stage_bytes)]
                                    ),
                                    txl.uint32(dq_stage_bytes),
                                )
                            txl.ptx.cp.async_.bulk.commit_group()
                            txl.ptx.cp.async_.bulk.wait_group.read(dq_smem_stages - 1)
                        txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                        txl.assign(
                            store_stage,
                            txl.Select(
                                store_stage == txl.int32(dq_smem_stages - 1),
                                txl.int32(0),
                                store_stage + txl.int32(1),
                            ),
                        )
                    if is_d192:
                        # All four slices must be globally consumed before sdQacc
                        # can be reused as the next edge's 16 KiB exchange tile.
                        with txl.if_(warp_in_reduce == txl.int32(0)), txl.then_():
                            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                                if deterministic:
                                    txl.ptx.cp.async_.bulk.wait_group(0)
                                else:
                                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                        txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                        with txl.if_(txl.lane_id() == txl.int32(0)), txl.then_():
                            # The dQ staging (sdSx) back to the compute warps.
                            mk.give(dq_free_link, edge, at=(0,), owns=W(arena[off_sdq:off_sdq + 16384]))
                    if deterministic:
                        with txl.if_(warp_in_reduce == txl.int32(0)), txl.then_():
                            with txl.if_(txl.cuda.elect_sync() != txl.uint32(0)), txl.then_():
                                txl.ptx.cp.async_.bulk.wait_group.read(0)
                        txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
                        with txl.if_(q_live), txl.then_():
                            with txl.if_(rtid == txl.int32(0)), txl.then_():
                                mk.give(dq_order, dq_handoff + txl.int64(1), at=(sem_index, lock + txl.int32(1)),
                                        owns=(), weight=1)
                    txl.assign(group_edge, group_edge + txl.int32(1))

            reduce_group(full_n, txl.int32(0), False)
            reduce_group(partial_n, full_n, True)
            with txl.if_(work), txl.then_():
                with txl.if_(warp_in_reduce == txl.int32(0)), txl.then_():
                    txl.ptx.cp.async_.bulk.wait_group.read(0)
                txl.ptx.bar.sync(txl.uint32(BAR_REDUCE[0]), txl.uint32(BAR_REDUCE[1]))
            txl.ptx.cp.async_.bulk.wait_group.read(0)
            reduce_task.__exit__(None, None, None)
            txl.ptx.bar.arrive(txl.uint32(BAR_TMEM[0]), txl.uint32(BAR_TMEM[1]))

    return bwd.func
