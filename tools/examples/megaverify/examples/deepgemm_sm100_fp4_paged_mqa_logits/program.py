# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""DeepGEMM SM100 FP4 paged MQA logits decomposed into Tasks; see records/deepgemm_sm100_fp4_paged_mqa_logits/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.deepgemm.paged_mqa_logits_fp4 import _SM100_SMEM_CAPACITY, _align_up, _make_config

R, W = mk.permission.R, mk.permission.W


def get_kernel(*, backend_config=None, **kwargs: Any):
    config = _make_config(**kwargs)

    num_heads = config.num_heads
    head_dim = config.head_dim
    page_size = config.page_size
    k_pad_odd_n = (not config.varlen) and (config.next_n % 2 == 1) and (config.next_n >= 3)
    next_n_atom = 2 if (config.varlen or config.next_n >= 2) else 1
    num_next_n_atoms = _align_up(config.next_n, next_n_atom) // next_n_atom
    num_q_stages = 3
    split_kv = config.split_kv
    umma_m = 128
    umma_k = 64
    umma_n = next_n_atom * num_heads
    num_math_warpgroups = split_kv // umma_m
    num_tiles_per_split = split_kv // umma_m
    num_pages_per_tile = umma_m // page_size
    num_utccp_aligned_elems = 128
    num_specialized_threads = 128
    num_specialized_registers = 24
    num_math_registers = 240
    num_math_threads = num_math_warpgroups * 128
    num_threads = num_specialized_threads + num_math_threads
    num_warps = num_threads // 32
    spec_warp_start = num_math_warpgroups * 4
    tma_warp_0 = spec_warp_start
    tma_warp_1 = spec_warp_start + 1
    umma_warp_0 = spec_warp_start + 2
    num_sfq_atom = _align_up(next_n_atom * num_heads, num_utccp_aligned_elems)
    num_sfkv = _align_up(umma_m, num_utccp_aligned_elems)
    real_num_sfq_atom = next_n_atom * num_heads
    smem_alignment = 8 * (head_dim // 2)
    desc_sdo = 8 * (head_dim // 2) // 16
    sf_desc_sdo = 8 * 4 * 4 // 16
    smem_q_size_per_stage = next_n_atom * num_heads * (head_dim // 2)
    smem_sf_q_size_per_stage = num_sfq_atom * 4
    smem_kv_size_per_stage = umma_m * (head_dim // 2)
    smem_sf_kv_size_per_stage = num_sfkv * 4
    smem_weight_size_per_stage = next_n_atom * num_heads * 4
    _kv_stage_bytes = (smem_kv_size_per_stage + smem_sf_kv_size_per_stage) * num_math_warpgroups
    _fixed_smem_bytes = (
        smem_q_size_per_stage * num_q_stages
        + smem_sf_q_size_per_stage * num_q_stages * num_math_warpgroups
        + smem_weight_size_per_stage * num_q_stages
        + 1024
    )
    num_kv_stages = min(8, max(3, (_SM100_SMEM_CAPACITY - _fixed_smem_bytes) // _kv_stage_bytes))
    num_tmem_stages = 2
    num_accum_tmem_cols = next_n_atom * num_heads * num_math_warpgroups * num_tmem_stages
    num_sfa_tmem_cols = (num_sfq_atom // 32) * num_math_warpgroups
    num_sfb_tmem_cols = (num_sfkv // 32) * num_math_warpgroups
    num_requested_tmem_cols = num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols
    if num_requested_tmem_cols > 512:
        num_tmem_stages = 1
        num_accum_tmem_cols = next_n_atom * num_heads * num_math_warpgroups * num_tmem_stages
        num_requested_tmem_cols = num_accum_tmem_cols + num_sfa_tmem_cols + num_sfb_tmem_cols
    num_tmem_cols = 32
    if num_requested_tmem_cols > 32:
        num_tmem_cols = 64
    if num_requested_tmem_cols > 64:
        num_tmem_cols = 128
    if num_requested_tmem_cols > 128:
        num_tmem_cols = 256
    if num_requested_tmem_cols > 256:
        num_tmem_cols = 512
    num_tmem_barriers = num_math_warpgroups * num_tmem_stages
    logits_tir_dtype = "float32" if config.logits_dtype == "float32" else "bfloat16"

    # The original's own static assertions, kept as trace-time asserts. They
    # check Python constants on both sides and emit nothing either way.
    assert num_specialized_threads == 128 and num_math_threads % 128 == 0, "Invalid threads"
    assert split_kv == num_math_warpgroups * umma_m and split_kv % num_utccp_aligned_elems == 0
    assert split_kv == umma_m * num_tiles_per_split, "Invalid `SPLIT_KV`"
    assert umma_m == page_size * num_pages_per_tile, "Invalid `UMMA_M`"
    assert smem_q_size_per_stage % smem_alignment == 0, "Unaligned TMA swizzling"
    assert smem_kv_size_per_stage % smem_alignment == 0, "Unaligned TMA swizzling"
    assert num_requested_tmem_cols <= 512 and num_tmem_cols <= 512, "Too many tensor memory"
    assert head_dim % umma_k == 0, "Invalid head dim"
    assert num_heads % 8 == 0, "Invalid head"
    assert num_heads in (32, 64), "Unsupported TMEM load size"

    # Block-table L2 warm-up coverage (trace-time ints): the whole table, capped
    # at 512 lines (64 KB).
    num_block_table_bytes = config.batch_size * config.max_num_pages * 4
    num_prefetch_lines = min((num_block_table_bytes + 127) // 128, 512)

    # One ptx spelling per rank: unicast, no .cta_group modifier, evict-normal
    # L2 cache policy as a real operand (the original's own strings).
    TMA_G2S_2D = (
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
    )
    TMA_G2S_3D = (
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
    )
    TCGEN05_CP = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    TC_LD = f"tcgen05.ld.sync.aligned.32x32b.x{num_heads}.b32"

    @txl.kernel()
    def sm100_fp4_paged_mqa_logits(
        batch_size: "uint32",
        logits_stride: "uint32",
        block_table_stride: "uint32",
        context_lens_flat: txl.Tensor((txl.int64(),), "int32"),
        logits_flat: txl.Tensor((txl.int64(),), logits_tir_dtype),
        block_table_flat: txl.Tensor((txl.int64(),), "int32"),
        indices: txl.Tensor((txl.int64(),), "int32"),
        schedule_meta_flat: txl.Tensor((txl.int64(),), "int32"),
        tensor_map_q: txl.Ptr(txl.TensorMap),
        tensor_map_sf_q: txl.Ptr(txl.TensorMap),
        tensor_map_kv: txl.Ptr(txl.TensorMap),
        tensor_map_sf_kv: txl.Ptr(txl.TensorMap),
        tensor_map_weights: txl.Ptr(txl.TensorMap),
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=config.num_sms, block=num_warps * 32, programmatic_stream_serialization=True
            ),
            kernel_attrs=txl.cuda.KernelAttributes(min_blocks_per_sm=1),
            backend_config=backend_config,
        )

        cache_policy_evict_normal = txl.uint64(1152921504606846976)

        sm_idx_u32 = txl.local_scalar("uint32")
        txl.ptx.mov.u32(sm_idx_u32, txl.cast(txl.cta_id(), "uint32"))
        warp_idx = txl.warp_id()
        warp_idx_u32 = txl.cast(warp_idx, "uint32")
        warp_idx_presync_u32 = txl.local_scalar("uint32")
        txl.ptx.mov.u32(warp_idx_presync_u32, warp_idx_u32)
        warp_idx_presync = txl.cast(warp_idx_presync_u32, "int32")
        warpgroup_idx = txl.cuda.warpgroup_id()
        lane_idx = txl.lane_id()
        lane_idx_u32 = txl.local_scalar("uint32", init=txl.cast(lane_idx, "uint32"))

        with txl.if_(warp_idx_presync == spec_warp_start), txl.then_():
            txl.ptx.prefetch.tensormap(txl.address_of(tensor_map_q))
            txl.ptx.prefetch.tensormap(txl.address_of(tensor_map_sf_q))
            txl.ptx.prefetch.tensormap(txl.address_of(tensor_map_weights))
            txl.ptx.prefetch.tensormap(txl.address_of(tensor_map_kv))
            txl.ptx.prefetch.tensormap(txl.address_of(tensor_map_sf_kv))

        # ---------------- SMEM / TMEM ownership -------------------------
        # Allocation order is the physical SMEM layout. These buffers remain
        # raw because the TMA maps and the hand-matched MMA descriptors own the
        # 128 B swizzle; the pool owns alignment and offsets.
        smem = txl.smem_pool()
        smem_q = smem.alloc(
            (num_q_stages, next_n_atom * num_heads, head_dim // 2), "uint8", align=smem_alignment
        )
        smem_kv = smem.alloc(
            (num_math_warpgroups, num_kv_stages, umma_m, head_dim // 2),
            "uint8",
            align=smem_alignment,
        )
        smem_sf_q = smem.alloc((num_math_warpgroups, num_q_stages, num_sfq_atom), "uint32", align=16)
        smem_sf_kv = smem.alloc((num_math_warpgroups, num_kv_stages, num_sfkv), "uint32", align=16)
        smem_weights = smem.alloc((num_q_stages, next_n_atom, num_heads), "float32", align=16)

        # Typed barrier families preserve the original allocation and explicit
        # four-warp initialization order below.
        full_q_barriers = txl.TMABar(smem, num_q_stages)
        empty_q_barriers = txl.MBarrier(smem, num_q_stages)
        full_kv_barriers = txl.TMABar(smem, num_kv_stages * num_math_warpgroups)
        empty_kv_barriers = txl.TCGen05Bar(smem, num_kv_stages * num_math_warpgroups)
        full_tmem_barriers = txl.TCGen05Bar(smem, num_tmem_barriers)
        empty_tmem_barriers = txl.MBarrier(smem, num_tmem_barriers)
        tmem_ptr_in_smem = smem.alloc((1,), "uint32", align=4)
        if smem.bytes > _SM100_SMEM_CAPACITY:
            raise ValueError(f"dynamic shared memory {smem.bytes} exceeds SM100 capacity")

        # TMEM is a fixed column map: accumulator first, then SFQ and SFKV.
        # Keep these as raw columns; tirx-lite deliberately has no tmem buffers.
        accum_tmem_col = 0
        sfq_tmem_col = num_accum_tmem_cols
        sfkv_tmem_col = num_accum_tmem_cols + num_sfa_tmem_cols

        launcher = mk.link()
        q_full = mk.link(mk.contracts.Mbarrier, full_q_barriers)
        q_empty = mk.link(mk.contracts.Mbarrier, empty_q_barriers)
        kv_full = mk.link(mk.contracts.Mbarrier, full_kv_barriers)
        kv_empty = mk.link(mk.contracts.Mbarrier, empty_kv_barriers)
        tm_full = mk.link(mk.contracts.Mbarrier, full_tmem_barriers)
        tm_empty = mk.link(mk.contracts.Mbarrier, empty_tmem_barriers)

        def q_data(stage):
            return (W(smem_q[stage:stage + 1, :, :]), W(smem_sf_q[:, stage:stage + 1, :]),
                    W(smem_weights[stage:stage + 1, :, :]))

        def q_operand(group, stage, present=True):
            """Q and the group's transposed Q scales, as the group's MMA operands, or none."""
            count = int(present) if isinstance(present, bool) else txl.if_then_else(present, 1, 0)
            return (R(smem_q[stage:stage + count, :, :]), W(smem_sf_q[group:group + 1, stage:stage + count, :]))

        def weight_read(stage, present=True):
            count = int(present) if isinstance(present, bool) else txl.if_then_else(present, 1, 0)
            return R(smem_weights[stage:stage + count, :, :])

        def kv_data(group, stage):
            return (W(smem_kv[group:group + 1, stage:stage + 1, :, :]), W(smem_sf_kv[group:group + 1, stage:stage + 1, :]))

        def accum_data(group, stage):
            column = accum_tmem_col + (group * num_tmem_stages + stage) * umma_n
            return W((tmem_ptr_in_smem, column, column + umma_n))

        def scale_columns(group):
            """The group's Q and KV scale columns in TMEM, which its MMA warp keeps across items."""
            q_cols, kv_cols = num_sfq_atom // 32, num_sfkv // 32
            return (W((tmem_ptr_in_smem, sfq_tmem_col + group * q_cols, sfq_tmem_col + (group + 1) * q_cols)),
                    W((tmem_ptr_in_smem, sfkv_tmem_col + group * kv_cols, sfkv_tmem_col + (group + 1) * kv_cols)))

        def last_query_task(state, end_kv):
            """This task is its atom's last on this CTA: the next differs, or the schedule ends."""
            return txl.Or(state["cur_q"][0] != state["next_q"][0],
                          txl.And(state["cur_q"][0] == end_q_atom_idx, state["cur_kv"][0] == end_kv))

        def page_end(pages, index):
            """One past the page, or the page itself when an earlier box of the tile already names it."""
            unique = txl.bool(True)
            for prior in range(index):
                unique = txl.And(unique, pages[index] != pages[prior])
            return pages[index] + txl.cast(unique, "uint32")

        scheduler_result = txl.alloc_local([7], "uint32")
        num_kv_result = txl.local_scalar("uint32")
        atom_advance_result = txl.local_scalar("uint32")

        # ---------------- trace-time helpers ----------------------------

        def atom_to_token_idx_expr(q_atom_idx):
            if config.varlen:
                return q_atom_idx
            if k_pad_odd_n:
                return q_atom_idx // txl.uint32(num_next_n_atoms) * txl.uint32(
                    config.next_n
                ) + q_atom_idx % txl.uint32(num_next_n_atoms) * txl.uint32(next_n_atom)
            if next_n_atom == 1:
                return q_atom_idx
            return q_atom_idx * txl.uint32(next_n_atom)

        def atom_to_block_table_row_expr(q_atom_idx):
            if config.varlen:
                return q_atom_idx
            if num_next_n_atoms == 1:
                return q_atom_idx
            return q_atom_idx // txl.uint32(num_next_n_atoms)

        def should_refresh_num_kv_expr(q_atom_idx):
            if config.varlen:
                return txl.bool(True)
            if num_next_n_atoms == 1:
                return txl.bool(True)
            return q_atom_idx % txl.uint32(num_next_n_atoms) == txl.uint32(0)

        def exist_q_atom_idx_expr(q_atom_idx, end_q_atom_idx_arg, end_kv_idx_arg):
            return txl.Or(
                q_atom_idx < end_q_atom_idx_arg,
                txl.And(q_atom_idx == end_q_atom_idx_arg, txl.uint32(0) < end_kv_idx_arg),
            )

        def local(dtype, value=None):
            """One scalar local, the port's spelling of the original's `x: txl.t = v`.

            The original declares these everywhere -- annotated (`q_idx:
            txl.uint32`), unannotated (`weight_col = weight_j * 4`, which
            TVMScript still binds as a let) and via `txl.local_scalar`. All three
            emit `alignas(64) T x_ptr[1]`, so all three are an `alloc_local`
            here. A Python name holding an unbound expression is not a binding
            and re-emits the whole expression at every use site.
            """
            slot = txl.alloc_local([1], dtype)
            if value is not None:
                txl.assign(slot[0], value)
            return slot

        def relu2_fma_f32x2(a, w, c):
            a_lo = txl.local_scalar("float32")
            a_hi = txl.local_scalar("float32")
            abs_lo = txl.local_scalar("float32")
            abs_hi = txl.local_scalar("float32")
            abs_pair = txl.local_scalar("uint64")
            relu_pair = txl.local_scalar("uint64")
            out = txl.local_scalar("uint64")
            txl.ptx.mov.b64(a_lo, a_hi, a)
            txl.ptx.abs.f32(abs_lo, a_lo)
            txl.ptx.abs.f32(abs_hi, a_hi)
            txl.ptx.mov.b64(abs_pair, abs_lo, abs_hi)
            txl.ptx.add.rn.f32x2(relu_pair, a, abs_pair)
            txl.ptx.fma.rn.f32x2(out, relu_pair, w, c)
            return out

        def replace_smem_desc_addr(desc, smem_ptr):
            start_addr = txl.cast(
                txl.bitwise_and(
                    txl.shift_right(txl.cuda.cvta_generic_to_shared(smem_ptr), txl.uint32(4)),
                    txl.uint32(0x3FFF),
                ),
                "uint64",
            )
            return txl.bitwise_or(
                txl.bitwise_and(desc, txl.bitwise_not(txl.uint64(0x3FFF))), start_addr
            )

        def make_runtime_instr_desc_with_sf_id(desc, sfa_id, sfb_id):
            runtime_desc = txl.bitwise_and(desc, txl.uint32(0x9FFFFFCF))
            runtime_desc = txl.bitwise_or(
                runtime_desc, txl.shift_left(txl.cast(sfa_id, "uint32"), txl.uint32(29))
            )
            runtime_desc = txl.bitwise_or(
                runtime_desc, txl.shift_left(txl.cast(sfb_id, "uint32"), txl.uint32(4))
            )
            return txl.shift_left(txl.cast(runtime_desc, "uint64"), txl.uint64(32))

        def make_sf_desc(desc, smem_ptr):
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(desc), smem_ptr, ldo=0, sdo=sf_desc_sdo, swizzle=0
            )

        def make_smem_desc(desc, smem_ptr):
            txl.cuda.tcgen05.encode_matrix_descriptor(
                txl.address_of(desc), smem_ptr, ldo=0, sdo=desc_sdo, swizzle=2
            )

        def mma_mxf4_block32_ss(desc_a, desc_b, tmem_c, scale_c, desc, tmem_sfa, tmem_sfb):
            i_desc_hi = txl.cast(txl.shift_right(desc, txl.uint64(32)), "uint32")
            txl.ptx["tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X"](
                tmem_c, desc_a, desc_b, i_desc_hi, tmem_sfa, tmem_sfb, txl.ptx.pred(scale_c)
            )

        def utccp_required_smem_warp_transpose(buf, prefix, base_offset):
            values = txl.alloc_local([4], "uint32")
            for i in range(4):
                i_u32 = local("uint32", txl.uint32(i))
                col = local(
                    "uint32",
                    txl.bitwise_xor(i_u32[0], txl.shift_right(lane_idx_u32, txl.uint32(3)))
                    * txl.uint32(32)
                    + lane_idx_u32,
                )
                txl.ptx.ld.shared.u32(
                    values[i], buf.ptr_to([*prefix, txl.cast(base_offset + col[0], "int32")])
                )
            txl.cuda.warp_sync()
            for i in range(4):
                i_u32 = local("uint32", txl.uint32(i))
                col = local(
                    "uint32",
                    lane_idx_u32 * txl.uint32(4)
                    + txl.bitwise_xor(i_u32[0], txl.shift_right(lane_idx_u32, txl.uint32(3))),
                )
                txl.ptx.st.shared.u32(
                    buf.ptr_to([*prefix, txl.cast(base_offset + col[0], "int32")]), values[i]
                )
            txl.cuda.warp_sync()

        def load_num_kv(q_atom_idx_arg, runtime_batch_size_arg):
            # The one-page specialization has exactly one positive BLOCK_KV
            # page, so it intentionally performs no metadata read.
            if not config.varlen and config.max_num_pages == 1:
                txl.assign(num_kv_result, txl.uint32(1))
            elif config.varlen:
                context_idx = local("uint32", q_atom_idx_arg)
                with txl.if_(q_atom_idx_arg + txl.uint32(1) < runtime_batch_size_arg), txl.then_():
                    index_0 = txl.local_scalar("int32")
                    index_1 = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(
                        index_0, indices.ptr_to([txl.cast(q_atom_idx_arg, "int32")])
                    )
                    txl.ptx.ld.global_.s32(
                        index_1, indices.ptr_to([txl.cast(q_atom_idx_arg + txl.uint32(1), "int32")])
                    )
                    with txl.if_(index_0 == index_1), txl.then_():
                        txl.assign(context_idx[0], q_atom_idx_arg + txl.uint32(1))
                context_len = txl.local_scalar("uint32")
                txl.ptx.ld.global_.u32(
                    context_len, context_lens_flat.ptr_to([txl.cast(context_idx[0], "int32")])
                )
                txl.assign(
                    num_kv_result, (context_len + txl.uint32(umma_m - 1)) // txl.uint32(umma_m)
                )
            else:
                if num_next_n_atoms == 1:
                    q_idx = local("uint32", q_atom_idx_arg)
                else:
                    q_idx = local("uint32", q_atom_idx_arg // txl.uint32(num_next_n_atoms))
                lens_idx = local(
                    "uint32", q_idx[0] * txl.uint32(config.next_n) + txl.uint32(config.next_n - 1)
                )
                context_len = txl.local_scalar("uint32")
                txl.ptx.ld.global_.u32(
                    context_len, context_lens_flat.ptr_to([txl.cast(lens_idx[0], "int32")])
                )
                txl.assign(
                    num_kv_result, (context_len + txl.uint32(umma_m - 1)) // txl.uint32(umma_m)
                )

        def load_atom_advance(q_atom_idx_arg, bound_arg):
            txl.assign(atom_advance_result, txl.uint32(1))
            if config.varlen:
                with txl.if_(q_atom_idx_arg + txl.uint32(1) < bound_arg), txl.then_():
                    index_0 = txl.local_scalar("int32")
                    index_1 = txl.local_scalar("int32")
                    txl.ptx.ld.global_.s32(
                        index_0, indices.ptr_to([txl.cast(q_atom_idx_arg, "int32")])
                    )
                    txl.ptx.ld.global_.s32(
                        index_1, indices.ptr_to([txl.cast(q_atom_idx_arg + txl.uint32(1), "int32")])
                    )
                    with txl.if_(index_0 == index_1), txl.then_():
                        txl.assign(atom_advance_result, txl.uint32(2))

        def fetch_next_task(cur_q_atom, cur_kv_idx, cur_num_kv, end_q_atom, end_kv):
            txl.ptx.mov.b32(scheduler_result[0], cur_q_atom)
            txl.ptx.mov.b32(scheduler_result[1], cur_kv_idx)
            txl.ptx.mov.b32(scheduler_result[2], cur_num_kv)
            txl.ptx.mov.b32(scheduler_result[4], cur_q_atom)
            txl.ptx.mov.b32(scheduler_result[5], cur_kv_idx)
            txl.ptx.mov.b32(scheduler_result[6], cur_num_kv)
            with txl.if_(txl.And(cur_q_atom == end_q_atom, cur_kv_idx == end_kv)):
                with txl.then_():
                    txl.ptx.mov.b32(scheduler_result[3], txl.uint32(0))
                with txl.else_():
                    txl.ptx.mov.b32(
                        scheduler_result[5], cur_kv_idx + txl.uint32(num_tiles_per_split)
                    )
                    with txl.if_(scheduler_result[5] >= cur_num_kv), txl.then_():
                        txl.ptx.mov.b32(scheduler_result[5], txl.uint32(0))
                        load_atom_advance(cur_q_atom, end_q_atom)
                        txl.ptx.mov.b32(scheduler_result[4], cur_q_atom + atom_advance_result)
                        with (
                            txl.if_(
                                txl.And(
                                    should_refresh_num_kv_expr(scheduler_result[4]),
                                    exist_q_atom_idx_expr(scheduler_result[4], end_q_atom, end_kv),
                                )
                            ),
                            txl.then_(),
                        ):
                            load_num_kv(scheduler_result[4], batch_size)
                            txl.ptx.mov.b32(scheduler_result[6], num_kv_result)
                    txl.ptx.mov.b32(scheduler_result[3], txl.uint32(1))

        def issue_tma_q(stage_idx, tma_q_atom_idx, phase, reuse=True):
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                if reuse:
                    # Port: the math threads' generic weight reads before the TMA overwrite (records/deepgemm_sm100_fp4_paged_mqa_logits/plan.md).
                    txl.ptx.fence.proxy.async_.shared__cta()
                q_token_idx = local("uint32", atom_to_token_idx_expr(tma_q_atom_idx))
                tokens = config.batch_size * config.next_n
                first, end = q_token_idx[0], txl.min(q_token_idx[0] + next_n_atom, tokens)
                mk.take(launcher, tma_q_atom_idx, owns=(
                    R((tensor_map_q, (0, head_dim), (first * num_heads, end * num_heads))),
                    R((tensor_map_sf_q, (0, num_heads), (first, end))),
                    R((tensor_map_weights, (0, num_heads), (first, end)))))
                txl.ptx[TMA_G2S_2D](
                    smem_q.ptr_to([stage_idx, 0, 0]),
                    txl.address_of(tensor_map_q),
                    txl.cast(txl.uint32(0), "int32"),
                    txl.cast(q_token_idx[0] * txl.uint32(num_heads), "int32"),
                    full_q_barriers.ptr_to([stage_idx]),
                    cache_policy_evict_normal,
                )
                txl.ptx[TMA_G2S_2D](
                    smem_sf_q.ptr_to([0, stage_idx, 0]),
                    txl.address_of(tensor_map_sf_q),
                    txl.cast(txl.uint32(0), "int32"),
                    txl.cast(q_token_idx[0], "int32"),
                    full_q_barriers.ptr_to([stage_idx]),
                    cache_policy_evict_normal,
                )
                txl.ptx[TMA_G2S_2D](
                    smem_sf_q.ptr_to([1, stage_idx, 0]),
                    txl.address_of(tensor_map_sf_q),
                    txl.cast(txl.uint32(0), "int32"),
                    txl.cast(q_token_idx[0], "int32"),
                    full_q_barriers.ptr_to([stage_idx]),
                    cache_policy_evict_normal,
                )
                txl.ptx[TMA_G2S_2D](
                    smem_weights.ptr_to([stage_idx, 0, 0]),
                    txl.address_of(tensor_map_weights),
                    txl.cast(txl.uint32(0), "int32"),
                    txl.cast(q_token_idx[0], "int32"),
                    full_q_barriers.ptr_to([stage_idx]),
                    cache_policy_evict_normal,
                )
                mk.give(q_full, stage_idx + num_q_stages * (phase), at=(stage_idx, phase), owns=q_data(stage_idx), completion="target",
                        tx=(
                            smem_q_size_per_stage
                            + real_num_sfq_atom * 4 * 2
                            + smem_weight_size_per_stage
                        ))

        # ---------------- CTA-scope prologue ----------------------------
        # Read before griddepcontrol.wait: the schedule, the context lengths and the varlen pairing.
        mk.launch_available(R(schedule_meta_flat[:]), R(context_lens_flat[:]),
                            *((R(indices[:]),) if config.varlen else ()))
        # Early schedule-metadata load: issue the global loads before the
        # pipeline/barrier prologue so the ~200-cycle L2 latency overlaps setup.
        # The original match_buffers schedule_meta as int32 and reads it through
        # a uint32 decl_tensor view; its generated CUDA carries the
        # `((uint*)schedule_meta_ptr)` cast. Same view here, over the flat gptr.
        schedule_meta_u32_flat = txl.decl_tensor(
            ((config.num_sms + 1) * 2,),
            "uint32",
            data=schedule_meta_flat.data,
            scope="global",
            elem_offset=0,
        )
        start_q_atom_idx = txl.local_scalar("uint32")
        start_kv_tile_idx = txl.local_scalar("uint32")
        end_q_atom_idx = txl.local_scalar("uint32")
        end_kv_tile_idx = txl.local_scalar("uint32")
        txl.ptx.ld.global_.u32(
            start_q_atom_idx,
            schedule_meta_u32_flat.ptr_to([txl.cast(sm_idx_u32 * txl.uint32(2), "int32")]),
        )
        txl.ptx.ld.global_.u32(
            start_kv_tile_idx,
            schedule_meta_u32_flat.ptr_to(
                [txl.cast(sm_idx_u32 * txl.uint32(2) + txl.uint32(1), "int32")]
            ),
        )
        txl.ptx.ld.global_.u32(
            end_q_atom_idx,
            schedule_meta_u32_flat.ptr_to(
                [txl.cast((sm_idx_u32 + txl.uint32(1)) * txl.uint32(2), "int32")]
            ),
        )
        txl.ptx.ld.global_.u32(
            end_kv_tile_idx,
            schedule_meta_u32_flat.ptr_to(
                [txl.cast((sm_idx_u32 + txl.uint32(1)) * txl.uint32(2) + txl.uint32(1), "int32")]
            ),
        )
        start_kv_idx = start_kv_tile_idx * txl.uint32(num_tiles_per_split)
        # Clamp the context-length read for zero-work CTAs (start == total q
        # atoms); the value is stale but never used, because has_work is false.
        load_num_kv(
            txl.min(start_q_atom_idx, batch_size * txl.uint32(num_next_n_atoms) - txl.uint32(1)),
            batch_size,
        )
        start_num_kv = num_kv_result

        # Warm the block table into L2 as early as possible. Race-safe: a stale
        # prefetched line is invalidated by any later producer write, so the PDL
        # contract is unaffected. Guarded by `warp_idx`, not the opaque copy --
        # that is the original's own choice and it is preserved.
        with txl.if_(txl.Or(warp_idx == tma_warp_0, warp_idx == tma_warp_1)), txl.then_():
            for pf_i in range((num_prefetch_lines + 63) // 64):
                line_idx = local(
                    "uint32",
                    (warp_idx_u32 - txl.uint32(tma_warp_0)) * txl.uint32(32)
                    + lane_idx_u32
                    + txl.uint32(pf_i * 64),
                )
                with txl.if_(line_idx[0] < txl.uint32(num_prefetch_lines)), txl.then_():
                    txl.ptx.prefetch.global_.L2(
                        block_table_flat.ptr_to([txl.cast(line_idx[0] * txl.uint32(32), "int64")])
                    )

        # Four barrier-init blocks on the OPAQUE warp id. Note the first tests
        # the same warp as the tensormap-prefetch block above and is still a
        # separate `if`: that is the original's shape.
        with txl.if_(warp_idx_presync == tma_warp_0), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                for init_i in range(num_q_stages):
                    txl.ptx.mbarrier.init.shared.b64(
                        full_q_barriers.ptr_to([init_i]), txl.uint32(1)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        empty_q_barriers.ptr_to([init_i]), txl.uint32(num_math_threads)
                    )
                txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp_idx_presync == tma_warp_1), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                for init_i in range(num_kv_stages):
                    txl.ptx.mbarrier.init.shared.b64(
                        full_kv_barriers.ptr_to([init_i]), txl.uint32(1)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        empty_kv_barriers.ptr_to([init_i]), txl.uint32(1)
                    )
                txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp_idx_presync == umma_warp_0), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                for init_i in range(num_kv_stages):
                    txl.ptx.mbarrier.init.shared.b64(
                        full_kv_barriers.ptr_to([num_kv_stages + init_i]), txl.uint32(1)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        empty_kv_barriers.ptr_to([num_kv_stages + init_i]), txl.uint32(1)
                    )
                txl.ptx.fence.mbarrier_init.release.cluster()
        with txl.if_(warp_idx_presync == umma_warp_0 + 1), txl.then_():
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                for init_i in range(num_tmem_barriers):
                    txl.ptx.mbarrier.init.shared.b64(
                        full_tmem_barriers.ptr_to([init_i]), txl.uint32(1)
                    )
                    txl.ptx.mbarrier.init.shared.b64(
                        empty_tmem_barriers.ptr_to([init_i]), txl.uint32(128)
                    )
                txl.ptx.fence.mbarrier_init.release.cluster()
            # Warp-wide, OUTSIDE the elect: the original's placement.
            txl.ptx.tcgen05.alloc.cta_group__1.sync.aligned.shared__cta.b32(
                txl.address_of(tmem_ptr_in_smem[0]), txl.uint32(num_tmem_cols)
            )
        txl.cuda.cta_sync()
        txl.ptx.griddepcontrol.wait()

        for stage in range(1, num_q_stages):
            mk.give(q_empty, stage + num_q_stages * (1), at=(stage, 1), completion="init", owns=q_data(stage))
        for group in range(num_math_warpgroups):
            for stage in range(num_kv_stages):
                mk.give(kv_empty, group * num_kv_stages + stage + num_math_warpgroups * num_kv_stages * (1), at=(group * num_kv_stages + stage, 1), completion="init",
                        owns=kv_data(group, stage))
            for stage in range(num_tmem_stages):
                mk.give(tm_empty, group * num_tmem_stages + stage + num_math_warpgroups * num_tmem_stages * (1), at=(group * num_tmem_stages + stage, 1), completion="init",
                        owns=accum_data(group, stage))

        # ---------------- roles -----------------------------------------
        # The original writes this partition as a genuine if/elif chain, so
        sp = txl.specialize()
        tma0 = sp.role("tma0", warps=[tma_warp_0], regs=num_specialized_registers)
        tma1 = sp.role("tma1", warps=[tma_warp_1], regs=num_specialized_registers)
        umma = sp.role("umma", warps=[umma_warp_0, umma_warp_0 + 1], regs=num_specialized_registers)
        math = sp.role("math", warps=list(range(spec_warp_start)), regs=num_math_registers)

        def scheduler_state():
            """Task/block-table state only; protocol cursors are txl.RingState."""
            state = {
                name: txl.alloc_local([1], "uint32")
                for name in (
                    "cur_q",
                    "cur_kv",
                    "cur_num_kv",
                    "q_atom",
                    "kv_idx",
                    "num_kv",
                    "next_q",
                    "next_kv",
                    "next_num_kv",
                )
            }
            txl.assign(state["cur_q"][0], start_q_atom_idx)
            txl.assign(state["cur_kv"][0], start_kv_idx)
            txl.assign(state["cur_num_kv"][0], start_num_kv)
            txl.assign(state["q_atom"][0], batch_size * txl.uint32(num_next_n_atoms))
            txl.assign(state["kv_idx"][0], txl.uint32(0))
            txl.assign(state["num_kv"][0], txl.uint32(0))
            txl.assign(state["next_q"][0], state["cur_q"][0])
            txl.assign(state["next_kv"][0], state["cur_kv"][0])
            txl.assign(state["next_num_kv"][0], state["cur_num_kv"][0])
            return state

        def pump(state, end_kv, fetched=None):
            """One `fetch_next_task` + write-back, exactly as the original does.

            The `next_* = cur_*` triple is emitted only on the in-loop calls.
            Each role's *first* `fetch_next_task` is not preceded by it in the
            original -- the initial values were just written by the declarations
            -- and adding it there would be twelve dead self-assignments the
            statement census sees (4 roles x 3).
            """
            if fetched is not None:
                txl.assign(state["next_q"][0], state["cur_q"][0])
                txl.assign(state["next_kv"][0], state["cur_kv"][0])
                txl.assign(state["next_num_kv"][0], state["cur_num_kv"][0])
            fetch_next_task(
                state["cur_q"][0],
                state["cur_kv"][0],
                state["cur_num_kv"][0],
                end_q_atom_idx,
                end_kv,
            )
            txl.assign(state["next_q"][0], scheduler_result[0])
            txl.assign(state["next_kv"][0], scheduler_result[1])
            txl.assign(state["next_num_kv"][0], scheduler_result[2])
            if fetched is None:
                fetched = local("bool", scheduler_result[3] != txl.uint32(0))
            else:
                txl.assign(fetched[0], scheduler_result[3] != txl.uint32(0))
            txl.assign(state["cur_q"][0], scheduler_result[4])
            txl.assign(state["cur_kv"][0], scheduler_result[5])
            txl.assign(state["cur_num_kv"][0], scheduler_result[6])
            return fetched

        def load_block_table(state, kv_ptr, cached, lane_offset_tiles):
            """Block-table gather + the warp broadcast, at the original's own
            position inside the task loop. The __shfl_sync is a value-returning
            warp collective in a loop: G3 forbids moving it."""
            with txl.if_(kv_ptr[0] == txl.uint32(32)), txl.then_():
                txl.assign(kv_ptr[0], txl.uint32(0))
                block_table_offset = local(
                    "uint64",
                    txl.cast(atom_to_block_table_row_expr(state["q_atom"][0]), "uint64")
                    * txl.cast(block_table_stride, "uint64"),
                )
                prefetch_tile_idx = local(
                    "uint32",
                    state["kv_idx"][0]
                    + txl.uint32(lane_offset_tiles)
                    + lane_idx_u32 * txl.uint32(num_tiles_per_split),
                )
                block_table_index = local(
                    "uint64",
                    block_table_offset[0]
                    + txl.cast(prefetch_tile_idx[0] * txl.uint32(num_pages_per_tile), "uint64"),
                )
                for block_i in range(num_pages_per_tile):
                    # Guard the trailing partial tile: a valid compute tile may
                    # still exceed the block table's row length, and an
                    # out-of-range garbage page id would send TMA out of bounds
                    # (page 0 is used as the masked-dumpster tile).
                    with txl.if_(
                        txl.And(
                            prefetch_tile_idx[0] < state["num_kv"][0],
                            prefetch_tile_idx[0] * txl.uint32(num_pages_per_tile)
                            + txl.uint32(block_i)
                            < txl.uint32(config.max_num_pages),
                        )
                    ):
                        with txl.then_():
                            txl.ptx.ld.global_.u32(
                                cached[block_i],
                                block_table_flat.ptr_to(
                                    [
                                        txl.cast(
                                            block_table_index[0] + txl.cast(block_i, "uint64"),
                                            "int64",
                                        )
                                    ]
                                ),
                            )
                        with txl.else_():
                            txl.ptx.mov.b32(cached[block_i], txl.uint32(0))
            txl.cuda.warp_sync()
            kv_block_idx = txl.alloc_local([num_pages_per_tile], "uint32")
            for block_i in range(num_pages_per_tile):
                txl.ptx.shfl_sync.idx.b32(
                    kv_block_idx[block_i],
                    cached[block_i],
                    kv_ptr[0],
                    txl.uint32(0x1F),
                    txl.uint32(0xFFFFFFFF),
                )
            txl.assign(kv_ptr[0], kv_ptr[0] + txl.uint32(1))
            return kv_block_idx

        def issue_kv_tma(group, kv_state, kv_block_idx):
            kv_stage_idx = txl.local_scalar("uint32", init=kv_state.stage)
            kv_phase = txl.local_scalar("uint32", init=kv_state.phase)
            kv_state.advance()
            base = txl.uint32(group * num_kv_stages)
            mk.take(kv_empty, base + kv_stage_idx + num_math_warpgroups * num_kv_stages * (kv_phase ^ txl.uint32(1)), at=(base + kv_stage_idx, kv_phase ^ txl.uint32(1)),
                    owns=kv_data(group, kv_stage_idx))
            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                mk.take(launcher, 0, owns=tuple(
                    own for page in range(num_pages_per_tile) for own in (
                        R((tensor_map_kv, (0, head_dim), (0, page_size), (kv_block_idx[page], page_end(kv_block_idx, page)))),
                        R((tensor_map_sf_kv, (0, page_size), (kv_block_idx[page], page_end(kv_block_idx, page)))))))
                for block_i in range(num_pages_per_tile):
                    txl.ptx[TMA_G2S_3D](
                        smem_kv.ptr_to([group, kv_stage_idx, block_i * page_size, 0]),
                        txl.address_of(tensor_map_kv),
                        txl.cast(txl.uint32(0), "int32"),
                        txl.cast(txl.uint32(0), "int32"),
                        txl.cast(kv_block_idx[block_i], "int32"),
                        full_kv_barriers.ptr_to([base + kv_stage_idx]),
                        cache_policy_evict_normal,
                    )
                    txl.ptx[TMA_G2S_2D](
                        smem_sf_kv.ptr_to([group, kv_stage_idx, block_i * page_size]),
                        txl.address_of(tensor_map_sf_kv),
                        txl.cast(txl.uint32(0), "int32"),
                        txl.cast(kv_block_idx[block_i], "int32"),
                        full_kv_barriers.ptr_to([base + kv_stage_idx]),
                        cache_policy_evict_normal,
                    )
                mk.give(kv_full, base + kv_stage_idx + num_math_warpgroups * num_kv_stages * (kv_phase), at=(base + kv_stage_idx, kv_phase),
                        owns=kv_data(group, kv_stage_idx), completion="target",
                        tx=smem_kv_size_per_stage + smem_sf_kv_size_per_stage)

        # ---------------- warp 8: Q + SFQ + weights, and KV for group 0 --
        with tma0:
            tma0_end_kv_idx = end_kv_tile_idx * txl.uint32(num_tiles_per_split)
            state = scheduler_state()
            q_state = txl.RingState(num_q_stages)
            kv_state = txl.RingState(num_kv_stages)
            fetched = pump(state, tma0_end_kv_idx)
            with txl.if_(fetched[0]), txl.then_():
                with mk.task("load_query", state["next_q"][0]):
                    mk.take(launcher, 0, owns=q_data(q_state.stage))
                    issue_tma_q(q_state.stage, state["next_q"][0], q_state.phase, reuse=False)
                q_state.advance()
            kv_ptr = local("uint32", txl.uint32(32))
            cached = txl.alloc_local([num_pages_per_tile], "uint32")
            with txl.while_(fetched[0]):
                load_atom_advance(state["next_q"][0], batch_size)
                next_advance = local("uint32", atom_advance_result)
                prefetch_q = local(
                    "bool",
                    txl.And(
                        state["q_atom"][0] != state["next_q"][0],
                        exist_q_atom_idx_expr(
                            state["next_q"][0] + next_advance[0], end_q_atom_idx, tma0_end_kv_idx
                        ),
                    ),
                )
                with txl.if_(state["q_atom"][0] != state["next_q"][0]), txl.then_():
                    txl.assign(kv_ptr[0], txl.uint32(32))
                txl.assign(state["q_atom"][0], state["next_q"][0])
                txl.assign(state["kv_idx"][0], state["next_kv"][0])
                txl.assign(state["num_kv"][0], state["next_num_kv"][0])

                with txl.if_(prefetch_q[0]), txl.then_():
                    with mk.task("load_query", state["q_atom"][0] + next_advance[0]):
                        mk.take(q_empty, q_state.stage + num_q_stages * (q_state.phase ^ txl.uint32(1)), at=(q_state.stage, q_state.phase ^ txl.uint32(1)),
                                owns=q_data(q_state.stage))
                        issue_tma_q(q_state.stage, state["q_atom"][0] + next_advance[0], q_state.phase)
                    q_state.advance()

                kv_block_idx = load_block_table(state, kv_ptr, cached, 0)
                with mk.task("load_key_value", (state["q_atom"][0], state["kv_idx"][0], 0)):
                    issue_kv_tma(0, kv_state, kv_block_idx)
                pump(state, tma0_end_kv_idx, fetched)

        # ---------------- warp 9: KV for group 1 -------------------------
        with tma1:
            tma1_end_kv_idx = end_kv_tile_idx * txl.uint32(num_tiles_per_split)
            state = scheduler_state()
            kv_state = txl.RingState(num_kv_stages)
            fetched = pump(state, tma1_end_kv_idx)
            kv_ptr = local("uint32", txl.uint32(32))
            cached = txl.alloc_local([num_pages_per_tile], "uint32")
            with txl.while_(fetched[0]):
                with txl.if_(state["q_atom"][0] != state["next_q"][0]), txl.then_():
                    txl.assign(kv_ptr[0], txl.uint32(32))
                txl.assign(state["q_atom"][0], state["next_q"][0])
                txl.assign(state["kv_idx"][0], state["next_kv"][0])
                txl.assign(state["num_kv"][0], state["next_num_kv"][0])
                kv_block_idx = load_block_table(state, kv_ptr, cached, 1)
                with mk.task("load_key_value", (state["q_atom"][0], state["kv_idx"][0], 1)):
                    issue_kv_tma(1, kv_state, kv_block_idx)
                pump(state, tma1_end_kv_idx, fetched)

        # ---------------- warps 10-11: UMMA + UTCCP issuers --------------
        with umma:
            umma_end_kv_idx = end_kv_tile_idx * txl.uint32(num_tiles_per_split)
            umma_group_idx = warp_idx_u32 - txl.uint32(umma_warp_0)
            tmem_allocated = txl.local_scalar("uint32")
            txl.ptx.ld.shared.u32(tmem_allocated, tmem_ptr_in_smem.ptr_to([0]))
            txl.cuda.trap_when_assert_failed(tmem_allocated == txl.uint32(accum_tmem_col))
            desc_i = txl.local_scalar("uint32")
            desc_sf = txl.local_scalar("uint64")
            desc_a = txl.local_scalar("uint64")
            desc_b = txl.local_scalar("uint64")
            txl.cuda.tcgen05.encode_instr_descriptor_block_scaled(
                txl.address_of(desc_i),
                d_dtype="float32",
                a_dtype="float4_e2m1fn",
                b_dtype="float4_e2m1fn",
                sfa_dtype="float8_e8m0fnu",
                sfb_dtype="float8_e8m0fnu",
                M=umma_m,
                N=umma_n,
                K=umma_k,
                trans_a=False,
                trans_b=False,
                n_cta_groups=1,
            )
            make_sf_desc(desc_sf, txl.reinterpret(txl.uint64(0), ty="handle"))

            state = scheduler_state()
            q_state = txl.RingState(num_q_stages)
            kv_state = txl.RingState(num_kv_stages)
            tmem_state = txl.RingState(num_tmem_stages)
            q_stage = local("uint32", txl.uint32(0))
            fetched = pump(state, umma_end_kv_idx)
            with mk.task("mma_query", umma_group_idx):
                # The group's scale columns, and the schedule its pumps read.
                mk.take(launcher, 0, owns=(*scale_columns(umma_group_idx), R(context_lens_flat[:]),
                                           *((R(indices[:]),) if config.varlen else ())))
                with txl.while_(fetched[0]):
                    with txl.if_(state["q_atom"][0] != state["next_q"][0]), txl.then_():
                        # Wait for the new Q stage (wait only; Math releases it),
                        # then copy this group's Q scale factors into its own TMEM
                        # sfb region (duplicated per group to stay cross-warp-free).
                        txl.assign(q_stage[0], q_state.stage)
                        q_phase = txl.local_scalar("uint32", init=q_state.phase)
                        q_state.advance()
                        mk.take(q_full, q_stage[0] + num_q_stages * (q_phase), at=(q_stage[0], q_phase), owns=q_operand(umma_group_idx, q_stage[0]))
                        for sfq_i in range(num_sfq_atom // num_utccp_aligned_elems):
                            sfq_base = local("uint32", txl.uint32(sfq_i * num_utccp_aligned_elems))
                            utccp_required_smem_warp_transpose(
                                smem_sf_q, [umma_group_idx, q_stage[0]], sfq_base[0]
                            )
                            txl.ptx.fence.proxy.async_.shared__cta()
                            txl.assign(
                                desc_sf,
                                replace_smem_desc_addr(
                                    desc_sf, smem_sf_q.ptr_to([umma_group_idx, q_stage[0], sfq_base[0]])
                                ),
                            )
                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                txl.ptx[TCGEN05_CP](
                                    txl.cast(
                                        txl.uint32(sfq_tmem_col)
                                        + umma_group_idx * txl.uint32(num_sfq_atom // 32)
                                        + sfq_i * 4,
                                        "uint32",
                                    ),
                                    desc_sf,
                                )
                            txl.cuda.warp_sync()
                    txl.assign(state["q_atom"][0], state["next_q"][0])
                    txl.assign(state["kv_idx"][0], state["next_kv"][0])

                    kv_stage_idx = txl.local_scalar("uint32", init=kv_state.stage)
                    kv_phase = txl.local_scalar("uint32", init=kv_state.phase)
                    kv_state.advance()
                    mk.take(kv_full, umma_group_idx * txl.uint32(num_kv_stages) + kv_stage_idx + num_math_warpgroups * num_kv_stages * (kv_phase), at=(umma_group_idx * txl.uint32(num_kv_stages) + kv_stage_idx, kv_phase),
                            owns=kv_data(umma_group_idx, kv_stage_idx))
                    for sfkv_i in range(num_sfkv // num_utccp_aligned_elems):
                        sfkv_base = local("uint32", txl.uint32(sfkv_i * num_utccp_aligned_elems))
                        utccp_required_smem_warp_transpose(
                            smem_sf_kv, [umma_group_idx, kv_stage_idx], sfkv_base[0]
                        )
                        txl.ptx.fence.proxy.async_.shared__cta()
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        for sfkv_i in range(num_sfkv // num_utccp_aligned_elems):
                            sfkv_base = local("uint32", txl.uint32(sfkv_i * num_utccp_aligned_elems))
                            txl.assign(
                                desc_sf,
                                replace_smem_desc_addr(
                                    desc_sf,
                                    smem_sf_kv.ptr_to([umma_group_idx, kv_stage_idx, sfkv_base[0]]),
                                ),
                            )
                            txl.ptx[TCGEN05_CP](
                                txl.cast(
                                    txl.uint32(sfkv_tmem_col)
                                    + umma_group_idx * txl.uint32(num_sfkv // 32)
                                    + sfkv_i * 4,
                                    "uint32",
                                ),
                                desc_sf,
                            )

                    tmem_stage_idx = txl.local_scalar("uint32", init=tmem_state.stage)
                    tmem_phase = txl.local_scalar("uint32", init=tmem_state.phase)
                    tmem_state.advance()
                    mk.take(tm_empty, umma_group_idx * txl.uint32(num_tmem_stages) + tmem_stage_idx + num_math_warpgroups * num_tmem_stages * (tmem_phase ^ txl.uint32(1)), at=(umma_group_idx * txl.uint32(num_tmem_stages) + tmem_stage_idx, tmem_phase ^ txl.uint32(1)),
                            owns=accum_data(umma_group_idx, tmem_stage_idx))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    tmem_addr = local(
                        "uint32",
                        txl.uint32(accum_tmem_col)
                        + umma_group_idx * txl.uint32(umma_n * num_tmem_stages)
                        + tmem_stage_idx * txl.uint32(umma_n),
                    )
                    # G3, LAW: elect_sync wraps the whole k loop here and the
                    # descriptor recompute is INSIDE it -- the original's placement,
                    # preserved verbatim and never normalised to the fp8 sibling's
                    # per-MMA elect form.
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        for k in range(head_dim // umma_k):
                            runtime_desc_i = local(
                                "uint64", make_runtime_instr_desc_with_sf_id(desc_i, k * 2, k * 2)
                            )
                            make_smem_desc(
                                desc_a,
                                smem_kv.ptr_to([umma_group_idx, kv_stage_idx, 0, k * umma_k // 2]),
                            )
                            make_smem_desc(desc_b, smem_q.ptr_to([q_stage[0], 0, k * umma_k // 2]))
                            mma_mxf4_block32_ss(
                                desc_a,
                                desc_b,
                                tmem_addr[0],
                                txl.uint32(k),
                                runtime_desc_i[0],
                                txl.uint32(sfkv_tmem_col) + umma_group_idx * txl.uint32(num_sfkv // 32),
                                txl.uint32(sfq_tmem_col)
                                + umma_group_idx * txl.uint32(num_sfq_atom // 32),
                            )
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        # The accumulator, and Q with its transposed scales on the atom's last task on this CTA.
                        mk.give(tm_full, umma_group_idx * txl.uint32(num_tmem_stages) + tmem_stage_idx + num_math_warpgroups * num_tmem_stages * (tmem_phase), at=(umma_group_idx * txl.uint32(num_tmem_stages) + tmem_stage_idx, tmem_phase),
                                owns=(accum_data(umma_group_idx, tmem_stage_idx),
                                      *q_operand(umma_group_idx, q_stage[0], last_query_task(state, umma_end_kv_idx))),
                                completion="tcgen05")
                        # Release the KV stage once the MMAs consuming it complete
                        # (Math never reads KV SMEM; the commit tracks it).
                        mk.give(kv_empty, umma_group_idx * txl.uint32(num_kv_stages) + kv_stage_idx + num_math_warpgroups * num_kv_stages * (kv_phase), at=(umma_group_idx * txl.uint32(num_kv_stages) + kv_stage_idx, kv_phase),
                                owns=kv_data(umma_group_idx, kv_stage_idx), completion="tcgen05")
                    pump(state, umma_end_kv_idx, fetched)

            # ---------------- warps 0-7: math + epilogue ---------------------

        with math:
            math_end_kv_idx = end_kv_tile_idx * txl.uint32(num_tiles_per_split)
            state = scheduler_state()
            q_state = txl.RingState(num_q_stages)
            tmem_state = txl.RingState(num_tmem_stages)
            q_stage = local("uint32", txl.uint32(0))
            has_q_stage = local("bool", txl.bool(False))
            math_wg_idx = local("int32", warpgroup_idx)
            math_wg_u32 = txl.cast(math_wg_idx[0], "uint32")
            math_thread_idx = local(
                "uint32", (warp_idx_u32 % txl.uint32(4)) * txl.uint32(32) + lane_idx_u32
            )
            accum = txl.alloc_local([num_heads], "float32")
            cached_weights = txl.alloc_local([next_n_atom, num_heads], "float32")
            fetched = pump(state, math_end_kv_idx)
            is_paired_atom = local("bool", txl.bool(False))

            def reduce_and_store(num_iters_c, kv_offset_arg, tmem_stage_idx_arg, tmem_phase_arg):
                # The 32 columns of each row of this KV tile's logits this warp stores.
                row0 = kv_offset_arg - txl.cast(lane_idx_u32, "uint64")
                mk.take(launcher, txl.cast(row0, "int64"), owns=tuple(
                    W(logits_flat[row0 + txl.cast(txl.uint32(row), "uint64") * txl.cast(logits_stride, "uint64"):
                                  row0 + txl.cast(txl.uint32(row), "uint64") * txl.cast(logits_stride, "uint64") + 32])
                    for row in range(num_iters_c)))
                for q_inner_i in range(num_iters_c):
                    tmem_addr = local(
                        "uint32",
                        txl.uint32(accum_tmem_col)
                        + math_wg_u32 * txl.uint32(umma_n * num_tmem_stages)
                        + tmem_stage_idx_arg * txl.uint32(umma_n)
                        + txl.uint32(q_inner_i * num_heads),
                    )
                    txl.ptx[TC_LD](*[accum[h] for h in range(num_heads)], txl.uint32(tmem_addr[0]))
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    if q_inner_i == num_iters_c - 1:
                        # Release the TMEM stage right after the last TMEM load
                        # so the next MMA can start while the FMA chain and the
                        # store are still running.
                        txl.ptx.tcgen05.fence__before_thread_sync()
                        mk.give(tm_empty, math_wg_u32 * txl.uint32(num_tmem_stages) + tmem_stage_idx_arg + num_math_warpgroups * num_tmem_stages * (tmem_phase_arg), at=(math_wg_u32 * txl.uint32(num_tmem_stages) + tmem_stage_idx_arg, tmem_phase_arg),
                                owns=accum_data(math_wg_u32, tmem_stage_idx_arg))
                    sum_0 = local("uint64", txl.cuda.make_float2(txl.float32(0), txl.float32(0)))
                    sum_1 = local("uint64", txl.cuda.make_float2(txl.float32(0), txl.float32(0)))
                    for head_j_group in range(num_heads // 4):
                        # A local, not a Python int: `reduce_and_store` is
                        # `@txl.inline` in the original, so TVMScript binds this
                        # unannotated assignment as a let and it appears as
                        # `head_j_ptr[0]` in the generated CUDA (16 sites).
                        head_j = local("int32", txl.int32(head_j_group * 4))
                        txl.assign(
                            sum_0[0],
                            relu2_fma_f32x2(
                                txl.cuda.make_float2(accum[head_j[0]], accum[head_j[0] + 1]),
                                txl.cuda.make_float2(
                                    cached_weights[q_inner_i, head_j[0]],
                                    cached_weights[q_inner_i, head_j[0] + 1],
                                ),
                                sum_0[0],
                            ),
                        )
                        txl.assign(
                            sum_1[0],
                            relu2_fma_f32x2(
                                txl.cuda.make_float2(accum[head_j[0] + 2], accum[head_j[0] + 3]),
                                txl.cuda.make_float2(
                                    cached_weights[q_inner_i, head_j[0] + 2],
                                    cached_weights[q_inner_i, head_j[0] + 3],
                                ),
                                sum_1[0],
                            ),
                        )
                    sum_v = txl.local_scalar("uint64")
                    txl.ptx.add.rn.f32x2(sum_v, sum_0[0], sum_1[0])
                    # The 0.5 completes relu(x) = (x + |x|) * 0.5, folded across
                    # the packed-f32x2 ReLU accumulation in relu2_fma_f32x2.
                    _add = txl.local_scalar("float32")
                    txl.ptx.add.rn.f32(_add, txl.cuda.float2_x(sum_v), txl.cuda.float2_y(sum_v))
                    result_f32 = txl.local_scalar("float32")
                    txl.ptx.mul.rn.f32(result_f32, txl.float32(0.5), _add)
                    result = local(logits_tir_dtype, txl.cast(result_f32, logits_tir_dtype))
                    logits_offset = local(
                        "uint64",
                        txl.cast(kv_offset_arg, "uint64")
                        + txl.cast(q_inner_i, "uint64") * txl.cast(logits_stride, "uint64"),
                    )
                    if config.logits_dtype == "float32":
                        txl.ptx.st.global_.f32(logits_flat.ptr_to([logits_offset[0]]), result[0])
                    else:
                        txl.ptx.st.global_.b16(logits_flat.ptr_to([logits_offset[0]]), result[0])

            with txl.while_(fetched[0]):
                with txl.if_(state["q_atom"][0] != state["next_q"][0]), txl.then_():
                    with txl.if_(has_q_stage[0]), txl.then_():
                        with mk.task("reduce_query", (state["q_atom"][0], math_wg_u32)):
                            # The previous atom's weights, and its Q from the last task's accumulator.
                            mk.give(q_empty, q_state.stage + num_q_stages * (q_state.phase), at=(q_state.stage, q_state.phase),
                                    owns=(weight_read(q_state.stage), *q_operand(math_wg_u32, q_state.stage)))
                        q_state.advance()
                    txl.assign(q_stage[0], q_state.stage)
                    q_phase = q_state.phase
                    with mk.task("reduce_query", (state["next_q"][0], math_wg_u32)):
                      mk.take(q_full, q_stage[0] + num_q_stages * (q_phase), at=(q_stage[0], q_phase), owns=weight_read(q_stage[0]))
                      txl.assign(has_q_stage[0], txl.bool(True))
                      for weight_i in range(next_n_atom):
                          for weight_j in range(num_heads // 4):
                              weight_col = local("int32", txl.int32(weight_j * 4))
                              txl.ptx.ld.shared.v4.f32(
                                  cached_weights[weight_i, weight_col[0]],
                                  cached_weights[weight_i, weight_col[0] + 1],
                                  cached_weights[weight_i, weight_col[0] + 2],
                                  cached_weights[weight_i, weight_col[0] + 3],
                                  smem_weights.ptr_to([q_stage[0], weight_i, weight_col[0]]),
                              )
                    if config.varlen:
                        load_atom_advance(state["next_q"][0], batch_size)
                        txl.assign(is_paired_atom[0], atom_advance_result == txl.uint32(2))
                txl.assign(state["q_atom"][0], state["next_q"][0])
                kv_idx = local("uint32", state["next_kv"][0])
                kv_offset = local(
                    "uint64",
                    txl.cast(atom_to_token_idx_expr(state["q_atom"][0]), "uint64")
                    * txl.cast(logits_stride, "uint64")
                    + txl.cast((kv_idx[0] + math_wg_u32) * txl.uint32(umma_m), "uint64")
                    + txl.cast(math_thread_idx[0], "uint64"),
                )
                with mk.task("reduce_query", (state["q_atom"][0], math_wg_u32)):
                    tmem_stage_idx = txl.local_scalar("uint32", init=tmem_state.stage)
                    tmem_phase = txl.local_scalar("uint32", init=tmem_state.phase)
                    tmem_state.advance()
                    mk.take(tm_full, math_wg_u32 * txl.uint32(num_tmem_stages) + tmem_stage_idx + num_math_warpgroups * num_tmem_stages * (tmem_phase), at=(math_wg_u32 * txl.uint32(num_tmem_stages) + tmem_stage_idx, tmem_phase),
                            owns=(accum_data(math_wg_u32, tmem_stage_idx),
                                  *q_operand(math_wg_u32, q_stage[0], last_query_task(state, math_end_kv_idx))))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    if config.varlen:
                        with txl.if_(is_paired_atom[0]):
                            with txl.then_():
                                reduce_and_store(next_n_atom, kv_offset[0], tmem_stage_idx, tmem_phase)
                            with txl.else_():
                                reduce_and_store(1, kv_offset[0], tmem_stage_idx, tmem_phase)
                    elif k_pad_odd_n:
                        with txl.if_(
                            state["q_atom"][0] % txl.uint32(num_next_n_atoms)
                            == txl.uint32(num_next_n_atoms - 1)
                        ):
                            with txl.then_():
                                reduce_and_store(1, kv_offset[0], tmem_stage_idx, tmem_phase)
                            with txl.else_():
                                reduce_and_store(next_n_atom, kv_offset[0], tmem_stage_idx, tmem_phase)
                    else:
                        reduce_and_store(next_n_atom, kv_offset[0], tmem_stage_idx, tmem_phase)
                pump(state, math_end_kv_idx, fetched)
            txl.ptx.griddepcontrol.launch_dependents()
            with mk.task("reduce_query", (state["q_atom"][0], math_wg_u32)):
                txl.ptx.bar.sync(8, txl.uint32(num_math_threads))
                # The last atom has no empty arrive in the source: its Q and weights return to the launch.
                mk.give(launcher, 0, owns=(weight_read(q_stage[0], has_q_stage[0]),
                                           *q_operand(math_wg_u32, q_stage[0], has_q_stage[0])))
            with txl.if_(warp_idx == 0), txl.then_():
                txl.ptx.tcgen05.dealloc.cta_group__1.sync.aligned.b32(
                    txl.uint32(accum_tmem_col), txl.uint32(num_tmem_cols)
                )

    return sm100_fp4_paged_mqa_logits.func
