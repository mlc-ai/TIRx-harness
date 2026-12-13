# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer fused-add RMSNorm (original.py) decomposed into Tasks; see records/flashinfer_fused_add_rmsnorm/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.norm.fused_add_rmsnorm import (
    _DEFAULT_EPS,
    _ELEM_BYTES,
    _add_f32,
    _butterfly_sum_f32,
    _ceil_div,
    _cvt_from_f32,
    _cvt_pair_from_f32,
    _cvt_to_f32,
    _div_rn_f32,
    _fma_rn_f32,
    _load_global_bits,
    _load_shared_bits,
    _mapa_u32,
    _rsqrt_approx_ftz,
    _source_config,
    _store_global_fragment,
    _uses_compact_specialization,
    _uses_rolled_fragment_loops,
    _validate,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
    variant: str,
    dtype: str,
    M: int,
    H: int,
    input_layout: str,
    residual_layout: str,
    enable_pdl: bool,
    eps: float = _DEFAULT_EPS,
    *,
    backend_config=None,
    **kwargs: Any,
):
    """Return the compact or explicit-i64-strided runtime-M specialization."""
    _validate(variant, dtype, M, H, input_layout, residual_layout, eps)
    compact = _uses_compact_specialization(M, H, input_layout, residual_layout)
    source = _source_config(H)
    cluster_n = int(source["cluster_n"])
    tpr = int(source["tpr"])
    threads = int(source["threads"])
    rows = int(source["rows"])
    warps_per_row = int(source["warps_per_row"])
    vec = int(source["vec"])
    copy_bits = int(source["copy_bits"])
    vec_blocks = int(source["vec_blocks"])
    cols = int(source["cols"])
    tile_bytes = int(source["tile_bytes"])
    two_tile_bytes = int(source["two_tile_bytes"])
    use_async = bool(source["use_async"])
    smem_bytes = int(source["smem_bytes"])
    total_values = vec * vec_blocks
    packed_pairs = _ceil_div(total_values, 2)
    pair_values = packed_pairs * 2
    roll_large_fragments = _uses_rolled_fragment_loops(H)
    packed_narrow = not (vec == 1 or (vec == 2 and vec_blocks == 3))
    weight_bias = 0.0 if variant == "fused_add_rmsnorm" else 1.0
    copy_bytes = copy_bits // 8
    reduce_base = two_tile_bytes if use_async else 0
    reduce_count = rows * warps_per_row * cluster_n
    mbar_offset = reduce_base + reduce_count * 4
    expected_bytes = reduce_count * 4
    total_partials_per_row = warps_per_row * cluster_n
    row_lane_xors = tuple(
        lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)
    )
    full_lane_xors = (1, 2, 4, 8, 16)

    def fragment_range(extent: int):
        if roll_large_fragments:
            return txl.serial(extent, unroll=False)
        return txl.unroll(extent)

    x_row_stride_hint = kwargs.get("x_row_stride", H)
    residual_row_stride_hint = kwargs.get("residual_row_stride", H)
    if x_row_stride_hint is not None and int(x_row_stride_hint) % vec != 0:
        raise ValueError(
            f"x_row_stride={x_row_stride_hint} must be divisible by vec={vec}"
        )
    if (
        residual_row_stride_hint is not None
        and int(residual_row_stride_hint) % vec != 0
    ):
        raise ValueError(
            f"residual_row_stride={residual_row_stride_hint} must be divisible by vec={vec}"
        )

    max_registers = 125 if compact and enable_pdl and H == 4096 else None

    def kernel_body(
        input_buffer,
        residual,
        weight,
        runtime_M,
        runtime_eps,
        x_row_stride,
        residual_row_stride,
    ):
        # TIRX_TRANSCRIBE_START flashinfer_fused_add_rmsnorm
        if cluster_n > 1:
            block_x_raw, block_y_raw = (
                txl.cuda.block_idx("x"),
                txl.cuda.block_idx("y"),
            )
            _, cta_rank_raw = (
                txl.cuda.cluster_cta_id("x"),
                txl.cuda.cluster_cta_id("y"),
            )
            block_y = txl.local_scalar(
                "int32", init=txl.cast(block_y_raw, "int32"), name="block_y"
            )
            cta_rank = txl.local_scalar(
                "int32", init=txl.cast(cta_rank_raw, "int32"), name="cta_rank"
            )
        else:
            block_x_raw = txl.cuda.block_idx("x")
            block_y = txl.local_scalar("int32", init=txl.int32(0), name="block_y")
            cta_rank = txl.local_scalar("int32", init=txl.int32(0), name="cta_rank")
        tid = txl.thread_id()

        if enable_pdl:
            txl.ptx.griddepcontrol.wait()

        block_x = txl.local_scalar(
            "int32", init=txl.cast(block_x_raw, "int32"), name="block_x"
        )
        row_in_cta = txl.local_scalar("int32", init=tid // tpr, name="row_in_cta")
        thread_in_row = txl.local_scalar("int32", init=tid % tpr, name="thread_in_row")
        row_i32 = txl.local_scalar(
            "int32", init=block_x * rows + row_in_cta, name="row_i32"
        )
        row_i64 = txl.local_scalar(
            "int64", init=txl.cast(row_i32, "int64"), name="row_i64"
        )
        row_valid = txl.local_scalar("bool", init=row_i64 < runtime_M, name="row_valid")
        warp = txl.local_scalar("int32", init=tid // 32, name="warp")
        lane = txl.local_scalar("int32", init=tid % 32, name="lane")
        row_warp = txl.local_scalar(
            "int32", init=warp // warps_per_row, name="row_warp"
        )
        warp_in_row = txl.local_scalar(
            "int32", init=warp % warps_per_row, name="warp_in_row"
        )

        smem = txl.smem_pool()
        shared_raw = smem.alloc(
            (mbar_offset if cluster_n > 1 else smem_bytes,), "uint8"
        )
        launcher = mk.link()
        if cluster_n > 1:
            sums_bar = txl.MBarrier(smem, 1)
            sums = mk.link(mk.contracts.Mbarrier, sums_bar, domain="cluster")

        if cluster_n > 1:
            with txl.if_(tid == 0), txl.then_():
                txl.ptx.mbarrier.init.shared.b64(sums_bar.ptr_to([0]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
            txl.ptx.barrier.cluster.arrive.relaxed()
            txl.ptx.barrier.cluster.wait()

        def finish_reduction(sum_sq):
            if H & (H - 1) == 0:
                shifted = txl.local_scalar(
                    "float32",
                    init=_fma_rn_f32(sum_sq, txl.float32(1.0 / H), runtime_eps),
                    name="shifted",
                )
            else:
                mean_sq = txl.local_scalar(
                    "float32",
                    init=_div_rn_f32(sum_sq, txl.float32(H)),
                    name="mean_sq",
                )
                shifted = txl.local_scalar(
                    "float32", init=_add_f32(mean_sq, runtime_eps), name="shifted"
                )
            rstd = txl.local_scalar(
                "float32", init=_rsqrt_approx_ftz(shifted), name="rstd"
            )

            if cluster_n > 1:
                txl.ptx.barrier.cluster.arrive.relaxed()
                txl.ptx.barrier.cluster.wait()
            else:
                txl.ptx.bar.sync(txl.uint32(0))

            return rstd

        col_start = block_y * cols
        thread_item = (row_i32 * cluster_n + block_y) * threads + tid

        def fragment_set(piece):
            return mk.permission.each(vec_blocks, piece)

        staged_x_owns = (
            fragment_set(
                lambda vb: W(
                    shared_raw[
                        (row_in_cta * cols + (thread_in_row + vb * tpr) * vec)
                        * _ELEM_BYTES : (
                            row_in_cta * cols + (thread_in_row + vb * tpr) * vec + vec
                        )
                        * _ELEM_BYTES
                    ]
                )
            )
            if use_async
            else ()
        )
        staged_residual_owns = (
            fragment_set(
                lambda vb: W(
                    shared_raw[
                        tile_bytes
                        + (row_in_cta * cols + (thread_in_row + vb * tpr) * vec)
                        * _ELEM_BYTES : tile_bytes
                        + (row_in_cta * cols + (thread_in_row + vb * tpr) * vec + vec)
                        * _ELEM_BYTES
                    ]
                )
            )
            if use_async
            else ()
        )
        weight_owns = fragment_set(
            lambda vb: R(
                weight[
                    txl.min(col_start + (thread_in_row + vb * tpr) * vec, H) : txl.min(
                        col_start + (thread_in_row + vb * tpr) * vec + vec, H
                    )
                ]
            )
        )
        reduction_scratch_owns = (
            tuple(
                W(
                    shared_raw[
                        reduce_base + (row_in_cta + partial * rows) * 4 : reduce_base
                        + (row_in_cta + partial * rows + 1) * 4
                    ]
                )
                for partial in range(warps_per_row)
            )
            if cluster_n == 1 and warps_per_row > 1
            else ()
        )

        def valid_row_piece(permission, buffer, stride, start, end):
            begin = txl.if_then_else(row_valid, row_i64 * stride + start, txl.int64(0))
            limit = txl.if_then_else(row_valid, row_i64 * stride + end, txl.int64(0))
            return permission(buffer[begin:limit])

        input_read_owns = fragment_set(
            lambda vb: valid_row_piece(
                R,
                input_buffer,
                x_row_stride,
                txl.min(col_start + (thread_in_row + vb * tpr) * vec, H),
                txl.min(col_start + (thread_in_row + vb * tpr) * vec + vec, H),
            )
        )
        residual_owns = fragment_set(
            lambda vb: valid_row_piece(
                W,
                residual,
                residual_row_stride,
                txl.min(col_start + (thread_in_row + vb * tpr) * vec, H),
                txl.min(col_start + (thread_in_row + vb * tpr) * vec + vec, H),
            )
        )
        output_owns = fragment_set(
            lambda vb: valid_row_piece(
                W,
                input_buffer,
                x_row_stride,
                txl.min(col_start + (thread_in_row + vb * tpr) * vec, H),
                txl.min(col_start + (thread_in_row + vb * tpr) * vec + vec, H),
            )
        )

        with mk.task("statistics", row_i32):
            mk.take(launcher, thread_item, owns=weight_owns)
            if staged_x_owns:
                mk.take(launcher, thread_item, owns=staged_x_owns)
                mk.take(launcher, thread_item, owns=staged_residual_owns)
            mk.take(launcher, thread_item, owns=input_read_owns)
            mk.take(launcher, thread_item, owns=residual_owns)
            if reduction_scratch_owns:
                mk.take(launcher, row_i32, owns=reduction_scratch_owns)
            x_bits = txl.alloc_local((pair_values,), "uint16")
            r_bits = txl.alloc_local((pair_values,), "uint16")
            w_bits = txl.alloc_local((pair_values,), "uint16")
            x_f32 = txl.alloc_local((pair_values,), "float32")
            r_f32 = txl.alloc_local((pair_values,), "float32")
            w_f32 = txl.alloc_local((pair_values,), "float32")
            h_f32 = txl.alloc_local((pair_values,), "float32")
            h_sq = txl.alloc_local((pair_values,), "float32")
            undefined_f32 = txl.alloc_local((1,), "float32")

            if not use_async:
                with fragment_range(total_values) as value:
                    txl.assign(x_bits[value], txl.uint16(0))
                    txl.assign(r_bits[value], txl.uint16(0))

            with fragment_range(vec_blocks) as vb:
                local_col = txl.local_scalar(
                    "int32", init=(thread_in_row + vb * tpr) * vec, name="local_col"
                )
                absolute_col = txl.local_scalar(
                    "int32", init=block_y * cols + local_col, name="absolute_col"
                )
                col_valid = txl.local_scalar(
                    "bool", init=absolute_col < H, name="col_valid"
                )
                if compact:
                    x_offset = txl.local_scalar(
                        "int32", init=row_i32 * H + absolute_col, name="x_offset"
                    )
                else:
                    x_offset = txl.local_scalar(
                        "int64",
                        init=row_i64 * x_row_stride + txl.cast(absolute_col, "int64"),
                        name="x_offset",
                    )
                if use_async:
                    with txl.if_(row_valid), txl.then_():
                        source_bytes = txl.local_scalar(
                            "uint32",
                            init=txl.cast(
                                txl.if_then_else(col_valid, copy_bytes, 0), "uint32"
                            ),
                            name="source_bytes",
                        )
                        txl.ptx.cp.async_.ca.shared.global_(
                            shared_raw.ptr_to(
                                [(row_in_cta * cols + local_col) * _ELEM_BYTES]
                            ),
                            input_buffer.ptr_to([x_offset]),
                            copy_bytes,
                            source_bytes,
                        )
                else:
                    with txl.if_(txl.And(row_valid, col_valid)), txl.then_():
                        _load_global_bits(
                            input_buffer, x_offset, x_bits, vb * vec, VEC=vec
                        )

            with fragment_range(vec_blocks) as vb:
                local_col = txl.local_scalar(
                    "int32", init=(thread_in_row + vb * tpr) * vec, name="local_col"
                )
                absolute_col = txl.local_scalar(
                    "int32", init=block_y * cols + local_col, name="absolute_col"
                )
                col_valid = txl.local_scalar(
                    "bool", init=absolute_col < H, name="col_valid"
                )
                if compact:
                    residual_offset = txl.local_scalar(
                        "int32", init=row_i32 * H + absolute_col, name="residual_offset"
                    )
                else:
                    residual_offset = txl.local_scalar(
                        "int64",
                        init=row_i64 * residual_row_stride
                        + txl.cast(absolute_col, "int64"),
                        name="residual_offset",
                    )
                if use_async:
                    with txl.if_(row_valid), txl.then_():
                        source_bytes = txl.local_scalar(
                            "uint32",
                            init=txl.cast(
                                txl.if_then_else(col_valid, copy_bytes, 0), "uint32"
                            ),
                            name="source_bytes",
                        )
                        txl.ptx.cp.async_.ca.shared.global_(
                            shared_raw.ptr_to(
                                [
                                    tile_bytes
                                    + (row_in_cta * cols + local_col) * _ELEM_BYTES
                                ]
                            ),
                            residual.ptr_to([residual_offset]),
                            copy_bytes,
                            source_bytes,
                        )
                else:
                    with txl.if_(txl.And(row_valid, col_valid)), txl.then_():
                        _load_global_bits(
                            residual, residual_offset, r_bits, vb * vec, VEC=vec
                        )

            if use_async:
                txl.ptx.cp.async_.commit_group()

            with fragment_range(vec_blocks) as vb:
                local_col = txl.local_scalar(
                    "int32", init=(thread_in_row + vb * tpr) * vec, name="local_col"
                )
                absolute_col = txl.local_scalar(
                    "int32", init=block_y * cols + local_col, name="absolute_col"
                )
                with txl.if_(absolute_col < H), txl.then_():
                    _load_global_bits(weight, absolute_col, w_bits, vb * vec, VEC=vec)

            if use_async:
                txl.ptx.cp.async_.wait_group(0)
                with fragment_range(vec_blocks) as vb:
                    local_col = txl.local_scalar(
                        "int32", init=(thread_in_row + vb * tpr) * vec, name="local_col"
                    )
                    _load_shared_bits(
                        shared_raw,
                        (row_in_cta * cols + local_col) * _ELEM_BYTES,
                        x_bits,
                        vb * vec,
                        VEC=vec,
                    )
                with fragment_range(vec_blocks) as vb:
                    local_col = txl.local_scalar(
                        "int32", init=(thread_in_row + vb * tpr) * vec, name="local_col"
                    )
                    _load_shared_bits(
                        shared_raw,
                        tile_bytes + (row_in_cta * cols + local_col) * _ELEM_BYTES,
                        r_bits,
                        vb * vec,
                        VEC=vec,
                    )

            with fragment_range(total_values) as value:
                txl.assign(x_f32[value], _cvt_to_f32(x_bits[value], dtype))
            with fragment_range(total_values) as value:
                txl.assign(r_f32[value], _cvt_to_f32(r_bits[value], dtype))

            with fragment_range(packed_pairs) as pair:
                x_high = txl.local_scalar(
                    "float32", init=x_f32[pair * 2 + 1], name="x_high"
                )
                r_high = txl.local_scalar(
                    "float32", init=r_f32[pair * 2 + 1], name="r_high"
                )
                with txl.if_(pair * 2 + 1 >= total_values), txl.then_():
                    txl.assign(x_high, undefined_f32[0])
                    txl.assign(r_high, undefined_f32[0])
                packed = txl.alloc_local((1,), "uint64")
                txl.ptx.add.f32x2(
                    packed[0],
                    txl.cuda.make_float2(x_f32[pair * 2], x_high),
                    txl.cuda.make_float2(r_f32[pair * 2], r_high),
                )
                txl.ptx.mov.b64(h_f32[pair * 2], h_f32[pair * 2 + 1], packed[0])

            residual_bits = txl.alloc_local((pair_values,), "uint16")
            residual_words = txl.alloc_local((packed_pairs,), "uint32")
            if packed_narrow:
                with fragment_range(packed_pairs) as pair:
                    txl.assign(
                        residual_words[pair],
                        _cvt_pair_from_f32(h_f32[pair * 2 + 1], h_f32[pair * 2], dtype),
                    )
            else:
                with fragment_range(total_values) as value:
                    txl.assign(residual_bits[value], _cvt_from_f32(h_f32[value], dtype))

            with fragment_range(vec_blocks) as vb:
                local_col = txl.local_scalar(
                    "int32", init=(thread_in_row + vb * tpr) * vec, name="local_col"
                )
                absolute_col = txl.local_scalar(
                    "int32", init=block_y * cols + local_col, name="absolute_col"
                )
                col_valid = txl.local_scalar(
                    "bool", init=absolute_col < H, name="col_valid"
                )
                if compact:
                    residual_offset = txl.local_scalar(
                        "int32", init=row_i32 * H + absolute_col, name="residual_offset"
                    )
                else:
                    residual_offset = txl.local_scalar(
                        "int64",
                        init=row_i64 * residual_row_stride
                        + txl.cast(absolute_col, "int64"),
                        name="residual_offset",
                    )
                _store_global_fragment(
                    residual,
                    residual_offset,
                    residual_bits,
                    residual_words,
                    txl.And(row_valid, col_valid),
                    vb * vec,
                    vb * vec // 2,
                    VEC=vec,
                    PACKED_NARROW=packed_narrow,
                )

            with fragment_range(packed_pairs) as pair:
                packed = txl.alloc_local((1,), "uint64")
                txl.ptx.mul.f32x2(
                    packed[0],
                    txl.cuda.make_float2(h_f32[pair * 2], h_f32[pair * 2 + 1]),
                    txl.cuda.make_float2(h_f32[pair * 2], h_f32[pair * 2 + 1]),
                )
                txl.ptx.mov.b64(h_sq[pair * 2], h_sq[pair * 2 + 1], packed[0])

            local_sum = txl.local_scalar(
                "float32", init=txl.float32(0.0), name="local_sum"
            )
            with fragment_range(total_values) as value:
                txl.assign(local_sum, _add_f32(local_sum, h_sq[value]))
            txl.assign(local_sum, _butterfly_sum_f32(local_sum, row_lane_xors))
            warp_sum = txl.local_scalar("float32", init=local_sum, name="warp_sum")
            if warps_per_row > 1 and cluster_n == 1:
                with txl.if_(lane == 0), txl.then_():
                    reduce_index = txl.local_scalar(
                        "int32", init=row_warp + warp_in_row * rows, name="reduce_index"
                    )
                    txl.ptx.st.shared.b32(
                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),
                        txl.reinterpret(warp_sum, ty="uint32"),
                    )
                txl.ptx.bar.sync(txl.uint32(0))
                final_sum = txl.local_scalar(
                    "float32", init=txl.float32(0.0), name="final_sum"
                )
                with txl.if_(lane < warps_per_row), txl.then_():
                    reduce_word = txl.alloc_local((1,), "uint32")
                    reduce_index = txl.local_scalar(
                        "int32", init=row_warp + lane * rows, name="reduce_index"
                    )
                    txl.ptx.ld.shared.b32(
                        reduce_word[0],
                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),
                    )
                    txl.assign(final_sum, txl.reinterpret(reduce_word[0], ty="float32"))
                txl.assign(final_sum, _butterfly_sum_f32(final_sum, full_lane_xors))
                sum_sq = txl.local_scalar("float32", init=final_sum, name="sum_sq")
            elif cluster_n > 1:
                with txl.if_(warp == 0), txl.then_():  # noqa: SIM117 -- preserve source nesting
                    with txl.if_(txl.cuda.elect_sync()), txl.then_():
                        mk.give(
                            sums,
                            block_x,
                            at=(0, 0),
                            owns=(),
                            completion="target",
                            tx=expected_bytes,
                        )
                with txl.if_(lane < cluster_n), txl.then_():
                    reduce_index = txl.local_scalar(
                        "int32",
                        init=row_warp
                        + warp_in_row * rows
                        + cta_rank * rows * warps_per_row,
                        name="reduce_index",
                    )
                    partial_owns = (
                        W(
                            shared_raw[
                                reduce_base + reduce_index * 4 : reduce_base
                                + (reduce_index + 1) * 4
                            ],
                            ctas=(lane, lane + 1),
                        ),
                    )
                    mk.take(launcher, block_x, owns=partial_owns)
                    peer_reduce = txl.local_scalar(
                        "uint32",
                        init=_mapa_u32(
                            shared_raw.ptr_to([reduce_base + reduce_index * 4]), lane
                        ),
                        name="peer_reduce",
                    )
                    peer_mbar = txl.local_scalar(
                        "uint32",
                        init=_mapa_u32(sums_bar.ptr_to([0]), lane),
                        name="peer_mbar",
                    )
                    txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.f32(
                        peer_reduce, warp_sum, peer_mbar
                    )
                    mk.give(
                        sums,
                        block_x,
                        at=(0, 0),
                        owns=partial_owns,
                        completion="target",
                    )
            else:
                sum_sq = txl.local_scalar("float32", init=warp_sum, name="sum_sq")

            if cluster_n == 1:
                rstd = finish_reduction(sum_sq)
            mk.give(launcher, thread_item, owns=input_read_owns)
            mk.give(launcher, thread_item, owns=residual_owns)
            mk.give(launcher, thread_item, owns=weight_owns)
            if staged_x_owns:
                mk.give(launcher, thread_item, owns=staged_x_owns)
                mk.give(launcher, thread_item, owns=staged_residual_owns)
            if reduction_scratch_owns:
                mk.give(launcher, row_i32, owns=reduction_scratch_owns)

        if cluster_n > 1:
            reduction_owns = tuple(
                R(
                    shared_raw[
                        txl.min(
                            reduce_base
                            + (
                                row_warp
                                + (partial % warps_per_row) * rows
                                + (partial // warps_per_row) * rows * warps_per_row
                            )
                            * 4,
                            mbar_offset,
                        ) : txl.min(
                            reduce_base
                            + (
                                row_warp
                                + (partial % warps_per_row) * rows
                                + (partial // warps_per_row) * rows * warps_per_row
                            )
                            * 4
                            + 4,
                            mbar_offset,
                        )
                    ]
                )
                for partial in (
                    lane + iteration * 32
                    for iteration in range(_ceil_div(total_partials_per_row, 32))
                )
            )
            with mk.task("reduce", block_x * (threads // 32) + warp):
                mk.take(sums, block_x, at=(0, 0), owns=reduction_owns)
                final_sum = txl.local_scalar(
                    "float32", init=txl.float32(0.0), name="final_sum"
                )
                for iteration in range(_ceil_div(total_partials_per_row, 32)):
                    partial = txl.local_scalar(
                        "int32", init=lane + iteration * 32, name="partial"
                    )
                    with txl.if_(partial < total_partials_per_row), txl.then_():
                        partial_warp = txl.local_scalar(
                            "int32", init=partial % warps_per_row, name="partial_warp"
                        )
                        partial_cta = txl.local_scalar(
                            "int32", init=partial // warps_per_row, name="partial_cta"
                        )
                        reduce_index = txl.local_scalar(
                            "int32",
                            init=row_warp
                            + partial_warp * rows
                            + partial_cta * rows * warps_per_row,
                            name="reduce_index",
                        )
                        reduce_word = txl.alloc_local((1,), "uint32")
                        txl.ptx.ld.shared.b32(
                            reduce_word[0],
                            shared_raw.ptr_to([reduce_base + reduce_index * 4]),
                        )
                        txl.assign(
                            final_sum,
                            _add_f32(
                                final_sum,
                                txl.reinterpret(reduce_word[0], ty="float32"),
                            ),
                        )
                txl.assign(final_sum, _butterfly_sum_f32(final_sum, full_lane_xors))
                sum_sq = txl.local_scalar("float32", init=final_sum, name="sum_sq")
                rstd = finish_reduction(sum_sq)
                mk.give(launcher, thread_item, owns=reduction_owns)

        with mk.task("normalize", row_i32):
            mk.take(launcher, thread_item, owns=output_owns)
            with fragment_range(total_values) as value:
                txl.assign(w_f32[value], _cvt_to_f32(w_bits[value], dtype))

            normalized = txl.alloc_local((pair_values,), "float32")
            biased_weight = txl.alloc_local((pair_values,), "float32")
            with fragment_range(packed_pairs) as pair:
                high_scale = txl.local_scalar("float32", init=rstd, name="high_scale")
                with txl.if_(pair * 2 + 1 >= total_values), txl.then_():
                    txl.assign(high_scale, undefined_f32[0])
                packed = txl.alloc_local((1,), "uint64")
                txl.ptx.mul.f32x2(
                    packed[0],
                    txl.cuda.make_float2(h_f32[pair * 2], h_f32[pair * 2 + 1]),
                    txl.cuda.make_float2(rstd, high_scale),
                )
                txl.ptx.mov.b64(
                    normalized[pair * 2], normalized[pair * 2 + 1], packed[0]
                )

            with fragment_range(packed_pairs) as pair:
                high_bias = txl.local_scalar(
                    "float32", init=txl.float32(weight_bias), name="high_bias"
                )
                with txl.if_(pair * 2 + 1 >= total_values), txl.then_():
                    txl.assign(high_bias, undefined_f32[0])
                packed = txl.alloc_local((1,), "uint64")
                txl.ptx.add.f32x2(
                    packed[0],
                    txl.cuda.make_float2(w_f32[pair * 2], w_f32[pair * 2 + 1]),
                    txl.cuda.make_float2(txl.float32(weight_bias), high_bias),
                )
                txl.ptx.mov.b64(
                    biased_weight[pair * 2], biased_weight[pair * 2 + 1], packed[0]
                )

            with fragment_range(packed_pairs) as pair:
                packed = txl.alloc_local((1,), "uint64")
                txl.ptx.mul.f32x2(
                    packed[0],
                    txl.cuda.make_float2(
                        normalized[pair * 2], normalized[pair * 2 + 1]
                    ),
                    txl.cuda.make_float2(
                        biased_weight[pair * 2], biased_weight[pair * 2 + 1]
                    ),
                )
                txl.ptx.mov.b64(
                    normalized[pair * 2], normalized[pair * 2 + 1], packed[0]
                )

            output_bits = txl.alloc_local((pair_values,), "uint16")
            output_words = txl.alloc_local((packed_pairs,), "uint32")
            if packed_narrow:
                with fragment_range(packed_pairs) as pair:
                    txl.assign(
                        output_words[pair],
                        _cvt_pair_from_f32(
                            normalized[pair * 2 + 1], normalized[pair * 2], dtype
                        ),
                    )
            else:
                with fragment_range(total_values) as value:
                    txl.assign(
                        output_bits[value], _cvt_from_f32(normalized[value], dtype)
                    )

            with fragment_range(vec_blocks) as vb:
                local_col = txl.local_scalar(
                    "int32", init=(thread_in_row + vb * tpr) * vec, name="local_col"
                )
                absolute_col = txl.local_scalar(
                    "int32", init=block_y * cols + local_col, name="absolute_col"
                )
                col_valid = txl.local_scalar(
                    "bool", init=absolute_col < H, name="col_valid"
                )
                if compact:
                    x_offset = txl.local_scalar(
                        "int32", init=row_i32 * H + absolute_col, name="x_offset"
                    )
                else:
                    x_offset = txl.local_scalar(
                        "int64",
                        init=row_i64 * x_row_stride + txl.cast(absolute_col, "int64"),
                        name="x_offset",
                    )
                _store_global_fragment(
                    input_buffer,
                    x_offset,
                    output_bits,
                    output_words,
                    txl.And(row_valid, col_valid),
                    vb * vec,
                    vb * vec // 2,
                    VEC=vec,
                    PACKED_NARROW=packed_narrow,
                )
            mk.give(launcher, thread_item, owns=output_owns)

        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    if compact:

        @txl.kernel()
        def flashinfer_fused_add_rmsnorm_compact(
            input_buffer: txl.Tensor((txl.int64(),), dtype),
            residual: txl.Tensor((txl.int64(),), dtype),
            weight: txl.Tensor((H,), dtype),
            runtime_M: "int64",  # noqa: F821 -- TIRx scalar annotation
            runtime_eps: "float32",  # noqa: F821 -- TIRx scalar annotation
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(
                    grid=(
                        txl.cast(txl.ceildiv(runtime_M, txl.int64(rows)), "int32"),
                        cluster_n,
                    )
                    if cluster_n > 1
                    else (txl.cast(txl.ceildiv(runtime_M, txl.int64(rows)), "int32"),),
                    block=threads // 32 * 32,
                    cluster=(1, cluster_n) if cluster_n > 1 else None,
                    preferred_cluster=(1, cluster_n) if cluster_n > 1 else None,
                    programmatic_stream_serialization=enable_pdl,
                ),
                kernel_attrs=txl.cuda.KernelAttributes(
                    max_registers_per_thread=max_registers
                ),
                backend_config=backend_config,
            )

            kernel_body(
                input_buffer,
                residual,
                weight,
                runtime_M,
                runtime_eps,
                txl.int64(H),
                txl.int64(H),
            )

        kernel = flashinfer_fused_add_rmsnorm_compact.func
    else:

        @txl.kernel()
        def flashinfer_fused_add_rmsnorm_strided(
            input_buffer: txl.Tensor((txl.int64(),), dtype),
            residual: txl.Tensor((txl.int64(),), dtype),
            weight: txl.Tensor((H,), dtype),
            runtime_M: "int64",  # noqa: F821 -- TIRx scalar annotation
            runtime_eps: "float32",  # noqa: F821 -- TIRx scalar annotation
            x_row_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
            residual_row_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(
                    grid=(
                        txl.cast(txl.ceildiv(runtime_M, txl.int64(rows)), "int32"),
                        cluster_n,
                    )
                    if cluster_n > 1
                    else (txl.cast(txl.ceildiv(runtime_M, txl.int64(rows)), "int32"),),
                    block=threads // 32 * 32,
                    cluster=(1, cluster_n) if cluster_n > 1 else None,
                    preferred_cluster=(1, cluster_n) if cluster_n > 1 else None,
                    programmatic_stream_serialization=enable_pdl,
                ),
                kernel_attrs=txl.cuda.KernelAttributes(
                    max_registers_per_thread=max_registers
                ),
                backend_config=backend_config,
            )

            kernel_body(
                input_buffer,
                residual,
                weight,
                runtime_M,
                runtime_eps,
                x_row_stride,
                residual_row_stride,
            )

        kernel = flashinfer_fused_add_rmsnorm_strided.func

    return kernel
