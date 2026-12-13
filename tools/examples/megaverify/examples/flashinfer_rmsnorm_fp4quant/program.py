# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer RMSNorm/FP4 quantization decomposed into Tasks; see records/flashinfer_rmsnorm_fp4quant/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.norm.rmsnorm_fp4quant import (
    _add_f32,
    _add_s32,
    _butterfly_sum_f32,
    _ceil_div,
    _cvt_to_f32,
    _div_rn_f32,
    _fma_rn_f32,
    _mapa_u32,
    _process_scale_block,
    _rcp_approx_ftz,
    _rsqrt_approx_ftz,
    _scale_offset,
    _source_config,
    _validate,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
    input_dtype: str,
    M: int,
    H: int,
    block_size: int,
    scale_format: str,
    swizzled: bool,
    enable_pdl: bool,
    *,
    backend_config=None,
    **kwargs: Any,
):
    """Return the compact source-faithful RMSNorm/FP4 specialization."""
    _validate(input_dtype, H, block_size, scale_format, M)
    del kwargs
    source = _source_config(H)
    cluster_n = int(source["cluster_n"])
    tpr = int(source["tpr"])
    threads = int(source["threads"])
    rows = int(source["rows"])
    warps_per_row = int(source["warps_per_row"])
    vec_blocks = int(source["vec_blocks"])
    cols = int(source["cols"])
    tile_bytes = int(source["tile_bytes"])
    smem_bytes = int(source["smem_bytes"])
    total_values = 8 * vec_blocks
    packed_pairs = total_values // 2
    reduce_base = tile_bytes
    reduce_count = rows * warps_per_row * cluster_n
    mbar_offset = reduce_base + reduce_count * 4
    expected_bytes = reduce_count * 4
    total_partials_per_row = warps_per_row * cluster_n
    full_columns = H == cluster_n * cols
    num_scale_blocks = H // block_size
    scale_blocks_per_cta = cols // block_size
    scale_blocks_per_thread = _ceil_div(scale_blocks_per_cta, tpr)
    use_e4m3_scale = block_size == 16 or scale_format == "e4m3"
    row_lane_xors = tuple(
        lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)
    )
    full_lane_xors = (1, 2, 4, 8, 16)

    def kernel_body(x, weight, y, scales, global_scale, runtime_M, runtime_eps):
        # TIRX_TRANSCRIBE_START flashinfer_rmsnorm_fp4quant
        if cluster_n > 1:
            block_x_raw, block_y_raw = (
                txl.cuda.block_idx("x"),
                txl.cuda.block_idx("y"),
            )
            _, cta_rank_raw = (
                txl.cuda.cluster_cta_id("x"),
                txl.cuda.cluster_cta_id("y"),
            )
            block_y: txl.int32 = txl.cast(block_y_raw, "int32")
            cta_rank: txl.int32 = txl.cast(cta_rank_raw, "int32")
        else:
            block_x_raw = txl.cuda.block_idx("x")
            block_y = txl.int32(0)
            cta_rank = txl.int32(0)
        tid = txl.thread_id()

        if enable_pdl:
            txl.ptx.griddepcontrol.wait()

        fp4_max_rcp: txl.float32 = _rcp_approx_ftz(txl.float32(6.0))
        block_x: txl.int32 = txl.cast(block_x_raw, "int32")
        row_in_cta: txl.int32 = tid // tpr
        thread_in_row: txl.int32 = tid % tpr
        actual_row: txl.int32 = block_x * rows + row_in_cta
        row_valid: txl.bool = actual_row < runtime_M
        warp: txl.int32 = tid // 32
        lane: txl.int32 = tid % 32
        row_warp: txl.int32 = warp // warps_per_row
        warp_in_row: txl.int32 = warp % warps_per_row

        smem = txl.smem_pool()
        shared_raw = smem.alloc(
            (mbar_offset if cluster_n > 1 else smem_bytes,),
            "uint8",
            align=1024,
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

        thread_item = (actual_row * cluster_n + block_y) * threads + tid

        def finish_reduction(sum_sq):
            if H & (H - 1) == 0:
                shifted: txl.float32 = _fma_rn_f32(
                    sum_sq, txl.float32(1.0 / H), runtime_eps
                )
            else:
                mean_sq: txl.float32 = _div_rn_f32(sum_sq, txl.float32(H))
                shifted = _add_f32(mean_sq, runtime_eps)
            rstd: txl.float32 = _rsqrt_approx_ftz(shifted)

            global_scale_value: txl.float32 = txl.float32(0.0)
            global_scale_owns = (R(global_scale[0:1]),)
            if use_e4m3_scale:
                mk.take(launcher, block_x, owns=global_scale_owns)
                scale_bits = txl.alloc_local((1,), "uint32")
                txl.ptx.ld.global_.b32(scale_bits[0], global_scale.ptr_to([0]))
                global_scale_value = txl.reinterpret(scale_bits[0], ty="float32")

            if cluster_n > 1:
                txl.ptx.barrier.cluster.arrive.relaxed()
                txl.ptx.barrier.cluster.wait()
            else:
                txl.ptx.bar.sync(txl.uint32(0))

            if use_e4m3_scale:
                mk.give(launcher, block_x, owns=global_scale_owns)
            return rstd, global_scale_value

        col_start = block_y * cols

        def fragment_set(piece):
            return mk.permission.each(vec_blocks, piece)

        def valid_row_piece(permission, buffer, start, end):
            row_start = txl.cast(actual_row, "int64") * txl.int64(H)
            begin = txl.if_then_else(row_valid, row_start + start, txl.int64(0))
            limit = txl.if_then_else(row_valid, row_start + end, txl.int64(0))
            return permission(buffer[begin:limit])

        input_owns = fragment_set(
            lambda vb: valid_row_piece(
                R,
                x,
                txl.min(col_start + (thread_in_row + vb * tpr) * 8, H),
                txl.min(col_start + (thread_in_row + vb * tpr) * 8 + 8, H),
            )
        )
        staged_owns = fragment_set(
            lambda vb: W(
                shared_raw[
                    (row_in_cta * cols + (thread_in_row + vb * tpr) * 8) * 2 : (
                        row_in_cta * cols + (thread_in_row + vb * tpr) * 8 + 8
                    )
                    * 2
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

        with mk.task("statistics", actual_row):
            mk.take(launcher, thread_item, owns=input_owns)
            mk.take(launcher, thread_item, owns=staged_owns)
            if reduction_scratch_owns:
                mk.take(launcher, actual_row, owns=reduction_scratch_owns)
            for vb in range(vec_blocks):
                local_col: txl.int32 = (thread_in_row + vb * tpr) * 8
                absolute_col: txl.int32 = block_y * cols + local_col
                col_valid: txl.bool = absolute_col < H
                with txl.if_(row_valid), txl.then_():
                    source_bytes: txl.uint32 = txl.uint32(16)
                    if not full_columns:
                        source_bytes = txl.cast(
                            txl.if_then_else(col_valid, 16, 0), "uint32"
                        )
                    x_offset: txl.int64 = txl.cast(actual_row, "int64") * txl.int64(
                        H
                    ) + txl.cast(absolute_col, "int64")
                    txl.ptx["cp.async.ca.shared.global"](
                        shared_raw.ptr_to([(row_in_cta * cols + local_col) * 2]),
                        x.ptr_to([x_offset]),
                        16,
                        source_bytes,
                    )
            txl.ptx.cp.async_.commit_group()
            txl.ptx.cp.async_.wait_group(0)

            x_words = txl.alloc_local((packed_pairs,), "uint32")
            for vb in range(vec_blocks):
                local_col: txl.int32 = (thread_in_row + vb * tpr) * 8
                txl.ptx.ld.shared.v4.b32(
                    x_words[vb * 4],
                    x_words[vb * 4 + 1],
                    x_words[vb * 4 + 2],
                    x_words[vb * 4 + 3],
                    shared_raw.ptr_to([(row_in_cta * cols + local_col) * 2]),
                )

            x_f32_pairs = txl.alloc_local((packed_pairs,), "uint64")
            for pair in range(packed_pairs):
                low_bits = txl.alloc_local((1,), "uint16")
                high_bits = txl.alloc_local((1,), "uint16")
                txl.ptx.mov.b32(low_bits[0], high_bits[0], x_words[pair])
                low_x: txl.float32 = _cvt_to_f32(low_bits[0], input_dtype)
                high_x: txl.float32 = _cvt_to_f32(high_bits[0], input_dtype)
                txl.ptx.mov.b64(x_f32_pairs[pair], low_x, high_x)

            x_sq = txl.alloc_local((total_values,), "float32")
            for pair in range(packed_pairs):
                product = txl.alloc_local((1,), "uint64")
                txl.ptx.mul.f32x2(product[0], x_f32_pairs[pair], x_f32_pairs[pair])
                txl.ptx.mov.b64(x_sq[pair * 2], x_sq[pair * 2 + 1], product[0])

            local_sum = txl.local_scalar("float32", init=txl.float32(0.0))
            for value in range(total_values):
                txl.assign(local_sum, _add_f32(local_sum, x_sq[value]))

            txl.assign(local_sum, _butterfly_sum_f32(local_sum, row_lane_xors))
            warp_sum: txl.float32 = local_sum
            if warps_per_row > 1 and cluster_n == 1:
                with txl.if_(lane == 0), txl.then_():
                    reduce_index: txl.int32 = row_warp + warp_in_row * rows
                    txl.ptx.st.shared.b32(
                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),
                        txl.reinterpret(warp_sum, ty="uint32"),
                    )
                txl.ptx.bar.sync(txl.uint32(0))
                final_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.if_(lane < warps_per_row), txl.then_():
                    reduce_word = txl.alloc_local((1,), "uint32")
                    reduce_index: txl.int32 = row_warp + lane * rows
                    txl.ptx.ld.shared.b32(
                        reduce_word[0],
                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),
                    )
                    txl.assign(final_sum, txl.reinterpret(reduce_word[0], ty="float32"))
                txl.assign(final_sum, _butterfly_sum_f32(final_sum, full_lane_xors))
                sum_sq: txl.float32 = final_sum
            elif cluster_n > 1:
                with (
                    txl.if_(warp == 0),
                    txl.then_(),
                    txl.if_(txl.cuda.elect_sync()),
                    txl.then_(),
                ):
                    mk.give(
                        sums,
                        block_x,
                        at=(0, 0),
                        owns=(),
                        completion="target",
                        tx=expected_bytes,
                    )
                with txl.if_(lane < cluster_n), txl.then_():
                    reduce_index: txl.int32 = (
                        row_warp + warp_in_row * rows + cta_rank * rows * warps_per_row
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
                    peer_reduce: txl.uint32 = _mapa_u32(
                        shared_raw.ptr_to([reduce_base + reduce_index * 4]),
                        lane,
                    )
                    peer_mbar: txl.uint32 = _mapa_u32(sums_bar.ptr_to([0]), lane)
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
                sum_sq = warp_sum

            if cluster_n == 1:
                rstd, global_scale_value = finish_reduction(sum_sq)
            mk.give(launcher, thread_item, owns=input_owns)
            mk.give(launcher, thread_item, owns=staged_owns)
            if reduction_scratch_owns:
                mk.give(launcher, actual_row, owns=reduction_scratch_owns)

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
            with mk.task("reduce", thread_item):
                mk.take(sums, block_x, at=(0, 0), owns=reduction_owns)
                final_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                for iteration in range(_ceil_div(total_partials_per_row, 32)):
                    partial: txl.int32 = lane + iteration * 32
                    with txl.if_(partial < total_partials_per_row), txl.then_():
                        partial_warp: txl.int32 = partial % warps_per_row
                        partial_cta: txl.int32 = partial // warps_per_row
                        reduce_index: txl.int32 = (
                            row_warp
                            + partial_warp * rows
                            + partial_cta * rows * warps_per_row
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
                txl.assign(
                    final_sum,
                    _butterfly_sum_f32(final_sum, full_lane_xors),
                )
                sum_sq = final_sum
                rstd, global_scale_value = finish_reduction(sum_sq)
                mk.give(launcher, thread_item, owns=reduction_owns)

        def quantize_scale_block(sf_index):
            block_start = txl.min(sf_index * block_size, H)
            block_end = txl.min(sf_index * block_size + block_size, H)
            row_start = txl.cast(actual_row, "int64") * txl.int64(H)
            y_row_start = txl.cast(actual_row, "int64") * txl.int64(H // 2)
            sf_valid = sf_index < num_scale_blocks
            raw_scale_offset = _scale_offset(
                actual_row, sf_index, H, block_size, swizzled
            )
            scale_begin = txl.if_then_else(
                sf_valid, txl.cast(raw_scale_offset, "int64"), txl.int64(0)
            )
            scale_limit = txl.if_then_else(
                sf_valid,
                txl.cast(raw_scale_offset, "int64") + txl.int64(1),
                txl.int64(0),
            )
            item_owns = (
                R(x[row_start + block_start : row_start + block_end]),
                R(weight[block_start:block_end]),
                W(y[y_row_start + block_start // 2 : y_row_start + block_end // 2]),
                W(scales[scale_begin:scale_limit]),
            )
            scale_item_span = tpr * scale_blocks_per_thread
            item = (
                (actual_row * cluster_n + block_y) * scale_item_span
                + sf_index
                - block_y * scale_blocks_per_cta
            )
            with mk.task("quantize", item):
                mk.take(launcher, item, owns=item_owns)
                _process_scale_block(
                    x,
                    weight,
                    y,
                    scales,
                    actual_row,
                    sf_index,
                    rstd,
                    global_scale_value,
                    fp4_max_rcp,
                    H=H,
                    block_size=block_size,
                    scale_format=scale_format,
                    swizzled=swizzled,
                    input_dtype=input_dtype,
                )
                mk.give(launcher, item, owns=item_owns)

        with txl.if_(row_valid), txl.then_():
            if scale_blocks_per_thread <= 7:
                for scale_iteration in range(scale_blocks_per_thread):
                    sf_index: txl.int32 = (
                        block_y * scale_blocks_per_cta
                        + thread_in_row
                        + scale_iteration * tpr
                    )
                    quantize_scale_block(sf_index)
            else:
                scale_iteration = txl.local_scalar("int32", init=txl.int32(0))
                with txl.while_(scale_iteration < scale_blocks_per_thread):
                    sf_index0: txl.int32 = (
                        block_y * scale_blocks_per_cta
                        + thread_in_row
                        + scale_iteration * tpr
                    )
                    quantize_scale_block(sf_index0)
                    sf_index1: txl.int32 = (
                        block_y * scale_blocks_per_cta
                        + thread_in_row
                        + (scale_iteration + 1) * tpr
                    )
                    quantize_scale_block(sf_index1)
                    txl.assign(
                        scale_iteration,
                        _add_s32(scale_iteration, txl.int32(2)),
                    )

        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    @txl.kernel()
    def flashinfer_rmsnorm_fp4quant(
        x: txl.Tensor((txl.int64(),), input_dtype),
        weight: txl.Tensor((H,), input_dtype),
        y: txl.Tensor((txl.int64(),), "uint8"),
        scales: txl.Tensor((txl.int64(),), "uint8"),
        global_scale: txl.Tensor((1,), "float32"),
        runtime_M: "int32",  # noqa: F821
        runtime_eps: "float32",  # noqa: F821
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(
                    txl.cast(txl.ceildiv(runtime_M, txl.int32(rows)), "int32"),
                    cluster_n,
                )
                if cluster_n > 1
                else (txl.cast(txl.ceildiv(runtime_M, txl.int32(rows)), "int32"),),
                block=threads // 32 * 32,
                cluster=(1, cluster_n) if cluster_n > 1 else None,
                preferred_cluster=(1, cluster_n) if cluster_n > 1 else None,
                programmatic_stream_serialization=enable_pdl,
            ),
            kernel_attrs=txl.cuda.KernelAttributes(required_block_size=True),
            backend_config=backend_config,
        )

        kernel_body(x, weight, y, scales, global_scale, runtime_M, runtime_eps)

    return flashinfer_rmsnorm_fp4quant.func
