# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer RMSNorm (original.py) decomposed into Tasks; see records/flashinfer_rmsnorm/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.norm.rmsnorm import (
    _CP_ASYNC,
    _CVT_FROM_F32,
    _CVT_PAIR_FROM_F32,
    _CVT_TO_F32,
    _DEFAULT_EPS,
    _ELEM_BYTES,
    _butterfly_sum_f32,
    _ceil_div,
    _load_global_bits,
    _load_shared_bits,
    _preparing_for_thor,
    _source_config,
    _store_global_fragment,
    _uses_compact_specialization,
    _validate,
    resolve_backend_config,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
    variant: str,
    dtype: str,
    M: int,
    H: int,
    input_layout: str,
    output_layout: str,
    enable_pdl: bool,
    eps: float = _DEFAULT_EPS,
    *,
    backend_config=None,
    **kwargs: Any,
):
    """Return the compact or explicit-i64-strided runtime-M specialization."""
    _validate(variant, dtype, M, H, input_layout, output_layout, eps)
    compact = _uses_compact_specialization(M, H, input_layout, output_layout)
    source = _source_config(H, backend_config=backend_config)
    # A wider CTA plus register-resident input wins for this cold-cache Thor row.
    if (
        _preparing_for_thor(backend_config=backend_config)
        and variant == "rmsnorm"
        and dtype == "bfloat16"
        and H == 8192
    ):
        source = {
            **source,
            "tpr": 256,
            "threads": 256,
            "rows": 1,
            "warps_per_row": 8,
            "vec_blocks": 4,
            "smem_bytes": 32,
        }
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
    use_async = bool(source["use_async"])
    smem_bytes = int(source["smem_bytes"])
    total_values = vec * vec_blocks
    packed_pairs = _ceil_div(total_values, 2)
    pair_values = packed_pairs * 2
    packed_narrow = not (vec == 1 or (vec == 2 and vec_blocks == 3))
    weight_bias = 0.0 if variant == "rmsnorm" else 1.0
    is_thor = _preparing_for_thor(backend_config=backend_config)
    thor_zero_weight_bias = is_thor and variant == "rmsnorm"
    thor_full_rows = is_thor and compact and M % rows == 0
    thor_full_cols = is_thor and H == cluster_n * cols
    thor_gemma_bf16_fma = (
        is_thor
        and variant == "gemma_rmsnorm"
        and dtype == "bfloat16"
        and H in (4096, 8192)
    )
    thor_rms_bf16_fma = (
        is_thor and variant == "rmsnorm" and dtype == "bfloat16" and H in (4096, 8192)
    )
    # Multiple accumulators expose enough independent FP32 work to cover Thor's
    # FMA latency without changing the source launch decomposition.
    thor_parallel_reduction = is_thor and H in (4096, 8192)
    thor_bf16_reduction = thor_parallel_reduction and dtype == "bfloat16" and use_async
    thor_keep_bf16_x = thor_bf16_reduction
    thor_reduction_partials = (
        8 if H == 4096 or (variant == "rmsnorm" and H == 8192) else 4
    )
    thor_leader_warp_finalize = (
        is_thor
        and variant == "rmsnorm"
        and dtype == "bfloat16"
        and H == 8192
        and cluster_n == 1
        and tpr == 256
    )
    thor_direct_x = thor_leader_warp_finalize
    copy_bytes = copy_bits // 8
    reduce_base = 0 if thor_direct_x else (tile_bytes if use_async else 0)
    reduce_count = rows * warps_per_row * cluster_n
    mbar_offset = reduce_base + reduce_count * 4
    expected_bytes = reduce_count * 4
    total_partials_per_row = warps_per_row * cluster_n
    row_lane_xors = tuple(
        lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)
    )
    full_lane_xors = (1, 2, 4, 8, 16)
    cvt_to_f32 = _CVT_TO_F32[dtype]
    cvt_from_f32 = _CVT_FROM_F32[dtype]
    cvt_pair_from_f32 = _CVT_PAIR_FROM_F32[dtype]

    x_row_stride_hint = kwargs.get("x_row_stride", H)
    y_row_stride_hint = kwargs.get("y_row_stride", H)
    if x_row_stride_hint is not None and int(x_row_stride_hint) % vec != 0:
        raise ValueError(
            f"x_row_stride={x_row_stride_hint} must be divisible by vec={vec}"
        )
    if y_row_stride_hint is not None and int(y_row_stride_hint) % vec != 0:
        raise ValueError(
            f"y_row_stride={y_row_stride_hint} must be divisible by vec={vec}"
        )

    # A 128-thread entry caps its own allocation; the 256-thread entry pins one
    # CTA per SM instead, and the two spellings are mutually exclusive downstream.
    max_registers = None
    if threads == 128:  # noqa: SIM102 -- preserve the pinned source control flow
        # The exact Thor PDL workload schedules better without the source port's
        # 64-register launch bound; its grid still fits in one resident wave.
        if not (
            is_thor and variant == "rmsnorm" and M == 32 and H == 4096 and enable_pdl
        ):
            max_registers = 64 if enable_pdl else (96 if H == 8192 else 93)

    def kernel_body(x, weight, y, runtime_M, runtime_eps, x_row_stride, y_row_stride):
        # TIRX_TRANSCRIBE_START flashinfer_rmsnorm
        grid_rows = (  # noqa: F841 -- retained byte-for-byte from the pinned body
            txl.int32(M // rows)
            if thor_full_rows
            else txl.cast(txl.ceildiv(runtime_M, txl.int64(rows)), "int32")
        )
        if cluster_n > 1:
            block_x_raw, block_y_raw = (
                txl.cuda.block_idx("x"),
                txl.cuda.block_idx("y"),
            )
            _, cta_rank_raw = (
                txl.cuda.cluster_cta_id("x"),
                txl.cuda.cluster_cta_id("y"),
            )
            block_y = txl.cast(block_y_raw, "int32")
            cta_rank = txl.cast(cta_rank_raw, "int32")
        else:
            block_x_raw = txl.cuda.block_idx("x")
            block_y = 0
            cta_rank = 0
        tid = txl.thread_id()

        if enable_pdl:
            txl.ptx.griddepcontrol.wait()

        block_x = txl.cast(block_x_raw, "int32")
        row_in_cta = tid // tpr
        thread_in_row = tid % tpr
        # The row index and, in the compact layout, the whole element offset are
        # 32-bit in the source. This Tensor parameter's axis is int64, and a cast applied to
        # a *sum* is distributed over its terms by the simplifier, so each term
        # would widen on its own (one IMAD.WIDE apiece). Landing the finished
        # int32 value in a local first gives the cast a single Var to sit on.
        row_i32 = txl.local_scalar("int32", init=block_x * rows + row_in_cta)
        row_i64 = txl.cast(row_i32, "int64")
        row_valid = txl.bool(True) if thor_full_rows else row_i64 < runtime_M
        warp = tid // 32
        lane = tid % 32
        row_warp = warp // warps_per_row
        warp_in_row = warp % warps_per_row

        smem = txl.smem_pool()
        shared_raw = smem.alloc([mbar_offset if cluster_n > 1 else smem_bytes], "uint8")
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
            shifted = txl.local_scalar("float32")
            if H & (H - 1) == 0:
                txl.ptx.fma.rn.f32(shifted, sum_sq, txl.float32(1.0 / H), runtime_eps)
            else:
                txl.ptx.div.rn.f32(shifted, sum_sq, txl.float32(H))
                txl.ptx.add.f32(shifted, shifted, runtime_eps)
            rstd = txl.local_scalar("float32")
            txl.ptx.rsqrt.approx.ftz.f32(rstd, shifted)

            # A cluster-1 full Thor tile only reads the staged input after this
            # point; the earlier block-reduction barrier completed shared writes.
            if cluster_n > 1:
                txl.ptx.barrier.cluster.arrive.relaxed()
                txl.ptx.barrier.cluster.wait()
            elif not (is_thor and thor_full_rows and thor_full_cols):
                txl.ptx.bar.sync(txl.uint32(0))

            return rstd

        col_start = block_y * cols
        thread_item = (row_i32 * cluster_n + block_y) * threads + tid
        staged_owns = (
            tuple(
                W(
                    shared_raw[
                        (row_in_cta * cols + (thread_in_row + vb * tpr) * vec)
                        * _ELEM_BYTES : (
                            row_in_cta * cols + (thread_in_row + vb * tpr) * vec + vec
                        )
                        * _ELEM_BYTES
                    ]
                )
                for vb in range(vec_blocks)
            )
            if reduce_base
            else ()
        )
        statistics_owns = (
            tuple(
                R(
                    weight[
                        txl.min(
                            col_start + (thread_in_row + vb * tpr) * vec, H
                        ) : txl.min(
                            col_start + (thread_in_row + vb * tpr) * vec + vec, H
                        )
                    ]
                )
                for vb in range(vec_blocks)
            )
            + staged_owns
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
            """A row fragment, empty for the source's invalid runtime rows."""
            begin = txl.if_then_else(row_valid, row_i64 * stride + start, txl.int64(0))
            limit = txl.if_then_else(row_valid, row_i64 * stride + end, txl.int64(0))
            return permission(buffer[begin:limit])

        input_owns = tuple(
            valid_row_piece(
                R,
                x,
                x_row_stride,
                txl.min(col_start + (thread_in_row + vb * tpr) * vec, H),
                txl.min(col_start + (thread_in_row + vb * tpr) * vec + vec, H),
            )
            for vb in range(vec_blocks)
        )
        output_owns = tuple(
            valid_row_piece(
                W,
                y,
                y_row_stride,
                txl.min(col_start + (thread_in_row + vb * tpr) * vec, H),
                txl.min(col_start + (thread_in_row + vb * tpr) * vec + vec, H),
            )
            for vb in range(vec_blocks)
        )
        with mk.task("statistics", row_i32):
            mk.take(launcher, thread_item, owns=statistics_owns)
            mk.take(launcher, thread_item, owns=input_owns)
            if reduction_scratch_owns:
                mk.take(launcher, row_i32, owns=reduction_scratch_owns)
            x_bits = txl.alloc_local([pair_values], "uint16")
            w_bits = txl.alloc_local([pair_values], "uint16")
            x_f32 = txl.alloc_local([pair_values], "float32")
            w_f32 = txl.alloc_local([pair_values], "float32")
            if thor_parallel_reduction:
                partial_sums = txl.alloc_local([thor_reduction_partials], "float32")
            else:
                x_sq = txl.alloc_local([pair_values], "float32")
            # The odd upper half of the last pair is a don't-care lane the source
            # leaves uninitialized; reading it keeps the packed shape intact.
            undefined_f32 = txl.local_scalar("float32")
            packed = txl.local_scalar("uint64")

            if compact:
                element = txl.local_scalar("int32")

                def compact_index(value):
                    """One compact element offset, widened to the int64 axis exactly once."""
                    txl.assign(element, value)
                    return txl.cast(element, "int64")

            if not use_async:
                for value in range(total_values):
                    txl.assign(x_bits[value], txl.uint16(0))

            for vb in range(vec_blocks):
                local_col = (thread_in_row + vb * tpr) * vec
                absolute_col = block_y * cols + local_col
                col_valid = absolute_col < H
                if compact:
                    x_offset = compact_index(row_i32 * H + absolute_col)
                else:
                    x_offset = row_i64 * x_row_stride + txl.cast(absolute_col, "int64")

                if thor_direct_x:
                    if thor_full_rows and thor_full_cols:
                        _load_global_bits(
                            x_bits, vb * vec, x, x_offset, vec, l1_evict_first=True
                        )
                    else:
                        with txl.if_(txl.And(row_valid, col_valid)), txl.then_():
                            _load_global_bits(
                                x_bits, vb * vec, x, x_offset, vec, l1_evict_first=True
                            )
                elif use_async:
                    if thor_full_rows:
                        source_bytes = (
                            txl.uint32(copy_bytes)
                            if thor_full_cols
                            else txl.cast(
                                txl.if_then_else(col_valid, copy_bytes, 0), "uint32"
                            )
                        )
                        txl.ptx[_CP_ASYNC](
                            shared_raw.ptr_to(
                                [(row_in_cta * cols + local_col) * _ELEM_BYTES]
                            ),
                            x.ptr_to([x_offset]),
                            copy_bytes,
                            source_bytes,
                        )
                    else:
                        with txl.if_(row_valid), txl.then_():
                            # Ignore-src: an out-of-range column copies nothing and the
                            # staged bytes read back as zero.
                            txl.ptx[_CP_ASYNC](
                                shared_raw.ptr_to(
                                    [(row_in_cta * cols + local_col) * _ELEM_BYTES]
                                ),
                                x.ptr_to([x_offset]),
                                copy_bytes,
                                txl.cast(
                                    txl.if_then_else(col_valid, copy_bytes, 0), "uint32"
                                ),
                            )
                else:
                    if thor_full_rows and thor_full_cols:
                        _load_global_bits(x_bits, vb * vec, x, x_offset, vec)
                    else:
                        with txl.if_(txl.And(row_valid, col_valid)), txl.then_():
                            _load_global_bits(x_bits, vb * vec, x, x_offset, vec)

            if use_async and not thor_direct_x:
                txl.ptx.cp.async_.commit_group()

            for vb in range(vec_blocks):
                local_col = (thread_in_row + vb * tpr) * vec
                absolute_col = block_y * cols + local_col
                if thor_full_cols:
                    _load_global_bits(w_bits, vb * vec, weight, absolute_col, vec)
                else:
                    with txl.if_(absolute_col < H), txl.then_():
                        _load_global_bits(w_bits, vb * vec, weight, absolute_col, vec)

            if use_async and not thor_direct_x:
                txl.ptx.cp.async_.wait_group(0)
                for vb in range(vec_blocks):
                    local_col = (thread_in_row + vb * tpr) * vec
                    _load_shared_bits(
                        x_bits,
                        vb * vec,
                        shared_raw,
                        (row_in_cta * cols + local_col) * _ELEM_BYTES,
                        vec,
                    )

            if not thor_bf16_reduction:
                for value in range(total_values):
                    txl.ptx[cvt_to_f32](x_f32[value], x_bits[value])

            if thor_parallel_reduction:
                for partial in range(thor_reduction_partials):
                    txl.assign(partial_sums[partial], txl.float32(0.0))
                for value in range(total_values):
                    partial = value % thor_reduction_partials
                    if thor_bf16_reduction:
                        txl.ptx.fma.rn.f32.bf16(
                            partial_sums[partial],
                            x_bits[value],
                            x_bits[value],
                            partial_sums[partial],
                        )
                    else:
                        txl.ptx.fma.rn.f32(
                            partial_sums[partial],
                            x_f32[value],
                            x_f32[value],
                            partial_sums[partial],
                        )
                local_sum = txl.local_scalar("float32", init=partial_sums[0])
                for partial in range(1, thor_reduction_partials):
                    txl.ptx.add.f32(local_sum, local_sum, partial_sums[partial])
            else:
                for pair in range(packed_pairs):
                    txl.ptx.mul.f32x2(
                        packed,
                        txl.cuda.make_float2(x_f32[pair * 2], x_f32[pair * 2 + 1]),
                        txl.cuda.make_float2(x_f32[pair * 2], x_f32[pair * 2 + 1]),
                    )
                    txl.ptx.mov.b64(x_sq[pair * 2], x_sq[pair * 2 + 1], packed)

                local_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                for value in range(total_values):
                    txl.ptx.add.f32(local_sum, local_sum, x_sq[value])

            _butterfly_sum_f32(local_sum, row_lane_xors)
            warp_sum = local_sum

            if warps_per_row > 1 and cluster_n == 1:
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.b32(
                        shared_raw.ptr_to(
                            [reduce_base + (row_warp + warp_in_row * rows) * 4]
                        ),
                        txl.reinterpret(warp_sum, ty="uint32"),
                    )
                txl.ptx.bar.sync(txl.uint32(0))
                final_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                if thor_leader_warp_finalize:
                    with txl.if_(warp_in_row == 0), txl.then_():
                        with txl.if_(lane < warps_per_row), txl.then_():
                            reduce_word = txl.local_scalar("uint32")
                            txl.ptx.ld.shared.b32(
                                reduce_word,
                                shared_raw.ptr_to(
                                    [reduce_base + (row_warp + lane * rows) * 4]
                                ),
                            )
                            txl.assign(
                                final_sum, txl.reinterpret(reduce_word, ty="float32")
                            )
                        _butterfly_sum_f32(final_sum, full_lane_xors)
                        with txl.if_(lane == 0), txl.then_():
                            txl.ptx.st.shared.b32(
                                shared_raw.ptr_to([reduce_base + row_warp * 4]),
                                txl.reinterpret(final_sum, ty="uint32"),
                            )
                    txl.ptx.bar.sync(txl.uint32(0))
                    final_word = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.b32(
                        final_word, shared_raw.ptr_to([reduce_base + row_warp * 4])
                    )
                    sum_sq = txl.reinterpret(final_word, ty="float32")
                else:
                    with txl.if_(lane < warps_per_row), txl.then_():
                        reduce_word = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(
                            reduce_word,
                            shared_raw.ptr_to(
                                [reduce_base + (row_warp + lane * rows) * 4]
                            ),
                        )
                        txl.assign(
                            final_sum, txl.reinterpret(reduce_word, ty="float32")
                        )
                    _butterfly_sum_f32(final_sum, full_lane_xors)
                    sum_sq = final_sum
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
                    reduce_index = (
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
                    peer_reduce = txl.local_scalar("uint32")
                    txl.ptx.mapa.shared__cluster.u32(
                        peer_reduce,
                        txl.cuda.cvta_generic_to_shared(
                            shared_raw.ptr_to([reduce_base + reduce_index * 4])
                        ),
                        txl.cast(lane, "uint32"),
                    )
                    peer_mbar = txl.local_scalar("uint32")
                    txl.ptx.mapa.shared__cluster.u32(
                        peer_mbar,
                        txl.cuda.cvta_generic_to_shared(sums_bar.ptr_to([0])),
                        txl.cast(lane, "uint32"),
                    )
                    txl.ptx.st_async.shared__cluster.mbarrier__complete_tx__bytes.f32(
                        peer_reduce, warp_sum, peer_mbar
                    )
                    mk.give(
                        sums, block_x, at=(0, 0), owns=partial_owns, completion="target"
                    )

            else:
                sum_sq = warp_sum

            if cluster_n == 1:
                rstd = finish_reduction(sum_sq)
            mk.give(launcher, thread_item, owns=input_owns)
            mk.give(launcher, thread_item, owns=statistics_owns)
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
                final_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                for iteration in range(_ceil_div(total_partials_per_row, 32)):
                    partial = lane + iteration * 32
                    with txl.if_(partial < total_partials_per_row), txl.then_():
                        reduce_index = (
                            row_warp
                            + (partial % warps_per_row) * rows
                            + (partial // warps_per_row) * rows * warps_per_row
                        )
                        reduce_word = txl.local_scalar("uint32")
                        txl.ptx.ld.shared.b32(
                            reduce_word,
                            shared_raw.ptr_to([reduce_base + reduce_index * 4]),
                        )
                        txl.ptx.add.f32(
                            final_sum,
                            final_sum,
                            txl.reinterpret(reduce_word, ty="float32"),
                        )
                _butterfly_sum_f32(final_sum, full_lane_xors)
                sum_sq = final_sum
                rstd = finish_reduction(sum_sq)
                mk.give(launcher, thread_item, owns=reduction_owns)

        with mk.task("normalize", row_i32):
            if staged_owns:
                mk.take(launcher, thread_item, owns=staged_owns)
            mk.take(launcher, thread_item, owns=output_owns)
            if use_async:
                if not thor_keep_bf16_x:
                    for vb in range(vec_blocks):
                        local_col = (thread_in_row + vb * tpr) * vec
                        _load_shared_bits(
                            x_bits,
                            vb * vec,
                            shared_raw,
                            (row_in_cta * cols + local_col) * _ELEM_BYTES,
                            vec,
                        )
                if not thor_rms_bf16_fma:
                    for value in range(total_values):
                        txl.ptx[cvt_to_f32](x_f32[value], x_bits[value])

            if thor_gemma_bf16_fma or thor_rms_bf16_fma:
                # Keep BF16 operands in their native registers for the inner FMA,
                # then apply rstd in FP32. Gemma adds x to form x * (weight + 1).
                for value in range(total_values):
                    txl.ptx.fma.rn.f32.bf16(
                        x_f32[value],
                        x_bits[value],
                        w_bits[value],
                        x_f32[value] if thor_gemma_bf16_fma else txl.float32(0.0),
                    )
                for pair in range(packed_pairs):
                    high_scale = rstd if pair * 2 + 1 < total_values else undefined_f32
                    txl.ptx.mul.f32x2(
                        packed,
                        txl.cuda.make_float2(x_f32[pair * 2], x_f32[pair * 2 + 1]),
                        txl.cuda.make_float2(rstd, high_scale),
                    )
                    txl.ptx.mov.b64(x_f32[pair * 2], x_f32[pair * 2 + 1], packed)
            else:
                for value in range(total_values):
                    txl.ptx[cvt_to_f32](w_f32[value], w_bits[value])
                for pair in range(packed_pairs):
                    high_scale = rstd if pair * 2 + 1 < total_values else undefined_f32
                    txl.ptx.mul.f32x2(
                        packed,
                        txl.cuda.make_float2(x_f32[pair * 2], x_f32[pair * 2 + 1]),
                        txl.cuda.make_float2(rstd, high_scale),
                    )
                    txl.ptx.mov.b64(x_f32[pair * 2], x_f32[pair * 2 + 1], packed)
                if not thor_zero_weight_bias:
                    for pair in range(packed_pairs):
                        high_bias = (
                            txl.float32(weight_bias)
                            if pair * 2 + 1 < total_values
                            else undefined_f32
                        )
                        txl.ptx.add.f32x2(
                            packed,
                            txl.cuda.make_float2(w_f32[pair * 2], w_f32[pair * 2 + 1]),
                            txl.cuda.make_float2(txl.float32(weight_bias), high_bias),
                        )
                        txl.ptx.mov.b64(w_f32[pair * 2], w_f32[pair * 2 + 1], packed)
                for pair in range(packed_pairs):
                    txl.ptx.mul.f32x2(
                        packed,
                        txl.cuda.make_float2(x_f32[pair * 2], x_f32[pair * 2 + 1]),
                        txl.cuda.make_float2(w_f32[pair * 2], w_f32[pair * 2 + 1]),
                    )
                    txl.ptx.mov.b64(x_f32[pair * 2], x_f32[pair * 2 + 1], packed)

            y_bits = txl.alloc_local([pair_values], "uint16")
            y_words = txl.alloc_local([packed_pairs], "uint32")
            if packed_narrow:
                for pair in range(packed_pairs):
                    txl.ptx[cvt_pair_from_f32](
                        y_words[pair], x_f32[pair * 2 + 1], x_f32[pair * 2]
                    )
            else:
                for value in range(total_values):
                    txl.ptx[cvt_from_f32](y_bits[value], x_f32[value])

            for vb in range(vec_blocks):
                local_col = (thread_in_row + vb * tpr) * vec
                absolute_col = block_y * cols + local_col
                col_valid = absolute_col < H
                if compact:
                    y_offset = compact_index(row_i32 * H + absolute_col)
                else:
                    y_offset = row_i64 * y_row_stride + txl.cast(absolute_col, "int64")
                store_predicate = (
                    None
                    if thor_full_rows and thor_full_cols
                    else txl.And(row_valid, col_valid)
                )
                _store_global_fragment(
                    y,
                    y_offset,
                    y_bits,
                    y_words,
                    store_predicate,
                    vb * vec,
                    vb * vec // 2,
                    vec,
                    packed_narrow,
                )

            mk.give(launcher, thread_item, owns=output_owns)
            if staged_owns:
                mk.give(launcher, thread_item, owns=staged_owns)

        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    if compact:

        @txl.kernel()
        def flashinfer_rmsnorm_compact(
            x: txl.Tensor((txl.int64(),), dtype),
            weight: txl.Tensor((H,), dtype),
            y: txl.Tensor((txl.int64(),), dtype),
            runtime_M: "int64",  # noqa: F821 -- TIRx scalar annotation
            runtime_eps: "float32",  # noqa: F821 -- TIRx scalar annotation
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(
                    grid=(
                        txl.int32(M // rows)
                        if thor_full_rows
                        else txl.cast(txl.ceildiv(runtime_M, txl.int64(rows)), "int32"),
                        cluster_n,
                    )
                    if cluster_n > 1
                    else (
                        txl.int32(M // rows)
                        if thor_full_rows
                        else txl.cast(txl.ceildiv(runtime_M, txl.int64(rows)), "int32"),
                    ),
                    block=threads,
                    cluster=(1, cluster_n) if cluster_n > 1 else None,
                    preferred_cluster=(1, cluster_n) if cluster_n > 1 else None,
                    programmatic_stream_serialization=enable_pdl,
                ),
                kernel_attrs=txl.cuda.KernelAttributes(
                    min_blocks_per_sm=None if threads == 128 else 1,
                    max_registers_per_thread=max_registers,
                ),
                backend_config=resolve_backend_config(backend_config),
            )

            kernel_body(
                x, weight, y, runtime_M, runtime_eps, txl.int64(H), txl.int64(H)
            )

        kernel = flashinfer_rmsnorm_compact.func
    else:

        @txl.kernel()
        def flashinfer_rmsnorm_strided(
            x: txl.Tensor((txl.int64(),), dtype),
            weight: txl.Tensor((H,), dtype),
            y: txl.Tensor((txl.int64(),), dtype),
            runtime_M: "int64",  # noqa: F821 -- TIRx scalar annotation
            runtime_eps: "float32",  # noqa: F821 -- TIRx scalar annotation
            x_row_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
            y_row_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
        ):
            txl.device_entry(
                launch=txl.cuda.LaunchConfig(
                    grid=(
                        txl.int32(M // rows)
                        if thor_full_rows
                        else txl.cast(txl.ceildiv(runtime_M, txl.int64(rows)), "int32"),
                        cluster_n,
                    )
                    if cluster_n > 1
                    else (
                        txl.int32(M // rows)
                        if thor_full_rows
                        else txl.cast(txl.ceildiv(runtime_M, txl.int64(rows)), "int32"),
                    ),
                    block=threads,
                    cluster=(1, cluster_n) if cluster_n > 1 else None,
                    preferred_cluster=(1, cluster_n) if cluster_n > 1 else None,
                    programmatic_stream_serialization=enable_pdl,
                ),
                kernel_attrs=txl.cuda.KernelAttributes(
                    min_blocks_per_sm=None if threads == 128 else 1,
                    max_registers_per_thread=max_registers,
                ),
                backend_config=resolve_backend_config(backend_config),
            )

            kernel_body(
                x, weight, y, runtime_M, runtime_eps, x_row_stride, y_row_stride
            )

        kernel = flashinfer_rmsnorm_strided.func

    return kernel
