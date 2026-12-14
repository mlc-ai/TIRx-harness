# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer QK RMSNorm (original.py) decomposed into tasks; see records/flashinfer_qk_rmsnorm/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.norm.qk_rmsnorm import (
    _CP_ASYNC,
    _CVT_FROM_F32,
    _CVT_PAIR_FROM_F32,
    _CVT_TO_F32,
    _DEFAULT_EPS,
    _ELEM_BYTES,
    _FMA_HALF_TO_F32,
    _butterfly_sum_f32,
    _ceil_div,
    _load_global_element,
    _load_global_packed,
    _load_shared_bits,
    _preparing_for_thor,
    _source_config,
    _store_global_element,
    _store_global_packed,
    _validate,
    resolve_backend_config,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
    *,
    variant: str,
    dtype: str,
    H: int,
    enable_pdl: bool,
    B: int = 1,
    N: int = 1,
    eps: float = _DEFAULT_EPS,
    backend_config=None,
    **kwargs: Any,
):
    """Return the source-shaped dynamic-stride QK RMSNorm specialization."""
    _validate(variant, dtype, B, N, H, eps)
    source = _source_config(H)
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
    full_tile = H == cols
    vb_pow2 = vec_blocks & (vec_blocks - 1) == 0
    packed_narrow = vec > 1 and (vb_pow2 or full_tile)
    sync_x_packed = vec == 8 or (vec in (2, 4) and vb_pow2)
    output_packed = vec == 8 or (vec in (2, 4) and vb_pow2)
    weight_bias = 0.0 if variant == "rmsnorm" else 1.0
    copy_bytes = copy_bits // 8
    reduce_base = tile_bytes if use_async else 0
    row_lane_xors = tuple(
        lane_xor for lane_xor in (1, 2, 4, 8, 16) if lane_xor < min(tpr, 32)
    )
    full_lane_xors = (1, 2, 4, 8, 16)
    cvt_to_f32 = _CVT_TO_F32[dtype]
    cvt_from_f32 = _CVT_FROM_F32[dtype]
    cvt_pair_from_f32 = _CVT_PAIR_FROM_F32[dtype]
    fma_half_to_f32 = _FMA_HALF_TO_F32[dtype]
    # The packed x staging is only reachable on the synchronous full-tile
    # power-of-two shape; elsewhere the f32 lanes carry x directly.
    packed_x_pairs = not use_async and full_tile and vb_pow2
    thor_predicated_async = (
        _preparing_for_thor(backend_config=backend_config) and H == 128
    )
    thor_static_n = thor_predicated_async and N & (N - 1) == 0

    for name in ("x_batch_stride", "x_head_stride", "y_batch_stride", "y_head_stride"):
        stride = kwargs.get(name)
        if stride is not None and int(stride) % vec != 0:
            raise ValueError(f"{name}={stride} must be divisible by vec={vec}")

    def weight_uses_packed(vb: int) -> bool:
        if vec == 1:
            return False
        if vec == 8:
            return True
        if vec_blocks == 1:
            return False
        if vb_pow2:
            return True
        if total_values < 28:
            return False
        return vb != vec_blocks - 1

    @txl.kernel()
    def flashinfer_qk_rmsnorm(
        x: txl.Tensor((txl.int64(),), dtype),
        weight: txl.Tensor((H,), dtype),
        y: txl.Tensor((txl.int64(),), dtype),
        runtime_B: "int64",  # noqa: F821 -- TIRx scalar annotation
        runtime_N: "int64",  # noqa: F821 -- TIRx scalar annotation
        runtime_eps: "float32",  # noqa: F821 -- TIRx scalar annotation
        x_batch_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
        x_head_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
        y_batch_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
        y_head_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
    ):
        # QK_RMSNORM_KERNEL_START
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=(
                    txl.cast(
                        txl.ceildiv(runtime_B * runtime_N, txl.int64(rows)), "int32"
                    ),
                ),
                block=threads // 32 * 32,
                programmatic_stream_serialization=enable_pdl,
            ),
            backend_config=resolve_backend_config(backend_config),
        )

        block_raw = txl.cuda.block_idx("x")
        tid = txl.thread_id()

        if enable_pdl:
            txl.ptx.griddepcontrol.wait()

        block = txl.cast(block_raw, "int32")
        row_in_cta = tid // tpr
        thread_in_row = tid % tpr
        # The row index is 32-bit in the source. This Tensor parameter's axis is int64 and
        # the simplifier distributes a cast over a sum, so landing the finished
        # int32 value in a local gives the widening a single Var to sit on.
        row_i32 = txl.local_scalar("int32", init=block * rows + row_in_cta)
        row_i64 = txl.cast(row_i32, "int64")
        row_valid = row_i64 < runtime_B * runtime_N
        if thor_static_n:
            batch_idx = txl.local_scalar("int64")
            head_idx = txl.local_scalar("int64")
            with txl.if_(runtime_N == txl.int64(N)):
                with txl.then_():
                    txl.assign(batch_idx, row_i64 // txl.int64(N))
                    txl.assign(head_idx, row_i64 % txl.int64(N))
                with txl.else_():
                    txl.assign(batch_idx, row_i64 // runtime_N)
                    txl.assign(head_idx, row_i64 % runtime_N)
        else:
            # One 64-bit divide and remainder per thread: must run once.
            batch_idx = txl.local_scalar("int64", init=row_i64 // runtime_N)
            head_idx = txl.local_scalar("int64", init=row_i64 % runtime_N)
        warp = tid // 32
        lane = tid % 32
        row_warp = warp // warps_per_row
        warp_in_row = warp % warps_per_row

        shared_raw = txl.smem_pool().alloc([smem_bytes], "uint8")

        launcher = mk.link()
        thread_item = row_i32 * threads + tid

        def fragment_set(piece):
            return mk.permission.each(vec_blocks, piece)

        # Keep the checker metadata symbolic.  A Python tuple duplicates the
        # complete address expression once per vector block in every take and
        # give; vec_blocks reaches 65, which makes rustc optimize several MiB
        # of otherwise identical generated code.  ``each`` names the same
        # per-thread fragments through one static symbolic index and erases
        # with the surrounding marker.
        staged_owns = (
            fragment_set(
                lambda vb: W(
                    shared_raw[
                        (row_in_cta * cols + (thread_in_row + vb * tpr) * vec)
                        * _ELEM_BYTES : (
                            row_in_cta * cols + (thread_in_row + vb * tpr) * vec + vec
                        )
                        * _ELEM_BYTES
                    ]
                ),
            )
            if use_async
            else ()
        )
        weight_owns = fragment_set(
            lambda vb: R(
                weight[
                    txl.min((thread_in_row + vb * tpr) * vec, H) : txl.min(
                        (thread_in_row + vb * tpr) * vec + vec, H
                    )
                ]
            ),
        )
        if use_async:
            statistics_owns = (weight_owns, staged_owns)
        else:
            statistics_owns = weight_owns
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
            if warps_per_row > 1
            else ()
        )

        def valid_row_piece(permission, buffer, start, end):
            begin = txl.if_then_else(row_valid, start, txl.int64(0))
            limit = txl.if_then_else(row_valid, end, txl.int64(0))
            return permission(buffer[begin:limit])

        input_start = batch_idx * x_batch_stride + head_idx * x_head_stride
        output_start = batch_idx * y_batch_stride + head_idx * y_head_stride
        input_owns = fragment_set(
            lambda vb: valid_row_piece(
                R,
                x,
                input_start + txl.min((thread_in_row + vb * tpr) * vec, H),
                input_start + txl.min((thread_in_row + vb * tpr) * vec + vec, H),
            ),
        )
        output_owns = fragment_set(
            lambda vb: valid_row_piece(
                W,
                y,
                output_start + txl.min((thread_in_row + vb * tpr) * vec, H),
                output_start + txl.min((thread_in_row + vb * tpr) * vec + vec, H),
            ),
        )
        with mk.task("statistics", row_i32):
            mk.take(launcher, thread_item, owns=statistics_owns)
            mk.take(launcher, thread_item, owns=input_owns)
            if reduction_scratch_owns:
                mk.take(launcher, row_i32, owns=reduction_scratch_owns)
            x_bits = txl.alloc_local([pair_values], "uint16")
            w_bits = txl.alloc_local([pair_values], "uint16")
            x_f32 = txl.alloc_local([pair_values], "float32")
            x_f32_pairs = txl.alloc_local([packed_pairs], "uint64")
            w_f32 = txl.alloc_local([pair_values], "float32")
            # The odd upper half of the last pair is a don't-care lane the source
            # leaves uninitialized; reading it keeps the packed shape intact.
            undefined_f32 = txl.local_scalar("float32")
            packed = txl.local_scalar("uint64")

            if not use_async:
                # A masked lane must contribute exact zeros, and the source zeroes
                # whichever staging shape that specialization goes on to read.
                if packed_x_pairs:
                    zero = txl.local_scalar("float32")
                    txl.ptx.mov.b32(zero, txl.float32(0))
                    for pair in range(packed_pairs):
                        txl.ptx.mov.b64(x_f32_pairs[pair], zero, zero)
                elif full_tile:
                    for value in range(total_values):
                        txl.ptx.mov.b32(x_f32[value], txl.float32(0))
                elif vb_pow2 and total_values > 1:
                    for pair in range(total_values // 2):
                        txl.ptx.mov.b32(
                            x_bits[pair * 2], x_bits[pair * 2 + 1], txl.uint32(0)
                        )
                else:
                    for value in range(total_values):
                        txl.ptx.mov.b16(x_bits[value], txl.uint16(0))

            for vb in range(vec_blocks):
                local_col = (thread_in_row + vb * tpr) * vec
                col_valid = local_col < H
                x_offset = (
                    batch_idx * x_batch_stride
                    + head_idx * x_head_stride
                    + txl.cast(local_col, "int64")
                )
                if use_async:
                    if thor_predicated_async:
                        txl.ptx[_CP_ASYNC](
                            shared_raw.ptr_to(
                                [(row_in_cta * cols + local_col) * _ELEM_BYTES]
                            ),
                            x.ptr_to([x_offset]),
                            copy_bytes,
                            txl.cast(
                                txl.if_then_else(col_valid, copy_bytes, 0), "uint32"
                            ),
                            pred=row_valid,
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
                    with txl.if_(txl.And(row_valid, col_valid)), txl.then_():
                        if sync_x_packed:
                            _load_global_packed(x_bits, vb * vec, x, x_offset, vec)
                        else:
                            if total_values == 1:
                                txl.ptx.mov.b16(x_bits[0], txl.uint16(0))
                            _load_global_element(x_bits, vb * vec, x, x_offset, vec)

            if use_async:
                txl.ptx.cp.async_.commit_group()

            for vb in range(vec_blocks):
                local_col = (thread_in_row + vb * tpr) * vec
                with txl.if_(local_col < H), txl.then_():
                    if weight_uses_packed(vb):
                        _load_global_packed(w_bits, vb * vec, weight, local_col, vec)
                    else:
                        _load_global_element(w_bits, vb * vec, weight, local_col, vec)

            if use_async:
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

            if packed_x_pairs:
                with txl.if_(row_valid), txl.then_():
                    for pair in range(packed_pairs):
                        x_low = txl.local_scalar("float32")
                        x_high = txl.local_scalar("float32")
                        txl.ptx[cvt_to_f32](x_low, x_bits[pair * 2])
                        txl.ptx[cvt_to_f32](x_high, x_bits[pair * 2 + 1])
                        txl.ptx.mov.b64(x_f32_pairs[pair], x_low, x_high)
            elif not use_async and full_tile:
                with txl.if_(row_valid), txl.then_():
                    for value in range(total_values):
                        txl.ptx[cvt_to_f32](x_f32[value], x_bits[value])
            else:
                for value in range(total_values):
                    txl.ptx[cvt_to_f32](x_f32[value], x_bits[value])

            local_sum = txl.local_scalar("float32")
            if total_values == 1:
                txl.ptx[fma_half_to_f32](
                    local_sum, x_bits[0], x_bits[0], txl.float32(0.0)
                )
            else:
                x_sq = txl.alloc_local([pair_values], "float32")
                for pair in range(packed_pairs):
                    if packed_x_pairs:
                        x_pair = x_f32_pairs[pair]
                    else:
                        # Both squaring operands are the same packed value; land it
                        # once instead of emitting the pack twice.
                        x_pair = txl.local_scalar(
                            "uint64",
                            init=txl.cuda.make_float2(
                                x_f32[pair * 2], x_f32[pair * 2 + 1]
                            ),
                        )
                    txl.ptx.mul.f32x2(packed, x_pair, x_pair)
                    txl.ptx.mov.b64(x_sq[pair * 2], x_sq[pair * 2 + 1], packed)
                txl.assign(local_sum, txl.float32(0.0))
                for value in range(total_values):
                    txl.ptx.add.f32(local_sum, local_sum, x_sq[value])

            _butterfly_sum_f32(local_sum, row_lane_xors)
            warp_sum = local_sum

            if warps_per_row > 1:
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.b32(
                        shared_raw.ptr_to(
                            [reduce_base + (row_warp + warp_in_row * rows) * 4]
                        ),
                        txl.reinterpret(warp_sum, ty="uint32"),
                    )
                txl.ptx.bar.sync(txl.uint32(0))
                final_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.if_(lane < warps_per_row), txl.then_():
                    reduce_word = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.b32(
                        reduce_word,
                        shared_raw.ptr_to([reduce_base + (row_warp + lane * rows) * 4]),
                    )
                    txl.assign(final_sum, txl.reinterpret(reduce_word, ty="float32"))
                _butterfly_sum_f32(final_sum, full_lane_xors)
                sum_sq = final_sum
            else:
                sum_sq = warp_sum

            shifted = txl.local_scalar("float32")
            if H == 1:
                txl.ptx.add.f32(shifted, sum_sq, runtime_eps)
            elif H & (H - 1) == 0:
                txl.ptx.fma.rn.f32(shifted, sum_sq, txl.float32(1.0 / H), runtime_eps)
            else:
                txl.ptx.div.rn.f32(shifted, sum_sq, txl.float32(H))
                txl.ptx.add.f32(shifted, shifted, runtime_eps)
            rstd = txl.local_scalar("float32")
            txl.ptx.rsqrt.approx.ftz.f32(rstd, shifted)

            txl.ptx.bar.sync(txl.uint32(0))

            mk.give(launcher, thread_item, owns=input_owns)
            mk.give(launcher, thread_item, owns=statistics_owns)
            if reduction_scratch_owns:
                mk.give(launcher, row_i32, owns=reduction_scratch_owns)

        with mk.task("normalize", row_i32):
            if staged_owns:
                mk.take(launcher, thread_item, owns=staged_owns)
            mk.take(launcher, thread_item, owns=output_owns)
            if use_async:
                for vb in range(vec_blocks):
                    local_col = (thread_in_row + vb * tpr) * vec
                    _load_shared_bits(
                        x_bits,
                        vb * vec,
                        shared_raw,
                        (row_in_cta * cols + local_col) * _ELEM_BYTES,
                        vec,
                    )
                for value in range(total_values):
                    txl.ptx[cvt_to_f32](x_f32[value], x_bits[value])

            for value in range(total_values):
                txl.ptx[cvt_to_f32](w_f32[value], w_bits[value])

            if total_values == 1:
                txl.ptx.mul.f32(x_f32[0], x_f32[0], rstd)
                txl.ptx.add.f32(w_f32[0], w_f32[0], txl.float32(weight_bias))
                txl.ptx.mul.f32(x_f32[0], x_f32[0], w_f32[0])
            else:
                for pair in range(packed_pairs):
                    high_scale = rstd if pair * 2 + 1 < total_values else undefined_f32
                    x_pair = (
                        x_f32_pairs[pair]
                        if packed_x_pairs
                        else txl.cuda.make_float2(x_f32[pair * 2], x_f32[pair * 2 + 1])
                    )
                    txl.ptx.mul.f32x2(
                        packed, x_pair, txl.cuda.make_float2(rstd, high_scale)
                    )
                    txl.ptx.mov.b64(x_f32[pair * 2], x_f32[pair * 2 + 1], packed)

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
                if output_packed:
                    for pair in range(total_values // 2):
                        txl.ptx.mov.b32(
                            y_words[pair], y_bits[pair * 2], y_bits[pair * 2 + 1]
                        )

            for vb in range(vec_blocks):
                local_col = (thread_in_row + vb * tpr) * vec
                col_valid = local_col < H
                y_offset = (
                    batch_idx * y_batch_stride
                    + head_idx * y_head_stride
                    + txl.cast(local_col, "int64")
                )
                predicate = txl.And(row_valid, col_valid)
                if output_packed:
                    _store_global_packed(
                        y, y_offset, y_words, vb * vec // 2, predicate, vec
                    )
                else:
                    _store_global_element(y, y_offset, y_bits, vb * vec, predicate, vec)

            mk.give(launcher, thread_item, owns=output_owns)
            if staged_owns:
                mk.give(launcher, thread_item, owns=staged_owns)
        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    return flashinfer_qk_rmsnorm.func.with_attr("tir.is_entry_func", True)
