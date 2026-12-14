# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""FlashInfer LayerNorm (original.py) decomposed into tasks; see records/flashinfer_layernorm/plan.md."""

from typing import Any

import tirx_kernels.tirx_lite as txl

from tirx_harness import megaverify as mk
from tirx_kernels.ported.flashinfer.norm.layernorm import (
    _DEFAULT_EPS,
    _add_bf16_to_f32,
    _add_f32,
    _butterfly_sum_f32,
    _ceil_div,
    _cvt_bf16_to_f32,
    _cvt_f32_to_bf16,
    _cvt_pair_f32_to_bf16,
    _div_rn_f32,
    _fma_rn_f32,
    _load_affine_f32x4,
    _load_affine_f32x8,
    _load_x,
    _mul_f32,
    _preparing_for_thor,
    _rsqrt_approx_ftz,
    _source_config,
    _store_y,
    _sub_f32,
    _validate,
    resolve_backend_config,
)

R, W = mk.permission.R, mk.permission.W


def get_kernel(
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
    """Return the source-faithful dynamic-Int64-stride specialization."""
    _validate(M, H, input_layout, output_layout, eps)
    source = _source_config(H)
    vec = int(source["vec"])
    threads = int(source["threads"])
    warps = int(source["warps"])
    vec_blocks = int(source["vec_blocks"])
    total_values = int(source["total_values"])
    smem_bytes = int(source["smem_bytes"])
    mixed_local_sum = bool(source["mixed_local_sum"])
    packed_pairs = _ceil_div(total_values, 2)
    pair_values = packed_pairs * 2
    thor_vector_affine = _preparing_for_thor(backend_config=backend_config) and vec in (
        4,
        8,
    )
    full_affine_tile = int(source["cols"]) == H

    x_stride_hint = int(
        kwargs.get("x_row_stride", H if input_layout == "compact" else 2 * H)
    )
    y_stride_hint = int(
        kwargs.get("y_row_stride", H if output_layout == "compact" else 2 * H)
    )
    if x_stride_hint < H or y_stride_hint < H:
        raise ValueError(
            f"row strides must cover H={H}: x={x_stride_hint}, y={y_stride_hint}"
        )
    if x_stride_hint % vec != 0 or y_stride_hint % vec != 0:
        raise ValueError(
            f"row strides must be divisible by vec={vec}: x={x_stride_hint}, y={y_stride_hint}"
        )

    @txl.kernel()
    def flashinfer_layernorm(
        out: txl.Tensor((txl.int64(),), "bfloat16"),
        x: txl.Tensor((txl.int64(),), "bfloat16"),
        gamma: txl.Tensor((txl.int64(),), "float32"),
        beta: txl.Tensor((txl.int64(),), "float32"),
        runtime_M: "int64",  # noqa: F821 -- TIRx scalar annotation
        runtime_eps: "float32",  # noqa: F821 -- TIRx scalar annotation
        y_row_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
        x_row_stride: "int64",  # noqa: F821 -- TIRx scalar annotation
    ):
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=txl.cast(runtime_M, "int32"),
                block=warps * 32,
                dynamic_smem_bytes=smem_bytes,
                programmatic_stream_serialization=enable_pdl,
            ),
            backend_config=resolve_backend_config(backend_config),
        )

        row_raw = txl.cta_id()
        tid = txl.thread_id()
        row = txl.cast(row_raw, "int64")
        lane = tid % 32
        warp = tid // 32

        if warps > 1:
            shared_raw = txl.alloc_tensor(
                [smem_bytes], "uint8", scope="shared.dyn", align=1024
            )
        if enable_pdl:
            txl.ptx.griddepcontrol.wait()

        launcher = mk.link()
        thread_item = row_raw * threads + tid
        statistics_owns = tuple(
            R(
                x[
                    row * x_row_stride + txl.min((tid + vb * threads) * vec, H) : row
                    * x_row_stride
                    + txl.min((tid + vb * threads) * vec + vec, H)
                ]
            )
            for vb in range(vec_blocks)
        )
        shared_owns = (W(shared_raw),) if warps > 1 else ()
        with mk.task("statistics", row_raw):
            mk.take(launcher, thread_item, owns=statistics_owns)
            if shared_owns:
                mk.take(launcher, row_raw, owns=shared_owns)
            x_bits = txl.alloc_local([pair_values], "uint16")
            x_f32 = txl.alloc_local([pair_values], "float32")
            for value in range(total_values):
                txl.assign(x_bits[value], txl.uint16(0))
            for vb in range(vec_blocks):
                col = (tid + vb * threads) * vec
                x_offset = row * x_row_stride + txl.cast(col, "int64")
                with txl.if_(col < H), txl.then_():
                    _load_x(x, x_offset, x_bits, vb * vec, VEC=vec)
            for value in range(total_values):
                txl.assign(x_f32[value], _cvt_bf16_to_f32(x_bits[value]))

            local_sum = txl.local_scalar(
                "float32", init=_add_f32(x_f32[0], txl.float32(0.0))
            )
            if total_values > 1:
                for step in range(total_values - 1):
                    value = step + 1
                    if mixed_local_sum:
                        txl.assign(
                            local_sum, _add_bf16_to_f32(x_bits[value], local_sum)
                        )
                    else:
                        txl.assign(local_sum, _add_f32(local_sum, x_f32[value]))
            warp_sum = _butterfly_sum_f32(local_sum)
            if warps > 1:
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.b32(
                        shared_raw.ptr_to([warp * 4]),
                        txl.reinterpret(warp_sum, ty="uint32"),
                    )
                txl.ptx.bar.sync(txl.uint32(0))
                block_sum = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.if_(lane < warps), txl.then_():
                    sum_word = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.b32(sum_word, shared_raw.ptr_to([lane * 4]))
                    txl.assign(block_sum, txl.reinterpret(sum_word, ty="float32"))
                sum_x = _butterfly_sum_f32(block_sum)
            else:
                sum_x = warp_sum

            if H & (H - 1) == 0:
                mean = _mul_f32(sum_x, txl.float32(1.0 / H))
            elif total_values > 1:
                mean = _div_rn_f32(sum_x, txl.float32(H))
            else:
                negative_mean = _div_rn_f32(sum_x, txl.float32(-H))

            diff = txl.alloc_local([pair_values], "float32")
            diff_sq = txl.alloc_local([pair_values], "float32")
            if total_values == 1:
                if H & (H - 1) == 0:
                    txl.assign(diff[0], _sub_f32(x_f32[0], mean))
                else:
                    txl.assign(diff[0], _add_f32(x_f32[0], negative_mean))
                txl.assign(diff_sq[0], _mul_f32(diff[0], diff[0]))
            else:
                for pair in range(packed_pairs):
                    packed = txl.local_scalar("uint64")
                    txl.ptx.sub.f32x2(
                        packed,
                        txl.cuda.make_float2(x_f32[pair * 2], x_f32[pair * 2 + 1]),
                        txl.cuda.make_float2(mean, mean),
                    )
                    txl.ptx.mov.b64(diff[pair * 2], diff[pair * 2 + 1], packed)
                for pair in range(packed_pairs):
                    packed = txl.local_scalar("uint64")
                    diff_pair = txl.cuda.make_float2(diff[pair * 2], diff[pair * 2 + 1])
                    txl.ptx.mul.f32x2(packed, diff_pair, diff_pair)
                    txl.ptx.mov.b64(diff_sq[pair * 2], diff_sq[pair * 2 + 1], packed)

            for vb in range(vec_blocks):
                col = (tid + vb * threads) * vec
                with txl.if_(col >= H), txl.then_():
                    for e in range(vec):
                        txl.assign(diff_sq[vb * vec + e], txl.float32(0.0))

            local_var = txl.local_scalar(
                "float32", init=_add_f32(diff_sq[0], txl.float32(0.0))
            )
            if total_values > 1:
                for step in range(total_values - 1):
                    value = step + 1
                    txl.assign(local_var, _add_f32(local_var, diff_sq[value]))
            warp_var = _butterfly_sum_f32(local_var)
            if warps > 1:
                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.b32(
                        shared_raw.ptr_to([warps * 4 + warp * 4]),
                        txl.reinterpret(warp_var, ty="uint32"),
                    )
                txl.ptx.bar.sync(txl.uint32(0))
                block_var = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.if_(lane < warps), txl.then_():
                    var_word = txl.local_scalar("uint32")
                    txl.ptx.ld.shared.b32(
                        var_word, shared_raw.ptr_to([warps * 4 + lane * 4])
                    )
                    txl.assign(block_var, txl.reinterpret(var_word, ty="float32"))
                sum_diff_sq = _butterfly_sum_f32(block_var)
            else:
                sum_diff_sq = warp_var
            if H & (H - 1) == 0:
                shifted_var = _fma_rn_f32(
                    sum_diff_sq, txl.float32(1.0 / H), runtime_eps
                )
            else:
                variance = _div_rn_f32(sum_diff_sq, txl.float32(H))
                shifted_var = _add_f32(variance, runtime_eps)
            rstd = _rsqrt_approx_ftz(shifted_var)
            txl.ptx.bar.sync(txl.uint32(0))

            mk.give(launcher, thread_item, owns=statistics_owns)
            if shared_owns:
                mk.give(launcher, row_raw, owns=shared_owns)

        affine_owns = tuple(
            R(
                buffer[
                    txl.min((tid + vb * threads) * vec, H) : txl.min(
                        (tid + vb * threads) * vec + vec, H
                    )
                ]
            )
            for buffer in (gamma, beta)
            for vb in range(vec_blocks)
        ) + tuple(
            W(
                out[
                    row * y_row_stride + txl.min((tid + vb * threads) * vec, H) : row
                    * y_row_stride
                    + txl.min((tid + vb * threads) * vec + vec, H)
                ]
            )
            for vb in range(vec_blocks)
        )
        with mk.task("affine", row_raw):
            mk.take(launcher, thread_item, owns=affine_owns)
            gamma_frag = txl.alloc_local([pair_values], "float32")
            beta_frag = txl.alloc_local([pair_values], "float32")
            for value in range(total_values):
                txl.assign(gamma_frag[value], txl.float32(0.0))
                txl.assign(beta_frag[value], txl.float32(0.0))
            if thor_vector_affine:
                for vb in range(vec_blocks):
                    value_offset = vb * vec
                    col = tid * vec + vb * threads * vec
                    if full_affine_tile:
                        if vec == 8:
                            _load_affine_f32x8(
                                gamma, beta, col, gamma_frag, beta_frag, value_offset
                            )
                        else:
                            _load_affine_f32x4(
                                gamma, beta, col, gamma_frag, beta_frag, value_offset
                            )
                    else:
                        with txl.if_(col < H), txl.then_():
                            if vec == 8:
                                _load_affine_f32x8(
                                    gamma,
                                    beta,
                                    col,
                                    gamma_frag,
                                    beta_frag,
                                    value_offset,
                                )
                            else:
                                _load_affine_f32x4(
                                    gamma,
                                    beta,
                                    col,
                                    gamma_frag,
                                    beta_frag,
                                    value_offset,
                                )
            else:
                for vb in range(vec_blocks):
                    for e in range(vec):
                        value = vb * vec + e
                        col = tid * vec + vb * threads * vec + e
                        with txl.if_(col < H), txl.then_():
                            txl.ptx.ld.global_.b32(
                                gamma_frag[value], gamma.ptr_to([col])
                            )
                            txl.ptx.ld.global_.b32(beta_frag[value], beta.ptr_to([col]))

            y_f32 = txl.alloc_local([pair_values], "float32")
            if total_values == 1:
                normalized = _mul_f32(diff[0], rstd)
                txl.assign(
                    y_f32[0], _fma_rn_f32(normalized, gamma_frag[0], beta_frag[0])
                )
            else:
                normalized = txl.alloc_local([pair_values], "float32")
                scaled = txl.alloc_local([pair_values], "float32")
                for pair in range(packed_pairs):
                    packed = txl.local_scalar("uint64")
                    txl.ptx.mul.f32x2(
                        packed,
                        txl.cuda.make_float2(diff[pair * 2], diff[pair * 2 + 1]),
                        txl.cuda.make_float2(rstd, rstd),
                    )
                    txl.ptx.mov.b64(
                        normalized[pair * 2], normalized[pair * 2 + 1], packed
                    )
                for pair in range(packed_pairs):
                    packed = txl.local_scalar("uint64")
                    txl.ptx.mul.f32x2(
                        packed,
                        txl.cuda.make_float2(
                            normalized[pair * 2], normalized[pair * 2 + 1]
                        ),
                        txl.cuda.make_float2(
                            gamma_frag[pair * 2], gamma_frag[pair * 2 + 1]
                        ),
                    )
                    txl.ptx.mov.b64(scaled[pair * 2], scaled[pair * 2 + 1], packed)
                for pair in range(packed_pairs):
                    packed = txl.local_scalar("uint64")
                    txl.ptx.add.f32x2(
                        packed,
                        txl.cuda.make_float2(scaled[pair * 2], scaled[pair * 2 + 1]),
                        txl.cuda.make_float2(
                            beta_frag[pair * 2], beta_frag[pair * 2 + 1]
                        ),
                    )
                    txl.ptx.mov.b64(y_f32[pair * 2], y_f32[pair * 2 + 1], packed)

            y_bits = txl.alloc_local([pair_values], "uint16")
            y_words = txl.alloc_local([max(packed_pairs, 1)], "uint32")
            if vec == 1:
                for value in range(total_values):
                    txl.assign(y_bits[value], _cvt_f32_to_bf16(y_f32[value]))
            else:
                for pair in range(packed_pairs):
                    txl.assign(
                        y_words[pair],
                        _cvt_pair_f32_to_bf16(y_f32[pair * 2 + 1], y_f32[pair * 2]),
                    )
            for vb in range(vec_blocks):
                col = (tid + vb * threads) * vec
                y_offset = row * y_row_stride + txl.cast(col, "int64")
                with txl.if_(col < H), txl.then_():
                    _store_y(
                        out, y_offset, y_bits, y_words, vb * vec, vb * vec // 2, VEC=vec
                    )
            mk.give(launcher, thread_item, owns=affine_owns)
        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    return flashinfer_layernorm.func
