# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors
# ruff: noqa: F821, SIM117

"""FlashInfer CuTe-DSL fused add RMSNorm with FP8 quantization.

The source implementation is ``FusedAddRMSNormQuantKernel`` in
``flashinfer/norm/kernels/fused_add_rmsnorm.py`` together with RMSNorm and FP8
helpers from ``flashinfer/norm/kernels/rmsnorm.py`` and
``flashinfer/norm/utils.py``.  The public dispatch is
``flashinfer.norm.fused_add_rmsnorm_quant``.
"""

import math
from typing import Any

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import bench, cache_backend_config

from tirx_harness import megaverify as mk

R, W = mk.permission.R, mk.permission.W

from tirx_kernels.ported.flashinfer.norm._tirx_lite_helpers import (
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
    _store_global_fragment,
    _threads_per_row,
)
from tirx_kernels.ported.flashinfer.norm.fused_add_rmsnorm import _source_config as _fused_source_config
from tirx_kernels.ported.flashinfer.norm.rmsnorm_quant import (
    _cvt_fp8_pair,
    _maximum_f32,
    _minimum_f32,
    _pack_b16_pair,
    _rcp_approx_ftz,
)

KERNEL_META = {
    "name": "flashinfer_fused_add_rmsnorm_quant",
    "category": "ported.flashinfer",
    "runtime_cuda_archs": ["sm_100a", "sm_103a", "sm_107a"],
    "reference_requirements": (
        {
            "package": "flashinfer-python",
            "git": {
                "url": "https://github.com/flashinfer-ai/flashinfer.git",
                "commit": "f2e04400e330fb2debe0bf8730d9424a1d37927f",
            },
            "import": "flashinfer",
        },
        {
            "package": "nvidia-cutlass-dsl",
            "specifier": "==4.8.0.dev0",
            "import": "cutlass",
        },
    ),
}

_INPUT_DTYPES = ("float16", "bfloat16")
_OUTPUT_DTYPES = ("float8_e4m3fn", "float8_e5m2")
_LAYOUTS = ("compact", "strided")
_SCALES = (0.01, 1.0, 10.0)
_DEFAULT_EPS = 1e-6
_INT32_MAX = 2**31 - 1
_OPTIN_SMEM_BYTES = 232448
_INPUT_ELEM_BYTES = 2


def _derived_config(H: int, cluster_n: int) -> dict[str, int | bool]:
    H_per_cta = H // cluster_n
    tpr = _threads_per_row(H_per_cta)
    threads = 128 if H_per_cta <= 16384 else 256
    if H_per_cta > 8192 and threads < 256:
        threads = 256
    rows = threads // tpr
    warps_per_row = max(tpr // 32, 1)
    vec = min(H_per_cta & -H_per_cta, 8)
    copy_bits = 16 * vec
    vec_blocks = max(1, _ceil_div(H_per_cta // vec, tpr))
    cols = vec * vec_blocks * tpr
    tile_bytes = rows * cols * _INPUT_ELEM_BYTES
    two_tile_bytes = 2 * tile_bytes
    use_async = copy_bits >= 32 and two_tile_bytes <= _OPTIN_SMEM_BYTES // 2
    reduce_bytes = rows * warps_per_row * cluster_n * 4
    smem_bytes = (two_tile_bytes if use_async else 0) + reduce_bytes
    if cluster_n > 1:
        smem_bytes += 8
    return {
        "cluster_n": cluster_n,
        "H_per_cta": H_per_cta,
        "tpr": tpr,
        "threads": threads,
        "rows": rows,
        "warps_per_row": warps_per_row,
        "vec": vec,
        "copy_bits": copy_bits,
        "vec_blocks": vec_blocks,
        "cols": cols,
        "tile_bytes": tile_bytes,
        "two_tile_bytes": two_tile_bytes,
        "use_async": use_async,
        "smem_bytes": smem_bytes,
    }


def _source_config(H: int) -> dict[str, int | bool]:
    cluster_n = int(_fused_source_config(H)["cluster_n"])
    return _derived_config(H, cluster_n)


def _uses_rolled_fragment_loops(H: int) -> bool:
    source = _source_config(H)
    return int(source["vec"]) * int(source["vec_blocks"]) > 512


def _short_dtype(dtype: str) -> str:
    return {
        "float16": "fp16",
        "bfloat16": "bf16",
        "float8_e4m3fn": "e4m3",
        "float8_e5m2": "e5m2",
    }[dtype]


def _layout_code(layout: str) -> str:
    return "c" if layout == "compact" else "s"


def _scale_code(scale: float) -> str:
    return f"{scale:g}".replace(".", "p")


def _cfg(
    input_dtype: str,
    output_dtype: str,
    M: int,
    H: int,
    input_layout: str,
    residual_layout: str,
    output_layout: str,
    enable_pdl: bool,
    scale: float,
    *,
    eps: float = _DEFAULT_EPS,
    x_row_stride: int | None = None,
    residual_row_stride: int | None = None,
    y_row_stride: int | None = None,
    suffix: str | None = None,
) -> dict[str, Any]:
    label = (
        f"{_short_dtype(input_dtype)}_{_short_dtype(output_dtype)}_m{M}_h{H}_"
        f"x{_layout_code(input_layout)}_r{_layout_code(residual_layout)}_"
        f"y{_layout_code(output_layout)}_pdl{int(enable_pdl)}_s{_scale_code(scale)}"
    )
    if suffix:
        label += f"_{suffix}"
    config: dict[str, Any] = {
        "label": label,
        "input_dtype": input_dtype,
        "output_dtype": output_dtype,
        "M": M,
        "H": H,
        "input_layout": input_layout,
        "residual_layout": residual_layout,
        "output_layout": output_layout,
        "enable_pdl": enable_pdl,
        "scale": scale,
        "eps": eps,
    }
    if x_row_stride is not None:
        config["x_row_stride"] = x_row_stride
    if residual_row_stride is not None:
        config["residual_row_stride"] = residual_row_stride
    if y_row_stride is not None:
        config["y_row_stride"] = y_row_stride
    return config


_UPSTREAM_CONFIGS = [
    _cfg(
        input_dtype,
        output_dtype,
        M,
        H,
        input_layout,
        "compact",
        "compact",
        enable_pdl,
        scale,
        x_row_stride=2 * H if input_layout == "strided" else None,
    )
    for M in (1, 19, 99, 989)
    for H in (111, 500, 1024, 3072, 3584, 4096, 8192, 16384)
    for input_dtype in _INPUT_DTYPES
    for output_dtype in _OUTPUT_DTYPES
    for scale in _SCALES
    for enable_pdl in (False, True)
    for input_layout in _LAYOUTS
]

_ACTIVE_BENCHMARK_CONFIGS = [
    _cfg(
        "bfloat16",
        "float8_e4m3fn",
        32,
        4096,
        "compact",
        "compact",
        "compact",
        False,
        1.0,
    ),
    _cfg(
        "bfloat16",
        "float8_e4m3fn",
        64,
        8192,
        "compact",
        "compact",
        "compact",
        False,
        1.0,
    ),
    _cfg(
        "bfloat16",
        "float8_e4m3fn",
        32,
        4096,
        "compact",
        "compact",
        "compact",
        True,
        1.0,
    ),
]

_I64_CONFIGS = [
    _cfg(
        "bfloat16",
        "float8_e4m3fn",
        2,
        128,
        "strided",
        "compact",
        "compact",
        False,
        1.0,
        x_row_stride=2**31,
        suffix="i64_xstride",
    ),
    _cfg(
        "float16",
        "float8_e4m3fn",
        175000,
        12288,
        "compact",
        "compact",
        "compact",
        False,
        1.0,
        suffix="compact_overflow_to_strided_i64",
    ),
]

_TRACE_CONFIGS = [
    _cfg("bfloat16", "float8_e4m3fn", M, H, "compact", "compact", "compact", False, 1.0)
    for M, H in ((32, 2048), (7, 1024), (32, 7168))
]

_STRUCTURE_CONFIGS = [
    _cfg(
        "float16",
        "float8_e4m3fn",
        3,
        64,
        "compact",
        "compact",
        "compact",
        False,
        1.0,
        suffix="vec8_tpr8_async",
    ),
    _cfg(
        "bfloat16",
        "float8_e5m2",
        989,
        66,
        "compact",
        "compact",
        "compact",
        True,
        10.0,
        suffix="vec2",
    ),
    _cfg(
        "float16",
        "float8_e4m3fn",
        3,
        16385,
        "compact",
        "compact",
        "compact",
        False,
        1.0,
        suffix="vec1_sync",
    ),
    _cfg(
        "float16",
        "float8_e4m3fn",
        3,
        32768,
        "compact",
        "compact",
        "compact",
        False,
        1.0,
        suffix="cluster2_sync",
    ),
    _cfg(
        "bfloat16",
        "float8_e5m2",
        3,
        65536,
        "compact",
        "compact",
        "compact",
        True,
        1.0,
        suffix="cluster4_sync",
    ),
    _cfg(
        "float16",
        "float8_e4m3fn",
        3,
        131072,
        "compact",
        "compact",
        "compact",
        False,
        1.0,
        suffix="cluster8_sync",
    ),
    _cfg(
        "bfloat16",
        "float8_e5m2",
        3,
        262144,
        "compact",
        "compact",
        "compact",
        True,
        1.0,
        suffix="cluster16_sync",
    ),
    _cfg(
        "float16",
        "float8_e4m3fn",
        3,
        524288,
        "compact",
        "compact",
        "compact",
        False,
        1.0,
        suffix="cluster16_sync_large",
    ),
    _cfg(
        "bfloat16",
        "float8_e5m2",
        3,
        1048576,
        "compact",
        "compact",
        "compact",
        True,
        1.0,
        suffix="cluster1_sync_fallback",
    ),
    _cfg(
        "float16",
        "float8_e4m3fn",
        3,
        131070,
        "compact",
        "compact",
        "compact",
        False,
        1.0,
        suffix="fragment512",
    ),
    _cfg(
        "bfloat16",
        "float8_e5m2",
        3,
        131073,
        "compact",
        "compact",
        "compact",
        True,
        1.0,
        suffix="fragment513_rolled",
    ),
]

_ABI_CONFIGS = [
    _cfg(
        "float16",
        "float8_e5m2",
        19,
        500,
        "strided",
        "strided",
        "strided",
        True,
        1.0,
        eps=1e-4,
        x_row_stride=1000,
        residual_row_stride=1500,
        y_row_stride=2000,
        suffix="eps1e4_full_abi",
    )
]

CONFIGS = [
    *_UPSTREAM_CONFIGS,
    *_ACTIVE_BENCHMARK_CONFIGS,
    *_I64_CONFIGS,
    *_TRACE_CONFIGS,
    *_STRUCTURE_CONFIGS,
    *_ABI_CONFIGS,
]
BENCH_CONFIGS = list(_ACTIVE_BENCHMARK_CONFIGS)

assert len(_UPSTREAM_CONFIGS) == 1536
assert len(CONFIGS) == 1556
assert len(BENCH_CONFIGS) == 3
assert len({config["label"] for config in CONFIGS}) == len(CONFIGS)


def _validate(
    input_dtype: str,
    output_dtype: str,
    M: int,
    H: int,
    input_layout: str,
    residual_layout: str,
    output_layout: str,
    scale: float,
    eps: float,
) -> None:
    if input_dtype not in _INPUT_DTYPES:
        raise ValueError(f"unsupported input dtype: {input_dtype}")
    if output_dtype not in _OUTPUT_DTYPES:
        raise ValueError(f"unsupported output dtype: {output_dtype}")
    for name, layout in (
        ("input", input_layout),
        ("residual", residual_layout),
        ("output", output_layout),
    ):
        if layout not in _LAYOUTS:
            raise ValueError(f"unsupported {name} layout: {layout}")
    if M <= 0 or H <= 0:
        raise ValueError(f"M and H must be positive, got M={M}, H={H}")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be positive and finite, got {scale}")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be positive and finite, got {eps}")


def _uses_compact_specialization(
    M: int, H: int, input_layout: str, residual_layout: str, output_layout: str
) -> bool:
    return (
        input_layout == residual_layout == output_layout == "compact"
        and M * H <= _INT32_MAX
    )


def get_kernel(
    input_dtype: str,
    output_dtype: str,
    M: int,
    H: int,
    input_layout: str,
    residual_layout: str,
    output_layout: str,
    enable_pdl: bool,
    scale: float,
    eps: float = _DEFAULT_EPS,
    *,
    backend_config=None,
    **kwargs: Any,
):
    """Return the compact or explicit-int64-strided source specialization."""
    _validate(
        input_dtype,
        output_dtype,
        M,
        H,
        input_layout,
        residual_layout,
        output_layout,
        scale,
        eps,
    )
    compact = _uses_compact_specialization(
        M, H, input_layout, residual_layout, output_layout
    )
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
    packed_narrow = not (vec == 1 or (vec == 2 and vec_blocks == 3))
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
    fp8_max = 448.0 if output_dtype == "float8_e4m3fn" else 57344.0
    roll_large_fragments = _uses_rolled_fragment_loops(H)

    def fragment_range(extent: int):
        if roll_large_fragments:
            return txl.serial(extent, unroll=False)
        return txl.unroll(extent)

    x_row_stride_hint = int(kwargs.get("x_row_stride", H))
    residual_row_stride_hint = int(kwargs.get("residual_row_stride", H))
    y_row_stride_hint = int(kwargs.get("y_row_stride", H))
    for name, stride_hint in (
        ("x", x_row_stride_hint),
        ("residual", residual_row_stride_hint),
        ("y", y_row_stride_hint),
    ):
        if stride_hint % vec != 0:
            raise ValueError(
                f"{name}_row_stride={stride_hint} must be divisible by vec={vec}"
            )

    def kernel_body(
        out,
        input_buffer,
        residual,
        weight,
        runtime_M,
        scale_buffer,
        runtime_eps,
        y_row_stride,
        x_row_stride,
        residual_row_stride,
    ):
        # TIRX_TRANSCRIBE_START flashinfer_fused_add_rmsnorm_quant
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

        launcher = mk.link()
        scale_item = block_x_raw * threads + tid
        with mk.task("load_scale", scale_item):
            mk.take(launcher, scale_item, owns=(R(scale_buffer[0:1]),))
            scale_bits = txl.alloc_local((1,), "uint32")
            txl.ptx.ld.global_.b32(scale_bits[0], scale_buffer.ptr_to([0]))
            scale_value: txl.float32 = txl.reinterpret(scale_bits[0], ty="float32")
            inv_scale: txl.float32 = _rcp_approx_ftz(scale_value)
            mk.give(launcher, scale_item, owns=(R(scale_buffer[0:1]),))

        block_x: txl.int32 = txl.cast(block_x_raw, "int32")
        row_in_cta: txl.int32 = tid // tpr
        thread_in_row: txl.int32 = tid % tpr
        compact_row_i32: txl.int32 = block_x * rows + row_in_cta
        actual_row: txl.int64 = txl.cast(block_x, "int64") * txl.int64(rows) + txl.cast(
            row_in_cta, "int64"
        )
        row_valid: txl.bool = actual_row < runtime_M
        warp: txl.int32 = tid // 32
        lane: txl.int32 = tid % 32
        row_warp: txl.int32 = warp // warps_per_row
        warp_in_row: txl.int32 = warp % warps_per_row

        smem = txl.smem_pool()
        shared_raw = smem.alloc(
            (mbar_offset if cluster_n > 1 else smem_bytes,), "uint8"
        )
        if cluster_n > 1:
            sums_bar = txl.MBarrier(smem.pool, 1)
            sums = mk.link(mk.contracts.Mbarrier, sums_bar, domain="cluster")

        if cluster_n > 1:
            with txl.if_(tid == 0), txl.then_():
                txl.ptx.mbarrier.init.shared.b64(sums_bar.ptr_to([0]), txl.uint32(1))
            txl.ptx.fence.mbarrier_init.release.cluster()
            txl.ptx.barrier.cluster.arrive.relaxed()
            txl.ptx.barrier.cluster.wait()

        def finish_reduction(sum_sq):
            if H & (H - 1) == 0:
                shifted: txl.float32 = _fma_rn_f32(
                    sum_sq, txl.float32(1.0 / H), runtime_eps
                )
            else:
                mean_sq: txl.float32 = _div_rn_f32(sum_sq, txl.float32(H))
                shifted = _add_f32(mean_sq, runtime_eps)
            rstd: txl.float32 = _rsqrt_approx_ftz(shifted)

            if cluster_n > 1:
                txl.ptx.barrier.cluster.arrive.relaxed()
                txl.ptx.barrier.cluster.wait()
            else:
                txl.ptx.bar.sync(txl.uint32(0))

            return rstd

        col_start = block_y * cols
        thread_item = (compact_row_i32 * cluster_n + block_y) * threads + tid

        def fragment_set(piece):
            return mk.permission.each(vec_blocks, piece)

        staged_x_owns = (
            fragment_set(
                lambda vb: W(
                    shared_raw[
                        (row_in_cta * cols + (thread_in_row + vb * tpr) * vec)
                        * _INPUT_ELEM_BYTES : (
                            row_in_cta * cols + (thread_in_row + vb * tpr) * vec + vec
                        )
                        * _INPUT_ELEM_BYTES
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
                        * _INPUT_ELEM_BYTES : tile_bytes
                        + (row_in_cta * cols + (thread_in_row + vb * tpr) * vec + vec)
                        * _INPUT_ELEM_BYTES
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

        def valid_row_piece(permission, buffer, stride, start_col, end_col):
            begin = txl.if_then_else(
                row_valid, actual_row * stride + start_col, txl.int64(0)
            )
            limit = txl.if_then_else(
                row_valid, actual_row * stride + end_col, txl.int64(0)
            )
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
                out,
                y_row_stride,
                txl.min(col_start + (thread_in_row + vb * tpr) * vec, H),
                txl.min(col_start + (thread_in_row + vb * tpr) * vec + vec, H),
            )
        )

        with mk.task("statistics", compact_row_i32):
            mk.take(launcher, thread_item, owns=weight_owns)
            if staged_x_owns:
                mk.take(launcher, thread_item, owns=staged_x_owns)
                mk.take(launcher, thread_item, owns=staged_residual_owns)
            mk.take(launcher, thread_item, owns=input_read_owns)
            mk.take(launcher, thread_item, owns=residual_owns)
            if reduction_scratch_owns:
                mk.take(launcher, compact_row_i32, owns=reduction_scratch_owns)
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
                local_col: txl.int32 = (thread_in_row + vb * tpr) * vec
                absolute_col: txl.int32 = block_y * cols + local_col
                col_valid: txl.bool = absolute_col < H
                if compact:
                    x_offset = compact_row_i32 * H + absolute_col
                else:
                    x_offset = actual_row * x_row_stride + txl.cast(
                        absolute_col, "int64"
                    )
                if use_async:
                    with txl.if_(row_valid), txl.then_():
                        source_bytes: txl.uint32 = txl.cast(
                            txl.if_then_else(col_valid, copy_bytes, 0), "uint32"
                        )
                        txl.ptx.cp.async_.ca.shared.global_(
                            shared_raw.ptr_to(
                                [(row_in_cta * cols + local_col) * _INPUT_ELEM_BYTES]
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
                local_col: txl.int32 = (thread_in_row + vb * tpr) * vec
                absolute_col: txl.int32 = block_y * cols + local_col
                col_valid: txl.bool = absolute_col < H
                if compact:
                    residual_offset = compact_row_i32 * H + absolute_col
                else:
                    residual_offset = actual_row * residual_row_stride + txl.cast(
                        absolute_col, "int64"
                    )
                if use_async:
                    with txl.if_(row_valid), txl.then_():
                        source_bytes: txl.uint32 = txl.cast(
                            txl.if_then_else(col_valid, copy_bytes, 0), "uint32"
                        )
                        txl.ptx.cp.async_.ca.shared.global_(
                            shared_raw.ptr_to(
                                [
                                    tile_bytes
                                    + (row_in_cta * cols + local_col)
                                    * _INPUT_ELEM_BYTES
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
                local_col: txl.int32 = (thread_in_row + vb * tpr) * vec
                absolute_col: txl.int32 = block_y * cols + local_col
                with txl.if_(absolute_col < H), txl.then_():
                    _load_global_bits(weight, absolute_col, w_bits, vb * vec, VEC=vec)

            if use_async:
                txl.ptx.cp.async_.wait_group(0)
                with fragment_range(vec_blocks) as vb:
                    local_col: txl.int32 = (thread_in_row + vb * tpr) * vec
                    _load_shared_bits(
                        shared_raw,
                        (row_in_cta * cols + local_col) * _INPUT_ELEM_BYTES,
                        x_bits,
                        vb * vec,
                        VEC=vec,
                    )
                with fragment_range(vec_blocks) as vb:
                    local_col: txl.int32 = (thread_in_row + vb * tpr) * vec
                    _load_shared_bits(
                        shared_raw,
                        tile_bytes
                        + (row_in_cta * cols + local_col) * _INPUT_ELEM_BYTES,
                        r_bits,
                        vb * vec,
                        VEC=vec,
                    )

            with fragment_range(total_values) as value:
                txl.assign(x_f32[value], _cvt_to_f32(x_bits[value], input_dtype))
            with fragment_range(total_values) as value:
                txl.assign(r_f32[value], _cvt_to_f32(r_bits[value], input_dtype))

            with fragment_range(packed_pairs) as pair:
                x_high = txl.local_scalar("float32", init=x_f32[pair * 2 + 1])
                r_high = txl.local_scalar("float32", init=r_f32[pair * 2 + 1])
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
                        _cvt_pair_from_f32(
                            h_f32[pair * 2 + 1], h_f32[pair * 2], input_dtype
                        ),
                    )
            else:
                with fragment_range(total_values) as value:
                    txl.assign(
                        residual_bits[value], _cvt_from_f32(h_f32[value], input_dtype)
                    )

            with fragment_range(vec_blocks) as vb:
                local_col: txl.int32 = (thread_in_row + vb * tpr) * vec
                absolute_col: txl.int32 = block_y * cols + local_col
                col_valid: txl.bool = absolute_col < H
                if compact:
                    residual_offset = compact_row_i32 * H + absolute_col
                else:
                    residual_offset = actual_row * residual_row_stride + txl.cast(
                        absolute_col, "int64"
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

            local_sum = txl.local_scalar("float32", init=txl.float32(0.0))
            with fragment_range(total_values) as value:
                txl.assign(local_sum, _add_f32(local_sum, h_sq[value]))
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
                with txl.if_(warp == 0), txl.then_():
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
                        shared_raw.ptr_to([reduce_base + reduce_index * 4]), lane
                    )
                    peer_mbar: txl.uint32 = _mapa_u32(sums_bar.ptr_to([0]), lane)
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
            mk.give(launcher, thread_item, owns=input_read_owns)
            mk.give(launcher, thread_item, owns=residual_owns)
            mk.give(launcher, thread_item, owns=weight_owns)
            if staged_x_owns:
                mk.give(launcher, thread_item, owns=staged_x_owns)
                mk.give(launcher, thread_item, owns=staged_residual_owns)
            if reduction_scratch_owns:
                mk.give(launcher, compact_row_i32, owns=reduction_scratch_owns)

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
                                final_sum, txl.reinterpret(reduce_word[0], ty="float32")
                            ),
                        )
                txl.assign(final_sum, _butterfly_sum_f32(final_sum, full_lane_xors))
                sum_sq = final_sum
                rstd = finish_reduction(sum_sq)
                mk.give(launcher, thread_item, owns=reduction_owns)

        with mk.task("normalize_quantize", compact_row_i32):
            mk.take(launcher, thread_item, owns=output_owns)
            with fragment_range(total_values) as value:
                txl.assign(w_f32[value], _cvt_to_f32(w_bits[value], input_dtype))

            normalized = txl.alloc_local((pair_values,), "float32")
            biased_weight = txl.alloc_local((pair_values,), "float32")
            weighted = txl.alloc_local((pair_values,), "float32")
            y_f32 = txl.alloc_local((pair_values,), "float32")

            with fragment_range(packed_pairs) as pair:
                high_scale = txl.local_scalar("float32", init=rstd)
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
                high_bias = txl.local_scalar("float32", init=txl.float32(0.0))
                with txl.if_(pair * 2 + 1 >= total_values), txl.then_():
                    txl.assign(high_bias, undefined_f32[0])
                packed = txl.alloc_local((1,), "uint64")
                txl.ptx.add.f32x2(
                    packed[0],
                    txl.cuda.make_float2(w_f32[pair * 2], w_f32[pair * 2 + 1]),
                    txl.cuda.make_float2(txl.float32(0.0), high_bias),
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
                txl.ptx.mov.b64(weighted[pair * 2], weighted[pair * 2 + 1], packed[0])

            with fragment_range(packed_pairs) as pair:
                high_inv_scale = txl.local_scalar("float32", init=inv_scale)
                with txl.if_(pair * 2 + 1 >= total_values), txl.then_():
                    txl.assign(high_inv_scale, undefined_f32[0])
                packed = txl.alloc_local((1,), "uint64")
                txl.ptx.mul.f32x2(
                    packed[0],
                    txl.cuda.make_float2(weighted[pair * 2], weighted[pair * 2 + 1]),
                    txl.cuda.make_float2(inv_scale, high_inv_scale),
                )
                txl.ptx.mov.b64(y_f32[pair * 2], y_f32[pair * 2 + 1], packed[0])

            with fragment_range(vec_blocks) as vb:
                local_col: txl.int32 = (thread_in_row + vb * tpr) * vec
                absolute_col: txl.int32 = block_y * cols + local_col
                if compact:
                    y_offset = actual_row * txl.int64(H) + txl.cast(
                        absolute_col, "int64"
                    )
                else:
                    y_offset = actual_row * y_row_stride + txl.cast(
                        absolute_col, "int64"
                    )

                def store_scalars():
                    for element in range(vec):
                        scalar_col: txl.int32 = absolute_col + element
                        with txl.if_(txl.And(scalar_col < H, row_valid)), txl.then_():
                            clamped_low: txl.float32 = _maximum_f32(
                                y_f32[vb * vec + element], txl.float32(-fp8_max)
                            )
                            clamped: txl.float32 = _minimum_f32(
                                clamped_low, txl.float32(fp8_max)
                            )
                            pair: txl.uint16 = _cvt_fp8_pair(
                                clamped, txl.float32(0.0), output_dtype
                            )
                            if compact:
                                scalar_offset = actual_row * txl.int64(H) + txl.cast(
                                    scalar_col, "int64"
                                )
                            else:
                                scalar_offset = actual_row * y_row_stride + txl.cast(
                                    scalar_col, "int64"
                                )
                            txl.ptx.st.global_.b8(
                                out.ptr_to([scalar_offset]), txl.cast(pair, "uint8")
                            )

                vector_guard = txl.And(absolute_col + vec <= H, row_valid)
                with txl.if_(vector_guard):
                    with txl.then_():
                        if vec == 8:
                            p01: txl.uint16 = _cvt_fp8_pair(
                                y_f32[vb * 8], y_f32[vb * 8 + 1], output_dtype
                            )
                            p23: txl.uint16 = _cvt_fp8_pair(
                                y_f32[vb * 8 + 2], y_f32[vb * 8 + 3], output_dtype
                            )
                            p45: txl.uint16 = _cvt_fp8_pair(
                                y_f32[vb * 8 + 4], y_f32[vb * 8 + 5], output_dtype
                            )
                            p67: txl.uint16 = _cvt_fp8_pair(
                                y_f32[vb * 8 + 6], y_f32[vb * 8 + 7], output_dtype
                            )
                            lo_word: txl.uint32 = _pack_b16_pair(p01, p23)
                            hi_word: txl.uint32 = _pack_b16_pair(p45, p67)
                            txl.ptx.st.global_.v2.b32(
                                out.ptr_to([y_offset]), lo_word, hi_word
                            )
                        elif vec == 4:
                            p01 = _cvt_fp8_pair(
                                y_f32[vb * 4], y_f32[vb * 4 + 1], output_dtype
                            )
                            p23 = _cvt_fp8_pair(
                                y_f32[vb * 4 + 2], y_f32[vb * 4 + 3], output_dtype
                            )
                            packed_word: txl.uint32 = _pack_b16_pair(p01, p23)
                            txl.ptx.st.global_.b32(out.ptr_to([y_offset]), packed_word)
                        elif vec == 2:
                            p01 = _cvt_fp8_pair(
                                y_f32[vb * 2], y_f32[vb * 2 + 1], output_dtype
                            )
                            txl.ptx.st.global_.b16(out.ptr_to([y_offset]), p01)
                        else:
                            store_scalars()
                    with txl.else_():
                        store_scalars()

            mk.give(launcher, thread_item, owns=output_owns)

        if enable_pdl:
            txl.ptx.griddepcontrol.launch_dependents()

    if compact:

        @txl.kernel()
        def flashinfer_fused_add_rmsnorm_quant_compact(
            output: txl.Tensor((txl.int64(),), output_dtype),
            input_buffer: txl.Tensor((txl.int64(),), input_dtype),
            residual: txl.Tensor((txl.int64(),), input_dtype),
            weight: txl.Tensor((H,), input_dtype),
            runtime_M: "int64",
            scale_buffer: txl.Tensor((1,), "float32"),
            runtime_eps: "float32",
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
                backend_config=backend_config,
            )

            kernel_body(
                output,
                input_buffer,
                residual,
                weight,
                runtime_M,
                scale_buffer,
                runtime_eps,
                txl.int64(H),
                txl.int64(H),
                txl.int64(H),
            )

        kernel = flashinfer_fused_add_rmsnorm_quant_compact.func
    else:

        @txl.kernel()
        def flashinfer_fused_add_rmsnorm_quant_strided(
            output: txl.Tensor((txl.int64(),), output_dtype),
            input_buffer: txl.Tensor((txl.int64(),), input_dtype),
            residual: txl.Tensor((txl.int64(),), input_dtype),
            weight: txl.Tensor((H,), input_dtype),
            runtime_M: "int64",
            scale_buffer: txl.Tensor((1,), "float32"),
            runtime_eps: "float32",
            y_row_stride: "int64",
            x_row_stride: "int64",
            residual_row_stride: "int64",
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
                backend_config=backend_config,
            )

            kernel_body(
                output,
                input_buffer,
                residual,
                weight,
                runtime_M,
                scale_buffer,
                runtime_eps,
                y_row_stride,
                x_row_stride,
                residual_row_stride,
            )

        kernel = flashinfer_fused_add_rmsnorm_quant_strided.func

    return kernel


def prepare_data(**config: Any):
    """Create deterministic source-shaped tensors for the runtime ABI."""
    data = _prepare_tensors(dict(config))
    output = _prepare_output(
        int(config["M"]),
        int(config["H"]),
        data["y_row_stride"],
        str(config["output_dtype"]),
        initialize_padding=False,
    )
    return (
        output["view"],
        data["input"],
        data["residual"],
        data["weight"],
        data["scale"],
    )


_GUARD_ELEMENTS = 64
_GUARD_VALUE = 1.0


def _torch_input_dtype(dtype: str):
    import torch

    return {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]


def _torch_output_dtype(dtype: str):
    import torch

    return {"float8_e4m3fn": torch.float8_e4m3fn, "float8_e5m2": torch.float8_e5m2}[
        dtype
    ]


def _row_strides(config: dict[str, Any]) -> tuple[int, int, int]:
    H = int(config["H"])
    x_stride = int(
        config.get("x_row_stride", 2 * H if config["input_layout"] == "strided" else H)
    )
    residual_stride = int(
        config.get(
            "residual_row_stride",
            2 * H if config["residual_layout"] == "strided" else H,
        )
    )
    y_stride = int(
        config.get("y_row_stride", 2 * H if config["output_layout"] == "strided" else H)
    )
    return x_stride, residual_stride, y_stride


def _storage_size(M: int, H: int, row_stride: int) -> int:
    return (M - 1) * row_stride + H


def _allocate_strided(M: int, H: int, row_stride: int, dtype) -> dict[str, Any]:
    import torch

    size = _storage_size(M, H, row_stride)
    backing = torch.empty(size + _GUARD_ELEMENTS, dtype=dtype, device="cuda")
    backing.fill_(_GUARD_VALUE)
    arg = backing[:size]
    view = arg.as_strided((M, H), (row_stride, 1))
    return {
        "view": view,
        "arg": arg,
        "backing": backing,
        "size": size,
        "data_ptr": view.data_ptr(),
        "stride": view.stride(),
    }


def _prepare_tensors(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    M = int(config["M"])
    H = int(config["H"])
    input_dtype = str(config["input_dtype"])
    output_dtype = str(config["output_dtype"])
    scale_value = float(config["scale"])
    eps = float(config.get("eps", _DEFAULT_EPS))
    _validate(
        input_dtype,
        output_dtype,
        M,
        H,
        str(config["input_layout"]),
        str(config["residual_layout"]),
        str(config["output_layout"]),
        scale_value,
        eps,
    )
    x_stride, residual_stride, y_stride = _row_strides(config)
    vec = int(_source_config(H)["vec"])
    for name, stride in (
        ("x", x_stride),
        ("residual", residual_stride),
        ("y", y_stride),
    ):
        if stride < H:
            raise ValueError(f"{name} row stride {stride} does not cover H={H}")
        if stride % vec != 0:
            raise ValueError(
                f"{name} row stride {stride} must be divisible by vec={vec}"
            )

    torch_dtype = _torch_input_dtype(input_dtype)
    generator = torch.Generator(device="cuda").manual_seed(42)
    x = _allocate_strided(M, H, x_stride, torch_dtype)
    residual = _allocate_strided(M, H, residual_stride, torch_dtype)

    if (input_dtype == "bfloat16" and H >= 4096) or H >= 65536:
        columns = torch.arange(H, device="cuda")
        x_mag = torch.where(columns % 257 < 128, 0.5, 1.0)
        r_mag = torch.where(columns % 193 < 96, 0.25, 0.75)
        x_pattern = torch.where(columns % 2 == 0, x_mag, -x_mag).to(torch_dtype)
        r_pattern = torch.where(columns % 3 == 0, r_mag, -r_mag).to(torch_dtype)
        x["view"].copy_(x_pattern.expand(M, H))
        residual["view"].copy_(r_pattern.expand(M, H))
        x["view"][1::2].neg_()
        residual["view"][2::3].neg_()
    else:
        x["view"].normal_(generator=generator)
        residual["view"].normal_(generator=generator)

    weight_backing = torch.empty(H + _GUARD_ELEMENTS, dtype=torch_dtype, device="cuda")
    weight = weight_backing[:H]
    weight.normal_(generator=generator)
    if H >= 3:
        dtype_limit = torch.finfo(torch_dtype).max
        weight[0] = dtype_limit
        weight[1] = torch.tensor(
            1.0546875 * scale_value, dtype=torch_dtype, device="cuda"
        )
        weight[2] = torch.tensor(
            1.0703125 * scale_value, dtype=torch_dtype, device="cuda"
        )
    weight_backing[H:].fill_(_GUARD_VALUE)
    scale = torch.tensor([scale_value], dtype=torch.float32, device="cuda")
    return {
        "input": x["view"],
        "input_arg": x["arg"],
        "input_backing": x["backing"],
        "input_size": x["size"],
        "input_data_ptr": x["data_ptr"],
        "input_stride": x["stride"],
        "residual": residual["view"],
        "residual_arg": residual["arg"],
        "residual_backing": residual["backing"],
        "residual_size": residual["size"],
        "residual_data_ptr": residual["data_ptr"],
        "residual_stride": residual["stride"],
        "weight": weight,
        "weight_backing": weight_backing,
        "scale": scale,
        "x_row_stride": x_stride,
        "residual_row_stride": residual_stride,
        "y_row_stride": y_stride,
    }


def _prepare_output(
    M: int, H: int, row_stride: int, output_dtype: str, *, initialize_padding: bool
) -> dict[str, Any]:
    output = _allocate_strided(M, H, row_stride, _torch_output_dtype(output_dtype))
    if not initialize_padding:
        output["backing"][output["size"] :].fill_(_GUARD_VALUE)
    return output


def _raw_bytes(tensor):
    import torch

    return tensor.view(torch.uint8)


def _assert_guard(backing, size: int, *, name: str) -> None:
    import torch

    expected = torch.full(
        (_GUARD_ELEMENTS,), _GUARD_VALUE, dtype=backing.dtype, device=backing.device
    )
    if not torch.equal(_raw_bytes(backing[size:]), _raw_bytes(expected)):
        raise AssertionError(f"{name} guard was modified")


def _padding_sample(backing, M: int, H: int, stride: int):
    import torch

    if stride == H or M <= 1:
        return None
    width = stride - H
    count = (M - 1) * width
    if count <= 1_000_000:
        return backing.as_strided((M - 1, width), (stride, 1), H).reshape(-1)
    rows = sorted(row for row in {0, 1, (M - 2) // 2, M - 2} if 0 <= row < M - 1)
    cols = sorted({0, min(1, width - 1), width // 2, width - 1})
    row_index = torch.tensor(rows, device=backing.device, dtype=torch.int64)
    col_index = torch.tensor(cols, device=backing.device, dtype=torch.int64)
    return backing[row_index[:, None] * stride + H + col_index[None, :]].reshape(-1)


def _assert_padding(
    backing, size: int, M: int, H: int, stride: int, *, name: str
) -> None:
    import torch

    _assert_guard(backing, size, name=name)
    padding = _padding_sample(backing, M, H, stride)
    if padding is not None:
        expected = torch.full_like(padding, _GUARD_VALUE)
        if not torch.equal(_raw_bytes(padding), _raw_bytes(expected)):
            raise AssertionError(f"{name} row padding was modified")


def _overflow_rows(M: int, H: int) -> list[int] | None:
    if M * H <= _INT32_MAX:
        return None
    boundary = _ceil_div(2**31, H)
    return sorted(
        {
            row
            for row in (0, 1, boundary - 1, boundary, boundary + 1, M - 1)
            if 0 <= row < M
        }
    )


def _checked_view(tensor, rows: list[int] | None):
    return tensor if rows is None else tensor[rows]


def _snapshot(data: dict[str, Any], M: int, H: int) -> dict[str, Any]:
    rows = _overflow_rows(M, H)
    return {
        "rows": rows,
        "input": _checked_view(data["input"], rows).clone(),
        "residual": _checked_view(data["residual"], rows).clone(),
        "weight": data["weight"].clone(),
        "scale": data["scale"].clone(),
    }


def _math_oracle(snapshot: dict[str, Any], eps: float, output_dtype: str):
    h = snapshot["input"].float() + snapshot["residual"].float()
    expected_residual = h.to(snapshot["input"].dtype)
    variance = h.square().mean(dim=-1, keepdim=True)
    y = (
        h
        * variance.add(eps).rsqrt()
        * snapshot["weight"].float()
        * snapshot["scale"].float().reciprocal()
    )
    fp8_max = 448.0 if output_dtype == "float8_e4m3fn" else 57344.0
    expected_output = y.clamp(-fp8_max, fp8_max).to(_torch_output_dtype(output_dtype))
    return expected_output, expected_residual


def _assert_raw_equal(actual, expected, *, name: str) -> None:
    import torch

    if not torch.equal(_raw_bytes(actual), _raw_bytes(expected)):
        mismatch = _raw_bytes(actual) != _raw_bytes(expected)
        count = int(mismatch.sum().item())
        raise AssertionError(f"{name}: {count} FP8 bytes differ")


def _assert_residual_close(actual, expected, *, name: str) -> None:
    import torch

    torch.testing.assert_close(
        actual, expected, rtol=1e-3, atol=1e-3, msg=lambda message: f"{name}: {message}"
    )


def _assert_math_close(actual, expected, *, name: str) -> None:
    import torch

    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=1.0,
        atol=1.0,
        msg=lambda message: f"{name}: {message}",
    )


def _flashinfer_api(device):
    import flashinfer.norm as flashinfer_norm

    if flashinfer_norm._use_cuda_norm(device):
        raise AssertionError(
            "FlashInfer fused add RMSNorm quant oracle dispatched to legacy CUDA"
        )
    return flashinfer_norm.fused_add_rmsnorm_quant, flashinfer_norm


def _launch_tirx(executable, data, output, config: dict[str, Any]):
    M = int(config["M"])
    H = int(config["H"])
    eps = float(config.get("eps", _DEFAULT_EPS))
    compact = _uses_compact_specialization(
        M,
        H,
        str(config["input_layout"]),
        str(config["residual_layout"]),
        str(config["output_layout"]),
    )
    if compact:
        return executable(
            output["arg"],
            data["input_arg"],
            data["residual_arg"],
            data["weight"],
            M,
            data["scale"],
            eps,
        )
    return executable(
        output["arg"],
        data["input_arg"],
        data["residual_arg"],
        data["weight"],
        M,
        data["scale"],
        eps,
        data["y_row_stride"],
        data["x_row_stride"],
        data["residual_row_stride"],
    )


@cache_backend_config
def _compiled_test_specialization(
    input_dtype: str,
    output_dtype: str,
    H: int,
    compact: bool,
    enable_pdl: bool,
    *,
    backend_config=None,
):
    from tirx_kernels.runner import compile_kernel

    layout = "compact" if compact else "strided"
    return compile_kernel(
        get_kernel(
            input_dtype=input_dtype,
            output_dtype=output_dtype,
            M=1,
            H=H,
            input_layout=layout,
            residual_layout=layout,
            output_layout=layout,
            enable_pdl=enable_pdl,
            scale=1.0,
            eps=_DEFAULT_EPS,
            x_row_stride=H,
            residual_row_stride=H,
            y_row_stride=H,
            backend_config=backend_config,
        ),
        backend_config=backend_config,
    )


def _assert_identity(data: dict[str, Any], output: dict[str, Any]) -> None:
    for name in ("input", "residual"):
        if data[name].data_ptr() != data[f"{name}_data_ptr"]:
            raise AssertionError(f"{name} data pointer changed")
        if data[name].stride() != data[f"{name}_stride"]:
            raise AssertionError(f"{name} stride changed")
    if output["view"].data_ptr() != output["data_ptr"]:
        raise AssertionError("output data pointer changed")
    if output["view"].stride() != output["stride"]:
        raise AssertionError("output stride changed")


def run_test(*, backend_config=None, **config: Any) -> None:
    """Compile, launch, and validate both mutable outputs for one config."""
    import torch

    config = dict(config)
    M = int(config["M"])
    H = int(config["H"])
    output_dtype = str(config["output_dtype"])
    eps = float(config.get("eps", _DEFAULT_EPS))
    enable_pdl = bool(config["enable_pdl"])
    data = _prepare_tensors(config)
    snapshot = _snapshot(data, M, H)
    output = _prepare_output(
        M, H, data["y_row_stride"], output_dtype, initialize_padding=True
    )
    compact = _uses_compact_specialization(
        M,
        H,
        str(config["input_layout"]),
        str(config["residual_layout"]),
        str(config["output_layout"]),
    )
    executable = _compiled_test_specialization(
        str(config["input_dtype"]),
        output_dtype,
        H,
        compact,
        enable_pdl,
        backend_config=backend_config,
    )
    returned = _launch_tirx(executable, data, output, config)
    if returned is not None:
        raise AssertionError("TIRx fused add RMSNorm quant ABI must return None")

    reference = None
    reference_output = None
    if not _uses_rolled_fragment_loops(H):
        reference = _prepare_tensors(config)
        reference_output = _prepare_output(
            M, H, reference["y_row_stride"], output_dtype, initialize_padding=True
        )
        api, flashinfer_norm = _flashinfer_api(reference["input"].device)
        original_cute = flashinfer_norm.fused_add_rmsnorm_quant_cute
        cute_calls = 0

        def tracked_cute(*args, **kwargs):
            nonlocal cute_calls
            cute_calls += 1
            return original_cute(*args, **kwargs)

        flashinfer_norm.fused_add_rmsnorm_quant_cute = tracked_cute
        try:
            reference_returned = api(
                reference_output["view"],
                reference["input"],
                reference["residual"],
                reference["weight"],
                reference["scale"],
                eps,
                enable_pdl=enable_pdl,
            )
        finally:
            flashinfer_norm.fused_add_rmsnorm_quant_cute = original_cute
        if cute_calls != 1:
            raise AssertionError(
                f"expected one CuTe-DSL oracle dispatch, observed {cute_calls}"
            )
        if reference_returned is not None:
            raise AssertionError("FlashInfer fused_add_rmsnorm_quant must return None")

    torch.cuda.synchronize()
    rows = snapshot["rows"]
    actual_output = _checked_view(output["view"], rows)
    actual_residual = _checked_view(data["residual"], rows)
    if not torch.isfinite(actual_output.float()).all():
        raise AssertionError("TIRx FP8 output contains non-finite values")
    if not torch.isfinite(actual_residual.float()).all():
        raise AssertionError("TIRx residual output contains non-finite values")
    if reference is not None and reference_output is not None:
        _assert_raw_equal(
            actual_output,
            _checked_view(reference_output["view"], rows),
            name="FlashInfer raw-byte output oracle",
        )
        _assert_residual_close(
            actual_residual,
            _checked_view(reference["residual"], rows),
            name="FlashInfer residual oracle",
        )
    else:
        # The rolled-fragment rows exceed what the CuTe reference can run, so
        # the FP32 oracle is the only available arbiter for them.
        oracle_output, oracle_residual = _math_oracle(snapshot, eps, output_dtype)
        _assert_math_close(
            actual_output, oracle_output, name="independent FP32 output oracle"
        )
        _assert_residual_close(
            actual_residual, oracle_residual, name="independent FP32 residual oracle"
        )
    if not torch.equal(_checked_view(data["input"], rows), snapshot["input"]):
        raise AssertionError("TIRx modified input")
    if not torch.equal(data["weight"], snapshot["weight"]):
        raise AssertionError("TIRx modified weight")
    if not torch.equal(data["scale"], snapshot["scale"]):
        raise AssertionError("TIRx modified scale")
    _assert_identity(data, output)
    _assert_padding(
        data["input_backing"],
        data["input_size"],
        M,
        H,
        data["x_row_stride"],
        name="TIRx input",
    )
    _assert_padding(
        data["residual_backing"],
        data["residual_size"],
        M,
        H,
        data["residual_row_stride"],
        name="TIRx residual",
    )
    _assert_padding(
        output["backing"],
        output["size"],
        M,
        H,
        data["y_row_stride"],
        name="TIRx output",
    )


def prepare_bench(*, backend_config=None, **config: Any):
    """Compile the specialization before the bench suite assigns a GPU."""
    from tirx_kernels.runner import compile_kernel, prepared_gpu_benchmark

    state = {
        "config": dict(config),
        "executable": compile_kernel(
            get_kernel(**config, backend_config=backend_config),
            backend_config=backend_config,
        ),
    }
    return prepared_gpu_benchmark(run_gpu, state, backend_config=backend_config)


def run_gpu(
    state: dict[str, Any],
    *,
    warmup=None,
    repeat=None,
    timer=None,
    rounds=1,
    cooldown_s=1.0,
    backend_config=None,
    **kwargs: Any,
):
    """Build independent mutable closures and validate them before timing."""
    import torch

    config = dict(state["config"])
    config.update(kwargs)
    M = int(config["M"])
    H = int(config["H"])
    output_dtype = str(config["output_dtype"])
    eps = float(config.get("eps", _DEFAULT_EPS))
    enable_pdl = bool(config["enable_pdl"])
    tirx_data = _prepare_tensors(config)
    reference_data = _prepare_tensors(config)
    tirx_output = _prepare_output(
        M, H, tirx_data["y_row_stride"], output_dtype, initialize_padding=False
    )
    reference_output = _prepare_output(
        M, H, reference_data["y_row_stride"], output_dtype, initialize_padding=False
    )
    executable = state["executable"]

    def tirx_launch():
        return _launch_tirx(executable, tirx_data, tirx_output, config)

    if tirx_launch() is not None:
        raise AssertionError("TIRx benchmark closure must return None")
    torch.cuda.synchronize()

    def build_flashinfer_reference():
        api, flashinfer_norm = _flashinfer_api(reference_data["input"].device)
        original_cute = flashinfer_norm.fused_add_rmsnorm_quant_cute
        cute_calls = 0

        def tracked_cute(*args, **kwargs):
            nonlocal cute_calls
            cute_calls += 1
            return original_cute(*args, **kwargs)

        def flashinfer_launch():
            return api(
                reference_output["view"],
                reference_data["input"],
                reference_data["residual"],
                reference_data["weight"],
                reference_data["scale"],
                eps,
                enable_pdl=enable_pdl,
            )

        flashinfer_norm.fused_add_rmsnorm_quant_cute = tracked_cute
        try:
            returned = flashinfer_launch()
        finally:
            flashinfer_norm.fused_add_rmsnorm_quant_cute = original_cute
        if cute_calls != 1:
            raise AssertionError(
                f"expected one CuTe-DSL benchmark warmup, observed {cute_calls}"
            )
        if returned is not None:
            raise AssertionError("FlashInfer benchmark closure must return None")
        torch.cuda.synchronize()
        _assert_raw_equal(
            tirx_output["view"],
            reference_output["view"],
            name="benchmark raw-byte output precheck",
        )
        _assert_residual_close(
            tirx_data["residual"],
            reference_data["residual"],
            name="benchmark residual precheck",
        )
        return flashinfer_launch

    return bench(
        {"tirx": tirx_launch},
        references={"flashinfer_cutedsl": build_flashinfer_reference},
        warmup=warmup,
        repeat=repeat,
        timer=timer,
        rounds=rounds,
        cooldown_s=cooldown_s,
    )


def run_bench(
    *,
    warmup=None,
    repeat=None,
    timer=None,
    rounds=1,
    cooldown_s=1.0,
    backend_config=None,
    **config: Any,
):
    """Benchmark the implemented kernel against FlashInfer CuTe-DSL."""
    prepared = prepare_bench(**config, backend_config=backend_config)
    return prepared.run_gpu(
        warmup=warmup, repeat=repeat, timer=timer, rounds=rounds, cooldown_s=cooldown_s
    )


__all__ = [
    "BENCH_CONFIGS",
    "CONFIGS",
    "KERNEL_META",
    "get_kernel",
    "prepare_bench",
    "prepare_data",
    "run_bench",
    "run_gpu",
    "run_test",
]
