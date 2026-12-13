# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors
# ruff: noqa: F821, F841

"""FlashInfer fused DIT LayerNorm port.

The primary source is ``meta_fused_layernorm`` in
``include/flashinfer/norm/fused_dit_layernorm.cuh``.  The source dispatch and
public interfaces are in ``csrc/norm.cu``, ``csrc/flashinfer_norm_binding.cu``,
``flashinfer/norm/__init__.py``, and ``flashinfer/diffusion_ops/__init__.py``.
"""

from typing import Any

import tirx_kernels.tirx_lite as txl
from tirx_kernels.ported.flashinfer.utils.fp_quant import cvt_e2m1x8
from tirx_kernels.runner import bench, cache_backend_config

from tirx_harness import megaverify as mk

R, W = mk.permission.R, mk.permission.W

KERNEL_META = {
    "name": "flashinfer_fused_dit_layernorm",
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

_HIDDEN_SIZE = 3072
_BLOCK_SIZE = 384
_DEFAULT_EPSILON = 1e-6
_MODES = ("grgb", "rss", "grss")
_OUTPUT_FORMATS = ("bf16", "nvfp4", "mxfp8")
_FULL_MASK = 0xFFFFFFFF
_AUXILIARY_STRIDE = 6 * _HIDDEN_SIZE
_SF_SENTINEL = 0xA5
_GUARD_ELEMENTS = 64
_BF16_GUARD = 7.25


def _load_global_bf16x8(buffer, index):
    words = txl.alloc_local((4,), "uint32")
    values = txl.alloc_local((8,), "float32")
    bits = txl.alloc_local((8,), "uint16")
    txl.ptx.ld.global_.v4.b32(
        words[0], words[1], words[2], words[3], buffer.ptr_to([index])
    )
    for pair in range(4):
        txl.ptx.mov.b32(bits[pair * 2], bits[pair * 2 + 1], words[pair])
        txl.ptx.cvt.f32.bf16(values[pair * 2], bits[pair * 2])
        txl.ptx.cvt.f32.bf16(values[pair * 2 + 1], bits[pair * 2 + 1])
    return values


def _load_global_f32x8(buffer, index):
    words = txl.alloc_local((4,), "uint64")
    values = txl.alloc_local((8,), "float32")
    txl.ptx.ld.global_.v4.b64(
        words[0], words[1], words[2], words[3], buffer.ptr_to([index])
    )
    for pair in range(4):
        txl.ptx.mov.b64(values[pair * 2], values[pair * 2 + 1], words[pair])
    return values


def _load_global_f32(buffer, index):
    value = txl.alloc_local((1,), "float32")
    txl.ptx.ld.global_.b32(value[0], buffer.ptr_to([index]))
    return value[0]


def _pack_f32x2(low, high):
    packed = txl.alloc_local((1,), "uint64")
    txl.ptx.mov.b64(packed[0], low, high)
    return packed[0]


def _unpack_f32x2(packed):
    values = txl.alloc_local((2,), "float32")
    txl.ptx.mov.b64(values[0], values[1], packed)
    return values


def _f32x2_binary(chain: str, lhs_low, lhs_high, rhs_low, rhs_high):
    out = txl.alloc_local((1,), "uint64")
    txl.ptx[chain](
        out[0], _pack_f32x2(lhs_low, lhs_high), _pack_f32x2(rhs_low, rhs_high)
    )
    return _unpack_f32x2(out[0])


def _f32x2_fma(lhs_low, lhs_high, rhs_low, rhs_high, acc_low, acc_high):
    out = txl.alloc_local((1,), "uint64")
    txl.ptx.fma.rn.ftz.f32x2(
        out[0],
        _pack_f32x2(lhs_low, lhs_high),
        _pack_f32x2(rhs_low, rhs_high),
        _pack_f32x2(acc_low, acc_high),
    )
    return _unpack_f32x2(out[0])


def _add_f32(lhs, rhs):
    out = txl.alloc_local((1,), "float32")
    txl.ptx.add.rn.ftz.f32(out[0], lhs, rhs)
    return out[0]


def _mul_f32(lhs, rhs):
    out = txl.alloc_local((1,), "float32")
    txl.ptx.mul.ftz.f32(out[0], lhs, rhs)
    return out[0]


def _fma_f32(lhs, rhs, acc):
    out = txl.alloc_local((1,), "float32")
    txl.ptx.fma.rn.ftz.f32(out[0], lhs, rhs, acc)
    return out[0]


def _neg_f32(value):
    out = txl.alloc_local((1,), "float32")
    txl.ptx.neg.ftz.f32(out[0], value)
    return out[0]


def _max_f32(lhs, rhs):
    out = txl.alloc_local((1,), "float32")
    txl.ptx.max.ftz.f32(out[0], lhs, rhs)
    return out[0]


def _rcp_f32(value):
    out = txl.alloc_local((1,), "float32")
    txl.ptx.rcp.approx.ftz.f32(out[0], value)
    return out[0]


def _rsqrt_accurate(value, result):
    """Transcribe the SM100 ``__frsqrt_rn`` expansion from fresh source PTX."""
    bits: txl.int32 = txl.reinterpret(value, ty="int32")
    adjusted = txl.alloc_local((1,), "int32")
    txl.ptx.add.s32(adjusted[0], bits, txl.int32(-0x00800000))
    with txl.if_(txl.reinterpret(adjusted[0], ty="uint32") <= txl.uint32(0x7EFFFFFF)):
        with txl.then_():
            mantissa = txl.alloc_local((1,), "uint32")
            normalized_bits = txl.alloc_local((1,), "uint32")
            exponent_adjust = txl.alloc_local((1,), "int32")
            txl.ptx.and_.b32(
                mantissa[0], txl.reinterpret(bits, ty="uint32"), 0x00FFFFFF
            )
            txl.ptx.or_.b32(normalized_bits[0], mantissa[0], txl.uint32(0x3F000000))
            txl.ptx.sub.s32(
                exponent_adjust[0],
                txl.reinterpret(normalized_bits[0], ty="int32"),
                bits,
            )
            normalized: txl.float32 = txl.reinterpret(normalized_bits[0], ty="float32")
            seed = txl.alloc_local((1,), "float32")
            txl.ptx.rsqrt.approx.ftz.f32(seed[0], normalized)
            seed_sq: txl.float32 = _mul_f32(seed[0], seed[0])
            correction0: txl.float32 = _fma_f32(seed[0], seed[0], _neg_f32(seed_sq))
            neg_normalized: txl.float32 = _neg_f32(normalized)
            correction1: txl.float32 = _fma_f32(
                seed_sq, neg_normalized, txl.float32(1.0)
            )
            correction2: txl.float32 = _fma_f32(
                correction0, neg_normalized, correction1
            )
            correction3: txl.float32 = _fma_f32(
                correction2, txl.float32(0.375), txl.float32(0.5)
            )
            correction4: txl.float32 = _mul_f32(seed[0], correction2)
            refined: txl.float32 = _fma_f32(correction3, correction4, seed[0])
            half_adjust = txl.alloc_local((1,), "int32")
            result_bits = txl.alloc_local((1,), "int32")
            txl.ptx.shr.s32(half_adjust[0], exponent_adjust[0], txl.uint32(1))
            txl.ptx.add.s32(
                result_bits[0], half_adjust[0], txl.reinterpret(refined, ty="int32")
            )
            txl.assign(
                result[0],
                txl.reinterpret(
                    txl.reinterpret(result_bits[0], ty="uint32"), ty="float32"
                ),
            )
        with txl.else_():
            txl.ptx.rsqrt.approx.ftz.f32(result[0], value)


def _pack_bf16x8(values):
    words = txl.alloc_local((4,), "uint32")
    for pair in range(4):
        txl.ptx.cvt.rn.bf16x2.f32(words[pair], values[pair * 2 + 1], values[pair * 2])
    return words


def _store_global_v4_b32(buffer, index, words):
    txl.ptx.st.global_.v4.b32(
        buffer.ptr_to([index]), words[0], words[1], words[2], words[3]
    )


def _store_generic_v4_b32(buffer, index, words):
    txl.ptx.st.v4.b32(buffer.ptr_to([index]), words[0], words[1], words[2], words[3])


def _abs_bf16x2(value):
    out = txl.alloc_local((1,), "uint32")
    txl.ptx.abs.bf16x2(out[0], value)
    return out[0]


def _max_bf16x2(lhs, rhs):
    out = txl.alloc_local((1,), "uint32")
    txl.ptx.max.bf16x2(out[0], lhs, rhs)
    return out[0]


def _shfl_xor_u32(value, lane_xor: int):
    out = txl.alloc_local((1,), "uint32")
    txl.ptx.shfl_sync.bfly.b32(
        out[0], value, txl.uint32(lane_xor), txl.uint32(31), txl.uint32(_FULL_MASK)
    )
    return out[0]


def _bf16x2_horizontal_max_to_f32(value):
    bits = txl.alloc_local((2,), "uint16")
    maximum = txl.alloc_local((1,), "uint16")
    out = txl.alloc_local((1,), "float32")
    txl.ptx.mov.b32(bits[0], bits[1], value)
    txl.ptx.max.bf16(maximum[0], bits[0], bits[1])
    txl.ptx.cvt.f32.bf16(out[0], maximum[0])
    return out[0]


def _quant_group_max(words, output_format: str):
    maximum: txl.uint32 = _abs_bf16x2(words[0])
    next_value: txl.uint32 = _abs_bf16x2(words[1])
    maximum = _max_bf16x2(maximum, next_value)
    next_value = _abs_bf16x2(words[2])
    maximum = _max_bf16x2(maximum, next_value)
    next_value = _abs_bf16x2(words[3])
    maximum = _max_bf16x2(maximum, next_value)
    peer: txl.uint32 = _shfl_xor_u32(maximum, 1)
    maximum = _max_bf16x2(peer, maximum)
    if output_format == "mxfp8":
        peer = _shfl_xor_u32(maximum, 2)
        maximum = _max_bf16x2(peer, maximum)
    return _bf16x2_horizontal_max_to_f32(maximum)


def _widen_and_scale_bf16x8(words, scale):
    bits = txl.alloc_local((8,), "uint16")
    widened = txl.alloc_local((8,), "float32")
    values = txl.alloc_local((8,), "float32")
    for pair in range(4):
        txl.ptx.mov.b32(bits[pair * 2], bits[pair * 2 + 1], words[pair])
        txl.ptx.cvt.f32.bf16(widened[pair * 2], bits[pair * 2])
        txl.ptx.cvt.f32.bf16(widened[pair * 2 + 1], bits[pair * 2 + 1])
        txl.ptx.mul.ftz.f32(values[pair * 2], widened[pair * 2], scale)
        txl.ptx.mul.ftz.f32(values[pair * 2 + 1], widened[pair * 2 + 1], scale)
    return values


def _sf_offset(batch, row, col, runtime_num_rows, num_k_tiles: int):
    return (
        txl.cast(batch, "int64")
        * txl.ceildiv(txl.cast(runtime_num_rows, "int64"), txl.int64(128))
        * txl.int64(num_k_tiles * 512)
        + txl.truncdiv(txl.cast(row, "int64"), txl.int64(128))
        * txl.int64(num_k_tiles * 512)
        + txl.truncdiv(txl.cast(col, "int64"), txl.int64(4)) * txl.int64(512)
        + txl.truncmod(txl.cast(row, "int64"), txl.int64(32)) * txl.int64(16)
        + txl.truncdiv(
            txl.truncmod(txl.cast(row, "int64"), txl.int64(128)), txl.int64(32)
        )
        * txl.int64(4)
        + txl.truncmod(txl.cast(col, "int64"), txl.int64(4))
    )


def _store_nvfp4(
    output_words,
    norm_output,
    sf_output,
    output_sf_scale,
    batch,
    row,
    tid,
    runtime_num_rows,
):
    global_scale: txl.float32 = _load_global_f32(output_sf_scale, txl.int64(0))
    vec_max: txl.float32 = _quant_group_max(output_words, "nvfp4")
    sf_value: txl.float32 = _mul_f32(
        global_scale, _mul_f32(vec_max, _rcp_f32(txl.float32(6.0)))
    )
    sf_pair = txl.alloc_local((1,), "uint16")
    txl.ptx.cvt.rn.satfinite.e4m3x2.f32(sf_pair[0], txl.float32(0.0), sf_value)
    sf_col: txl.int32 = tid // 2
    sf_offset: txl.int64 = _sf_offset(batch, row, sf_col, runtime_num_rows, 48)
    txl.ptx.st.global_.b8(
        sf_output.ptr_to([sf_offset]),
        txl.cast(sf_pair[0], "uint8"),
        pred=txl.EQ(txl.bitwise_and(tid, 1), 0),
    )

    output_scale = txl.local_scalar("float32", init=txl.float32(0.0))
    with txl.if_(vec_max != txl.float32(0.0)), txl.then_():
        sf_low = txl.alloc_local((1,), "uint16")
        decoded_pair = txl.alloc_local((1,), "uint32")
        decoded_low = txl.alloc_local((1,), "uint16")
        decoded = txl.alloc_local((1,), "float32")
        txl.ptx.and_.b16(sf_low[0], sf_pair[0], txl.uint16(0x00FF))
        txl.ptx.cvt.rn.f16x2.e4m3x2(decoded_pair[0], sf_low[0])
        txl.ptx.cvt.u16.u32(decoded_low[0], decoded_pair[0])
        txl.ptx.cvt.f32.f16(decoded[0], decoded_low[0])
        decoded_over_global: txl.float32 = _mul_f32(decoded[0], _rcp_f32(global_scale))
        txl.ptx.rcp.approx.ftz.f32(output_scale, decoded_over_global)

    scaled = _widen_and_scale_bf16x8(output_words, output_scale)
    packed: txl.uint32 = cvt_e2m1x8([scaled[value] for value in range(8)])
    global_row: txl.int64 = txl.cast(batch, "int64") * txl.cast(
        runtime_num_rows, "int64"
    ) + txl.cast(row, "int64")
    txl.ptx.st.b32(norm_output.ptr_to([global_row * txl.int64(384) + tid]), packed)


def _store_mxfp8(
    output_words, norm_output, sf_output, batch, row, tid, runtime_num_rows
):
    vec_max: txl.float32 = _quant_group_max(output_words, "mxfp8")
    sf_value: txl.float32 = _mul_f32(vec_max, _rcp_f32(txl.float32(448.0)))
    sf_pair = txl.alloc_local((1,), "uint16")
    txl.ptx.cvt.rp.satfinite.ue8m0x2.f32(sf_pair[0], txl.float32(0.0), sf_value)

    output_scale = txl.local_scalar("float32", init=txl.float32(0.0))
    with txl.if_(vec_max != txl.float32(0.0)), txl.then_():
        sf_low = txl.alloc_local((1,), "uint16")
        decoded_pair = txl.alloc_local((1,), "uint32")
        decoded_bits = txl.alloc_local((1,), "uint32")
        txl.ptx.and_.b16(sf_low[0], sf_pair[0], txl.uint16(0x00FF))
        txl.ptx.cvt.rn.bf16x2.ue8m0x2(decoded_pair[0], sf_low[0])
        txl.ptx.shl.b32(decoded_bits[0], decoded_pair[0], txl.uint32(16))
        txl.ptx.rcp.approx.ftz.f32(
            output_scale, txl.reinterpret(decoded_bits[0], ty="float32")
        )

    sf_col: txl.int32 = tid // 4
    sf_offset: txl.int64 = _sf_offset(batch, row, sf_col, runtime_num_rows, 24)
    with txl.if_(tid % 4 == 0), txl.then_():
        txl.ptx.st.global_.b8(
            sf_output.ptr_to([sf_offset]), txl.cast(sf_pair[0], "uint8")
        )

    scaled = _widen_and_scale_bf16x8(output_words, output_scale)
    pairs = txl.alloc_local((4,), "uint16")
    wide = txl.alloc_local((4,), "uint64")
    for pair in range(4):
        txl.ptx.cvt.rn.satfinite.e4m3x2.f32(
            pairs[pair], scaled[pair * 2 + 1], scaled[pair * 2]
        )
        txl.ptx.cvt.u64.u16(wide[pair], pairs[pair])
    shifted = txl.alloc_local((3,), "uint64")
    packed = txl.alloc_local((1,), "uint64")
    txl.ptx.shl.b64(shifted[0], wide[1], txl.uint32(16))
    txl.ptx.or_.b64(packed[0], wide[0], shifted[0])
    txl.ptx.shl.b64(shifted[1], wide[2], txl.uint32(32))
    txl.ptx.or_.b64(packed[0], packed[0], shifted[1])
    txl.ptx.shl.b64(shifted[2], wide[3], txl.uint32(48))
    txl.ptx.or_.b64(packed[0], packed[0], shifted[2])
    global_row: txl.int64 = txl.cast(batch, "int64") * txl.cast(
        runtime_num_rows, "int64"
    ) + txl.cast(row, "int64")
    txl.ptx.st.b64(
        norm_output.ptr_to([global_row * txl.int64(768) + txl.cast(tid * 2, "int64")]),
        packed[0],
    )


def _cfg(
    mode: str,
    batch_size: int,
    num_rows: int,
    output_format: str = "bf16",
    *,
    use_input_sf_scale: bool = False,
    input_sf_scale: float = 1.0,
    has_residual: bool = True,
    destination_passing: bool = False,
    auxiliary_ndim: int = 3,
    bias_ndim: int = 2,
    suffix: str = "",
) -> dict[str, Any]:
    label = f"{mode}_{output_format}_b{batch_size}_r{num_rows}"
    if use_input_sf_scale:
        label += f"_inputsf{str(input_sf_scale).replace('.', 'p')}"
    if not has_residual:
        label += "_noresidual"
    if destination_passing:
        label += "_destination"
    if auxiliary_ndim == 2:
        label += "_aux2d"
    if bias_ndim == 1:
        label += "_bias1d"
    if suffix:
        label += f"_{suffix}"
    return {
        "label": label,
        "mode": mode,
        "batch_size": batch_size,
        "num_rows": num_rows,
        "output_format": output_format,
        "use_input_sf_scale": use_input_sf_scale,
        "input_sf_scale": input_sf_scale,
        "has_residual": has_residual,
        "destination_passing": destination_passing,
        "auxiliary_ndim": auxiliary_ndim,
        "bias_ndim": bias_ndim,
        "epsilon": _DEFAULT_EPSILON,
    }


_OFFICIAL_SHAPES = ((1, 1920), (1, 768), (2, 1920), (2, 768), (4, 1920))

_OFFICIAL_BF16_CONFIGS = [
    _cfg(mode, batch_size, num_rows)
    for mode in _MODES
    for batch_size, num_rows in _OFFICIAL_SHAPES
]

_OFFICIAL_QUANT_CONFIGS = [
    _cfg(mode, batch_size, num_rows, output_format)
    for mode in ("grgb", "rss")
    for output_format in ("nvfp4", "mxfp8")
    for batch_size, num_rows in ((1, 768), (2, 1920))
]

_DESTINATION_CONFIGS = [
    _cfg("grgb", 1, 768, destination_passing=True),
    _cfg("rss", 1, 768, destination_passing=True),
]

_BOUNDARY_CONFIGS = [
    _cfg("rss", 1, 768, has_residual=False),
    _cfg("grgb", 1, 769, suffix="odd_rows"),
    _cfg("grgb", 1, 1, suffix="single_row"),
    _cfg("grss", 1, 768, auxiliary_ndim=2),
    _cfg("rss", 1, 768, bias_ndim=1),
]

_GRSS_QUANT_CONFIGS = [
    _cfg("grss", 1, 768, output_format) for output_format in ("nvfp4", "mxfp8")
]

_INPUT_SCALE_CONFIGS = [
    _cfg(mode, 1, 768, output_format, use_input_sf_scale=True, input_sf_scale=0.75)
    for mode in _MODES
    for output_format in _OUTPUT_FORMATS
]

_SF_PADDING_CONFIGS = [
    _cfg("rss", 1, 129, output_format, suffix="sf_padding_guard")
    for output_format in ("nvfp4", "mxfp8")
]

CONFIGS = [
    *_OFFICIAL_BF16_CONFIGS,
    *_OFFICIAL_QUANT_CONFIGS,
    *_DESTINATION_CONFIGS,
    *_BOUNDARY_CONFIGS,
    *_GRSS_QUANT_CONFIGS,
    *_INPUT_SCALE_CONFIGS,
    *_SF_PADDING_CONFIGS,
]

BENCH_CONFIGS = [
    *[dict(config) for config in _OFFICIAL_BF16_CONFIGS],
    *[
        _cfg(mode, 1, 768, output_format)
        for mode in _MODES
        for output_format in ("nvfp4", "mxfp8")
    ],
    *[
        _cfg(mode, 1, 768, use_input_sf_scale=True, input_sf_scale=0.75)
        for mode in _MODES
    ],
]

assert len(CONFIGS) == 43
assert len(BENCH_CONFIGS) == 24
assert len({config["label"] for config in CONFIGS}) == len(CONFIGS)
assert len({config["label"] for config in BENCH_CONFIGS}) == len(BENCH_CONFIGS)


def _validate(
    mode: str,
    batch_size: int,
    num_rows: int,
    output_format: str,
    use_input_sf_scale: bool,
    input_sf_scale: float,
    has_residual: bool,
    destination_passing: bool,
    auxiliary_ndim: int,
    bias_ndim: int,
    epsilon: float,
) -> None:
    del destination_passing
    if mode not in _MODES:
        raise ValueError(f"unsupported mode: {mode}")
    if output_format not in _OUTPUT_FORMATS:
        raise ValueError(f"unsupported output format: {output_format}")
    if batch_size <= 0 or num_rows <= 0:
        raise ValueError(
            f"batch_size and num_rows must be positive, got {batch_size} and {num_rows}"
        )
    if mode != "rss" and not has_residual:
        raise ValueError(f"mode {mode} requires a residual input")
    if auxiliary_ndim not in (2, 3):
        raise ValueError(f"auxiliary_ndim must be 2 or 3, got {auxiliary_ndim}")
    if bias_ndim not in (1, 2):
        raise ValueError(f"bias_ndim must be 1 or 2, got {bias_ndim}")
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")
    if use_input_sf_scale and input_sf_scale <= 0:
        raise ValueError(f"input_sf_scale must be positive, got {input_sf_scale}")


def get_kernel(
    mode: str,
    batch_size: int,
    num_rows: int,
    output_format: str,
    use_input_sf_scale: bool,
    input_sf_scale: float,
    has_residual: bool,
    destination_passing: bool,
    auxiliary_ndim: int,
    bias_ndim: int,
    epsilon: float = _DEFAULT_EPSILON,
    *,
    backend_config=None,
):
    """Return one of the eighteen compile-time source specializations."""
    _validate(
        mode,
        batch_size,
        num_rows,
        output_format,
        use_input_sf_scale,
        input_sf_scale,
        has_residual,
        destination_passing,
        auxiliary_ndim,
        bias_ndim,
        epsilon,
    )

    norm_dtype = "bfloat16" if output_format == "bf16" else "int32"
    norm_values_per_row = _HIDDEN_SIZE if output_format == "bf16" else _HIDDEN_SIZE // 8
    if output_format == "mxfp8":
        norm_values_per_row = _HIDDEN_SIZE // 4
    sf_k_tiles = 1
    if output_format == "nvfp4":
        sf_k_tiles = (_HIDDEN_SIZE + 63) // 64
    elif output_format == "mxfp8":
        sf_k_tiles = (_HIDDEN_SIZE + 127) // 128

    @txl.kernel()
    def flashinfer_fused_dit_layernorm(
        input_buffer: txl.Tensor((txl.int64(),), "bfloat16"),
        residual_buffer: txl.Tensor((txl.int64(),), "bfloat16"),
        gate_buffer: txl.Tensor((txl.int64(),), "bfloat16"),
        gate_bias_buffer: txl.Tensor((txl.int64(),), "float32"),
        gamma_buffer: txl.Tensor((txl.int64(),), "float32"),
        beta_buffer: txl.Tensor((txl.int64(),), "float32"),
        scale_buffer: txl.Tensor((txl.int64(),), "bfloat16"),
        scale_bias_buffer: txl.Tensor((txl.int64(),), "float32"),
        shift_buffer: txl.Tensor((txl.int64(),), "bfloat16"),
        shift_bias_buffer: txl.Tensor((txl.int64(),), "float32"),
        residual_output_buffer: txl.Tensor((txl.int64(),), "bfloat16"),
        norm_output_buffer: txl.Tensor((txl.int64(),), norm_dtype),
        sf_output_buffer: txl.Tensor((txl.int64(),), "uint8"),
        output_sf_scale_buffer: txl.Tensor((txl.int64(),), "float32"),
        input_sf_scale_buffer: txl.Tensor((txl.int64(),), "float32"),
        runtime_batch_size: "int32",
        runtime_num_rows: "int32",
        runtime_epsilon: "float32",
        runtime_has_residual: "int32",
    ):
        # TIRX_TRANSCRIBE_START flashinfer_fused_dit_layernorm
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                grid=runtime_num_rows, block=_BLOCK_SIZE // 32 * 32
            ),
            backend_config=backend_config,
        )

        row = txl.cta_id()
        tid = txl.thread_id()
        lane: txl.int32 = tid % 32
        warp: txl.int32 = tid // 32

        reduce_store = txl.alloc_tensor((120,), "uint8", scope="shared", align=8)
        shared_mean = txl.alloc_tensor((8,), "uint8", scope="shared", align=8)
        shared_inv_std = txl.alloc_tensor((8,), "uint8", scope="shared", align=8)

        launcher = mk.link()
        cta_join = mk.link(
            mk.contracts.NamedBarrier,
            count=_BLOCK_SIZE,
            rendezvous=True,
        )
        parameter_owns = ()
        if use_input_sf_scale:
            parameter_owns += (R(input_sf_scale_buffer[0:1]),)
        if mode == "grgb":
            parameter_owns += (
                R(gamma_buffer[tid * 8 : tid * 8 + 8]),
                R(beta_buffer[tid * 8 : tid * 8 + 8]),
            )
        if mode in ("grgb", "grss"):
            parameter_owns += (R(gate_bias_buffer[tid * 8 : tid * 8 + 8]),)
        if mode in ("rss", "grss"):
            parameter_owns += (
                R(scale_bias_buffer[tid * 8 : tid * 8 + 8]),
                R(shift_bias_buffer[tid * 8 : tid * 8 + 8]),
            )
        parameter_item = row * _BLOCK_SIZE + tid
        with mk.task("parameters", parameter_item):
            mk.take(launcher, parameter_item, owns=parameter_owns)
            if use_input_sf_scale:
                input_scale: txl.float32 = _load_global_f32(
                    input_sf_scale_buffer, txl.int64(0)
                )
            else:
                input_scale: txl.float32 = txl.float32(1.0)

            if mode == "grgb":
                gamma_values = _load_global_f32x8(
                    gamma_buffer, txl.cast(tid * 8, "int64")
                )
                beta_values = _load_global_f32x8(
                    beta_buffer, txl.cast(tid * 8, "int64")
                )
            if mode in ("grgb", "grss"):
                gate_bias_values = _load_global_f32x8(
                    gate_bias_buffer, txl.cast(tid * 8, "int64")
                )
            if mode in ("rss", "grss"):
                scale_bias_values = _load_global_f32x8(
                    scale_bias_buffer, txl.cast(tid * 8, "int64")
                )
                shift_bias_values = _load_global_f32x8(
                    shift_bias_buffer, txl.cast(tid * 8, "int64")
                )

            mk.give(launcher, parameter_item, owns=parameter_owns)

        with txl.serial(runtime_batch_size, unroll=False) as batch_id:
            global_row: txl.int64 = txl.cast(batch_id, "int64") * txl.cast(
                runtime_num_rows, "int64"
            ) + txl.cast(row, "int64")
            dense_index: txl.int64 = global_row * txl.int64(_HIDDEN_SIZE) + txl.cast(
                tid * 8, "int64"
            )
            auxiliary_index: txl.int64 = global_row * txl.int64(
                _AUXILIARY_STRIDE
            ) + txl.cast(tid * 8, "int64")

            scratch_start = 16 + warp * 8
            scratch_end = scratch_start + txl.cast(lane == 0, "int32") * 8
            global_statistics_owns = (
                R(input_buffer[dense_index : dense_index + 8]),
                W(residual_output_buffer[dense_index : dense_index + 8]),
            )
            if mode in ("grgb", "grss"):
                global_statistics_owns += (
                    R(gate_buffer[auxiliary_index : auxiliary_index + 8]),
                )
            if has_residual:
                global_statistics_owns += (
                    R(residual_buffer[dense_index : dense_index + 8]),
                )
            scratch_piece = (W(reduce_store[scratch_start:scratch_end]),)
            statistics_owns = (*global_statistics_owns, *scratch_piece)
            scratch_whole = (
                W(reduce_store[16 : 16 + txl.cast(tid == 0, "int32") * 96]),
            )
            owns_initial_moments = txl.cast(txl.And(batch_id == 0, tid == 0), "int32")
            initial_moments = (
                W(shared_mean[0 : owns_initial_moments * 8]),
                W(shared_inv_std[0 : owns_initial_moments * 8]),
            )
            owns_moments_write = txl.cast(tid == 0, "int32")
            moments_write = (
                W(shared_mean[0 : owns_moments_write * 8]),
                W(shared_inv_std[0 : owns_moments_write * 8]),
            )
            moments_read = (R(shared_mean[0:8]), R(shared_inv_std[0:8]))
            thread_item = global_row * _BLOCK_SIZE + tid
            first_handoff = global_row * 2
            second_handoff = first_handoff + 1
            with mk.task("statistics", global_row):
                mk.take(
                    launcher, thread_item, owns=(*statistics_owns, *initial_moments)
                )
                input_values = _load_global_bf16x8(input_buffer, dense_index)
                residual_values = txl.alloc_local((8,), "float32")
                with txl.if_(runtime_has_residual != 0):
                    with txl.then_():
                        loaded_residual = _load_global_bf16x8(
                            residual_buffer, dense_index
                        )
                        for value in range(8):
                            txl.assign(residual_values[value], loaded_residual[value])
                    with txl.else_():
                        for value in range(8):
                            txl.assign(residual_values[value], txl.float32(0.0))

                if mode in ("grgb", "grss"):
                    gate_values = _load_global_bf16x8(gate_buffer, auxiliary_index)
                    if use_input_sf_scale:
                        biased_gate_values = txl.alloc_local((8,), "float32")
                        for pair in range(4):
                            biased_gate = _f32x2_binary(
                                "add.rn.ftz.f32x2",
                                gate_values[pair * 2],
                                gate_values[pair * 2 + 1],
                                gate_bias_values[pair * 2],
                                gate_bias_values[pair * 2 + 1],
                            )
                            txl.assign(biased_gate_values[pair * 2], biased_gate[0])
                            txl.assign(biased_gate_values[pair * 2 + 1], biased_gate[1])
                        scaled_gate_values = txl.alloc_local((8,), "float32")
                        for pair in range(4):
                            scaled_gate = _f32x2_binary(
                                "mul.rn.ftz.f32x2",
                                biased_gate_values[pair * 2],
                                biased_gate_values[pair * 2 + 1],
                                input_scale,
                                input_scale,
                            )
                            txl.assign(scaled_gate_values[pair * 2], scaled_gate[0])
                            txl.assign(scaled_gate_values[pair * 2 + 1], scaled_gate[1])
                        for pair in range(4):
                            updated = _f32x2_fma(
                                input_values[pair * 2],
                                input_values[pair * 2 + 1],
                                scaled_gate_values[pair * 2],
                                scaled_gate_values[pair * 2 + 1],
                                residual_values[pair * 2],
                                residual_values[pair * 2 + 1],
                            )
                            txl.assign(input_values[pair * 2], updated[0])
                            txl.assign(input_values[pair * 2 + 1], updated[1])
                    else:
                        for pair in range(4):
                            biased_gate = _f32x2_binary(
                                "add.rn.ftz.f32x2",
                                gate_values[pair * 2],
                                gate_values[pair * 2 + 1],
                                gate_bias_values[pair * 2],
                                gate_bias_values[pair * 2 + 1],
                            )
                            updated = _f32x2_fma(
                                input_values[pair * 2],
                                input_values[pair * 2 + 1],
                                biased_gate[0],
                                biased_gate[1],
                                residual_values[pair * 2],
                                residual_values[pair * 2 + 1],
                            )
                            txl.assign(input_values[pair * 2], updated[0])
                            txl.assign(input_values[pair * 2 + 1], updated[1])
                else:
                    if use_input_sf_scale:
                        for pair in range(4):
                            updated = _f32x2_fma(
                                input_values[pair * 2],
                                input_values[pair * 2 + 1],
                                input_scale,
                                input_scale,
                                residual_values[pair * 2],
                                residual_values[pair * 2 + 1],
                            )
                            txl.assign(input_values[pair * 2], updated[0])
                            txl.assign(input_values[pair * 2 + 1], updated[1])
                    else:
                        for pair in range(4):
                            updated = _f32x2_binary(
                                "add.rn.ftz.f32x2",
                                input_values[pair * 2],
                                input_values[pair * 2 + 1],
                                residual_values[pair * 2],
                                residual_values[pair * 2 + 1],
                            )
                            txl.assign(input_values[pair * 2], updated[0])
                            txl.assign(input_values[pair * 2 + 1], updated[1])

                residual_words = _pack_bf16x8(input_values)
                _store_global_v4_b32(
                    residual_output_buffer, dense_index, residual_words
                )

                thread_sum = txl.local_scalar(txl.f32, init=txl.float32(0.0))
                thread_sum_sq = txl.local_scalar(txl.f32, init=txl.float32(0.0))
                for pair in range(4):
                    txl.assign(
                        thread_sum,
                        _add_f32(
                            _add_f32(thread_sum, input_values[pair * 2]),
                            input_values[pair * 2 + 1],
                        ),
                    )
                    txl.assign(
                        thread_sum_sq,
                        _fma_f32(
                            input_values[pair * 2 + 1],
                            input_values[pair * 2 + 1],
                            _fma_f32(
                                input_values[pair * 2],
                                input_values[pair * 2],
                                thread_sum_sq,
                            ),
                        ),
                    )

                for stage in range(5):
                    delta: txl.int32 = 1 << stage
                    peer_sum_word = txl.alloc_local((1,), "uint32")
                    peer_sq_word = txl.alloc_local((1,), "uint32")
                    txl.ptx.shfl_sync.down.b32(
                        peer_sum_word[0],
                        txl.reinterpret(thread_sum, ty="uint32"),
                        txl.cast(delta, "uint32"),
                        txl.uint32(31),
                        txl.uint32(_FULL_MASK),
                    )
                    txl.ptx.shfl_sync.down.b32(
                        peer_sq_word[0],
                        txl.reinterpret(thread_sum_sq, ty="uint32"),
                        txl.cast(delta, "uint32"),
                        txl.uint32(31),
                        txl.uint32(_FULL_MASK),
                    )
                    with txl.if_(lane <= 31 - delta), txl.then_():
                        reduced = _f32x2_binary(
                            "add.rn.ftz.f32x2",
                            thread_sum,
                            thread_sum_sq,
                            txl.reinterpret(peer_sum_word[0], ty="float32"),
                            txl.reinterpret(peer_sq_word[0], ty="float32"),
                        )
                        txl.assign(thread_sum, reduced[0])
                        txl.assign(thread_sum_sq, reduced[1])

                with txl.if_(lane == 0), txl.then_():
                    txl.ptx.st.shared.v2.b32(
                        reduce_store.ptr_to([16 + warp * 8]),
                        txl.reinterpret(thread_sum, ty="uint32"),
                        txl.reinterpret(thread_sum_sq, ty="uint32"),
                    )
                mk.give(
                    cta_join,
                    first_handoff,
                    at=(0,),
                    owns=(*statistics_owns, *initial_moments),
                )

            with mk.task("reduce", global_row):
                mk.take(
                    cta_join,
                    first_handoff,
                    at=(0,),
                    owns=(
                        *global_statistics_owns,
                        *scratch_whole,
                        *moments_write,
                    ),
                )

                with txl.if_(tid == 0), txl.then_():
                    for partial_index in range(11):
                        partial_word = txl.alloc_local((1,), "uint64")
                        txl.ptx.ld.shared.b64(
                            partial_word[0],
                            reduce_store.ptr_to([24 + partial_index * 8]),
                        )
                        partial = _unpack_f32x2(partial_word[0])
                        reduced = _f32x2_binary(
                            "add.rn.ftz.f32x2",
                            thread_sum,
                            thread_sum_sq,
                            partial[0],
                            partial[1],
                        )
                        txl.assign(thread_sum, reduced[0])
                        txl.assign(thread_sum_sq, reduced[1])

                    mean: txl.float32 = _mul_f32(
                        thread_sum, txl.float32(1.0 / _HIDDEN_SIZE)
                    )
                    mean_sq: txl.float32 = _mul_f32(
                        thread_sum_sq, txl.float32(1.0 / _HIDDEN_SIZE)
                    )
                    variance: txl.float32 = _fma_f32(_neg_f32(mean), mean, mean_sq)
                    variance = _max_f32(variance, txl.float32(0.0))
                    inv_std = txl.alloc_local((1,), "float32")
                    _rsqrt_accurate(_add_f32(variance, runtime_epsilon), inv_std)
                    txl.ptx.st.shared.v2.b32(
                        shared_mean.ptr_to([0]),
                        txl.reinterpret(mean, ty="uint32"),
                        txl.reinterpret(mean, ty="uint32"),
                    )
                    txl.ptx.st.shared.v2.b32(
                        shared_inv_std.ptr_to([0]),
                        txl.reinterpret(inv_std[0], ty="uint32"),
                        txl.reinterpret(inv_std[0], ty="uint32"),
                    )
                mk.give(
                    cta_join,
                    second_handoff,
                    at=(0,),
                    owns=(
                        *global_statistics_owns,
                        *scratch_whole,
                        *moments_write,
                    ),
                )

            normalization_owns = ()
            if mode in ("rss", "grss"):
                normalization_owns += (
                    R(scale_buffer[auxiliary_index : auxiliary_index + 8]),
                    R(shift_buffer[auxiliary_index : auxiliary_index + 8]),
                )
            if output_format == "bf16":
                normalization_owns += (
                    W(norm_output_buffer[dense_index : dense_index + 8]),
                )
            elif output_format == "nvfp4":
                normalization_owns += (
                    W(
                        norm_output_buffer[
                            global_row * 384 + tid : global_row * 384 + tid + 1
                        ]
                    ),
                    R(output_sf_scale_buffer[0:1]),
                )
            else:
                normalization_owns += (
                    W(
                        norm_output_buffer[
                            global_row * 768 + tid * 2 : global_row * 768 + tid * 2 + 2
                        ]
                    ),
                )
            if output_format != "bf16":
                sf_group = 2 if output_format == "nvfp4" else 4
                sf_byte = _sf_offset(
                    batch_id, row, tid // sf_group, runtime_num_rows, sf_k_tiles
                )
                scale_owns = (W(sf_output_buffer[sf_byte : sf_byte + 1]),)
            normalize_item = thread_item
            with mk.task("normalize", normalize_item):
                mk.take(
                    cta_join,
                    second_handoff,
                    at=(0,),
                    owns=(*statistics_owns, *moments_read),
                )
                mk.take(launcher, normalize_item, owns=normalization_owns)
                if output_format != "bf16":
                    with txl.if_(tid % sf_group == 0), txl.then_():
                        mk.take(launcher, normalize_item, owns=scale_owns)
                mean_word = txl.alloc_local((1,), "uint64")
                inv_std_word = txl.alloc_local((1,), "uint64")
                txl.ptx.ld.shared.b64(mean_word[0], shared_mean.ptr_to([0]))
                txl.ptx.ld.shared.b64(inv_std_word[0], shared_inv_std.ptr_to([0]))
                mean_pair = _unpack_f32x2(mean_word[0])
                inv_std_pair = _unpack_f32x2(inv_std_word[0])

                for pair in range(4):
                    centered = _f32x2_fma(
                        txl.float32(-1.0),
                        txl.float32(-1.0),
                        mean_pair[0],
                        mean_pair[1],
                        input_values[pair * 2],
                        input_values[pair * 2 + 1],
                    )
                    txl.assign(input_values[pair * 2], centered[0])
                    txl.assign(input_values[pair * 2 + 1], centered[1])

                if mode == "grgb":
                    for pair in range(4):
                        scaled_inv = _f32x2_binary(
                            "mul.rn.ftz.f32x2",
                            inv_std_pair[0],
                            inv_std_pair[1],
                            gamma_values[pair * 2],
                            gamma_values[pair * 2 + 1],
                        )
                        normalized = _f32x2_fma(
                            input_values[pair * 2],
                            input_values[pair * 2 + 1],
                            scaled_inv[0],
                            scaled_inv[1],
                            beta_values[pair * 2],
                            beta_values[pair * 2 + 1],
                        )
                        txl.assign(input_values[pair * 2], normalized[0])
                        txl.assign(input_values[pair * 2 + 1], normalized[1])
                else:
                    for pair in range(4):
                        normalized = _f32x2_binary(
                            "mul.rn.ftz.f32x2",
                            input_values[pair * 2],
                            input_values[pair * 2 + 1],
                            inv_std_pair[0],
                            inv_std_pair[1],
                        )
                        txl.assign(input_values[pair * 2], normalized[0])
                        txl.assign(input_values[pair * 2 + 1], normalized[1])

                if mode in ("rss", "grss"):
                    scale_values = _load_global_bf16x8(scale_buffer, auxiliary_index)
                    shift_values = _load_global_bf16x8(shift_buffer, auxiliary_index)
                    for pair in range(4):
                        biased_scale = _f32x2_binary(
                            "add.rn.ftz.f32x2",
                            scale_values[pair * 2],
                            scale_values[pair * 2 + 1],
                            scale_bias_values[pair * 2],
                            scale_bias_values[pair * 2 + 1],
                        )
                        affine_scale = _f32x2_binary(
                            "add.rn.ftz.f32x2",
                            txl.float32(1.0),
                            txl.float32(1.0),
                            biased_scale[0],
                            biased_scale[1],
                        )
                        affine_shift = _f32x2_binary(
                            "add.rn.ftz.f32x2",
                            shift_values[pair * 2],
                            shift_values[pair * 2 + 1],
                            shift_bias_values[pair * 2],
                            shift_bias_values[pair * 2 + 1],
                        )
                        output_pair = _f32x2_fma(
                            input_values[pair * 2],
                            input_values[pair * 2 + 1],
                            affine_scale[0],
                            affine_scale[1],
                            affine_shift[0],
                            affine_shift[1],
                        )
                        txl.assign(input_values[pair * 2], output_pair[0])
                        txl.assign(input_values[pair * 2 + 1], output_pair[1])

                output_words = _pack_bf16x8(input_values)
                if output_format == "bf16":
                    _store_generic_v4_b32(norm_output_buffer, dense_index, output_words)
                elif output_format == "nvfp4":
                    _store_nvfp4(
                        output_words,
                        norm_output_buffer,
                        sf_output_buffer,
                        output_sf_scale_buffer,
                        batch_id,
                        row,
                        tid,
                        runtime_num_rows,
                    )
                else:
                    _store_mxfp8(
                        output_words,
                        norm_output_buffer,
                        sf_output_buffer,
                        batch_id,
                        row,
                        tid,
                        runtime_num_rows,
                    )
                if output_format != "bf16":
                    with txl.if_(tid % sf_group == 0), txl.then_():
                        mk.give(launcher, normalize_item, owns=scale_owns)
                mk.give(launcher, normalize_item, owns=normalization_owns)
                mk.give(launcher, normalize_item, owns=statistics_owns)
                with txl.if_(batch_id + 1 < runtime_batch_size):
                    with txl.then_():
                        mk.give(
                            cta_join,
                            (global_row + txl.cast(runtime_num_rows, "int64")) * 2,
                            at=(0,),
                            owns=moments_read,
                        )
                    with txl.else_():
                        mk.give(launcher, normalize_item, owns=moments_read)

    return flashinfer_fused_dit_layernorm.func


def prepare_data(**config: Any) -> tuple[Any, ...]:
    """Prepare the complete fixed-ABI argument tuple for one TIRx launch."""
    config = dict(config)
    _validate_config(config)
    data = _prepare_tensors(config)
    output = _prepare_output(config)
    return tuple(_tirx_args(data, output, config))


def run_test(*, backend_config=None, **config: Any) -> None:
    """Compile, launch, and validate one source-domain specialization."""
    import torch

    config = dict(config)
    _validate_config(config)
    data = _prepare_tensors(config)
    snapshot = _snapshot_inputs(data)
    tirx_output = _prepare_output(config)
    source_output = _prepare_output(config)
    executable = _compiled_specialization(
        str(config["mode"]),
        str(config["output_format"]),
        bool(config["use_input_sf_scale"]),
        backend_config=backend_config,
    )

    if _launch_tirx(executable, data, tirx_output, config) is not None:
        raise AssertionError("TIRx fused DIT LayerNorm ABI must return None")
    source_module = _flashinfer_module()
    if _launch_flashinfer(source_module, data, source_output, config) is not None:
        raise AssertionError("FlashInfer fused DIT LayerNorm ABI must return None")
    torch.cuda.synchronize()

    _assert_outputs_match(
        tirx_output, source_output, config, name="FlashInfer CUDA oracle"
    )
    _assert_output_integrity(tirx_output, config, name="TIRx output")
    _assert_output_integrity(source_output, config, name="FlashInfer output")
    _check_public_wrappers(source_module, data, source_output, config)
    _assert_inputs_unchanged(data, snapshot)


def prepare_bench(*, backend_config=None, **config: Any):
    """Compile the selected specialization before GPU assignment."""
    from tirx_kernels.runner import prepared_gpu_benchmark

    config = dict(config)
    _validate_config(config)
    state = {
        "config": config,
        "executable": _compiled_specialization(
            str(config["mode"]),
            str(config["output_format"]),
            bool(config["use_input_sf_scale"]),
            backend_config=backend_config,
        ),
    }
    return prepared_gpu_benchmark(run_gpu, state, backend_config=backend_config)


def run_gpu(
    prepared,
    *,
    warmup=None,
    repeat=None,
    timer=None,
    rounds=1,
    cooldown_s=1.0,
    backend_config=None,
    **kwargs: Any,
):
    """Construct and prevalidate two direct single-kernel launch closures."""
    import torch

    config = dict(prepared["config"])
    config.update(kwargs)
    _validate_config(config)
    data = _prepare_tensors(config)
    snapshot = _snapshot_inputs(data)
    tirx_output = _prepare_output(config)
    source_output = _prepare_output(config)
    executable = prepared["executable"]

    def tirx_launch():
        return _launch_tirx(executable, data, tirx_output, config)

    if tirx_launch() is not None:
        raise AssertionError("TIRx benchmark closure must return None")
    torch.cuda.synchronize()

    source_module = _flashinfer_module()

    def flashinfer_launch():
        return _launch_flashinfer(source_module, data, source_output, config)

    if flashinfer_launch() is not None:
        raise AssertionError("FlashInfer benchmark closure must return None")
    torch.cuda.synchronize()
    _assert_outputs_match(tirx_output, source_output, config, name="benchmark precheck")
    _check_public_wrappers(source_module, data, source_output, config)
    _assert_inputs_unchanged(data, snapshot)

    return bench(
        {"tirx": tirx_launch},
        references={"flashinfer_cuda": lambda: flashinfer_launch},
        warmup=warmup,
        repeat=repeat,
        timer=timer,
        rounds=rounds,
        cooldown_s=cooldown_s,
    )


def run_bench(
    *,
    warmup: float | None = None,
    repeat: float | None = None,
    timer: str | None = None,
    rounds: int = 1,
    cooldown_s: float = 1.0,
    backend_config=None,
    **config: Any,
) -> dict[str, Any]:
    """Benchmark the TIRx kernel against one direct FlashInfer CUDA launch."""
    prepared = prepare_bench(**config, backend_config=backend_config)
    return prepared.run_gpu(
        warmup=warmup, repeat=repeat, timer=timer, rounds=rounds, cooldown_s=cooldown_s
    )


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _validate_config(config: dict[str, Any]) -> None:
    _validate(
        str(config["mode"]),
        int(config["batch_size"]),
        int(config["num_rows"]),
        str(config["output_format"]),
        bool(config["use_input_sf_scale"]),
        float(config["input_sf_scale"]),
        bool(config["has_residual"]),
        bool(config["destination_passing"]),
        int(config["auxiliary_ndim"]),
        int(config["bias_ndim"]),
        float(config.get("epsilon", _DEFAULT_EPSILON)),
    )


def _mode_id(mode: str) -> int:
    return {"grgb": 0, "rss": 1, "grss": 2}[mode]


def _output_id(output_format: str) -> int:
    return {"bf16": 0, "nvfp4": 1, "mxfp8": 2}[output_format]


def _auxiliary_positions(mode: str) -> dict[str, int]:
    if mode == "grgb":
        return {"gate": 2}
    if mode == "rss":
        return {"scale": 4, "shift": 3}
    return {"gate": 5, "scale": 1, "shift": 0}


def _auxiliary_view(backing, position: int, config: dict[str, Any]):
    import torch

    batch_size = int(config["batch_size"])
    num_rows = int(config["num_rows"])
    offset = position * _HIDDEN_SIZE
    if int(config["auxiliary_ndim"]) == 2:
        return torch.as_strided(
            backing,
            size=(batch_size * num_rows, _HIDDEN_SIZE),
            stride=(_AUXILIARY_STRIDE, 1),
            storage_offset=offset,
        )
    return torch.as_strided(
        backing,
        size=(batch_size, num_rows, _HIDDEN_SIZE),
        stride=(num_rows * _AUXILIARY_STRIDE, _AUXILIARY_STRIDE, 1),
        storage_offset=offset,
    )


def _auxiliary_arg(backing, position: int, config: dict[str, Any]):
    rows = int(config["batch_size"]) * int(config["num_rows"])
    offset = position * _HIDDEN_SIZE
    size = (rows - 1) * _AUXILIARY_STRIDE + _HIDDEN_SIZE
    return backing[offset : offset + size]


def _bias_view(table, position: int, config: dict[str, Any]):
    if int(config["bias_ndim"]) == 1:
        return table[0, position]
    return table[:, position]


def _prepare_tensors(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    batch_size = int(config["batch_size"])
    num_rows = int(config["num_rows"])
    dense_size = batch_size * num_rows * _HIDDEN_SIZE
    auxiliary_size = batch_size * num_rows * 6 * _HIDDEN_SIZE
    generator = torch.Generator(device="cuda").manual_seed(42)

    input_backing = torch.empty(
        dense_size + _GUARD_ELEMENTS, dtype=torch.bfloat16, device="cuda"
    )
    residual_backing = torch.empty_like(input_backing)
    input_backing.fill_(_BF16_GUARD)
    residual_backing.fill_(_BF16_GUARD)
    input_tensor = input_backing[:dense_size].view(batch_size, num_rows, _HIDDEN_SIZE)
    residual = residual_backing[:dense_size].view(batch_size, num_rows, _HIDDEN_SIZE)
    input_tensor.normal_(generator=generator)
    residual.normal_(generator=generator)

    auxiliary_backing = torch.empty(
        auxiliary_size + _GUARD_ELEMENTS, dtype=torch.bfloat16, device="cuda"
    )
    auxiliary_backing.fill_(_BF16_GUARD)
    auxiliary_backing[:auxiliary_size].normal_(generator=generator)
    bias_backing = torch.empty(
        6 * _HIDDEN_SIZE + _GUARD_ELEMENTS, dtype=torch.float32, device="cuda"
    )
    bias_backing.fill_(_BF16_GUARD)
    bias_backing[: 6 * _HIDDEN_SIZE].normal_(generator=generator)
    bias_table = bias_backing[: 6 * _HIDDEN_SIZE].view(1, 6, _HIDDEN_SIZE)

    gamma_backing = torch.empty(
        _HIDDEN_SIZE + _GUARD_ELEMENTS, dtype=torch.float32, device="cuda"
    )
    beta_backing = torch.empty_like(gamma_backing)
    gamma_backing.fill_(_BF16_GUARD)
    beta_backing.fill_(_BF16_GUARD)
    gamma = gamma_backing[:_HIDDEN_SIZE]
    beta = beta_backing[:_HIDDEN_SIZE]
    gamma.normal_(generator=generator)
    beta.normal_(generator=generator)

    data: dict[str, Any] = {
        "input": input_tensor,
        "input_arg": input_backing[:dense_size],
        "input_backing": input_backing,
        "residual": residual,
        "residual_arg": residual_backing[:dense_size],
        "residual_backing": residual_backing,
        "auxiliary_backing": auxiliary_backing,
        "auxiliary_size": auxiliary_size,
        "bias_backing": bias_backing,
        "gamma": gamma,
        "gamma_backing": gamma_backing,
        "beta": beta,
        "beta_backing": beta_backing,
        "source_empty_bf16": torch.empty(0, dtype=torch.bfloat16, device="cuda"),
        "source_empty_f32": torch.empty(0, dtype=torch.float32, device="cuda"),
        "input_sf_scale": torch.tensor(
            [float(config["input_sf_scale"])], dtype=torch.float32, device="cuda"
        ),
    }
    for name, position in _auxiliary_positions(str(config["mode"])).items():
        data[name] = _auxiliary_view(auxiliary_backing, position, config)
        data[f"{name}_arg"] = _auxiliary_arg(auxiliary_backing, position, config)
        data[f"{name}_bias"] = _bias_view(bias_table, position, config)
        data[f"{name}_bias_arg"] = bias_backing[
            position * _HIDDEN_SIZE : (position + 1) * _HIDDEN_SIZE
        ]

    # All pointer slots in the fixed TIRx ABI receive valid, sufficiently large
    # storage even when their compile-time mode does not dereference them.
    default_aux = _auxiliary_arg(auxiliary_backing, 0, config)
    default_bias = bias_backing[:_HIDDEN_SIZE]
    for name in ("gate", "scale", "shift"):
        data.setdefault(f"{name}_arg", default_aux)
        data.setdefault(name, _auxiliary_view(auxiliary_backing, 0, config))
        data.setdefault(f"{name}_bias_arg", default_bias)
        data.setdefault(f"{name}_bias", _bias_view(bias_table, 0, config))

    if str(config["output_format"]) == "nvfp4":
        _, oracle_norm = _math_oracle(data, config)
        maximum = max(float(oracle_norm.abs().max().item()), 1e-12)
        output_scale = (448.0 * 6.0) / maximum
    else:
        output_scale = 0.0
    data["output_sf_scale"] = torch.tensor(
        [output_scale], dtype=torch.float32, device="cuda"
    )
    return data


def _output_layout(config: dict[str, Any]):
    import torch

    batch_size = int(config["batch_size"])
    num_rows = int(config["num_rows"])
    output_format = str(config["output_format"])
    if output_format == "bf16":
        norm_shape = (batch_size, num_rows, _HIDDEN_SIZE)
        norm_dtype = torch.bfloat16
        norm_bytes = batch_size * num_rows * _HIDDEN_SIZE * 2
        num_k_tiles = 1
    elif output_format == "nvfp4":
        norm_shape = (batch_size, num_rows, _HIDDEN_SIZE // 8)
        norm_dtype = torch.int32
        norm_bytes = batch_size * num_rows * (_HIDDEN_SIZE // 2)
        num_k_tiles = 48
    else:
        norm_shape = (batch_size, num_rows, _HIDDEN_SIZE // 4)
        norm_dtype = torch.int32
        norm_bytes = batch_size * num_rows * _HIDDEN_SIZE
        num_k_tiles = 24
    sf_shape = (batch_size, _ceil_div(num_rows, 128), num_k_tiles, 32, 4, 4)
    sf_size = batch_size * _ceil_div(num_rows, 128) * num_k_tiles * 512
    return norm_shape, norm_dtype, norm_bytes, sf_shape, sf_size


def _prepare_output(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    batch_size = int(config["batch_size"])
    num_rows = int(config["num_rows"])
    residual_size = batch_size * num_rows * _HIDDEN_SIZE
    norm_shape, norm_dtype, norm_bytes, sf_shape, sf_size = _output_layout(config)

    residual_backing = torch.empty(
        residual_size + _GUARD_ELEMENTS, dtype=torch.bfloat16, device="cuda"
    )
    residual_backing.fill_(_BF16_GUARD)
    residual = residual_backing[:residual_size].view(batch_size, num_rows, _HIDDEN_SIZE)

    if norm_dtype == torch.bfloat16:
        norm_elements = norm_bytes // 2
        norm_backing = torch.empty(
            norm_elements + _GUARD_ELEMENTS, dtype=torch.bfloat16, device="cuda"
        )
        norm_backing.fill_(_BF16_GUARD)
        norm_arg = norm_backing[:norm_elements]
        norm = norm_arg.view(norm_shape)
        norm_guard_size = norm_elements
    else:
        norm_backing = torch.full(
            (norm_bytes + _GUARD_ELEMENTS,),
            _SF_SENTINEL,
            dtype=torch.uint8,
            device="cuda",
        )
        norm_arg = norm_backing[:norm_bytes].view(torch.int32)
        norm = norm_arg.view(norm_shape)
        norm_guard_size = norm_bytes

    sf_backing = torch.full(
        (sf_size + _GUARD_ELEMENTS,), _SF_SENTINEL, dtype=torch.uint8, device="cuda"
    )
    sf_arg = sf_backing[:sf_size]
    sf = sf_arg.view(sf_shape)
    return {
        "residual": residual,
        "residual_arg": residual_backing[:residual_size],
        "residual_backing": residual_backing,
        "residual_size": residual_size,
        "norm": norm,
        "norm_arg": norm_arg,
        "norm_backing": norm_backing,
        "norm_guard_size": norm_guard_size,
        "sf": sf,
        "sf_arg": sf_arg,
        "sf_backing": sf_backing,
        "sf_size": sf_size,
        "pointers": (residual.data_ptr(), norm.data_ptr(), sf.data_ptr()),
        "shapes": (tuple(residual.shape), tuple(norm.shape), tuple(sf.shape)),
        "strides": (residual.stride(), norm.stride(), sf.stride()),
    }


def _tirx_args(data, output, config: dict[str, Any]) -> list[Any]:
    return [
        data["input_arg"],
        data["residual_arg"] if bool(config["has_residual"]) else data["input_arg"],
        data["gate_arg"],
        data["gate_bias_arg"],
        data["gamma"] if str(config["mode"]) == "grgb" else data["gate_bias_arg"],
        data["beta"] if str(config["mode"]) == "grgb" else data["gate_bias_arg"],
        data["scale_arg"],
        data["scale_bias_arg"],
        data["shift_arg"],
        data["shift_bias_arg"],
        output["residual_arg"],
        output["norm_arg"],
        output["sf_arg"],
        data["output_sf_scale"],
        data["input_sf_scale"],
        int(config["batch_size"]),
        int(config["num_rows"]),
        float(config.get("epsilon", _DEFAULT_EPSILON)),
        int(bool(config["has_residual"])),
    ]


def _launch_tirx(executable, data, output, config: dict[str, Any]):
    return executable(*_tirx_args(data, output, config))


@cache_backend_config
def _compiled_specialization(
    mode: str, output_format: str, use_input_sf_scale: bool, *, backend_config=None
):
    from tirx_kernels.runner import compile_kernel

    return compile_kernel(
        get_kernel(
            mode=mode,
            batch_size=1,
            num_rows=1,
            output_format=output_format,
            use_input_sf_scale=use_input_sf_scale,
            input_sf_scale=1.0,
            has_residual=True,
            destination_passing=False,
            auxiliary_ndim=3,
            bias_ndim=2,
            epsilon=_DEFAULT_EPSILON,
            backend_config=backend_config,
        ),
        backend_config=backend_config,
    )


def _flashinfer_module():
    import flashinfer.norm as flashinfer_norm

    return flashinfer_norm.get_norm_module()


def _launch_flashinfer(module, data, output, config: dict[str, Any]):
    mode = str(config["mode"])
    empty_bf16 = data["source_empty_bf16"]
    empty_f32 = data["source_empty_f32"]
    return module.fused_dit_layernorm(
        data["input"],
        data["residual"] if bool(config["has_residual"]) else empty_bf16,
        data["gate"] if mode in ("grgb", "grss") else empty_bf16,
        data["gate_bias"] if mode in ("grgb", "grss") else empty_f32,
        data["gamma"] if mode == "grgb" else empty_f32,
        data["beta"] if mode == "grgb" else empty_f32,
        data["scale"] if mode in ("rss", "grss") else empty_bf16,
        data["scale_bias"] if mode in ("rss", "grss") else empty_f32,
        data["shift"] if mode in ("rss", "grss") else empty_bf16,
        data["shift_bias"] if mode in ("rss", "grss") else empty_f32,
        output["residual"],
        output["norm"],
        output["sf"],
        data["output_sf_scale"],
        data["input_sf_scale"] if bool(config["use_input_sf_scale"]) else empty_f32,
        float(config.get("epsilon", _DEFAULT_EPSILON)),
        _mode_id(mode),
        _output_id(str(config["output_format"])),
    )


def _snapshot_inputs(data: dict[str, Any]) -> dict[str, Any]:
    return {
        name: data[name].clone()
        for name in (
            "input_backing",
            "residual_backing",
            "auxiliary_backing",
            "bias_backing",
            "gamma_backing",
            "beta_backing",
            "output_sf_scale",
            "input_sf_scale",
        )
    }


def _assert_inputs_unchanged(data: dict[str, Any], snapshot: dict[str, Any]) -> None:
    import torch

    for name, expected in snapshot.items():
        if not torch.equal(data[name], expected):
            count = int((data[name] != expected).sum().item())
            raise AssertionError(f"{name} was modified at {count} element(s)")


def _as_auxiliary_3d(value, config: dict[str, Any]):
    return value.reshape(
        int(config["batch_size"]), int(config["num_rows"]), _HIDDEN_SIZE
    )


def _math_oracle(data: dict[str, Any], config: dict[str, Any]):
    import torch

    mode = str(config["mode"])
    value = data["input"].float()
    residual = (
        data["residual"].float()
        if bool(config["has_residual"])
        else torch.zeros_like(value)
    )
    input_scale = (
        float(config["input_sf_scale"]) if bool(config["use_input_sf_scale"]) else 1.0
    )
    if mode in ("grgb", "grss"):
        gate = _as_auxiliary_3d(data["gate"], config).float()
        gate = gate + data["gate_bias"].reshape(-1, _HIDDEN_SIZE)[0].float()
        residual_fp32 = residual + value * (gate * input_scale)
    else:
        residual_fp32 = residual + value * input_scale

    mean = residual_fp32.mean(dim=-1, keepdim=True)
    mean_sq = residual_fp32.square().mean(dim=-1, keepdim=True)
    variance = torch.clamp_min(mean_sq - mean.square(), 0.0)
    normalized = (residual_fp32 - mean) * (variance + float(config["epsilon"])).rsqrt()
    if mode == "grgb":
        normalized = normalized * data["gamma"].float() + data["beta"].float()
    else:
        scale = _as_auxiliary_3d(data["scale"], config).float()
        shift = _as_auxiliary_3d(data["shift"], config).float()
        scale = scale + data["scale_bias"].reshape(-1, _HIDDEN_SIZE)[0].float()
        shift = shift + data["shift_bias"].reshape(-1, _HIDDEN_SIZE)[0].float()
        normalized = normalized * (1.0 + scale) + shift
    return residual_fp32.to(torch.bfloat16), normalized.to(torch.bfloat16)


def _logical_sf_bytes(sf, config: dict[str, Any]):
    import torch

    batch_size = int(config["batch_size"])
    num_rows = int(config["num_rows"])
    output_format = str(config["output_format"])
    columns = _HIDDEN_SIZE // (16 if output_format == "nvfp4" else 32)
    num_k_tiles = 48 if output_format == "nvfp4" else 24
    batches = torch.arange(batch_size, device="cuda", dtype=torch.int64)[:, None, None]
    rows = torch.arange(num_rows, device="cuda", dtype=torch.int64)[None, :, None]
    cols = torch.arange(columns, device="cuda", dtype=torch.int64)[None, None, :]
    offsets = (
        batches * (_ceil_div(num_rows, 128) * num_k_tiles * 512)
        + (rows // 128) * (num_k_tiles * 512)
        + (cols // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + (cols % 4)
    )
    return sf.reshape(-1)[offsets]


def _assert_outputs_match(
    actual: dict[str, Any],
    expected: dict[str, Any],
    config: dict[str, Any],
    *,
    name: str,
) -> None:
    import torch

    if not torch.equal(actual["residual"], expected["residual"]):
        count = int((actual["residual"] != expected["residual"]).sum().item())
        raise AssertionError(f"{name}: {count} residual BF16 values differ")
    if str(config["output_format"]) == "bf16":
        if not torch.allclose(actual["norm"], expected["norm"], rtol=1.6e-2, atol=1e-5):
            difference = (actual["norm"].float() - expected["norm"].float()).abs()
            count = int(
                (
                    ~torch.isclose(
                        actual["norm"], expected["norm"], rtol=1.6e-2, atol=1e-5
                    )
                )
                .sum()
                .item()
            )
            raise AssertionError(
                f"{name} BF16 norm: {count} values differ; "
                f"maximum absolute difference is {float(difference.max().item())}"
            )
        return
    actual_payload = actual["norm"].view(torch.uint8)
    expected_payload = expected["norm"].view(torch.uint8)
    if not torch.equal(actual_payload, expected_payload):
        count = int((actual_payload != expected_payload).sum().item())
        raise AssertionError(f"{name}: {count} packed quantization bytes differ")
    actual_sf = _logical_sf_bytes(actual["sf"], config)
    expected_sf = _logical_sf_bytes(expected["sf"], config)
    if not torch.equal(actual_sf, expected_sf):
        count = int((actual_sf != expected_sf).sum().item())
        raise AssertionError(f"{name}: {count} logical scale-factor bytes differ")


def _assert_output_integrity(output, config: dict[str, Any], *, name: str) -> None:
    import torch

    actual_pointers = (
        output["residual"].data_ptr(),
        output["norm"].data_ptr(),
        output["sf"].data_ptr(),
    )
    actual_shapes = (
        tuple(output["residual"].shape),
        tuple(output["norm"].shape),
        tuple(output["sf"].shape),
    )
    actual_strides = (
        output["residual"].stride(),
        output["norm"].stride(),
        output["sf"].stride(),
    )
    if actual_pointers != output["pointers"]:
        raise AssertionError(f"{name}: an output data pointer changed")
    if actual_shapes != output["shapes"] or actual_strides != output["strides"]:
        raise AssertionError(f"{name}: an output shape or stride changed")
    if not torch.all(
        output["residual_backing"][output["residual_size"] :] == _BF16_GUARD
    ):
        raise AssertionError(f"{name}: residual trailing guard was modified")
    norm_tail = output["norm_backing"][output["norm_guard_size"] :]
    norm_sentinel = _BF16_GUARD if norm_tail.dtype == torch.bfloat16 else _SF_SENTINEL
    if not torch.all(norm_tail == norm_sentinel):
        raise AssertionError(f"{name}: norm trailing guard was modified")
    if not torch.all(output["sf_backing"][output["sf_size"] :] == _SF_SENTINEL):
        raise AssertionError(f"{name}: scale-factor trailing guard was modified")

    output_format = str(config["output_format"])
    if output_format == "bf16":
        if not torch.all(output["sf_arg"] == _SF_SENTINEL):
            raise AssertionError(f"{name}: disabled scale-factor output was modified")
        return
    valid = _logical_sf_offsets(config)
    padding = torch.ones(output["sf_size"], dtype=torch.bool, device="cuda")
    padding[valid] = False
    if not torch.all(output["sf_arg"][padding] == _SF_SENTINEL):
        raise AssertionError(f"{name}: swizzled scale-factor padding was modified")


def _logical_sf_offsets(config: dict[str, Any]):
    import torch

    output_format = str(config["output_format"])
    columns = _HIDDEN_SIZE // (16 if output_format == "nvfp4" else 32)
    num_k_tiles = 48 if output_format == "nvfp4" else 24
    batch_size = int(config["batch_size"])
    num_rows = int(config["num_rows"])
    batches = torch.arange(batch_size, device="cuda", dtype=torch.int64)[:, None, None]
    rows = torch.arange(num_rows, device="cuda", dtype=torch.int64)[None, :, None]
    cols = torch.arange(columns, device="cuda", dtype=torch.int64)[None, None, :]
    return (
        batches * (_ceil_div(num_rows, 128) * num_k_tiles * 512)
        + (rows // 128) * (num_k_tiles * 512)
        + (cols // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + (cols % 4)
    ).reshape(-1)


def _public_call(api, data, output, config: dict[str, Any]):
    mode = str(config["mode"])
    common = {
        "epsilon": float(config["epsilon"]),
        "use_nvfp4": str(config["output_format"]) == "nvfp4",
        "use_mxfp8": str(config["output_format"]) == "mxfp8",
        "global_scaling_factor": (
            data["output_sf_scale"] if str(config["output_format"]) == "nvfp4" else None
        ),
        "input_global_scaling_factor": (
            data["input_sf_scale"] if bool(config["use_input_sf_scale"]) else None
        ),
    }
    if output is not None:
        common.update(
            residual_out=output["residual"],
            norm_out=output["norm"],
            sf_out=(output["sf"] if str(config["output_format"]) != "bf16" else None),
        )
    if mode == "grgb":
        return api(
            data["input"],
            data["residual"],
            data["gate"],
            data["gamma"],
            data["beta"],
            gate_bias=data["gate_bias"],
            **common,
        )
    if mode == "rss":
        return api(
            data["input"],
            data["scale"],
            data["shift"],
            residual=(data["residual"] if bool(config["has_residual"]) else None),
            scale_bias=data["scale_bias"],
            shift_bias=data["shift_bias"],
            **common,
        )
    return api(
        data["input"],
        data["residual"],
        data["gate"],
        data["scale"],
        data["shift"],
        gate_bias=data["gate_bias"],
        scale_bias=data["scale_bias"],
        shift_bias=data["shift_bias"],
        **common,
    )


def _check_public_wrappers(module, data, source_output, config: dict[str, Any]) -> None:
    import flashinfer.norm as flashinfer_norm

    mode = str(config["mode"])
    api = {
        "grgb": flashinfer_norm.fused_dit_gate_residual_layernorm_gamma_beta,
        "rss": flashinfer_norm.fused_dit_residual_layernorm_scale_shift,
        "grss": flashinfer_norm.fused_dit_gate_residual_layernorm_scale_shift,
    }[mode]
    captures: list[tuple[Any, ...]] = []

    class _TrackedNormModule:
        def __getattr__(self, name):
            return getattr(module, name)

        def fused_dit_layernorm(self, *args, **kwargs):
            captures.append(args)
            return module.fused_dit_layernorm(*args, **kwargs)

    original_get_norm_module = flashinfer_norm.get_norm_module
    flashinfer_norm.get_norm_module = lambda: _TrackedNormModule()
    try:
        auto_return = _public_call(api, data, None, config)
        destination = _prepare_output(config)
        destination_return = _public_call(api, data, destination, config)
    finally:
        flashinfer_norm.get_norm_module = original_get_norm_module

    if len(captures) != 2:
        raise AssertionError(
            f"public {mode} wrapper dispatched {len(captures)} low-level calls"
        )
    for index, returned in enumerate((auto_return, destination_return)):
        if (
            returned[0] is not captures[index][10]
            or returned[1] is not captures[index][11]
        ):
            raise AssertionError(
                f"public {mode} wrapper did not return its dispatched outputs"
            )
    if destination_return[0] is not destination["residual"]:
        raise AssertionError(f"public {mode} residual destination identity changed")
    if destination_return[1] is not destination["norm"]:
        raise AssertionError(f"public {mode} norm destination identity changed")

    auto_output = {
        "residual": auto_return[0],
        "norm": auto_return[1],
        "sf": captures[0][12],
    }
    _assert_outputs_match(
        auto_output, source_output, config, name=f"public {mode} auto"
    )
    _assert_outputs_match(
        destination, source_output, config, name=f"public {mode} destination"
    )
    _assert_output_integrity(destination, config, name=f"public {mode} destination")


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
