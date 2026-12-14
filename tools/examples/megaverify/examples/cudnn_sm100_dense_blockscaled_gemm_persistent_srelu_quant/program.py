# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Persistent SM100 block-scaled GEMM with sReLU, probability, and amax.

Upstream source:
``python/cudnn/gemm/cutedsl/dense/srelu/``
``dense_blockscaled_gemm_persistent_srelu_quant.py``.
"""

import heapq
from functools import cache
from itertools import combinations

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import cache_backend_config
from tirx_harness import megaverify as mk

R, W, ADD = mk.permission.R, mk.permission.W, mk.permission.ADD

_TRY_WAIT_TICKS = 10_000_000
_SMEM_CAPACITY = 232_448
_MAX_ACTIVE_CLUSTERS = {1: 148, 2: 74, 4: 33, 8: 15, 16: 7}
_SF_MODES = (("float8_e8m0fnu", 16), ("float8_e8m0fnu", 32), ("float8_e4m3fn", 16))
_C_DTYPES = ("float32", "float16", "bfloat16", "float8_e4m3fn", "float8_e5m2")
_D_DTYPES = ("float32", "float16", "bfloat16")
_MODE_KEYS = (
    "ab_dtype",
    "sf_dtype",
    "sf_vec_size",
    "c_dtype",
    "d_dtype",
    "a_major",
    "b_major",
    "c_major",
    "mma_tiler_mn",
    "cluster_shape_mn",
    "vector_f32",
    "L",
)
_SHORT_DTYPE = {
    "float4_e2m1fn": "f4",
    "bfloat16": "bf16",
    "float16": "f16",
    "float32": "f32",
    "float8_e4m3fn": "e4",
    "float8_e5m2": "e5",
    "float8_e8m0fnu": "e8",
}


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _align_up(value, alignment):
    return _ceil_div(value, alignment) * alignment


def _next_power_of_two(value):
    return 1 << (value - 1).bit_length()


def _dtype_bits(dtype):
    return {
        "float4_e2m1fn": 4,
        "float8_e4m3fn": 8,
        "float8_e5m2": 8,
        "float8_e8m0fnu": 8,
        "bfloat16": 16,
        "float16": 16,
        "float32": 32,
    }[dtype]


def _descriptor_base(ldo, sdo, swizzle):
    arrangement_type = {0: 0, 1: 6, 2: 4, 3: 2, 4: 1}[swizzle]
    value = 0
    value |= (ldo & 0x3FFF) << 16
    value |= (sdo & 0x3FFF) << 32
    value |= 1 << 46
    value |= (arrangement_type & 0x7) << 61
    return value & 0xFFFFFFFFFFFFFFFF


def _instruction_descriptor(M, N, ab_dtype, sf_dtype, a_major, b_major):
    """Fold the source SM100 block-scaled MMA descriptor fields."""
    if M not in (128, 256) or N not in (64, 128, 192, 256):
        raise ValueError(f"unsupported instruction shape {(M, N)}")
    sf_format = {"float8_e4m3fn": 0, "float8_e8m0fnu": 1}[sf_dtype]
    value = 0
    if ab_dtype in {"float4_e2m1fn", "float8_e5m2"}:
        value |= 1 << 7
        value |= 1 << 10
    if a_major == "m":
        value |= 1 << 15
    if b_major == "n":
        value |= 1 << 16
    value |= ((N >> 3) & 0x3F) << 17
    value |= (sf_format & 1) << 23
    value |= ((M >> 4) & 0x1F) << 24
    return value & 0xFFFFFFFF


def _descriptor_with_address(base, shared_address):
    base_value = txl.bitwise_or(
        txl.shift_left(txl.uint64(base >> 32), txl.uint64(32)), txl.uint64(base & 0xFFFFFFFF)
    )
    address_field = txl.cast(
        txl.bitwise_and(txl.shift_right(shared_address, txl.uint32(4)), txl.uint32(0x3FFF)),
        "uint64",
    )
    return txl.bitwise_or(base_value, address_field)


def _advance(state):
    state.advance()


def _try_wait_acquire(dst, barrier, phase):
    txl.ptx.mbarrier.try_wait.parity.acquire.cta.shared__cta.b64(
        dst, barrier, txl.cast(phase, "uint32")
    )


def _wait_plain(barrier, phase):
    ready = txl.local_scalar("uint32", init=txl.uint32(0))
    with txl.while_(ready == txl.uint32(0)):
        txl.ptx.mbarrier.try_wait.parity.shared.b64(
            ready, barrier, txl.cast(phase, "uint32"), txl.uint32(_TRY_WAIT_TICKS)
        )


def _wait_plain_if_needed(barrier, phase, speculative_ready):
    with txl.if_(speculative_ready == txl.uint32(0)):
        with txl.then_():
            _wait_plain(barrier, phase)


def _elected():
    elected_lane = txl.local_scalar("uint32")
    elected_pred = txl.local_scalar("uint32")
    txl.ptx.elect_sync(elected_lane, elected_pred, txl.uint32(0xFFFFFFFF))
    return elected_pred == txl.uint32(1)


def _issue_ptx_if(predicate, mnemonic, *args):
    with txl.if_(predicate):
        with txl.then_():
            txl.ptx[mnemonic](*args)


def _valid_mode(mode):
    tile_m, tile_n = mode["mma_tiler_mn"]
    cluster_m, cluster_n = mode["cluster_shape_mn"]
    if tile_m not in (128, 256) or tile_n not in (64, 128, 192, 256):
        return False
    if cluster_m not in (1, 2, 4) or cluster_n not in (1, 2, 4):
        return False
    if cluster_m * cluster_n > 16 or (tile_m == 256 and cluster_m % 2):
        return False
    if mode["ab_dtype"] == "float4_e2m1fn":
        if mode["a_major"] != "k" or mode["b_major"] != "k":
            return False
        if (mode["sf_dtype"], mode["sf_vec_size"]) not in _SF_MODES:
            return False
    else:
        if mode["a_major"] not in ("k", "m") or mode["b_major"] not in ("k", "n"):
            return False
        if (mode["sf_dtype"], mode["sf_vec_size"]) != ("float8_e8m0fnu", 32):
            return False
    return (
        mode["c_dtype"] in _C_DTYPES
        and mode["d_dtype"] in _D_DTYPES
        and mode["c_major"] == "n"
        and mode["L"] in (1, 2)
    )


def _mode_label(mode):
    tile_m, tile_n = mode["mma_tiler_mn"]
    cluster_m, cluster_n = mode["cluster_shape_mn"]
    return (
        f"{_SHORT_DTYPE[mode['ab_dtype']]}_{_SHORT_DTYPE[mode['sf_dtype']]}v{mode['sf_vec_size']}_"
        f"{_SHORT_DTYPE[mode['c_dtype']]}_{_SHORT_DTYPE[mode['d_dtype']]}_"
        f"{mode['a_major']}{mode['b_major']}_{mode['c_major']}_"
        f"t{tile_m}x{tile_n}_c{cluster_m}x{cluster_n}_"
        f"{'v' if mode['vector_f32'] else 's'}f32_l{mode['L']}"
    )


# Exact PASS rows from ``source_results/capability_matrix.json``.  Each row was
# compiled in an isolated process and matched the FP32 oracle on three launches.
# Keeping this frozen roster here prevents single-axis source probes from being
# accidentally expanded into an unverified Cartesian product.
_VERIFIED_PROBES = (
    (
        "anchor",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "input_float4_e2m1fn_float8_e8m0fnu_v16",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "input_float4_e2m1fn_float8_e8m0fnu_v32",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "input_float4_e2m1fn_float8_e4m3fn_v16",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e4m3fn",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "input_float8_e4m3fn_float8_e8m0fnu_v32",
        256,
        256,
        512,
        2,
        "float8_e4m3fn",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "m",
        "n",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "input_float8_e5m2_float8_e8m0fnu_v32",
        256,
        256,
        512,
        2,
        "float8_e5m2",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "m",
        "n",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "c_float16",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "float16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "c_float32",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "float32",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "c_float8_e4m3fn",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "float8_e4m3fn",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "c_float8_e5m2",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "float8_e5m2",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "d_float16",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "float16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "d_float32",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "float32",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "c_fp8e4_d_f32",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "float8_e4m3fn",
        "float32",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "c_f32_d_f16",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "float32",
        "float16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "c_f16_d_bf16",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "float16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "vector_f32_false",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        False,
    ),
    (
        "batch_l1",
        256,
        256,
        512,
        1,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "major_float8_e4m3fn_kk",
        256,
        256,
        512,
        2,
        "float8_e4m3fn",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "major_float8_e4m3fn_kn",
        256,
        256,
        512,
        2,
        "float8_e4m3fn",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "k",
        "n",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "major_float8_e4m3fn_mk",
        256,
        256,
        512,
        2,
        "float8_e4m3fn",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "m",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "major_float8_e4m3fn_mn_c_n",
        256,
        256,
        512,
        2,
        "float8_e4m3fn",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "m",
        "n",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "major_float8_e5m2_kk",
        256,
        256,
        512,
        2,
        "float8_e5m2",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "major_float8_e5m2_kn",
        256,
        256,
        512,
        2,
        "float8_e5m2",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "k",
        "n",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "major_float8_e5m2_mk",
        256,
        256,
        512,
        2,
        "float8_e5m2",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "m",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "major_float8_e5m2_mn_c_n",
        256,
        256,
        512,
        2,
        "float8_e5m2",
        "float8_e8m0fnu",
        32,
        "bfloat16",
        "bfloat16",
        "m",
        "n",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "tile_128x64",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        64,
        1,
        1,
        True,
    ),
    (
        "tile_128x128",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        128,
        1,
        1,
        True,
    ),
    (
        "tile_128x192",
        256,
        192,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        192,
        1,
        1,
        True,
    ),
    (
        "tile_128x256",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        1,
        1,
        True,
    ),
    (
        "tile_256x64",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        64,
        2,
        1,
        True,
    ),
    (
        "tile_256x128",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        128,
        2,
        1,
        True,
    ),
    (
        "tile_256x192",
        256,
        192,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        192,
        2,
        1,
        True,
    ),
    (
        "tile_256x256",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "cluster_cta1_1x1",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        1,
        1,
        True,
    ),
    (
        "cluster_cta1_1x2",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        1,
        2,
        True,
    ),
    (
        "cluster_cta1_1x4",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        1,
        4,
        True,
    ),
    (
        "cluster_cta1_2x1",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        2,
        1,
        True,
    ),
    (
        "cluster_cta1_2x2",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        2,
        2,
        True,
    ),
    (
        "cluster_cta1_2x4",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        2,
        4,
        True,
    ),
    (
        "cluster_cta1_4x1",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        4,
        1,
        True,
    ),
    (
        "cluster_cta1_4x2",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        4,
        2,
        True,
    ),
    (
        "cluster_cta1_4x4",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        256,
        4,
        4,
        True,
    ),
    (
        "cluster_cta2_2x1",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "cluster_cta2_2x2",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        2,
        True,
    ),
    (
        "cluster_cta2_2x4",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        4,
        True,
    ),
    (
        "cluster_cta2_4x1",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        4,
        1,
        True,
    ),
    (
        "cluster_cta2_4x2",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        4,
        2,
        True,
    ),
    (
        "cluster_cta2_4x4",
        256,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        4,
        4,
        True,
    ),
    (
        "tail_m",
        272,
        256,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "tail_n",
        256,
        272,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "tail_k",
        256,
        256,
        544,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "tail_mnk_l2",
        272,
        272,
        544,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        256,
        2,
        1,
        True,
    ),
    (
        "tail_cta1_n64",
        272,
        208,
        544,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        64,
        1,
        1,
        True,
    ),
    (
        "tail_cta2_n192",
        272,
        208,
        544,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        192,
        2,
        1,
        True,
    ),
    (
        "persistent_cta1",
        4096,
        512,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        128,
        128,
        1,
        1,
        True,
    ),
    (
        "persistent_cta2",
        4096,
        512,
        512,
        2,
        "float4_e2m1fn",
        "float8_e8m0fnu",
        16,
        "bfloat16",
        "bfloat16",
        "k",
        "k",
        "n",
        256,
        128,
        2,
        1,
        True,
    ),
)


def _probe_config(probe):
    (
        label,
        M,
        N,
        K_dim,
        L,
        ab_dtype,
        sf_dtype,
        sf_vec_size,
        c_dtype,
        d_dtype,
        a_major,
        b_major,
        c_major,
        tile_m,
        tile_n,
        cluster_m,
        cluster_n,
        vector_f32,
    ) = probe
    return {
        "label": f"source_{label}",
        "source_probe": label,
        "M": M,
        "N": N,
        "K": K_dim,
        "L": L,
        "alpha": 2.0 / 3.0,
        "ab_dtype": ab_dtype,
        "sf_dtype": sf_dtype,
        "sf_vec_size": sf_vec_size,
        "c_dtype": c_dtype,
        "d_dtype": d_dtype,
        "a_major": a_major,
        "b_major": b_major,
        "c_major": c_major,
        "mma_tiler_mn": (tile_m, tile_n),
        "cluster_shape_mn": (cluster_m, cluster_n),
        "vector_f32": vector_f32,
    }


@cache
def _verified_configs():
    return tuple(_probe_config(probe) for probe in _VERIFIED_PROBES)


def _verified_structure(mode):
    structural_keys = tuple(key for key in _MODE_KEYS if key != "L")
    return any(
        all(mode[key] == verified[key] for key in structural_keys)
        for verified in _verified_configs()
    )


def _pair_tokens(config):
    encoded = {key: repr(config[key]) for key in _MODE_KEYS}
    return frozenset(
        (left, encoded[left], right, encoded[right]) for left, right in combinations(_MODE_KEYS, 2)
    )


def _minimal_cover(candidates, token_fn):
    covers = [token_fn(mode) for mode in candidates]
    token_users = {}
    for index, tokens in enumerate(covers):
        for token in tokens:
            token_users.setdefault(token, []).append(index)
    uncovered = set(token_users)
    scores = [len(tokens) for tokens in covers]
    labels = [mode.get("label", _mode_label(mode)) for mode in candidates]
    heap = [(-score, labels[index], index) for index, score in enumerate(scores)]
    heapq.heapify(heap)
    selected = []
    while uncovered:
        while True:
            neg_score, _label, best = heapq.heappop(heap)
            if -neg_score == scores[best]:
                break
        if scores[best] == 0:
            raise AssertionError("structural coverage did not converge")
        selected.append(best)
        newly_covered = covers[best] & uncovered
        uncovered.difference_update(newly_covered)
        for token in newly_covered:
            for index in token_users[token]:
                scores[index] -= 1
                heapq.heappush(heap, (-scores[index], labels[index], index))
    counts = {}
    for index in selected:
        for token in covers[index]:
            counts[token] = counts.get(token, 0) + 1
    kept = []
    for index in reversed(selected):
        if all(counts[token] > 1 for token in covers[index]):
            for token in covers[index]:
                counts[token] -= 1
        else:
            kept.append(index)
    return [candidates[index] for index in reversed(kept)]


def _stage_parameters(mode):
    tile_m, tile_n = mode["mma_tiler_mn"]
    cta_group = tile_m // 128
    ab_bits = _dtype_bits(mode["ab_dtype"])
    c_bits = _dtype_bits(mode["c_dtype"])
    d_bits = _dtype_bits(mode["d_dtype"])
    k_tile = 256 if ab_bits == 4 else 128
    acc_stages = 1 if tile_n == 256 else 2
    a_stage = 128 * k_tile * ab_bits // 8
    b_stage = (tile_n // cta_group) * k_tile * ab_bits // 8
    sfa_stage = 128 * k_tile // mode["sf_vec_size"]
    sfb_stage = _align_up(tile_n, 128) * k_tile // mode["sf_vec_size"]
    c_stage = 128 * 32 * c_bits // 8
    d_stage = 128 * 32 * d_bits // 8
    ab_stage = a_stage + b_stage + sfa_stage + sfb_stage
    ab_stages = (_SMEM_CAPACITY - (1024 + 2 * c_stage + 2 * d_stage + 16)) // ab_stage
    c_offset = 1024
    d_offset = c_offset + 2 * c_stage
    a_offset = d_offset + 2 * d_stage
    b_offset = a_offset + ab_stages * a_stage
    sfa_offset = b_offset + ab_stages * b_stage
    sfb_offset = _align_up(sfa_offset + ab_stages * sfa_stage, 1024)
    amax_offset = _align_up(sfb_offset + ab_stages * sfb_stage, 1024)
    shared_bytes = _align_up(amax_offset + 16, 1024)
    return {
        "cta_group": cta_group,
        "k_tile": k_tile,
        "acc_stages": acc_stages,
        "ab_stages": ab_stages,
        "c_stages": 2,
        "d_stages": 2,
        "shared_bytes": shared_bytes,
    }


def _correctness_tokens(config):
    stages = _stage_parameters(config)
    tokens = set(_pair_tokens(config))
    tokens.add(
        (
            "stage_tuple",
            stages["acc_stages"],
            stages["ab_stages"],
            stages["c_stages"],
            stages["d_stages"],
            stages["shared_bytes"],
        )
    )
    source_probe = config["source_probe"]
    if source_probe == "anchor" or source_probe.startswith(("tail_", "persistent_")):
        tokens.add(("required_guard", source_probe))
    return frozenset(tokens)


def _correctness_configs():
    # Pairwise values, every stage tuple, and the frozen anchor/tail/persistent
    # guards are selected together, followed by reverse redundancy pruning.
    selected = _minimal_cover(_verified_configs(), _correctness_tokens)
    configs = []
    for selected_config in selected:
        config = dict(selected_config)
        config.pop("source_probe")
        configs.append(config)
    return sorted(configs, key=lambda config: config["label"])


def _performance_tokens(mode):
    stages = _stage_parameters(mode)
    return frozenset(
        {
            ("ab", mode["ab_dtype"]),
            ("sf", mode["sf_dtype"], mode["sf_vec_size"]),
            ("c", mode["c_dtype"]),
            ("d", mode["d_dtype"]),
            ("a_major", mode["a_major"]),
            ("b_major", mode["b_major"]),
            ("c_major", mode["c_major"]),
            ("cta_group", stages["cta_group"]),
            ("tile_n", mode["mma_tiler_mn"][1]),
            ("cluster", mode["cluster_shape_mn"]),
            ("mma", mode["ab_dtype"], mode["sf_dtype"], mode["sf_vec_size"]),
            ("store", mode["c_dtype"], mode["d_dtype"]),
            (
                "stages",
                stages["acc_stages"],
                stages["ab_stages"],
                stages["c_stages"],
                stages["d_stages"],
            ),
            ("amax", True),
        }
    )


def _benchmark_configs():
    # The independent PTX export proved vector_f32=true/false byte-identical,
    # so performance coverage keeps one representative (true) while CONFIGS
    # retain both correctness probes.
    unique_modes = {}
    for config in _verified_configs():
        if not config["vector_f32"]:
            continue
        key = tuple(config[name] for name in _MODE_KEYS if name != "L")
        unique_modes.setdefault(key, config)
    base_modes = tuple(sorted(unique_modes.values(), key=lambda config: config["label"]))
    representatives = _minimal_cover(base_modes, _performance_tokens)
    # Freeze one compact, deterministic instance roster after structural
    # representative selection. Every one of the 23 representatives remains
    # present, while seven extra rows cover small/large and L=1/L=2 boundaries.
    instances = {
        0: ((4096, 1), (8192, 1)),
        1: ((8192, 1),),
        2: ((1024, 1), (8192, 1)),
        3: ((1024, 1), (2048, 2), (4096, 1), (4096, 2), (8192, 2)),
        4: ((8192, 1),),
        5: ((4096, 2),),
        6: ((4096, 1),),
        7: ((1024, 2),),
        8: ((4096, 2),),
        9: ((8192, 1),),
        10: ((8192, 2),),
        11: ((8192, 2),),
        12: ((4096, 2),),
        13: ((4096, 1),),
        14: ((8192, 2),),
        15: ((4096, 2),),
        16: ((4096, 2),),
        17: ((2048, 2),),
        18: ((4096, 1),),
        19: ((4096, 1),),
        20: ((4096, 2),),
        21: ((4096, 2),),
        22: ((4096, 1), (8192, 2)),
    }
    assert len(representatives) == len(instances) == 23
    configs = []
    for index, base_mode in enumerate(representatives):
        for size, batch in instances[index]:
            mode = {**base_mode, "M": size, "N": size, "K": size, "L": batch}
            mode["label"] = f"perf{index:02d}_m{size}_n{size}_k{size}_l{batch}_{_mode_label(mode)}"
            mode.pop("source_probe")
            configs.append(mode)
    assert len(configs) == 30
    return sorted(configs, key=lambda config: config["label"])


KERNEL_META = {
    "name": "cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant",
    "category": "ported.cudnn",
    "runtime_cuda_archs": ["sm_100a", "sm_103a", "sm_107a"],
    "reference_requirements": (
        {
            "package": "nvidia-cudnn-frontend",
            "git": {
                "url": "https://github.com/NVIDIA/cudnn-frontend.git",
                "commit": "aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5",
            },
            "import": "cudnn",
        },
        {"package": "nvidia-cutlass-dsl", "specifier": "==4.8.0.dev0", "import": "cutlass"},
    ),
}

CONFIGS = _correctness_configs()
BENCH_CONFIGS = _benchmark_configs()


@cache_backend_config
def _make_kernel(
    M,
    N,
    K_dim,
    L,
    ab_dtype,
    sf_dtype,
    sf_vec_size,
    c_dtype,
    d_dtype,
    a_major,
    b_major,
    c_major,
    mma_tiler_mn,
    cluster_shape_mn,
    vector_f32,
    *,
    backend_config=None,
):
    if ab_dtype == "uint8":
        raise ValueError("the non-running uint8 packed-FP4 alias is not supported")
    if sf_dtype == "int8":
        sf_dtype = "float8_e8m0fnu"
    mma_tiler_mn = tuple(mma_tiler_mn)
    cluster_shape_mn = tuple(cluster_shape_mn)
    mode = {
        "ab_dtype": ab_dtype,
        "sf_dtype": sf_dtype,
        "sf_vec_size": sf_vec_size,
        "c_dtype": c_dtype,
        "d_dtype": d_dtype,
        "a_major": a_major,
        "b_major": b_major,
        "c_major": c_major,
        "mma_tiler_mn": mma_tiler_mn,
        "cluster_shape_mn": cluster_shape_mn,
        "vector_f32": vector_f32,
        "L": L,
    }
    if min(M, N, K_dim, L) <= 0:
        raise ValueError("M/N/K/L must be positive")
    if not _valid_mode(mode):
        raise ValueError(f"unsupported source specialization: {_mode_label(mode)}")
    if not _verified_structure(mode):
        raise ValueError(
            f"source specialization was not independently verified: {_mode_label(mode)}"
        )
    ab_bits = _dtype_bits(ab_dtype)
    c_bits = _dtype_bits(c_dtype)
    d_bits = _dtype_bits(d_dtype)
    if (M if a_major == "m" else K_dim) % (128 // ab_bits):
        raise ValueError("A's contiguous dimension must be 16-byte aligned")
    if (N if b_major == "n" else K_dim) % (128 // ab_bits):
        raise ValueError("B's contiguous dimension must be 16-byte aligned")
    if (M if c_major == "m" else N) % (128 // c_bits):
        raise ValueError("C's contiguous dimension must be 16-byte aligned")
    if (M if c_major == "m" else N) % (128 // d_bits):
        raise ValueError("D's contiguous dimension must be 16-byte aligned")

    tile_m, n_tile = mma_tiler_mn
    cta_group = tile_m // 128
    cta_m = 128
    b_rows = n_tile // cta_group
    cluster_m, cluster_n = cluster_shape_mn
    cluster_size = cluster_m * cluster_n
    cluster_m_groups = cluster_m // cta_group
    k_tile = 256 if ab_dtype == "float4_e2m1fn" else 128
    k_tiles = _ceil_div(K_dim, k_tile)
    m_tiles = _ceil_div(M, cta_m)
    n_tiles = _ceil_div(N, n_tile)
    cluster_m_tiles = _ceil_div(m_tiles, cluster_m)
    cluster_n_tiles = _ceil_div(n_tiles, cluster_n)
    cluster_work = cluster_m_tiles * cluster_n_tiles * L
    num_clusters = min(cluster_work, _MAX_ACTIVE_CLUSTERS[cluster_size])
    acc_stages = 1 if n_tile == 256 else 2
    c_stages = 2
    d_stages = 2
    epi_n = 32
    epilogue_subtiles = n_tile // epi_n
    a_stage_bytes = cta_m * k_tile * ab_bits // 8
    b_stage_bytes = b_rows * k_tile * ab_bits // 8
    sfa_stage_bytes = cta_m * k_tile // sf_vec_size
    # The source SFB layout is padded to a whole 128-column scale tile.
    # This padding participates in both SMEM allocation and mbarrier bytes.
    sfb_stage_bytes = _align_up(n_tile, 128) * k_tile // sf_vec_size
    ab_stage_bytes = a_stage_bytes + b_stage_bytes + sfa_stage_bytes + sfb_stage_bytes
    c_stage_bytes = cta_m * epi_n * c_bits // 8
    d_stage_bytes = cta_m * epi_n * d_bits // 8
    ab_stages = (
        _SMEM_CAPACITY - (1024 + c_stages * c_stage_bytes + d_stages * d_stage_bytes + 16)
    ) // ab_stage_bytes
    if ab_stages <= 0:
        raise ValueError("source stage heuristic exceeds SM100 shared-memory capacity")

    ab_full_offset = 0
    ab_empty_offset = ab_full_offset + ab_stages * 8
    acc_full_offset = ab_empty_offset + ab_stages * 8
    acc_empty_offset = acc_full_offset + acc_stages * 8
    tmem_dealloc_offset = acc_empty_offset + acc_stages * 8
    tmem_ptr_offset = tmem_dealloc_offset + 8
    c_offset = 1024
    d_offset = c_offset + c_stages * c_stage_bytes
    a_offset = d_offset + d_stages * d_stage_bytes
    b_offset = a_offset + ab_stages * a_stage_bytes
    sfa_offset = b_offset + ab_stages * b_stage_bytes
    sfb_offset = _align_up(sfa_offset + ab_stages * sfa_stage_bytes, 1024)
    sfb_storage_stage_bytes = sfb_stage_bytes
    amax_offset = _align_up(sfb_offset + ab_stages * sfb_storage_stage_bytes, 1024)
    shared_bytes = _align_up(amax_offset + 16, 1024)
    if shared_bytes > _SMEM_CAPACITY:
        raise ValueError(f"dynamic shared memory {shared_bytes} exceeds {_SMEM_CAPACITY}")

    ab_empty_arrivals = cluster_n + cluster_m_groups - 1
    acc_empty_arrivals = 4 * cta_group
    tmem_columns = 512
    tma_cache_hint = 0
    entry_max_registers = None

    def mn_smem_parameters(major_size):
        major_bits = major_size * ab_bits
        if ab_bits == 32 and major_bits % 1024 == 0:
            # MN_SW128_32B: S<2, 5, 2>, exposed to TMA as the
            # 128-byte-atom/32-byte-base swizzle.
            swizzle, chunk, sdo = 4, 32, 32
        elif major_bits % 1024 == 0:
            swizzle, chunk, sdo = 3, 1024 // ab_bits, 64
        elif major_bits % 512 == 0:
            swizzle, chunk, sdo = 2, 512 // ab_bits, 32
        elif major_bits % 256 == 0:
            swizzle, chunk, sdo = 1, 256 // ab_bits, 16
        else:
            raise ValueError("MN-major input tile must contain a 32-byte swizzle atom")
        copies = major_size // chunk
        ldo = 0 if copies == 1 else chunk * k_tile * (ab_bits // 8) // 16
        return swizzle, chunk, copies, ldo, sdo

    if a_major == "m":
        a_swizzle, a_chunk, a_copies, a_ldo, a_sdo = mn_smem_parameters(cta_m)
    else:
        a_swizzle, a_chunk, a_copies, a_ldo, a_sdo = 3, cta_m, 1, 1, 64
    if b_major == "n":
        b_swizzle, b_chunk, b_copies, b_ldo, b_sdo = mn_smem_parameters(b_rows)
    else:
        b_swizzle, b_chunk, b_copies, b_ldo, b_sdo = 3, b_rows, 1, 1, 64
    a_cluster_piece = (k_tile if a_major == "m" else cta_m) // cluster_n
    b_cluster_piece = (k_tile if b_major == "n" else b_rows) // cluster_m_groups
    a_piece_bytes = a_stage_bytes // (a_copies * cluster_n)
    b_piece_bytes = b_stage_bytes // (b_copies * cluster_m_groups)
    num_tma_load_bytes = ab_stage_bytes * cta_group

    a_desc_base = _descriptor_base(ldo=a_ldo, sdo=a_sdo, swizzle=a_swizzle)
    b_desc_base = _descriptor_base(ldo=b_ldo, sdo=b_sdo, swizzle=b_swizzle)
    sf_desc_base = _descriptor_base(ldo=1, sdo=8, swizzle=0)
    instr_desc = _instruction_descriptor(tile_m, n_tile, ab_dtype, sf_dtype, a_major, b_major)
    acc_columns = acc_stages * n_tile
    sfa_tmem_column = acc_columns
    sfa_chunks = sfa_stage_bytes // 512
    sfb_chunks = sfb_stage_bytes // 512
    sfb_tmem_column = sfa_tmem_column + sfa_chunks * 4
    if sfb_tmem_column + sfb_chunks * 4 > 512:
        raise ValueError("source TMEM scale regions exceed 512 columns")
    sf_k_box = k_tile // (4 * sf_vec_size)
    sfa_piece_values = 256 * sf_k_box // cluster_n
    sfb_n_box = _ceil_div(n_tile, 128)
    sfb_piece_values = 256 * sf_k_box * sfb_n_box // cluster_m_groups

    def prepare_host(params):
        a = params["a"]
        b = params["b"]
        sfa = params["sfa"]
        sfb = params["sfb"]
        c = params["c"]
        d = params["d"]
        a_map = txl.stack_alloca("tensormap", 1)
        b_map = txl.stack_alloca("tensormap", 1)
        sfa_map = txl.stack_alloca("tensormap", 1)
        sfb_map = txl.stack_alloca("tensormap", 1)
        c_map = txl.stack_alloca("tensormap", 1)
        d_map = txl.stack_alloca("tensormap", 1)

        def encode(descriptor, dtype, rank, data, *fields):
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled", descriptor, dtype, rank, data, *fields
            )

        a_contiguous_bytes = (M if a_major == "m" else K_dim) * ab_bits // 8
        b_contiguous_bytes = (N if b_major == "n" else K_dim) * ab_bits // 8
        if a_major == "m":
            a_fields = (
                M,
                K_dim,
                L,
                a_contiguous_bytes,
                M * K_dim * ab_bits // 8,
                a_chunk,
                a_cluster_piece,
                1,
            )
        else:
            a_fields = (
                K_dim,
                M,
                L,
                a_contiguous_bytes,
                M * K_dim * ab_bits // 8,
                k_tile,
                a_cluster_piece,
                1,
            )
        if b_major == "n":
            b_fields = (
                N,
                K_dim,
                L,
                b_contiguous_bytes,
                N * K_dim * ab_bits // 8,
                b_chunk,
                b_cluster_piece,
                1,
            )
        else:
            b_fields = (
                K_dim,
                N,
                L,
                b_contiguous_bytes,
                N * K_dim * ab_bits // 8,
                k_tile,
                b_cluster_piece,
                1,
            )
        tensor_tail = (1, 1, 1, 0, a_swizzle, 2, 0)
        if ab_dtype == "float4_e2m1fn":
            tensor_tail += (13,)
        encode(a_map, ab_dtype, 3, a.data, *a_fields, *tensor_tail)
        tensor_tail = (1, 1, 1, 0, b_swizzle, 2, 0)
        if ab_dtype == "float4_e2m1fn":
            tensor_tail += (13,)
        encode(b_map, ab_dtype, 3, b.data, *b_fields, *tensor_tail)

        sf_k_groups = _ceil_div(K_dim, 4 * sf_vec_size)
        sf_m_groups = _ceil_div(M, 128)
        sf_n_groups = _ceil_div(N, 128)
        sfa_box_0 = min(256, sfa_piece_values)
        sfa_box_1 = sfa_piece_values // sfa_box_0
        encode(
            sfa_map,
            "uint16",
            4,
            sfa.data,
            256,
            sf_k_groups,
            sf_m_groups,
            L,
            512,
            sf_k_groups * 512,
            sf_m_groups * sf_k_groups * 512,
            sfa_box_0,
            sfa_box_1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            2,
            0,
        )
        sfb_box_0 = min(256, sfb_piece_values)
        sfb_remaining = sfb_piece_values // sfb_box_0
        sfb_box_1 = min(sf_k_box, sfb_remaining)
        sfb_box_2 = sfb_remaining // sfb_box_1
        encode(
            sfb_map,
            "uint16",
            4,
            sfb.data,
            256,
            sf_k_groups,
            sf_n_groups,
            L,
            512,
            sf_k_groups * 512,
            sf_n_groups * sf_k_groups * 512,
            sfb_box_0,
            sfb_box_1,
            sfb_box_2,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            2,
            0,
        )

        def encode_output(descriptor, tensor, dtype, bits):
            element_bytes = bits // 8
            contiguous_bytes = N * element_bytes
            batch_bytes = M * N * element_bytes
            fields = (N, M, L, contiguous_bytes, batch_bytes, epi_n, cta_m, 1)
            row_bytes = epi_n * element_bytes
            swizzle = 3 if row_bytes >= 128 else 2 if row_bytes >= 64 else 1
            encode(descriptor, dtype, 3, tensor.data, *fields, 1, 1, 1, 0, swizzle, 2, 0)

        encode_output(c_map, c, c_dtype, c_bits)
        encode_output(d_map, d, d_dtype, d_bits)
        return a_map, b_map, sfa_map, sfb_map, c_map, d_map

    def kernel(a, b, sfa, sfb, c, d, prob, amax, alpha):
        host = prepare_host(
            {
                "a": a,
                "b": b,
                "sfa": sfa,
                "sfb": sfb,
                "c": c,
                "d": d,
                "prob": prob,
                "amax": amax,
                "alpha": alpha,
            }
        )
        txl.device_entry(
            launch=txl.cuda.LaunchConfig(
                block=6 * 32,
                grid=(cluster_m, cluster_n, num_clusters),
                cluster=[cluster_m, cluster_n],
                preferred_cluster=[cluster_m, cluster_n],
            ),
            kernel_attrs=txl.cuda.KernelAttributes(max_registers_per_thread=entry_max_registers),
            backend_config=backend_config,
        )

        del a, b, sfa, sfb, c, d
        a_map, b_map, sfa_map, sfb_map, c_map, d_map = host
        if entry_max_registers is None:
            _block_x, _block_y, cluster_work_id = txl.cta_id()
        else:
            _block_x, _block_y, cluster_work_id = txl.cta_id()
        cluster_x_scope, cluster_y_scope = (
            txl.cuda.cluster_cta_id("x"),
            txl.cuda.cluster_cta_id("y"),
        )
        del _block_x, _block_y, cluster_x_scope, cluster_y_scope
        cluster_rank = txl.local_scalar("int32", init=txl.cuda.mov_sreg(32, "cluster_ctarank"))
        cluster_x = txl.local_scalar("int32", init=cluster_rank & (cluster_m - 1))
        cluster_y = txl.local_scalar("int32", init=cluster_rank >> (cluster_m.bit_length() - 1))
        cta_v = cluster_x % cta_group
        leader_cta = cta_v == 0
        cluster_m_group = cluster_x // cta_group
        pair_leader_x = cluster_m_group * cta_group
        leader_rank = pair_leader_x + cluster_m * cluster_y
        warp = txl.warp_id()
        lane = txl.lane_id()

        roles = txl.specialize(chain_dispatch=True)
        epilogue_role = roles.role("epilogue", warps=[0, 1, 2, 3])
        mma_role = roles.role("mma", warps=[4])
        tma_role = roles.role("tma", warps=[5])

        smem = txl.alloc_tensor((shared_bytes,), "uint8", scope="shared.dyn", align=1024)
        protocol_pool = txl.smem_pool(base=smem)
        ab_full_bar = txl.TMABar(protocol_pool, ab_stages)
        ab_empty_bar = txl.TCGen05Bar(protocol_pool, ab_stages)
        acc_full_bar = txl.TCGen05Bar(protocol_pool, acc_stages)
        acc_empty_bar = txl.MBarrier(protocol_pool, acc_stages)
        if protocol_pool.bytes != tmem_dealloc_offset:
            raise AssertionError("protocol storage offsets changed")
        tmem_dealloc = protocol_pool.alloc((1,), "uint64", align=8)
        tmem_slot = protocol_pool.alloc((1,), "uint32", align=4)
        if protocol_pool.bytes != tmem_ptr_offset + 4:
            raise AssertionError("protocol storage header changed")

        with tma_role:
            txl.ptx.prefetch.tensormap(txl.address_of(a_map))
            txl.ptx.prefetch.tensormap(txl.address_of(b_map))
            txl.ptx.prefetch.tensormap(txl.address_of(sfa_map))
            txl.ptx.prefetch.tensormap(txl.address_of(sfb_map))
            txl.ptx.prefetch.tensormap(txl.address_of(c_map))
            txl.ptx.prefetch.tensormap(txl.address_of(d_map))

        with txl.if_(warp == 0):
            with txl.then_():
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, ab_stages) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                ab_full_bar.ptr_to([stage]), txl.uint32(1)
                            )
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, ab_stages) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                ab_empty_bar.ptr_to([stage]), txl.uint32(ab_empty_arrivals)
                            )
        with txl.if_(warp == 0):
            with txl.then_():
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, acc_stages) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                acc_full_bar.ptr_to([stage]), txl.uint32(1)
                            )
                with txl.if_(_elected()):
                    with txl.then_():
                        with txl.unroll(0, acc_stages) as stage:
                            txl.ptx.mbarrier.init.shared.b64(
                                acc_empty_bar.ptr_to([stage]), txl.uint32(acc_empty_arrivals)
                            )
        if cta_group == 2:
            with txl.if_(warp == 0):
                with txl.then_():
                    with txl.if_(_elected()):
                        with txl.then_():
                            txl.ptx.mbarrier.init.shared.b64(
                                tmem_dealloc.ptr_to([0]), txl.uint32(32)
                            )
            txl.ptx.fence.mbarrier_init.release.cluster()

        txl.ptx.fence.mbarrier_init.release.cluster()
        if cluster_size > 1:
            txl.ptx.barrier.cluster.arrive.relaxed()

        smem_base = txl.local_scalar("uint32")
        txl.assign(smem_base, txl.cuda.cvta_generic_to_shared(smem.ptr_to([0])))
        tmem_slot_addr = txl.uniform(smem_base + txl.uint32(tmem_ptr_offset))
        cluster_smem_u64 = txl.local_scalar("uint64")
        txl.ptx.cvta.to.shared__cluster.u64(cluster_smem_u64, smem.ptr_to([0]))
        cluster_smem = txl.local_scalar("uint32", init=txl.cast(cluster_smem_u64, "uint32"))
        a_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(a_desc_base, smem_base + a_offset)
        )
        b_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(b_desc_base, smem_base + b_offset)
        )
        sfa_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(sf_desc_base, smem_base + sfa_offset)
        )
        sfb_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(sf_desc_base, smem_base + sfb_offset)
        )

        a_mcast_mask = txl.local_scalar("uint32", init=txl.uint32(0))
        for peer_n in range(cluster_n):
            txl.assign(
                a_mcast_mask,
                txl.bitwise_or(
                    a_mcast_mask,
                    txl.uint32(1) << txl.cast(cluster_x + cluster_m * peer_n, "uint32"),
                ),
            )
        b_mcast_mask = txl.local_scalar("uint32", init=txl.uint32(0))
        for peer_group in range(cluster_m_groups):
            peer_x = cta_v + cta_group * peer_group
            txl.assign(
                b_mcast_mask,
                txl.bitwise_or(
                    b_mcast_mask,
                    txl.uint32(1) << txl.cast(peer_x + cluster_m * cluster_y, "uint32"),
                ),
            )
        ab_consumer_mask = txl.local_scalar("uint32", init=txl.uint32(0))
        for pair_v in range(cta_group):
            for peer_n in range(cluster_n):
                txl.assign(
                    ab_consumer_mask,
                    txl.bitwise_or(
                        ab_consumer_mask,
                        txl.uint32(1)
                        << txl.cast(pair_leader_x + pair_v + cluster_m * peer_n, "uint32"),
                    ),
                )
            for peer_group in range(cluster_m_groups):
                peer_x = pair_v + cta_group * peer_group
                txl.assign(
                    ab_consumer_mask,
                    txl.bitwise_or(
                        ab_consumer_mask,
                        txl.uint32(1) << txl.cast(peer_x + cluster_m * cluster_y, "uint32"),
                    ),
                )
        acc_producer_mask = txl.local_scalar(
            "uint32", init=txl.uint32((1 << cta_group) - 1) << txl.cast(leader_rank, "uint32")
        )
        ab_full_leader = ab_full_bar.remote_view(leader_rank)
        acc_empty_leader = acc_empty_bar.remote_view(leader_rank)
        launcher = mk.link()
        ab_full = mk.link(mk.contracts.Mbarrier, ab_full_bar,
                                  remote=leader_rank if cta_group == 2 else None,
                                  domain="cluster" if cluster_size > 1 else "cta")
        ab_empty = mk.link(mk.contracts.Mbarrier, ab_empty_bar, cta_group=cta_group,
                                   cta_mask=ab_consumer_mask if cluster_size > 1 else None)
        acc_full = mk.link(mk.contracts.Mbarrier, acc_full_bar, cta_group=cta_group,
                                   cta_mask=acc_producer_mask if cluster_size > 1 else None)
        acc_empty = mk.link(mk.contracts.Mbarrier, acc_empty_bar,
                                    remote=leader_rank if cta_group == 2 else None)
        def ordinal(work):
            return (work - cluster_work_id) // num_clusters

        def acc_item(work):
            return ordinal(work) * cluster_size + leader_rank

        def ab_slot(stage, own=W, ctas=None):
            return tuple(own(smem[base + stage * size:base + (stage + 1) * size], ctas=ctas)
                         for base, size in ((a_offset, a_stage_bytes), (b_offset, b_stage_bytes),
                                            (sfa_offset, sfa_stage_bytes), (sfb_offset, sfb_stage_bytes)))

        def load_pieces(stage):
            pieces = ()
            for copy in range(a_copies):
                offset = a_offset + stage * a_stage_bytes + copy * (a_stage_bytes // a_copies) + cluster_y * a_piece_bytes
                for peer_n in range(cluster_n):
                    peer = cluster_x + cluster_m * peer_n
                    pieces += (W(smem[offset:offset + a_piece_bytes], ctas=(peer, peer + 1)),)
            for copy in range(b_copies):
                offset = b_offset + stage * b_stage_bytes + copy * (b_stage_bytes // b_copies) + cluster_m_group * b_piece_bytes
                for peer_group in range(cluster_m_groups):
                    peer = cta_v + cta_group * peer_group + cluster_m * cluster_y
                    pieces += (W(smem[offset:offset + b_piece_bytes], ctas=(peer, peer + 1)),)
            offset = sfa_offset + stage * sfa_stage_bytes + cluster_y * (sfa_stage_bytes // cluster_n)
            for peer_n in range(cluster_n):
                peer = cluster_x + cluster_m * peer_n
                pieces += (W(smem[offset:offset + sfa_stage_bytes // cluster_n], ctas=(peer, peer + 1)),)
            offset = sfb_offset + stage * sfb_stage_bytes + cluster_m_group * (sfb_stage_bytes // cluster_m_groups)
            for peer_group in range(cluster_m_groups):
                peer = cta_v + cta_group * peer_group + cluster_m * cluster_y
                pieces += (W(smem[offset:offset + sfb_stage_bytes // cluster_m_groups], ctas=(peer, peer + 1)),)
            return pieces

        def input_regions(tile_m_idx, tile_n_idx, batch_idx, count, y=cluster_y, v=cta_v, m_group=cluster_m_group,
                          on=True):
            # on=False names no bytes: only the issuing lane holds the TMA source windows.
            def span(lo, hi):
                return (lo, txl.if_then_else(on, hi, lo))
            regions = ()
            batch = (batch_idx, batch_idx + 1)
            for copy in range(a_copies):
                if a_major == "m":
                    row = tile_m_idx * cta_m + copy * a_chunk
                    k = count * k_tile + y * a_cluster_piece
                    bounds = (span(row, row + a_chunk), (k, k + a_cluster_piece))
                else:
                    row = tile_m_idx * cta_m + y * a_cluster_piece
                    k = count * k_tile
                    bounds = (span(k, k + k_tile), (row, row + a_cluster_piece))
                regions += (R((a_map, *bounds, batch)),)
            for copy in range(b_copies):
                if b_major == "n":
                    row = tile_n_idx * n_tile + v * b_rows + copy * b_chunk
                    k = count * k_tile + m_group * b_cluster_piece
                    bounds = (span(row, row + b_chunk), (k, k + b_cluster_piece))
                else:
                    row = tile_n_idx * n_tile + v * b_rows + m_group * b_cluster_piece
                    k = count * k_tile
                    bounds = (span(k, k + k_tile), (row, row + b_cluster_piece))
                regions += (R((b_map, *bounds, batch)),)
            linear_a = y * sfa_piece_values
            a0 = linear_a % 256
            a1 = count * sf_k_box + linear_a // 256
            a_width = min(256, sfa_piece_values)
            regions += (R((sfa_map, span(a0, a0 + a_width),
                           (a1, a1 + sfa_piece_values // a_width), (tile_m_idx, tile_m_idx + 1), batch)),)
            linear_b = m_group * sfb_piece_values
            b0 = linear_b % 256
            b1 = count * sf_k_box + (linear_b // 256) % sf_k_box
            b2 = tile_n_idx * n_tile // 128 + (linear_b // 256) // sf_k_box
            b_width = min(256, sfb_piece_values)
            b_height = min(sf_k_box, sfb_piece_values // b_width)
            regions += (R((sfb_map, span(b0, b0 + b_width), (b1, b1 + b_height),
                           (b2, b2 + sfb_piece_values // (b_width * b_height)), batch)),)
            return regions

        def scale_columns(own, ctas=None, row_lo=0, row_hi=128, on=True):
            # on=False names no bytes. The last work item's accumulator commit also completes the scale copies
            # and the MMAs that read them, so the scales leave the MMA Tile with that commit.
            def cols(lo, hi):
                return (lo, txl.if_then_else(on, hi, lo))
            return (own((tmem_slot, row_lo, row_hi, *cols(sfa_tmem_column, sfa_tmem_column + sfa_chunks * 4)),
                        ctas=ctas),
                    own((tmem_slot, row_lo, row_hi, *cols(sfb_tmem_column, sfb_tmem_column + sfb_chunks * 4)),
                        ctas=ctas))

        def last_work(work):
            return work + num_clusters >= cluster_work

        def output_windows(tile_m_idx, tile_n_idx, batch_idx):
            m = (txl.min(tile_m_idx * cta_m, M), txl.min((tile_m_idx + 1) * cta_m, M))
            n = (txl.min(tile_n_idx * n_tile, N), txl.min((tile_n_idx + 1) * n_tile, N))
            bounds = ((m, n) if c_major == "m" else (n, m)) + ((batch_idx, batch_idx + 1),)
            return (W((c_map, *bounds)), W((d_map, *bounds)))

        def acc_permissions(stage, own=W, ctas=None, row_lo=0, row_hi=128):
            return own((tmem_slot, row_lo, row_hi, stage * n_tile, (stage + 1) * n_tile), ctas=ctas)

        def output_storage():
            return (W(smem[amax_offset:amax_offset + 16]),
                    W(smem[c_offset:c_offset + c_stages * c_stage_bytes]),
                    W(smem[d_offset:d_offset + d_stages * d_stage_bytes]))

        for stage in range(ab_stages):
            mk.give(ab_empty, stage - ab_stages, at=(stage, 1), completion="init",
                        owns=ab_slot(stage, ctas=(0, cluster_size)))
        for stage in range(acc_stages):
            mk.give(acc_empty, (stage - acc_stages) * cluster_size + leader_rank, at=(stage, 1), completion="init",
                        owns=acc_permissions(stage, ctas=(leader_rank, leader_rank + cta_group) if cta_group == 2 else None))

        if cluster_size > 1:
            txl.ptx.barrier.cluster.wait()
        else:
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(192))

        def scheduler_coords(work):
            cluster_m_idx = work % cluster_m_tiles
            quotient = work // cluster_m_tiles
            cluster_n_idx = quotient % cluster_n_tiles
            batch_idx = quotient // cluster_n_tiles
            tile_m_idx = cluster_m_idx * cluster_m + cluster_x
            tile_n_idx = cluster_n_idx * cluster_n + cluster_y
            return tile_m_idx, tile_n_idx, batch_idx

        def advance_work(work):
            txl.assign(work, work + num_clusters)

        # TMEM allocation is published through one physical 160-thread
        # barrier instruction shared by the four epilogue warps and the MMA
        # warp.  Keeping the arrival at one PC is required by synccheck and is
        # equivalent to the source's named-barrier-2 rendezvous.
        with txl.if_(warp < txl.uint32(5)):
            with txl.then_():
                with txl.if_(warp == 0):
                    with txl.then_():
                        txl.ptx[
                            "tcgen05.alloc.cta_group::"
                            + str(cta_group)
                            + ".sync.aligned.shared::cta.b32"
                        ](tmem_slot_addr, txl.uint32(tmem_columns))
                txl.ptx.bar.sync(txl.uint32(2), txl.uint32(160))

        with tma_role:
            tma_state = txl.PipelineState(ab_stages, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            count = txl.local_scalar("int32")
            speculative = txl.local_scalar("uint32")
            with txl.while_(work < cluster_work):
                tile_m_idx, tile_n_idx, batch_idx = scheduler_coords(work)
                txl.assign(count, 0)
                txl.assign(speculative, txl.uint32(1))
                with txl.while_(count < k_tiles):
                    with mk.task("load_inputs", (ordinal(work), count, cluster_rank)):
                        item = ordinal(work) * k_tiles + count
                        pieces = load_pieces(tma_state.stage)
                        inputs = input_regions(tile_m_idx, tile_n_idx, batch_idx, count, on=lane == 0)
                        mk.take(ab_empty, item - ab_stages, at=(tma_state.stage, tma_state.phase), owns=pieces)
                        mk.take(launcher, item, owns=inputs)
                        if k_tiles:
                            if ab_stages:

                                a_elected = _elected()
                                for copy in range(a_copies):
                                    a_coord_m = tile_m_idx * cta_m
                                    a_coord_k = count * k_tile
                                    if a_major == "m":
                                        a_coord_m = a_coord_m + copy * a_chunk
                                        a_coord_k = a_coord_k + cluster_y * a_cluster_piece
                                    else:
                                        a_coord_m = a_coord_m + cluster_y * a_cluster_piece
                                    a_coord_0 = a_coord_m if a_major == "m" else a_coord_k
                                    a_coord_1 = a_coord_k if a_major == "m" else a_coord_m
                                    a_smem_offset = (
                                        a_offset
                                        + tma_state.stage * a_stage_bytes
                                        + copy * (a_stage_bytes // a_copies)
                                        + cluster_y * a_piece_bytes
                                    )
                                    if cta_group == 1 and cluster_n == 1:
                                        _issue_ptx_if(
                                            a_elected,
                                            "cp.async.bulk.tensor.3d.shared::cta.global.tile"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint",
                                            smem.ptr_to([a_smem_offset]),
                                            txl.address_of(a_map),
                                            txl.cast(a_coord_0, "int32"),
                                            txl.cast(a_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_bar.ptr_to([tma_state.stage]),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    elif cta_group == 1:
                                        _issue_ptx_if(
                                            a_elected,
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.multicast::cluster"
                                            ".L2::cache_hint",
                                            cluster_smem + a_smem_offset,
                                            txl.address_of(a_map),
                                            txl.cast(a_coord_0, "int32"),
                                            txl.cast(a_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_bar.ptr_to([tma_state.stage]),
                                            txl.cast(a_mcast_mask, "uint16"),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    elif cluster_n == 1:
                                        _issue_ptx_if(
                                            a_elected,
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2",
                                            cluster_smem + a_smem_offset,
                                            txl.address_of(a_map),
                                            txl.cast(a_coord_0, "int32"),
                                            txl.cast(a_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_leader.ptr_to([tma_state.stage]),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    else:
                                        _issue_ptx_if(
                                            a_elected,
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.multicast::cluster"
                                            ".L2::cache_hint.cta_group::2",
                                            cluster_smem + a_smem_offset,
                                            txl.address_of(a_map),
                                            txl.cast(a_coord_0, "int32"),
                                            txl.cast(a_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_leader.ptr_to([tma_state.stage]),
                                            txl.cast(a_mcast_mask, "uint16"),
                                            txl.uint64(tma_cache_hint),
                                        )

                                b_elected = _elected()
                                for copy in range(b_copies):
                                    b_coord_n = tile_n_idx * n_tile + cta_v * b_rows
                                    b_coord_k = count * k_tile
                                    if b_major == "n":
                                        b_coord_n = b_coord_n + copy * b_chunk
                                        b_coord_k = b_coord_k + cluster_m_group * b_cluster_piece
                                    else:
                                        b_coord_n = b_coord_n + cluster_m_group * b_cluster_piece
                                    b_coord_0 = b_coord_n if b_major == "n" else b_coord_k
                                    b_coord_1 = b_coord_k if b_major == "n" else b_coord_n
                                    b_smem_offset = (
                                        b_offset
                                        + tma_state.stage * b_stage_bytes
                                        + copy * (b_stage_bytes // b_copies)
                                        + cluster_m_group * b_piece_bytes
                                    )
                                    if cta_group == 1 and cluster_m_groups == 1:
                                        _issue_ptx_if(
                                            b_elected,
                                            "cp.async.bulk.tensor.3d.shared::cta.global.tile"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint",
                                            smem.ptr_to([b_smem_offset]),
                                            txl.address_of(b_map),
                                            txl.cast(b_coord_0, "int32"),
                                            txl.cast(b_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_bar.ptr_to([tma_state.stage]),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    elif cta_group == 1:
                                        _issue_ptx_if(
                                            b_elected,
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.multicast::cluster"
                                            ".L2::cache_hint",
                                            cluster_smem + b_smem_offset,
                                            txl.address_of(b_map),
                                            txl.cast(b_coord_0, "int32"),
                                            txl.cast(b_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_bar.ptr_to([tma_state.stage]),
                                            txl.cast(b_mcast_mask, "uint16"),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    elif cluster_m_groups == 1:
                                        _issue_ptx_if(
                                            b_elected,
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2",
                                            cluster_smem + b_smem_offset,
                                            txl.address_of(b_map),
                                            txl.cast(b_coord_0, "int32"),
                                            txl.cast(b_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_leader.ptr_to([tma_state.stage]),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    else:
                                        _issue_ptx_if(
                                            b_elected,
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.multicast::cluster"
                                            ".L2::cache_hint.cta_group::2",
                                            cluster_smem + b_smem_offset,
                                            txl.address_of(b_map),
                                            txl.cast(b_coord_0, "int32"),
                                            txl.cast(b_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_leader.ptr_to([tma_state.stage]),
                                            txl.cast(b_mcast_mask, "uint16"),
                                            txl.uint64(tma_cache_hint),
                                        )

                                sfa_linear = cluster_y * sfa_piece_values
                                sfa_coord_0 = sfa_linear % 256
                                sfa_coord_1 = count * sf_k_box + sfa_linear // 256
                                sfa_smem_offset = (
                                    sfa_offset
                                    + tma_state.stage * sfa_stage_bytes
                                    + cluster_y * (sfa_stage_bytes // cluster_n)
                                )
                                sfa_elected = _elected()
                                if cta_group == 1 and cluster_n == 1:
                                    _issue_ptx_if(
                                        sfa_elected,
                                        "cp.async.bulk.tensor.4d.shared::cta.global.tile"
                                        ".mbarrier::complete_tx::bytes.L2::cache_hint",
                                        smem.ptr_to([sfa_smem_offset]),
                                        txl.address_of(sfa_map),
                                        txl.cast(sfa_coord_0, "int32"),
                                        txl.cast(sfa_coord_1, "int32"),
                                        txl.cast(tile_m_idx, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        ab_full_bar.ptr_to([tma_state.stage]),
                                        txl.uint64(tma_cache_hint),
                                    )
                                elif cta_group == 1:
                                    _issue_ptx_if(
                                        sfa_elected,
                                        "cp.async.bulk.tensor.4d.shared::cluster.global.tile"
                                        ".mbarrier::complete_tx::bytes.multicast::cluster"
                                        ".L2::cache_hint",
                                        cluster_smem + sfa_smem_offset,
                                        txl.address_of(sfa_map),
                                        txl.cast(sfa_coord_0, "int32"),
                                        txl.cast(sfa_coord_1, "int32"),
                                        txl.cast(tile_m_idx, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        ab_full_bar.ptr_to([tma_state.stage]),
                                        txl.cast(a_mcast_mask, "uint16"),
                                        txl.uint64(tma_cache_hint),
                                    )
                                elif cluster_n == 1:
                                    _issue_ptx_if(
                                        sfa_elected,
                                        "cp.async.bulk.tensor.4d.shared::cluster.global.tile"
                                        ".mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2",
                                        cluster_smem + sfa_smem_offset,
                                        txl.address_of(sfa_map),
                                        txl.cast(sfa_coord_0, "int32"),
                                        txl.cast(sfa_coord_1, "int32"),
                                        txl.cast(tile_m_idx, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        ab_full_leader.ptr_to([tma_state.stage]),
                                        txl.uint64(tma_cache_hint),
                                    )
                                else:
                                    _issue_ptx_if(
                                        sfa_elected,
                                        "cp.async.bulk.tensor.4d.shared::cluster.global.tile"
                                        ".mbarrier::complete_tx::bytes.multicast::cluster"
                                        ".L2::cache_hint.cta_group::2",
                                        cluster_smem + sfa_smem_offset,
                                        txl.address_of(sfa_map),
                                        txl.cast(sfa_coord_0, "int32"),
                                        txl.cast(sfa_coord_1, "int32"),
                                        txl.cast(tile_m_idx, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        ab_full_leader.ptr_to([tma_state.stage]),
                                        txl.cast(a_mcast_mask, "uint16"),
                                        txl.uint64(tma_cache_hint),
                                    )

                                sfb_linear = cluster_m_group * sfb_piece_values
                                sfb_coord_0 = sfb_linear % 256
                                sfb_quotient = sfb_linear // 256
                                sfb_coord_1 = count * sf_k_box + sfb_quotient % sf_k_box
                                # SFB is globally blocked in 128-column units.  N64
                                # and N192 tiles can start halfway through a scale
                                # block; the TMEM shift below selects that half.
                                sfb_global_block = tile_n_idx * n_tile // 128
                                sfb_coord_2 = sfb_global_block + sfb_quotient // sf_k_box
                                sfb_smem_offset = (
                                    sfb_offset
                                    + tma_state.stage * sfb_stage_bytes
                                    + cluster_m_group * (sfb_stage_bytes // cluster_m_groups)
                                )
                                sfb_elected = _elected()
                                if cta_group == 1 and cluster_m_groups == 1:
                                    _issue_ptx_if(
                                        sfb_elected,
                                        "cp.async.bulk.tensor.4d.shared::cta.global.tile"
                                        ".mbarrier::complete_tx::bytes.L2::cache_hint",
                                        smem.ptr_to([sfb_smem_offset]),
                                        txl.address_of(sfb_map),
                                        txl.cast(sfb_coord_0, "int32"),
                                        txl.cast(sfb_coord_1, "int32"),
                                        txl.cast(sfb_coord_2, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        ab_full_bar.ptr_to([tma_state.stage]),
                                        txl.uint64(tma_cache_hint),
                                    )
                                elif cta_group == 1:
                                    _issue_ptx_if(
                                        sfb_elected,
                                        "cp.async.bulk.tensor.4d.shared::cluster.global.tile"
                                        ".mbarrier::complete_tx::bytes.multicast::cluster"
                                        ".L2::cache_hint",
                                        cluster_smem + sfb_smem_offset,
                                        txl.address_of(sfb_map),
                                        txl.cast(sfb_coord_0, "int32"),
                                        txl.cast(sfb_coord_1, "int32"),
                                        txl.cast(sfb_coord_2, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        ab_full_bar.ptr_to([tma_state.stage]),
                                        txl.cast(b_mcast_mask, "uint16"),
                                        txl.uint64(tma_cache_hint),
                                    )
                                elif cluster_m_groups == 1:
                                    _issue_ptx_if(
                                        sfb_elected,
                                        "cp.async.bulk.tensor.4d.shared::cluster.global.tile"
                                        ".mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2",
                                        cluster_smem + sfb_smem_offset,
                                        txl.address_of(sfb_map),
                                        txl.cast(sfb_coord_0, "int32"),
                                        txl.cast(sfb_coord_1, "int32"),
                                        txl.cast(sfb_coord_2, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        ab_full_leader.ptr_to([tma_state.stage]),
                                        txl.uint64(tma_cache_hint),
                                    )
                                else:
                                    _issue_ptx_if(
                                        sfb_elected,
                                        "cp.async.bulk.tensor.4d.shared::cluster.global.tile"
                                        ".mbarrier::complete_tx::bytes.multicast::cluster"
                                        ".L2::cache_hint.cta_group::2",
                                        cluster_smem + sfb_smem_offset,
                                        txl.address_of(sfb_map),
                                        txl.cast(sfb_coord_0, "int32"),
                                        txl.cast(sfb_coord_1, "int32"),
                                        txl.cast(sfb_coord_2, "int32"),
                                        txl.cast(batch_idx, "int32"),
                                        ab_full_leader.ptr_to([tma_state.stage]),
                                        txl.cast(b_mcast_mask, "uint16"),
                                        txl.uint64(tma_cache_hint),
                                    )
                        # The input windows are read-only: this task keeps them to the end of the launch.
                        with txl.if_(_elected()), txl.then_():
                            with txl.if_(leader_cta):
                                with txl.then_():
                                    mk.give(ab_full, item, at=(tma_state.stage, tma_state.phase ^ 1),
                                                owns=pieces, completion="target", tx=num_tma_load_bytes)
                                with txl.else_():
                                    mk.give(ab_full, item, at=(tma_state.stage, tma_state.phase ^ 1),
                                                owns=pieces, completion="target")
                    _advance(tma_state)
                    txl.assign(count, count + 1)
                    txl.assign(speculative, txl.uint32(1))
                advance_work(work)
            with txl.unroll(0, ab_stages) as unused_stage:
                _wait_plain(ab_empty_bar.ptr_to([tma_state.stage]), tma_state.phase)
                _advance(tma_state)
            del unused_stage

        with mma_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot_addr)
            mma_state = txl.PipelineState(ab_stages, phase=0)
            acc_state = txl.PipelineState(acc_stages, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            count = txl.local_scalar("int32")
            speculative = txl.local_scalar("uint32")
            accumulate = txl.local_scalar("uint32")
            with txl.while_(work < cluster_work):
                _tile_m_idx, tile_n_idx, _batch_idx = scheduler_coords(work)
                with mk.task("mma_output", leader_rank):
                    txl.assign(count, 0)
                    txl.assign(speculative, txl.uint32(1))
                    with txl.if_(leader_cta):
                        with txl.then_():
                            mk.take(acc_empty, acc_item(work) - acc_stages * cluster_size,
                                        at=(acc_state.stage, acc_state.phase),
                                        owns=acc_permissions(acc_state.stage, ctas=(leader_rank, leader_rank + cta_group)))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                            scales = scale_columns(W, ctas=(leader_rank, leader_rank + cta_group))
                            with txl.if_(work == cluster_work_id), txl.then_():
                                mk.take(launcher, 0, owns=scales)
                    txl.assign(accumulate, txl.uint32(0))
                    with txl.while_(count < k_tiles):
                        with txl.if_(leader_cta):
                            with txl.then_():
                                k_item = ordinal(work) * k_tiles + count
                                mk.take(ab_full, k_item, at=(mma_state.stage, mma_state.phase),
                                            owns=ab_slot(mma_state.stage, R, (leader_rank, leader_rank + cta_group)))
                                for sf_chunk in range(sfa_chunks):
                                    with txl.if_(_elected()):
                                        with txl.then_():
                                            txl.ptx[
                                                "tcgen05.cp.cta_group::"
                                                + str(cta_group)
                                                + ".32x128b.warpx4"
                                            ](
                                                txl.cast(
                                                    tmem_base + sfa_tmem_column + sf_chunk * 4, "uint32"
                                                ),
                                                sfa_descriptor
                                                + txl.cast(
                                                    mma_state.stage * (sfa_stage_bytes // 16)
                                                    + sf_chunk * 32,
                                                    "uint64",
                                                ),
                                            )
                                for sf_chunk in range(sfb_chunks):
                                    sfb_shared_chunk = (
                                        sf_chunk % sfb_n_box
                                    ) * sf_k_box + sf_chunk // sfb_n_box
                                    with txl.if_(_elected()):
                                        with txl.then_():
                                            txl.ptx[
                                                "tcgen05.cp.cta_group::"
                                                + str(cta_group)
                                                + ".32x128b.warpx4"
                                            ](
                                                txl.cast(
                                                    tmem_base + sfb_tmem_column + sf_chunk * 4, "uint32"
                                                ),
                                                sfb_descriptor
                                                + txl.cast(
                                                    mma_state.stage * (sfb_stage_bytes // 16)
                                                    + sfb_shared_chunk * 32,
                                                    "uint64",
                                                ),
                                            )
                                for kblock in range(4):
                                    if sf_vec_size == 16:
                                        sfa_scale_offset = kblock * 4
                                        sfb_scale_offset = kblock * 4 * sfb_n_box
                                        sf_selector = 0
                                    elif ab_dtype == "float4_e2m1fn":
                                        sfa_scale_offset = (kblock // 2) * 4
                                        sfb_scale_offset = (kblock // 2) * 4 * sfb_n_box
                                        sf_selector = (kblock % 2) * 0x80000000
                                    else:
                                        sfa_scale_offset = 0
                                        sfb_scale_offset = 0
                                        sf_selector = kblock * 0x40000000
                                    sfb_tile_shift = 0
                                    if n_tile in (64, 192):
                                        sfb_tile_shift = (tile_n_idx % 2) * 2
                                    sfa_tmem_addr = txl.cast(
                                        tmem_base
                                        + sfa_tmem_column
                                        + sfa_scale_offset
                                        + txl.uint32(sf_selector),
                                        "uint32",
                                    )
                                    sfb_tmem_addr = txl.cast(
                                        tmem_base
                                        + sfb_tmem_column
                                        + sfb_tile_shift
                                        + sfb_scale_offset
                                        + txl.uint32(sf_selector),
                                        "uint32",
                                    )
                                    runtime_instr_desc = txl.bitwise_and(
                                        txl.uint32(instr_desc), txl.uint32(0x9FFFFFCF)
                                    )
                                    runtime_instr_desc = txl.bitwise_or(
                                        runtime_instr_desc,
                                        txl.bitwise_and(
                                            txl.shift_right(sfa_tmem_addr, txl.uint32(1)),
                                            txl.uint32(0x60000000),
                                        ),
                                    )
                                    runtime_instr_desc = txl.bitwise_or(
                                        runtime_instr_desc,
                                        txl.bitwise_and(
                                            txl.shift_right(sfb_tmem_addr, txl.uint32(26)), txl.uint32(0x30)
                                        ),
                                    )
                                    with txl.if_(_elected()):
                                        with txl.then_():
                                            mma_kind = (
                                                "mxf4nvf4"
                                                if ab_dtype == "float4_e2m1fn"
                                                else "mxf8f6f4"
                                            )
                                            a_kblock = (
                                                2 if a_major == "k" else a_chunk * 32 * ab_bits // 128
                                            )
                                            b_kblock = (
                                                2 if b_major == "k" else b_chunk * 32 * ab_bits // 128
                                            )
                                            txl.ptx[
                                                "tcgen05.mma.cta_group::"
                                                + str(cta_group)
                                                + ".kind::"
                                                + mma_kind
                                                + ".block_scale.block"
                                                + str(sf_vec_size)
                                            ](
                                                txl.cast(tmem_base + acc_state.stage * n_tile, "uint32"),
                                                a_descriptor
                                                + txl.cast(
                                                    mma_state.stage * (a_stage_bytes // 16)
                                                    + kblock * a_kblock,
                                                    "uint64",
                                                ),
                                                b_descriptor
                                                + txl.cast(
                                                    mma_state.stage * (b_stage_bytes // 16)
                                                    + kblock * b_kblock,
                                                    "uint64",
                                                ),
                                                runtime_instr_desc,
                                                sfa_tmem_addr,
                                                sfb_tmem_addr,
                                                txl.ptx.pred(txl.cast(accumulate, "bool")),
                                            )
                                    txl.assign(accumulate, txl.uint32(1))
                                with txl.if_(_elected()):
                                    with txl.then_():
                                        mk.give(ab_empty, k_item, at=(mma_state.stage, mma_state.phase),
                                                    owns=ab_slot(mma_state.stage, W, (leader_rank, leader_rank + cta_group)),
                                                    completion="tcgen05")
                        _advance(mma_state)
                        txl.assign(count, count + 1)
                        txl.assign(speculative, txl.uint32(1))
                    with txl.if_(leader_cta):
                        with txl.then_():
                            with txl.if_(_elected()):
                                with txl.then_():
                                    mk.give(acc_full, acc_item(work), at=(acc_state.stage, acc_state.phase ^ 1),
                                                owns=(acc_permissions(acc_state.stage, ctas=(leader_rank, leader_rank + cta_group)),
                                                      *scale_columns(W, ctas=(leader_rank, leader_rank + cta_group),
                                                                     on=last_work(work))),
                                                completion="tcgen05")
                _advance(acc_state)
                advance_work(work)
            with txl.if_(leader_cta):
                with txl.then_():
                    for _ in range(acc_stages - 1):
                        _advance(acc_state)
                    _wait_plain(acc_empty_bar.ptr_to([acc_state.stage]), acc_state.phase)

        with epilogue_role:
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot_addr)
            acc_state = txl.PipelineState(acc_stages, phase=0)
            work = txl.local_scalar("int32", init=cluster_work_id)
            executed_tiles = txl.local_scalar("int32", init=0)

            values = txl.alloc_local((32,), "float32")
            absolute_values = txl.alloc_local((32,), "float32")
            maxima = txl.alloc_local((11,), "float32")
            c_words = txl.alloc_local((32,), "uint32")
            d_words = txl.alloc_local((32,), "uint32")
            c_pairs = txl.alloc_local((16,), "uint16")
            d_pairs = txl.alloc_local((16,), "uint16")
            c_wide = txl.alloc_local((16,), "uint64")
            d_wide = txl.alloc_local((16,), "uint64")
            c_offsets = txl.alloc_local((8,), "int32")
            d_offsets = txl.alloc_local((8,), "int32")
            tile_amax = txl.local_scalar("float32")
            warp_amax = txl.local_scalar("float32")
            prob_value = txl.local_scalar("float32")

            def load_accumulator(subtile):
                tmem_load_addr = txl.local_scalar(
                    "uint32",
                    init=tmem_base + (warp << 21) + acc_state.stage * n_tile + subtile * epi_n,
                )
                txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                    *[values[index] for index in range(32)], tmem_load_addr
                )

            def multiply_pair(dst0, dst1, left0, left1, right0, right1):
                packed = txl.local_scalar("uint64")
                txl.ptx.mul.rn.f32x2(
                    packed, txl.cuda.make_float2(left0, left1), txl.cuda.make_float2(right0, right1)
                )
                txl.ptx.mov.b64(dst0, dst1, packed)

            def apply_alpha():
                for index in range(0, 32, 2):
                    multiply_pair(
                        values[index],
                        values[index + 1],
                        values[index],
                        values[index + 1],
                        alpha,
                        alpha,
                    )

            def pack_output(dtype, source_values, words, pairs, wide):
                if dtype == "float32":
                    for index in range(16):
                        txl.assign(
                            wide[index],
                            txl.cuda.make_float2(
                                source_values[index * 2], source_values[index * 2 + 1]
                            ),
                        )
                elif dtype in {"float16", "bfloat16"}:
                    for index in range(16):
                        if dtype == "float16":
                            txl.ptx.cvt.rn.f16x2.f32(
                                words[index], source_values[index * 2 + 1], source_values[index * 2]
                            )
                        else:
                            txl.ptx.cvt.rn.bf16x2.f32(
                                words[index], source_values[index * 2 + 1], source_values[index * 2]
                            )
                else:
                    for index in range(16):
                        if dtype == "float8_e4m3fn":
                            txl.ptx.cvt.rn.satfinite.e4m3x2.f32(
                                pairs[index], source_values[index * 2 + 1], source_values[index * 2]
                            )
                        else:
                            txl.ptx.cvt.rn.satfinite.e5m2x2.f32(
                                pairs[index], source_values[index * 2 + 1], source_values[index * 2]
                            )
                    for index in range(8):
                        txl.assign(
                            words[index],
                            txl.bitwise_or(
                                txl.cast(pairs[index * 2], "uint32"),
                                txl.shift_left(
                                    txl.cast(pairs[index * 2 + 1], "uint32"), txl.uint32(16)
                                ),
                            ),
                        )

            def stage_output(dtype, bits, words, wide, offsets, region_offset, stage, stage_bytes):
                row_bytes = epi_n * bits // 8
                word_count = epi_n * bits // 32
                vector_count = row_bytes // 16
                # The dynamic arena's fixed base preserves every admitted row
                # alignment, so apply the vector swizzle directly to the
                # arena-relative row offset.
                row_offset = txl.local_scalar(
                    "uint32",
                    init=region_offset
                    + stage * stage_bytes
                    + warp * (32 * row_bytes)
                    + lane * row_bytes,
                )
                swizzle_vector = txl.local_scalar(
                    "uint32",
                    init=txl.bitwise_and(
                        txl.shift_right(row_offset, txl.uint32(7)), txl.uint32(vector_count - 1)
                    ),
                )
                for vector in range(vector_count):
                    vector_offset = txl.shift_left(
                        txl.bitwise_xor(txl.uint32(vector), swizzle_vector), txl.uint32(4)
                    )
                    if dtype == "float32":
                        txl.assign(
                            offsets[vector],
                            txl.cast(txl.bitwise_or(row_offset, vector_offset), "int32"),
                        )
                    else:
                        txl.assign(
                            offsets[vector],
                            txl.cast(txl.bitwise_xor(row_offset, vector_offset), "int32"),
                        )
                if dtype == "float32":
                    for vector in range(vector_count):
                        txl.ptx["st.shared.v2.b64"](
                            smem.ptr_to([offsets[vector]]), wide[vector * 2], wide[vector * 2 + 1]
                        )
                else:
                    for vector in range(word_count // 4):
                        txl.ptx.st.shared.v4.b32(
                            smem.ptr_to([offsets[vector]]),
                            words[vector * 4],
                            words[vector * 4 + 1],
                            words[vector * 4 + 2],
                            words[vector * 4 + 3],
                        )

            def tma_store_output(map_ptr, region_offset, stage, stage_bytes, subtile):
                txl.ptx[
                    "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                ](
                    txl.address_of(map_ptr),
                    txl.cast(tile_n_idx * n_tile + subtile * epi_n, "int32"),
                    txl.cast(tile_m_idx * cta_m, "int32"),
                    txl.cast(batch_idx, "int32"),
                    smem.ptr_to([region_offset + stage * stage_bytes]),
                    txl.uint64(tma_cache_hint),
                )

            def apply_srelu_and_amax():
                for index in range(32):
                    txl.ptx.max.f32(values[index], values[index], txl.float32(0.0))
                for index in range(0, 32, 2):
                    multiply_pair(
                        values[index],
                        values[index + 1],
                        values[index],
                        values[index + 1],
                        values[index],
                        values[index + 1],
                    )
                for index in range(0, 32, 2):
                    multiply_pair(
                        values[index],
                        values[index + 1],
                        values[index],
                        values[index + 1],
                        prob_value,
                        prob_value,
                    )
                for index in range(32):
                    txl.ptx.abs.f32(absolute_values[index], values[index])

                # Fixed 17-instruction max.NaN tree for the source's 32-value
                # vector reduction, followed by one non-NaN running fmax.
                for index in range(10):
                    txl.ptx.max.NaN.f32(
                        maxima[index],
                        absolute_values[index * 3],
                        absolute_values[index * 3 + 1],
                        absolute_values[index * 3 + 2],
                    )
                txl.ptx.max.NaN.f32(
                    maxima[10], absolute_values[30], absolute_values[31], txl.float32(0.0)
                )
                for index in range(3):
                    txl.ptx.max.NaN.f32(
                        maxima[index],
                        maxima[index * 3],
                        maxima[index * 3 + 1],
                        maxima[index * 3 + 2],
                    )
                txl.ptx.max.NaN.f32(maxima[3], maxima[9], maxima[10], txl.float32(0.0))
                txl.ptx.max.NaN.f32(maxima[0], maxima[0], maxima[1], maxima[2])
                txl.ptx.max.NaN.f32(tile_amax, maxima[0], maxima[3], tile_amax)

            with txl.while_(work < cluster_work):
                tile_m_idx, tile_n_idx, batch_idx = scheduler_coords(work)
                with mk.task("srelu_output", 0):
                    final_scales = scale_columns(R, None, warp * 32, (warp + 1) * 32, on=last_work(work))
                    mk.take(acc_full, acc_item(work), at=(acc_state.stage, acc_state.phase),
                                owns=(acc_permissions(acc_state.stage, R, row_lo=warp * 32, row_hi=(warp + 1) * 32),
                                      *final_scales))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    mk.give(launcher, 0, owns=final_scales)
                    outputs = output_windows(tile_m_idx, tile_n_idx, batch_idx)
                    # The TMA store ring stays in this Tile until the final bulk wait.
                    with txl.if_(work == cluster_work_id), txl.then_():
                        mk.take(launcher, 0, owns=output_storage())
                    row = tile_m_idx * cta_m + warp * 32 + lane
                    prob_lo = batch_idx * (m_tiles * cta_m) + txl.min(row, M)
                    prob_hi = batch_idx * (m_tiles * cta_m) + txl.min(row + 1, M)
                    per_lane = (R(prob[prob_lo:prob_hi]),)
                    mk.take(launcher, ordinal(work), owns=outputs + per_lane)
                    txl.assign(tile_amax, txl.float32(0.0))
                    global_row = tile_m_idx * cta_m + warp * 32 + lane
                    prob_offset = batch_idx * (m_tiles * cta_m) + global_row
                    txl.assign(prob_value, txl.float32(0.0))
                    with txl.if_(global_row < M):
                        with txl.then_():
                            txl.ptx.ld.global_.b32(prob_value, prob.ptr_to([prob_offset]))
                    subtile = txl.local_scalar("int32", init=0)
                    with txl.while_(subtile < epilogue_subtiles):
                        linear_subtile = executed_tiles * epilogue_subtiles + subtile
                        c_stage = txl.bitwise_and(linear_subtile, txl.int32(1))
                        d_stage = txl.bitwise_and(linear_subtile, txl.int32(1))

                        load_accumulator(subtile)
                        apply_alpha()

                        # C is converted and stored before sReLU; the FP32 values
                        # remain live and are the sole input to D.
                        pack_output(c_dtype, values, c_words, c_pairs, c_wide)
                        stage_output(
                            c_dtype,
                            c_bits,
                            c_words,
                            c_wide,
                            c_offsets,
                            c_offset,
                            c_stage,
                            c_stage_bytes,
                        )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                        with txl.if_((warp == 0) & (lane == 0)):
                            with txl.then_():
                                tma_store_output(c_map, c_offset, c_stage, c_stage_bytes, subtile)
                                txl.ptx.cp.async_.bulk.commit_group()
                                txl.ptx.cp.async_.bulk.wait_group.read(c_stages - 1)
                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))

                        apply_srelu_and_amax()
                        pack_output(d_dtype, values, d_words, d_pairs, d_wide)
                        stage_output(
                            d_dtype,
                            d_bits,
                            d_words,
                            d_wide,
                            d_offsets,
                            d_offset,
                            d_stage,
                            d_stage_bytes,
                        )
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                        with txl.if_((warp == 0) & (lane == 0)):
                            with txl.then_():
                                tma_store_output(d_map, d_offset, d_stage, d_stage_bytes, subtile)
                                txl.ptx.cp.async_.bulk.commit_group()
                                txl.ptx.cp.async_.bulk.wait_group.read(d_stages - 1)
                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                        txl.assign(subtile, subtile + 1)

                    txl.ptx.redux_sync.max.NaN.f32(warp_amax, tile_amax, txl.uint32(0xFFFFFFFF))
                    with txl.if_(lane == 0):
                        with txl.then_():
                            txl.ptx.st.shared.b32(smem.ptr_to([amax_offset + warp * 4]), warp_amax)
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                    with txl.if_((warp == 0) & (lane == 0)):
                        with txl.then_():
                            amax_words = txl.alloc_local((4,), "uint32", align=16)
                            txl.ptx.ld.shared.v4.b32(
                                amax_words[0],
                                amax_words[1],
                                amax_words[2],
                                amax_words[3],
                                smem.ptr_to([amax_offset]),
                            )
                            block_amax = txl.local_scalar("float32")
                            txl.ptx.max.f32(
                                block_amax, txl.reinterpret(amax_words[0], ty="float32"), txl.float32(0.0)
                            )
                            for slot in range(1, 4):
                                txl.ptx.max.f32(
                                    block_amax, block_amax, txl.reinterpret(amax_words[slot], ty="float32")
                                )
                            # Only this lane reduces into AMAX: it alone holds the word.
                            mk.take(launcher, ordinal(work), owns=ADD(amax[0:1]))
                            txl.ptx["red.global.max.s32"](
                                amax.ptr_to([0]), txl.reinterpret(block_amax, ty="int32")
                            )
                            mk.give(launcher, ordinal(work), owns=ADD(amax[0:1]))
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    # Each lane fences its own TMEM loads before the elected lane returns the accumulator (records/cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                    with txl.if_(_elected()):
                        with txl.then_():
                            mk.give(acc_empty, acc_item(work), at=(acc_state.stage, acc_state.phase),
                                        owns=acc_permissions(acc_state.stage, row_lo=warp * 32, row_hi=(warp + 1) * 32))
                    mk.give(launcher, ordinal(work), owns=per_lane)
                _advance(acc_state)
                txl.assign(executed_tiles, executed_tiles + 1)
                advance_work(work)

            with txl.if_(warp == 0):
                with txl.then_():
                    txl.ptx[
                        "tcgen05.relinquish_alloc_permit.cta_group::"
                        + str(cta_group)
                        + ".sync.aligned"
                    ]()
            with mk.task("srelu_output", 0):
                # Only a full wait completes the output writes, and it precedes the closing barrier so every
                # epilogue thread observes it (records/cudnn_sm100_dense_blockscaled_gemm_persistent_srelu_quant/plan.md: the original's trailing .read waits do neither).
                txl.ptx.cp.async_.bulk.wait_group(0)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                with txl.if_(cluster_work_id < cluster_work), txl.then_():
                    returned = txl.local_scalar("int32", init=cluster_work_id)
                    with txl.while_(returned < cluster_work):
                        mk.give(launcher, ordinal(returned), owns=output_windows(*scheduler_coords(returned)))
                        advance_work(returned)
                    mk.give(launcher, 0, owns=output_storage())
            with txl.if_(warp == 0):
                with txl.then_():
                    if cta_group == 2:
                        remote_dealloc = txl.local_scalar("uint32")
                        txl.ptx.mapa.shared__cluster.u32(
                            remote_dealloc,
                            txl.cuda.cvta_generic_to_shared(tmem_dealloc.ptr_to([0])),
                            txl.cast(cluster_rank ^ 1, "uint32"),
                        )
                        txl.ptx.mbarrier.arrive.shared__cluster.b64(remote_dealloc, txl.uint32(1))
                        _wait_plain(tmem_dealloc.ptr_to([0]), txl.uint32(0))
                    txl.ptx["tcgen05.dealloc.cta_group::" + str(cta_group) + ".sync.aligned.b32"](
                        tmem_base, txl.uint32(tmem_columns)
                    )

    kernel.__annotations__ = {
        "a": txl.Tensor((M * K_dim * L * ab_bits // 8,), "uint8"),
        "b": txl.Tensor((N * K_dim * L * ab_bits // 8,), "uint8"),
        "sfa": txl.Tensor(
            (L * _ceil_div(M, 128) * _ceil_div(K_dim, 4 * sf_vec_size) * 512,), "uint8"
        ),
        "sfb": txl.Tensor(
            (L * _ceil_div(N, 128) * _ceil_div(K_dim, 4 * sf_vec_size) * 512,), "uint8"
        ),
        "c": txl.Tensor((M * N * L * c_bits // 8,), "uint8"),
        "d": txl.Tensor((M * N * L * d_bits // 8,), "uint8"),
        "prob": txl.Tensor((m_tiles * cta_m * L,), "float32"),
        "amax": txl.Tensor((1,), "float32"),
        "alpha": "float32",
    }
    return txl.kernel()(kernel)


def get_kernel(
    M,
    N,
    K,
    L,
    ab_dtype,
    sf_dtype,
    sf_vec_size,
    c_dtype,
    d_dtype,
    a_major,
    b_major,
    c_major,
    mma_tiler_mn,
    cluster_shape_mn,
    vector_f32,
    alpha=None,
    *,
    backend_config=None,
):
    del alpha
    return _make_kernel(
        M,
        N,
        K,
        L,
        ab_dtype,
        sf_dtype,
        sf_vec_size,
        c_dtype,
        d_dtype,
        a_major,
        b_major,
        c_major,
        tuple(mma_tiler_mn),
        tuple(cluster_shape_mn),
        vector_f32,
        backend_config=backend_config,
    ).func


def _without_label(config):
    return {key: value for key, value in config.items() if key != "label"}


def _torch_dtype(torch, dtype):
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "float8_e4m3fn": torch.float8_e4m3fn,
        "float8_e5m2": torch.float8_e5m2,
        "float8_e8m0fnu": torch.float8_e8m0fnu,
    }[dtype]


def _regular_tensor(torch, rows, columns, batch, dtype, first_major):
    bits = _dtype_bits(dtype)
    raw = torch.empty(rows * columns * batch * bits // 8, dtype=torch.uint8, device="cuda")
    storage = raw.view(_torch_dtype(torch, dtype))
    strides = (1, rows, rows * columns) if first_major else (columns, 1, rows * columns)
    logical = torch.as_strided(storage, (rows, columns, batch), strides)
    return raw, logical


def _signed_row_factors(torch, rows, batch, offset):
    row = torch.arange(rows, device="cuda", dtype=torch.int64)[:, None]
    batch_index = torch.arange(batch, device="cuda", dtype=torch.int64)[None, :]
    selector = ((row // 32) + batch_index + offset) % 4
    values = torch.tensor((-1.0, -0.5, 0.5, 1.0), dtype=torch.float32, device="cuda")
    return values[selector]


def _input_tensor(torch, rows, K_dim, batch, dtype, major, offset):
    factors = _signed_row_factors(torch, rows, batch, offset)
    if dtype == "float4_e2m1fn":
        if K_dim % 2:
            raise ValueError("packed FP4 K must be even")
        codes = (factors.abs() * 2.0).to(torch.uint8)
        codes = codes | ((factors < 0).to(torch.uint8) << 3)
        packed = codes | (codes << 4)
        physical = packed.transpose(0, 1)[:, :, None].expand(batch, rows, K_dim // 2).contiguous()
        logical = physical.view(torch.float4_e2m1fn_x2).permute(1, 2, 0)
        return {"raw": physical.reshape(-1), "source": logical, "factors": factors}
    raw, logical = _regular_tensor(torch, rows, K_dim, batch, dtype, first_major=major != "k")
    logical.copy_(factors[:, None, :].expand(rows, K_dim, batch).to(logical.dtype))
    return {"raw": raw, "source": logical, "factors": factors}


def _output_tensor(torch, rows, columns, batch, dtype, major):
    raw, logical = _regular_tensor(torch, rows, columns, batch, dtype, first_major=major == "m")
    logical.zero_()
    return {"raw": raw, "source": logical}


def _sf_storage(torch, rows, columns, batch, vec_size, dtype, fill):
    shape = (batch, _ceil_div(rows, 128), _ceil_div(columns, 4 * vec_size), 32, 4, 4)
    return torch.full(shape, fill, dtype=torch.float32, device="cuda").to(
        _torch_dtype(torch, dtype)
    )


def _prob_storage(torch, rows, padded_rows, batch, a_major):
    raw = torch.zeros(batch * padded_rows, dtype=torch.float32, device="cuda")
    strides = (1, padded_rows, padded_rows) if a_major == "m" else (1, 1, padded_rows)
    logical = torch.as_strided(raw, (rows, 1, batch), strides)
    row = torch.arange(rows, device="cuda", dtype=torch.int64)[:, None]
    batch_index = torch.arange(batch, device="cuda", dtype=torch.int64)[None, :]
    values = ((((row // 16) + batch_index) % 3).float() + 1.0) * 0.125
    logical.copy_(values[:, None, :])
    return {"raw": raw, "source": logical, "values": values}


def prepare_data(**config):
    """Allocate deterministic signed inputs and independent target/source outputs."""
    import math

    import torch

    config = _without_label(config)
    M, N, K_dim, L = (config[key] for key in ("M", "N", "K", "L"))
    sf_dtype = "float8_e8m0fnu" if config["sf_dtype"] == "int8" else config["sf_dtype"]
    a_data = _input_tensor(torch, M, K_dim, L, config["ab_dtype"], config["a_major"], 0)
    b_data = _input_tensor(torch, N, K_dim, L, config["ab_dtype"], config["b_major"], 1)

    scale_exponent = math.ceil(math.log2(max(1.0, K_dim / 512.0)))
    sfa_fill = 2.0 ** (-scale_exponent)
    sfb_fill = 0.5
    sfa = _sf_storage(torch, M, K_dim, L, config["sf_vec_size"], sf_dtype, sfa_fill)
    sfb = _sf_storage(torch, N, K_dim, L, config["sf_vec_size"], sf_dtype, sfb_fill)

    tirx_c = _output_tensor(torch, M, N, L, config["c_dtype"], config["c_major"])
    source_c = _output_tensor(torch, M, N, L, config["c_dtype"], config["c_major"])
    tirx_d = _output_tensor(torch, M, N, L, config["d_dtype"], config["c_major"])
    source_d = _output_tensor(torch, M, N, L, config["d_dtype"], config["c_major"])
    padded_m = _ceil_div(M, 128) * 128
    prob = _prob_storage(torch, M, padded_m, L, config["a_major"])
    tirx_amax = torch.full((1,), float("-inf"), dtype=torch.float32, device="cuda")
    source_amax = torch.full((1,), float("-inf"), dtype=torch.float32, device="cuda")

    return {
        "a": a_data,
        "b": b_data,
        "sfa": sfa,
        "sfb": sfb,
        "prob": prob,
        "tirx_c": tirx_c,
        "source_c": source_c,
        "tirx_d": tirx_d,
        "source_d": source_d,
        "tirx_amax": tirx_amax,
        "source_amax": source_amax,
    }


@cache
def _load_reference_source():
    from tirx_kernels.ported.cudnn._reference import load_reference_module

    return load_reference_module(
        "cudnn.gemm.cutedsl.dense.srelu.dense_blockscaled_gemm_persistent_srelu_quant"
    )


def _compile_reference(data, config):
    from tirx_kernels.ported.cudnn._reference import import_cutlass_reference

    cutlass = import_cutlass_reference()
    import cutlass.cute as cute
    import torch
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    module = _load_reference_source()
    config = _without_label(config)
    a = data["a"]["source"]
    b = data["b"]["source"]
    sfa = data["sfa"]
    sfb = data["sfb"]
    c = data["source_c"]["source"]
    d = data["source_d"]["source"]
    prob = data["prob"]["source"]
    amax = data["source_amax"]

    # Loading the reference can release stale TVM resources from an earlier
    # test, and CUDA resource cleanup is allowed to change the thread's current
    # device. DLPack requires it to match the tensor being exported.
    torch.cuda.set_device(a.device)

    def dynamic(tensor, leading_dim):
        return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic(leading_dim=leading_dim)

    a_cute = dynamic(a, 0 if config["a_major"] == "m" else 1)
    b_cute = dynamic(b, 0 if config["b_major"] == "n" else 1)
    sfa_cute = from_dlpack(sfa, assumed_align=16)
    sfb_cute = from_dlpack(sfb, assumed_align=16)
    c_cute = dynamic(c, 0 if config["c_major"] == "m" else 1)
    d_cute = dynamic(d, 0 if config["c_major"] == "m" else 1)
    prob_cute = dynamic(prob, 0 if config["a_major"] == "m" else 1)
    amax_cute = from_dlpack(amax, assumed_align=16)

    kernel = module.Sm100BlockScaledPersistentDenseGemmKernel(
        sf_vec_size=config["sf_vec_size"],
        mma_tiler_mn=tuple(config["mma_tiler_mn"]),
        cluster_shape_mn=tuple(config["cluster_shape_mn"]),
        vector_f32=config["vector_f32"],
    )
    cluster_size = config["cluster_shape_mn"][0] * config["cluster_shape_mn"][1]
    max_active_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_size)

    def epilogue_op(x):
        return cute.where(x > 0, x, cute.full_like(x, 0)) ** 2

    executable = cute.compile(
        kernel,
        a_tensor=a_cute,
        b_tensor=b_cute,
        sfa_tensor=sfa_cute,
        sfb_tensor=sfb_cute,
        c_tensor=c_cute,
        d_tensor=d_cute,
        prob_tensor=prob_cute,
        amax_tensor=amax_cute,
        sfd_tensor=None,
        norm_const_tensor=None,
        alpha=config["alpha"],
        max_active_clusters=max_active_clusters,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        epilogue_op=epilogue_op,
        options="--enable-tvm-ffi",
    )
    torch.cuda.set_device(a.device)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def launch():
        executable(a, b, sfa, sfb, c, d, prob, amax, None, None, config["alpha"], stream)

    launch._keep_alive = (executable, a, b, sfa, sfb, c, d, prob, amax, stream)
    return launch


def _tirx_launch(executable, data, alpha):
    import torch

    a = data["a"]["raw"]
    b = data["b"]["raw"]
    sfa = data["sfa"].view(torch.uint8).reshape(-1)
    sfb = data["sfb"].view(torch.uint8).reshape(-1)
    c = data["tirx_c"]["raw"]
    d = data["tirx_d"]["raw"]
    prob = data["prob"]["raw"]
    amax = data["tirx_amax"]

    def launch():
        executable(a, b, sfa, sfb, c, d, prob, amax, alpha)

    launch._keep_alive = (a, b, sfa, sfb, c, d, prob, amax)
    return launch


def _reset_outputs(data, prefix):
    data[f"{prefix}_c"]["source"].zero_()
    data[f"{prefix}_d"]["source"].zero_()
    data[f"{prefix}_amax"].fill_(float("-inf"))


def _assert_close(torch, actual, expected, *, atol, rtol, label):
    actual_f32 = actual.float()
    expected_f32 = expected.float()
    if actual_f32.shape != expected_f32.shape:
        raise AssertionError(f"{label} shape mismatch: {actual_f32.shape} != {expected_f32.shape}")
    close = torch.isclose(actual_f32, expected_f32, atol=atol, rtol=rtol)
    if bool(torch.all(close).item()):
        return
    absolute_error = torch.abs(actual_f32 - expected_f32)
    allowed_error = atol + rtol * torch.abs(expected_f32)
    excess = absolute_error - allowed_error
    worst_index = int(torch.argmax(excess).item())
    raise AssertionError(
        f"{label} mismatch: value={float(actual_f32.reshape(-1)[worst_index].item())}, "
        f"expected={float(expected_f32.reshape(-1)[worst_index].item())}, "
        f"absolute_error={float(absolute_error.reshape(-1)[worst_index].item())}"
    )


def _output_tolerance(dtype):
    return (1.0e-4, 1.0e-4) if dtype == "float32" else (0.12, 0.02)


def _validate_outputs(data, config, *, with_source):
    """Hold TIRx to the upstream kernel's outputs on the same bytes."""
    if not with_source:
        return
    import torch

    c_atol, c_rtol = _output_tolerance(config["c_dtype"])
    d_atol, d_rtol = _output_tolerance(config["d_dtype"])
    _assert_close(
        torch,
        data["tirx_c"]["source"],
        data["source_c"]["source"],
        atol=c_atol,
        rtol=c_rtol,
        label="TIRx C versus standalone source",
    )
    _assert_close(
        torch,
        data["tirx_d"]["source"],
        data["source_d"]["source"],
        atol=d_atol,
        rtol=d_rtol,
        label="TIRx D versus standalone source",
    )
    _assert_close(
        torch,
        data["tirx_amax"],
        data["source_amax"],
        atol=0.12,
        rtol=0.02,
        label="TIRx amax versus standalone source",
    )


def run_test(*, backend_config=None, **config):
    """Compare TIRx with the cuDNN Frontend kernel on identical inputs."""
    import torch

    from tirx_kernels.runner import compile_kernel

    kernel_config = _without_label(config)
    data = prepare_data(**kernel_config)
    executable = compile_kernel(
        get_kernel(**kernel_config, backend_config=backend_config), backend_config=backend_config
    )
    tirx_launch = _tirx_launch(executable, data, kernel_config["alpha"])
    source_launch = _compile_reference(data, kernel_config)
    _reset_outputs(data, "tirx")
    tirx_launch()
    _reset_outputs(data, "source")
    source_launch()
    torch.cuda.synchronize()
    _validate_outputs(data, kernel_config, with_source=True)
    return {"amax": float(data["source_amax"].item())}


def prepare_bench(*, backend_config=None, **config):
    """Compile TIRx before entering the GPU benchmark child."""
    from tirx_kernels.runner import compile_kernel, prepared_gpu_benchmark

    kernel_config = _without_label(config)
    state = {
        "config": kernel_config,
        "executable": compile_kernel(
            get_kernel(**kernel_config, backend_config=backend_config),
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
    cooldown_s=0.0,
    backend_config=None,
    **kwargs,
):
    """Validate once, then time closures containing exactly one kernel launch."""
    from tirx_kernels.runner import bench, defer_gpu_interrupts, external_references_enabled

    with defer_gpu_interrupts():
        import torch

    config = {**prepared["config"], **kwargs}
    kernel_config = _without_label(config)
    with_source = external_references_enabled()
    gpu_state = prepared.get("gpu_state")
    if gpu_state is None:
        data = prepare_data(**kernel_config)
        tirx_launch = _tirx_launch(prepared["executable"], data, kernel_config["alpha"])
        gpu_state = {
            "data": data,
            "tirx_launch": tirx_launch,
            "source_launch": None,
            "validated": False,
            "with_source": with_source,
        }
        prepared["gpu_state"] = gpu_state
    elif gpu_state["with_source"] != with_source:
        raise RuntimeError("reference timing mode changed within one prepared benchmark")
    data = gpu_state["data"]
    tirx_launch = gpu_state["tirx_launch"]
    source_launch = gpu_state["source_launch"]
    if not gpu_state["validated"]:
        _reset_outputs(data, "tirx")
        tirx_launch()
        torch.cuda.synchronize()
        if with_source:
            with defer_gpu_interrupts():
                if source_launch is None:
                    source_launch = _compile_reference(data, kernel_config)
                    gpu_state["source_launch"] = source_launch
                _reset_outputs(data, "source")
                source_launch()
                torch.cuda.synchronize()
        _validate_outputs(data, kernel_config, with_source=with_source)
        gpu_state["validated"] = True
    references = {"cudnn_frontend": lambda: source_launch} if source_launch is not None else None
    return bench(
        {"tirx": tirx_launch},
        references=references,
        warmup=warmup,
        repeat=repeat,
        timer=timer,
        rounds=rounds,
        cooldown_s=cooldown_s,
    )


def run_bench(
    *, warmup=None, repeat=None, timer=None, rounds=1, cooldown_s=0.0, backend_config=None, **config
):
    return prepare_bench(**config, backend_config=backend_config).run_gpu(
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
