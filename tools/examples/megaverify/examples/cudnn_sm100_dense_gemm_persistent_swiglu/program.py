# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ 7b5327b32907b9dd21d85a393d62f9573d7f0116), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Persistent SM100 dense GEMM with AB12 and interleaved SwiGLU outputs.

Upstream source:
``python/cudnn/gemm/cutedsl/dense/swiglu/dense_gemm_persistent_swiglu.py``.
"""

import heapq
from functools import cache
from itertools import combinations, product

import tirx_kernels.tirx_lite as txl
from tirx_kernels.runner import cache_backend_config
from tirx_harness import megaverify as mk

R, W = mk.permission.R, mk.permission.W

_TRY_WAIT_TICKS = 10_000_000
_SMEM_CAPACITY = 232_448
_MAX_ACTIVE_CLUSTERS = {1: 148, 2: 74, 4: 33, 8: 15, 16: 7}
_AB_DTYPES = ("bfloat16", "float16", "float32", "float8_e4m3fn", "float8_e5m2")
_OUTPUT_DTYPES = ("bfloat16", "float16")
_M256_CLUSTERS = ((2, 1), (2, 2), (2, 4), (2, 8), (4, 1), (4, 2), (4, 4), (8, 1), (8, 2), (16, 1))
_MODE_KEYS = (
    "ab_dtype",
    "acc_dtype",
    "ab12_dtype",
    "c_dtype",
    "a_major",
    "b_major",
    "c_major",
    "mma_tiler_mn",
    "cluster_shape_mn",
    "L",
)
_SHORT_DTYPE = {
    "bfloat16": "bf16",
    "float16": "f16",
    "float32": "f32",
    "float8_e4m3fn": "e4",
    "float8_e5m2": "e5",
}


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _align_up(value, alignment):
    return _ceil_div(value, alignment) * alignment


def _next_power_of_two(value):
    return 1 << (value - 1).bit_length()


def _dtype_bits(dtype):
    return {"float8_e4m3fn": 8, "float8_e5m2": 8, "bfloat16": 16, "float16": 16, "float32": 32}[
        dtype
    ]


def _mma_kind(dtype):
    if dtype == "float32":
        return "tf32"
    if dtype.startswith("float8_"):
        return "f8f6f4"
    return "f16"


def _instruction_k(dtype):
    return 8 if dtype == "float32" else 32 if dtype.startswith("float8_") else 16


def _descriptor_base(ldo, sdo, swizzle):
    arrangement_type = {0: 0, 1: 6, 2: 4, 3: 2, 4: 1}[swizzle]
    value = 0
    value |= (ldo & 0x3FFF) << 16
    value |= (sdo & 0x3FFF) << 32
    value |= 1 << 46
    value |= (arrangement_type & 0x7) << 61
    return value & 0xFFFFFFFFFFFFFFFF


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


def _dtype_combinations():
    modes = []
    for ab_dtype, ab12_dtype, c_dtype in product(
        _AB_DTYPES, ("float32", "float16", "bfloat16"), _OUTPUT_DTYPES
    ):
        modes.append((ab_dtype, "float32", ab12_dtype, c_dtype))
    for ab_dtype, ab12_dtype, c_dtype in product(
        ("float16", "float8_e4m3fn", "float8_e5m2"), _OUTPUT_DTYPES, _OUTPUT_DTYPES
    ):
        modes.append((ab_dtype, "float16", ab12_dtype, c_dtype))
    if len(modes) != 42:
        raise AssertionError("source dtype surface changed")
    return tuple(modes)


_DTYPE_COMBINATIONS = _dtype_combinations()


def _valid_mode(mode):
    tile_m, tile_n = mode["mma_tiler_mn"]
    cluster = tuple(mode["cluster_shape_mn"])
    # Odd counts of 32-column blocks leave the second SwiGLU operand outside
    # the MMA tile.  The source accepts those tiles at its public boundary,
    # but its generated kernel does not produce the documented C result.
    if tile_m not in (128, 256) or tile_n not in range(64, 257, 64):
        return False
    if tile_m == 128:
        if cluster != (1, 1):
            return False
    elif cluster not in _M256_CLUSTERS:
        return False
    dtype_tuple = tuple(mode[key] for key in ("ab_dtype", "acc_dtype", "ab12_dtype", "c_dtype"))
    return dtype_tuple in _DTYPE_COMBINATIONS


def _mode_label(mode):
    tile_m, tile_n = mode["mma_tiler_mn"]
    cluster_m, cluster_n = mode["cluster_shape_mn"]
    return (
        f"{_SHORT_DTYPE[mode['ab_dtype']]}_{_SHORT_DTYPE[mode['acc_dtype']]}_"
        f"{_SHORT_DTYPE[mode['ab12_dtype']]}_{_SHORT_DTYPE[mode['c_dtype']]}_"
        f"{mode['a_major']}{mode['b_major']}_{mode['c_major']}_"
        f"t{tile_m}x{tile_n}_c{cluster_m}x{cluster_n}_l{mode['L']}"
    )


@cache
def _structural_modes(include_batch=True):
    modes = []
    batches = (1, 2) if include_batch else (1,)
    tile_clusters = [((128, n), (1, 1)) for n in range(64, 257, 64)]
    tile_clusters.extend(
        ((256, n), cluster) for n in range(64, 257, 64) for cluster in _M256_CLUSTERS
    )
    for dtype_tuple, a_major, b_major, c_major, tile_cluster, batch in product(
        _DTYPE_COMBINATIONS, ("m", "k"), ("n", "k"), ("m", "n"), tile_clusters, batches
    ):
        tile, cluster = tile_cluster
        ab_dtype, acc_dtype, ab12_dtype, c_dtype = dtype_tuple
        modes.append(
            {
                "ab_dtype": ab_dtype,
                "acc_dtype": acc_dtype,
                "ab12_dtype": ab12_dtype,
                "c_dtype": c_dtype,
                "a_major": a_major,
                "b_major": b_major,
                "c_major": c_major,
                "mma_tiler_mn": tile,
                "cluster_shape_mn": cluster,
                "L": batch,
            }
        )
    expected = 14_784 * len(batches)
    if len(modes) != expected:
        raise AssertionError(f"expected {expected} source modes, got {len(modes)}")
    return tuple(sorted(modes, key=_mode_label))


def _pair_tokens(mode):
    encoded = {key: repr(mode[key]) for key in _MODE_KEYS}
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
    labels = [_mode_label(mode) for mode in candidates]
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
    for i in selected:
        for token in covers[i]:
            counts[token] = counts.get(token, 0) + 1
    kept = []
    for i in reversed(selected):
        if all(counts[token] > 1 for token in covers[i]):
            for token in covers[i]:
                counts[token] -= 1
        else:
            kept.append(i)
    return [candidates[i] for i in reversed(kept)]


def _make_case(mode, *, shape=(256, 256, 256), prefix="pair"):
    M, N, K_dim = shape
    return {
        "label": f"{prefix}_m{M}_n{N}_k{K_dim}_{_mode_label(mode)}",
        "M": M,
        "N": N,
        "K": K_dim,
        "alpha": 0.75,
        **mode,
    }


def _correctness_configs():
    configs = [_make_case(mode) for mode in _minimal_cover(_structural_modes(), _pair_tokens)]
    tails = (
        ((144, 192, 80), "bfloat16", "float32", 128, 1),
        ((272, 320, 144), "float8_e4m3fn", "float32", 256, 2),
        ((144, 192, 144), "float8_e5m2", "float16", 128, 2),
        ((136, 192, 36), "float32", "float32", 256, 1),
        ((144, 320, 80), "float16", "float16", 256, 1),
    )
    candidates = _structural_modes()
    for shape, ab_dtype, acc_dtype, tile_m, batch in tails:
        mode = min(
            (
                candidate
                for candidate in candidates
                if candidate["ab_dtype"] == ab_dtype
                and candidate["acc_dtype"] == acc_dtype
                and candidate["mma_tiler_mn"][0] == tile_m
                and candidate["L"] == batch
            ),
            key=_mode_label,
        )
        configs.append(_make_case(mode, shape=shape, prefix="tail"))
    return sorted(configs, key=lambda config: config["label"])


def _stage_parameters(mode):
    tile_m, tile_n = mode["mma_tiler_mn"]
    cta_group = tile_m // 128
    bits = _dtype_bits(mode["ab_dtype"])
    k_tile = 4 * _instruction_k(mode["ab_dtype"])
    b_rows = tile_n // cta_group
    epi_n = 32
    a_stage = 128 * k_tile * bits // 8
    b_stage = b_rows * k_tile * bits // 8
    ab12_stage = 128 * 32 * _dtype_bits(mode["ab12_dtype"]) // 8
    c_stage = 128 * epi_n * _dtype_bits(mode["c_dtype"]) // 8
    ab_stages = (_SMEM_CAPACITY - (1024 + 4 * ab12_stage + 2 * c_stage)) // (a_stage + b_stage)
    return cta_group, k_tile, epi_n, ab_stages


def _performance_tokens(mode):
    cta_group, k_tile, epi_n, ab_stages = _stage_parameters(mode)
    return frozenset(
        {
            ("input", mode["ab_dtype"]),
            ("acc", mode["acc_dtype"]),
            ("ab12", mode["ab12_dtype"]),
            ("c", mode["c_dtype"]),
            ("mma", _mma_kind(mode["ab_dtype"]), cta_group),
            ("a_tma", mode["ab_dtype"], mode["a_major"], cta_group),
            ("b_tma", mode["ab_dtype"], mode["b_major"], cta_group),
            ("store", mode["ab12_dtype"], mode["c_dtype"], mode["c_major"]),
            ("tile_n", mode["mma_tiler_mn"][1]),
            ("cluster", mode["cluster_shape_mn"]),
            ("k_tile", k_tile),
            ("epi_n", epi_n),
            ("ab_stages", ab_stages),
        }
    )


def _benchmark_configs():
    representatives = _minimal_cover(_structural_modes(include_batch=False), _performance_tokens)
    configs = []
    for index, base_mode in enumerate(representatives):
        for size in (1024, 2048, 4096, 8192):
            for batch in (1, 2):
                mode = {**base_mode, "L": batch}
                configs.append(
                    _make_case(mode, shape=(size, size, size), prefix=f"perf{index:02d}")
                )
    return sorted(configs, key=lambda config: config["label"])


KERNEL_META = {
    "name": "cudnn_sm100_dense_gemm_persistent_swiglu",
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
    acc_dtype,
    ab12_dtype,
    c_dtype,
    a_major,
    b_major,
    c_major,
    mma_tiler_mn,
    cluster_shape_mn,
    *,
    backend_config=None,
):
    mma_tiler_mn = tuple(mma_tiler_mn)
    cluster_shape_mn = tuple(cluster_shape_mn)
    mode = {
        "ab_dtype": ab_dtype,
        "acc_dtype": acc_dtype,
        "ab12_dtype": ab12_dtype,
        "c_dtype": c_dtype,
        "a_major": a_major,
        "b_major": b_major,
        "c_major": c_major,
        "mma_tiler_mn": mma_tiler_mn,
        "cluster_shape_mn": cluster_shape_mn,
        "L": L,
    }
    if min(M, N, K_dim, L) <= 0:
        raise ValueError("M/N/K/L must be positive")
    if not _valid_mode(mode):
        raise ValueError(f"unsupported source specialization: {_mode_label(mode)}")
    if N % 64:
        raise ValueError("N must be divisible by 64")
    ab_bits = _dtype_bits(ab_dtype)
    ab12_bits = _dtype_bits(ab12_dtype)
    c_bits = _dtype_bits(c_dtype)
    if (M if a_major == "m" else K_dim) % (128 // ab_bits):
        raise ValueError("A's contiguous dimension must be 16-byte aligned")
    if (N if b_major == "n" else K_dim) % (128 // ab_bits):
        raise ValueError("B's contiguous dimension must be 16-byte aligned")
    if (M if c_major == "m" else N) % (128 // ab12_bits):
        raise ValueError("AB12's contiguous dimension must be 16-byte aligned")
    if (M if c_major == "m" else N // 2) % (128 // c_bits):
        raise ValueError("C's contiguous dimension must be 16-byte aligned")

    tile_m, n_tile = mma_tiler_mn
    cta_group = tile_m // 128
    cta_m = 128
    b_rows = n_tile // cta_group
    cluster_m, cluster_n = cluster_shape_mn
    cluster_size = cluster_m * cluster_n
    cluster_m_groups = cluster_m // cta_group
    instruction_k = _instruction_k(ab_dtype)
    k_tile = instruction_k * 4
    k_tiles = _ceil_div(K_dim, k_tile)
    m_tiles = _ceil_div(M, cta_m)
    n_tiles = _ceil_div(N, n_tile)
    cluster_m_tiles = _ceil_div(m_tiles, cluster_m)
    cluster_n_tiles = _ceil_div(n_tiles, cluster_n)
    cluster_work = cluster_m_tiles * cluster_n_tiles * L
    num_clusters = min(cluster_work, _MAX_ACTIVE_CLUSTERS[cluster_size])

    acc_stages = 2
    ab12_stages = 4
    c_stages = 2
    epi_n = 32
    epilogue_subtiles = max(2, n_tile // epi_n)
    a_stage_bytes = cta_m * k_tile * ab_bits // 8
    b_stage_bytes = b_rows * k_tile * ab_bits // 8
    ab_stage_bytes = a_stage_bytes + b_stage_bytes
    ab12_stage_bytes = cta_m * 32 * ab12_bits // 8
    c_stage_bytes = cta_m * epi_n * c_bits // 8
    ab_stages = (
        _SMEM_CAPACITY - (1024 + ab12_stages * ab12_stage_bytes + c_stages * c_stage_bytes)
    ) // ab_stage_bytes
    if ab_stages <= 0:
        raise ValueError("source stage heuristic exceeds SM100 shared-memory capacity")

    ab_full_offset = 0
    ab_empty_offset = ab_full_offset + ab_stages * 8
    acc_full_offset = ab_empty_offset + ab_stages * 8
    acc_empty_offset = acc_full_offset + acc_stages * 8
    tmem_dealloc_offset = acc_empty_offset + acc_stages * 8
    tmem_ptr_offset = tmem_dealloc_offset + 8
    ab12_offset = 1024
    c_offset = ab12_offset + ab12_stages * ab12_stage_bytes
    a_offset = c_offset + c_stages * c_stage_bytes
    b_offset = a_offset + ab_stages * a_stage_bytes
    shared_bytes = _align_up(b_offset + ab_stages * b_stage_bytes, 1024)
    if shared_bytes > _SMEM_CAPACITY:
        raise ValueError(f"dynamic shared memory {shared_bytes} exceeds {_SMEM_CAPACITY}")

    ab_empty_arrivals = cluster_n + cluster_m_groups - 1
    acc_empty_arrivals = 4 * cta_group
    tmem_columns = _next_power_of_two(acc_stages * n_tile)
    if tmem_columns > 512:
        raise ValueError("source TMEM allocation exceeds 512 columns")
    tma_cache_hint = 0
    if acc_dtype == "float32" and ab12_bits == 32 and c_major == "m" and cluster_size == 8:
        entry_max_registers = 84
    elif (
        acc_dtype == "float16"
        and ab12_dtype == "float16"
        and c_dtype == "bfloat16"
        and c_major == "n"
        and n_tile == 128
        and cluster_size == 4
        and M == 2048
        and N == 2048
        and K_dim == 2048
        and L == 2
    ):
        entry_max_registers = 88
    else:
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

    def prepare_host(params):
        a = params["a"]
        b = params["b"]
        ab12 = params["ab12"]
        c = params["c"]
        a_map = txl.stack_alloca("tensormap", 1)
        b_map = txl.stack_alloca("tensormap", 1)
        ab12_map = txl.stack_alloca("tensormap", 1)
        c_map = txl.stack_alloca("tensormap", 1)

        def encode(descriptor, dtype, rank, data, *fields):
            txl.call_packed(
                "runtime.cuTensorMapEncodeTiled", descriptor, dtype, rank, data, *fields
            )

        ab_bytes = ab_bits // 8
        a_contiguous_bytes = (M if a_major == "m" else K_dim) * ab_bytes
        b_contiguous_bytes = (N if b_major == "n" else K_dim) * ab_bytes
        if a_major == "m":
            a_fields = (
                M,
                K_dim,
                L,
                a_contiguous_bytes,
                M * K_dim * ab_bytes,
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
                M * K_dim * ab_bytes,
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
                N * K_dim * ab_bytes,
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
                N * K_dim * ab_bytes,
                k_tile,
                b_cluster_piece,
                1,
            )
        tensor_tail = (1, 1, 1, 0)
        encode(a_map, ab_dtype, 3, a.data, *a_fields, *tensor_tail, a_swizzle, 2, 0)
        encode(b_map, ab_dtype, 3, b.data, *b_fields, *tensor_tail, b_swizzle, 2, 0)

        def encode_output(descriptor, tensor, dtype, columns, bits, logical_epi_n):
            element_bytes = bits // 8
            contiguous_bytes = (M if c_major == "m" else columns) * element_bytes
            batch_bytes = M * columns * element_bytes
            if c_major == "m":
                row_copies = element_bytes
                fields = (
                    M,
                    columns,
                    L,
                    contiguous_bytes,
                    batch_bytes,
                    cta_m // row_copies,
                    logical_epi_n,
                    1,
                )
                # FP32 MN-major epilogues use the source's
                # CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B encoding.  Its shared
                # address transform is S<2, 5, 2>, not the ordinary SW128
                # S<3, 4, 3> used by 16-bit outputs.
                swizzle = 4 if bits == 32 else 3
            else:
                fields = (columns, M, L, contiguous_bytes, batch_bytes, logical_epi_n, cta_m, 1)
                row_bytes = logical_epi_n * element_bytes
                swizzle = 3 if row_bytes >= 128 else 2 if row_bytes >= 64 else 1
            encode(descriptor, dtype, 3, tensor.data, *fields, 1, 1, 1, 0, swizzle, 2, 0)

        encode_output(ab12_map, ab12, ab12_dtype, N, ab12_bits, epi_n)
        encode_output(c_map, c, c_dtype, N // 2, c_bits, epi_n)
        return a_map, b_map, ab12_map, c_map

    def kernel(a, b, ab12, c, alpha):
        host = prepare_host({"a": a, "b": b, "ab12": ab12, "c": c, "alpha": alpha})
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

        del a, b, ab12, c
        a_map, b_map, ab12_map, c_map = host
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
            txl.ptx.prefetch.tensormap(txl.address_of(ab12_map))
            txl.ptx.prefetch.tensormap(txl.address_of(c_map))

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
        txl.ptx.fence.mbarrier_init.release.cluster()
        if cluster_size > 1:
            txl.ptx.barrier.cluster.arrive.relaxed()
            txl.ptx.barrier.cluster.wait()
        else:
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(192))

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
        txl.ptx.fence.mbarrier_init.release.cluster()
        if cluster_size > 1:
            txl.ptx.barrier.cluster.arrive.relaxed()
            txl.ptx.barrier.cluster.wait()
        else:
            txl.ptx.bar.sync(txl.uint32(0), txl.uint32(192))

        if cta_group == 2:
            with tma_role:
                with txl.if_(_elected()):
                    with txl.then_():
                        txl.ptx.mbarrier.init.shared.b64(tmem_dealloc.ptr_to([0]), txl.uint32(32))
        txl.ptx.fence.mbarrier_init.release.cluster()
        if cluster_size > 1:
            txl.ptx.barrier.cluster.arrive.relaxed()

        smem_base = txl.local_scalar("uint32")
        txl.assign(smem_base, txl.cuda.cvta_generic_to_shared(smem.ptr_to([0])))
        cluster_smem_u64 = txl.local_scalar("uint64")
        txl.ptx.cvta.to.shared__cluster.u64(cluster_smem_u64, smem.ptr_to([0]))
        cluster_smem = txl.local_scalar("uint32", init=txl.cast(cluster_smem_u64, "uint32"))
        a_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(a_desc_base, smem_base + a_offset)
        )
        b_descriptor = txl.local_scalar(
            "uint64", init=_descriptor_with_address(b_desc_base, smem_base + b_offset)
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
                                  scope="cta")
        ab_empty = mk.link(mk.contracts.Mbarrier, ab_empty_bar, cta_group=cta_group,
                                   cta_mask=ab_consumer_mask if cta_group == 2 else None,
                                   scope="cta")
        acc_full = mk.link(mk.contracts.Mbarrier, acc_full_bar, cta_group=cta_group,
                                   cta_mask=acc_producer_mask if cta_group == 2 else None,
                                   scope="cta")
        acc_empty = mk.link(mk.contracts.Mbarrier, acc_empty_bar,
                                    remote=leader_rank if cta_group == 2 else None)

        def ordinal(work):
            return (work - cluster_work_id) // num_clusters

        def ab_slot(stage, own=W, ctas=None):
            return (own(smem[a_offset + stage * a_stage_bytes:
                             a_offset + (stage + 1) * a_stage_bytes], ctas=ctas),
                    own(smem[b_offset + stage * b_stage_bytes:
                             b_offset + (stage + 1) * b_stage_bytes], ctas=ctas))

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
            return pieces

        def input_regions(tile_m_idx, tile_n_idx, batch_idx, count, y=cluster_y, v=cta_v, m_group=cluster_m_group,
                          on=True):
            # on=False names no bytes: only the issuing lane holds the TMA source windows.
            def span(lo, hi):
                return (lo, txl.if_then_else(on, hi, lo))
            regions = ()
            for copy in range(a_copies):
                if a_major == "m":
                    row = tile_m_idx * cta_m + copy * a_chunk
                    k = count * k_tile + y * a_cluster_piece
                    bounds = (span(row, row + a_chunk), (k, k + a_cluster_piece))
                else:
                    row = tile_m_idx * cta_m + y * a_cluster_piece
                    k = count * k_tile
                    bounds = (span(k, k + k_tile), (row, row + a_cluster_piece))
                regions += (R((a_map, *bounds, (batch_idx, batch_idx + 1))),)
            for copy in range(b_copies):
                if b_major == "n":
                    row = tile_n_idx * n_tile + v * b_rows + copy * b_chunk
                    k = count * k_tile + m_group * b_cluster_piece
                    bounds = (span(row, row + b_chunk), (k, k + b_cluster_piece))
                else:
                    row = tile_n_idx * n_tile + v * b_rows + m_group * b_cluster_piece
                    k = count * k_tile
                    bounds = (span(k, k + k_tile), (row, row + b_cluster_piece))
                regions += (R((b_map, *bounds, (batch_idx, batch_idx + 1))),)
            return regions

        def pair_inputs(work, count):
            # The pair's CTAs' windows: the pair leader's MMA observes both CTAs' TMA completions.
            cluster_m_idx = work % cluster_m_tiles
            quotient = work // cluster_m_tiles
            batch_idx = quotient // cluster_n_tiles
            tile_n_idx = (quotient % cluster_n_tiles) * cluster_n + cluster_y
            regions = ()
            for v in range(cta_group):
                x = pair_leader_x + v
                regions += input_regions(cluster_m_idx * cluster_m + x, tile_n_idx, batch_idx, count,
                                         v=v, m_group=x // cta_group)
            return regions

        def acc_slot(stage, own=W, ctas=None, row_lo=0, row_hi=128):
            return own((tmem_slot, row_lo, row_hi, stage * n_tile, (stage + 1) * n_tile), ctas=ctas)

        def epilogue_ring():
            return (W(smem[ab12_offset:ab12_offset + ab12_stages * ab12_stage_bytes]),
                    W(smem[c_offset:c_offset + c_stages * c_stage_bytes]))

        def output_regions(tile_m_idx, tile_n_idx, batch_idx):
            m = (txl.min(tile_m_idx * cta_m, M), txl.min((tile_m_idx + 1) * cta_m, M))
            n = (txl.min(tile_n_idx * n_tile, N), txl.min((tile_n_idx + 1) * n_tile, N))
            cn = (txl.min(tile_n_idx * (n_tile // 2), N // 2), txl.min((tile_n_idx + 1) * (n_tile // 2), N // 2))
            batch = (batch_idx, batch_idx + 1)
            return (W((ab12_map, *( (m, n) if c_major == "m" else (n, m) ), batch)),
                    W((c_map, *( (m, cn) if c_major == "m" else (cn, m) ), batch)))

        for stage in range(ab_stages):
            mk.give(ab_empty, stage - ab_stages, at=(stage, 1), completion="init",
                        owns=ab_slot(stage, ctas=(0, cluster_size)))
        for stage in range(acc_stages):
            mk.give(acc_empty, stage - acc_stages, at=(stage, 1), completion="init",
                        owns=acc_slot(stage, ctas=(0, cluster_size)))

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
                        mk.take(ab_empty, item - ab_stages,
                                    at=(tma_state.stage, tma_state.phase), owns=pieces)
                        mk.take(launcher, item, owns=inputs)

                        with txl.if_(_elected()):
                            with txl.then_():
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
                                    if cta_group == 1:
                                        txl.ptx[
                                            "cp.async.bulk.tensor.3d.shared::cta.global.tile"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint"
                                        ](
                                            smem.ptr_to([a_smem_offset]),
                                            txl.address_of(a_map),
                                            txl.cast(a_coord_0, "int32"),
                                            txl.cast(a_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_bar.ptr_to([tma_state.stage]),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    elif cluster_n == 1:
                                        txl.ptx[
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2"
                                        ](
                                            cluster_smem + a_smem_offset,
                                            txl.address_of(a_map),
                                            txl.cast(a_coord_0, "int32"),
                                            txl.cast(a_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_leader.ptr_to([tma_state.stage]),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    else:
                                        txl.ptx[
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.multicast::cluster"
                                            ".L2::cache_hint.cta_group::2"
                                        ](
                                            cluster_smem + a_smem_offset,
                                            txl.address_of(a_map),
                                            txl.cast(a_coord_0, "int32"),
                                            txl.cast(a_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_leader.ptr_to([tma_state.stage]),
                                            txl.cast(a_mcast_mask, "uint16"),
                                            txl.uint64(tma_cache_hint),
                                        )

                        with txl.if_(_elected()):
                            with txl.then_():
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
                                    if cta_group == 1:
                                        txl.ptx[
                                            "cp.async.bulk.tensor.3d.shared::cta.global.tile"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint"
                                        ](
                                            smem.ptr_to([b_smem_offset]),
                                            txl.address_of(b_map),
                                            txl.cast(b_coord_0, "int32"),
                                            txl.cast(b_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_bar.ptr_to([tma_state.stage]),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    elif cluster_m_groups == 1:
                                        txl.ptx[
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.L2::cache_hint.cta_group::2"
                                        ](
                                            cluster_smem + b_smem_offset,
                                            txl.address_of(b_map),
                                            txl.cast(b_coord_0, "int32"),
                                            txl.cast(b_coord_1, "int32"),
                                            txl.cast(batch_idx, "int32"),
                                            ab_full_leader.ptr_to([tma_state.stage]),
                                            txl.uint64(tma_cache_hint),
                                        )
                                    else:
                                        txl.ptx[
                                            "cp.async.bulk.tensor.3d.shared::cluster.global.tile"
                                            ".mbarrier::complete_tx::bytes.multicast::cluster"
                                            ".L2::cache_hint.cta_group::2"
                                        ](
                                            cluster_smem + b_smem_offset,
                                            txl.address_of(b_map),
                                            txl.cast(b_coord_0, "int32"),
                                            txl.cast(b_coord_1, "int32"),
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
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(160))
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            instruction_descriptor = txl.alloc_local((1,), "uint32")
            txl.cuda.tcgen05.encode_instr_descriptor(
                txl.address_of(instruction_descriptor[0]),
                d_dtype=acc_dtype,
                a_dtype="tf32" if ab_dtype == "float32" else ab_dtype,
                b_dtype="tf32" if ab_dtype == "float32" else ab_dtype,
                M=tile_m,
                N=n_tile,
                K=instruction_k,
                trans_a=a_major == "m",
                trans_b=b_major == "n",
                n_cta_groups=cta_group,
            )
            mma_state = txl.PipelineState(ab_stages, phase=0)
            acc_state = txl.PipelineState(acc_stages, phase=1)
            work = txl.local_scalar("int32", init=cluster_work_id)
            count = txl.local_scalar("int32")
            speculative = txl.local_scalar("uint32")
            accumulate = txl.local_scalar("uint32")
            with txl.while_(work < cluster_work):
                with mk.task("mma_output", (ordinal(work), leader_rank)):
                    txl.assign(count, 0)
                    txl.assign(speculative, txl.uint32(1))
                    with txl.if_(leader_cta):
                        with txl.then_():
                            mk.take(acc_empty, ordinal(work) - acc_stages,
                                        at=(acc_state.stage, acc_state.phase),
                                        owns=acc_slot(acc_state.stage, ctas=(leader_rank, leader_rank + cta_group)))
                            txl.ptx.tcgen05.fence__after_thread_sync()
                    txl.assign(accumulate, txl.uint32(0))
                    with txl.while_(count < k_tiles):
                        with txl.if_(leader_cta):
                            with txl.then_():
                                k_item = ordinal(work) * k_tiles + count
                                mk.take(ab_full, k_item, at=(mma_state.stage, mma_state.phase),
                                            owns=ab_slot(mma_state.stage, R, (leader_rank, leader_rank + cta_group)))
                                for kphase in range(4):
                                    if a_major == "k":
                                        a_kphase = kphase * (instruction_k * ab_bits // 128)
                                    else:
                                        a_kphase = kphase * (a_chunk * instruction_k * ab_bits // 128)
                                    if b_major == "k":
                                        b_kphase = kphase * (instruction_k * ab_bits // 128)
                                    else:
                                        b_kphase = kphase * (b_chunk * instruction_k * ab_bits // 128)
                                    with txl.if_(_elected()):
                                        with txl.then_():
                                            mma_operands = (
                                                txl.cast(tmem_base + acc_state.stage * n_tile, "uint32"),
                                                a_descriptor
                                                + txl.cast(
                                                    mma_state.stage * (a_stage_bytes // 16) + a_kphase,
                                                    "uint64",
                                                ),
                                                b_descriptor
                                                + txl.cast(
                                                    mma_state.stage * (b_stage_bytes // 16) + b_kphase,
                                                    "uint64",
                                                ),
                                                instruction_descriptor[0],
                                            )
                                            if cta_group == 2:
                                                txl.ptx[
                                                    "tcgen05.mma.cta_group::2.kind::"
                                                    + _mma_kind(ab_dtype)
                                                ](
                                                    *mma_operands,
                                                    *[txl.uint32(0) for _ in range(8)],
                                                    txl.ptx.pred(txl.cast(accumulate, "bool")),
                                                )
                                            else:
                                                txl.ptx[
                                                    "tcgen05.mma.cta_group::1.kind::"
                                                    + _mma_kind(ab_dtype)
                                                ](
                                                    *mma_operands,
                                                    *[txl.uint32(0) for _ in range(4)],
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
                                    mk.give(acc_full, ordinal(work), at=(acc_state.stage, acc_state.phase ^ 1),
                                                owns=acc_slot(acc_state.stage, ctas=(leader_rank, leader_rank + cta_group)),
                                                completion="tcgen05")
                _advance(acc_state)
                advance_work(work)
            with txl.if_(leader_cta):
                with txl.then_():
                    for _ in range(acc_stages - 1):
                        _advance(acc_state)
                    _wait_plain(acc_empty_bar.ptr_to([acc_state.stage]), acc_state.phase)

        with epilogue_role:
            with txl.if_(warp == 0):
                with txl.then_():
                    txl.ptx[
                        "tcgen05.alloc.cta_group::"
                        + str(cta_group)
                        + ".sync.aligned.shared::cta.b32"
                    ](tmem_slot.ptr_to([0]), txl.uint32(tmem_columns))
            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(160))
            tmem_base = txl.local_scalar("uint32")
            txl.ptx.ld.shared.b32(tmem_base, tmem_slot.ptr_to([0]))
            acc_state = txl.PipelineState(acc_stages, phase=0)
            work = txl.local_scalar("int32", init=cluster_work_id)
            executed_tiles = txl.local_scalar("int32", init=0)

            x_values = txl.alloc_local((32,), "float32")
            gate_values = txl.alloc_local((32,), "float32")
            c_values = txl.alloc_local((32,), "float32")
            gate_reciprocals = txl.alloc_local((32,), "float32")
            if acc_dtype == "float16":
                x_packed_acc = txl.alloc_local((16,), "uint32")
                gate_packed_acc = txl.alloc_local((16,), "uint32")
                rounded_denominators = txl.alloc_local((32,), "uint16")
            ab12_x_words = txl.alloc_local((32,), "uint32")
            ab12_gate_words = txl.alloc_local((32,), "uint32")
            scalar_c_store = c_major == "m" and ab12_bits == 32
            if scalar_c_store:
                c_halves = txl.alloc_local((32,), "uint16")
            else:
                c_words = txl.alloc_local((16,), "uint32")
            if c_major == "n":
                ab12_x_offsets = txl.alloc_local((8,), "int32")
                ab12_gate_offsets = txl.alloc_local((8,), "int32")
                c_offsets = txl.alloc_local((4,), "int32")

            def load_accumulator_pair(subtile):
                pair_base = txl.local_scalar(
                    "uint32",
                    init=(tmem_base + (warp << 21) + acc_state.stage * n_tile + subtile * epi_n),
                )
                if acc_dtype == "float32":
                    if c_major == "m" and ab12_bits == 16:
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x4.b32"](
                            *[gate_values[index] for index in range(16)], pair_base + epi_n
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x4.b32"](
                            *[gate_values[index] for index in range(16, 32)],
                            pair_base + epi_n + txl.uint32(1 << 20),
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x4.b32"](
                            *[x_values[index] for index in range(16)], pair_base
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x256b.x4.b32"](
                            *[x_values[index] for index in range(16, 32)],
                            pair_base + txl.uint32(1 << 20),
                        )
                    else:
                        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                            *[gate_values[index] for index in range(32)], pair_base + epi_n
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x32.b32"](
                            *[x_values[index] for index in range(32)], pair_base
                        )
                else:
                    if c_major == "m":
                        txl.ptx["tcgen05.ld.sync.aligned.16x128b.x4.pack::16b.b32"](
                            *[gate_packed_acc[index] for index in range(8)], pair_base + epi_n
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x128b.x4.pack::16b.b32"](
                            *[gate_packed_acc[index] for index in range(8, 16)],
                            pair_base + epi_n + txl.uint32(1 << 20),
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x128b.x4.pack::16b.b32"](
                            *[x_packed_acc[index] for index in range(8)], pair_base
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.16x128b.x4.pack::16b.b32"](
                            *[x_packed_acc[index] for index in range(8, 16)],
                            pair_base + txl.uint32(1 << 20),
                        )
                    else:
                        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.pack::16b.b32"](
                            *[gate_packed_acc[index] for index in range(16)], pair_base + epi_n
                        )
                        txl.ptx["tcgen05.ld.sync.aligned.32x32b.x16.pack::16b.b32"](
                            *[x_packed_acc[index] for index in range(16)], pair_base
                        )
                    for index in range(16):
                        txl.idioms.cast_f16x2_to_f32x2(x_values, index, x_packed_acc[index])
                        txl.idioms.cast_f16x2_to_f32x2(gate_values, index, gate_packed_acc[index])

            def apply_swiglu():
                for index in range(32):
                    txl.assign(x_values[index], x_values[index] * alpha)
                    txl.assign(gate_values[index], gate_values[index] * alpha)
                for index in range(epi_n):
                    txl.ptx.ex2.approx.ftz.f32(
                        gate_reciprocals[index],
                        gate_values[index] * txl.float32(-1.4426950408889634),
                    )
                for index in range(epi_n):
                    txl.assign(gate_reciprocals[index], txl.float32(1.0) + gate_reciprocals[index])
                if acc_dtype == "float16":
                    for index in range(epi_n):
                        txl.ptx.cvt.rn.f16.f32(rounded_denominators[index], gate_reciprocals[index])
                    for index in range(epi_n):
                        txl.ptx.cvt.f32.f16(gate_reciprocals[index], rounded_denominators[index])
                for index in range(epi_n):
                    txl.ptx.rcp.approx.ftz.f32(gate_reciprocals[index], gate_reciprocals[index])
                for index in range(epi_n):
                    txl.assign(
                        c_values[index],
                        x_values[index] * gate_values[index] * gate_reciprocals[index],
                    )

            def pack_b16(values, dtype, words, count):
                for index in range(count // 2):
                    if dtype == "float16":
                        txl.ptx.cvt.rn.f16x2.f32(
                            words[index], values[index * 2 + 1], values[index * 2]
                        )
                    else:
                        txl.ptx.cvt.rn.bf16x2.f32(
                            words[index], values[index * 2 + 1], values[index * 2]
                        )

            def pack_outputs():
                if ab12_dtype == "float32":
                    for index in range(32):
                        txl.assign(
                            ab12_x_words[index], txl.reinterpret(x_values[index], ty="uint32")
                        )
                        txl.assign(
                            ab12_gate_words[index], txl.reinterpret(gate_values[index], ty="uint32")
                        )
                else:
                    pack_b16(x_values, ab12_dtype, ab12_x_words, 32)
                    pack_b16(gate_values, ab12_dtype, ab12_gate_words, 32)
                if scalar_c_store:
                    for index in range(epi_n):
                        if c_dtype == "float16":
                            txl.ptx.cvt.rn.f16.f32(c_halves[index], c_values[index])
                        else:
                            txl.ptx.cvt.rn.bf16.f32(c_halves[index], c_values[index])
                else:
                    pack_b16(c_values, c_dtype, c_words, epi_n)

            def n_major_offset(region_offset, stage, stage_bytes, row_bytes, vector):
                unswizzled = (
                    smem_base
                    + region_offset
                    + stage * stage_bytes
                    + warp * (32 * row_bytes)
                    + lane * row_bytes
                    + vector * 16
                )
                swizzle_mask = {32: 16, 64: 48, 128: 112}[row_bytes]
                swizzled = txl.bitwise_xor(
                    unswizzled,
                    txl.bitwise_and(
                        txl.shift_right(unswizzled, txl.uint32(3)), txl.uint32(swizzle_mask)
                    ),
                )
                return txl.cast(swizzled - smem_base, "int32")

            def store_n_major(words, offsets, word_count):
                for vector in range(word_count // 4):
                    txl.ptx.st.shared.v4.b32(
                        smem.ptr_to([offsets[vector]]),
                        words[vector * 4],
                        words[vector * 4 + 1],
                        words[vector * 4 + 2],
                        words[vector * 4 + 3],
                    )

            def store_m_major(words, region_offset, stage, stage_bytes, bits, count):
                if bits == 32:
                    scalar_base = (
                        smem_base + region_offset + stage * stage_bytes + warp * 4096 + lane * 4
                    )
                    for index in range(count):
                        unswizzled = scalar_base + (index % 8) * 128 + (index // 8) * 1024
                        swizzled = txl.bitwise_xor(
                            unswizzled,
                            txl.bitwise_and(
                                txl.shift_right(unswizzled, txl.uint32(2)), txl.uint32(96)
                            ),
                        )
                        txl.ptx.st.shared.b32(
                            smem.ptr_to([txl.cast(swizzled - smem_base, "int32")]), words[index]
                        )
                else:
                    thread = warp * 32 + lane
                    temporary = txl.bitwise_or(
                        txl.bitwise_and(thread << 5, txl.int32(6144)),
                        txl.bitwise_and(thread, txl.int32(40)),
                    )
                    raw_address = txl.bitwise_or(
                        txl.bitwise_or(
                            txl.bitwise_and(thread << 7, txl.int32(896)), temporary << 1
                        ),
                        txl.bitwise_and(thread << 6, txl.int32(1024)),
                    )
                    first_unswizzled = smem_base + region_offset + stage * stage_bytes + raw_address
                    first_swizzled = txl.bitwise_xor(
                        first_unswizzled,
                        txl.bitwise_and(
                            txl.shift_right(first_unswizzled, txl.uint32(3)), txl.uint32(112)
                        ),
                    )
                    second_unswizzled = first_unswizzled + 32
                    second_swizzled = txl.bitwise_xor(
                        second_unswizzled,
                        txl.bitwise_and(
                            txl.shift_right(second_unswizzled, txl.uint32(3)), txl.uint32(112)
                        ),
                    )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        smem.ptr_to([txl.cast(first_swizzled - smem_base, "int32")]),
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                    )
                    txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                        smem.ptr_to([txl.cast(first_swizzled - smem_base + 2048, "int32")]),
                        words[4],
                        words[5],
                        words[6],
                        words[7],
                    )
                    if count == 32:
                        txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                            smem.ptr_to([txl.cast(second_swizzled - smem_base, "int32")]),
                            words[8],
                            words[9],
                            words[10],
                            words[11],
                        )
                        txl.ptx.stmatrix.sync.aligned.m8n8.x4.trans.shared.b16(
                            smem.ptr_to([txl.cast(second_swizzled - smem_base + 2048, "int32")]),
                            words[12],
                            words[13],
                            words[14],
                            words[15],
                        )

            def store_m_major_scalar_b16(halves, region_offset, stage, stage_bytes):
                thread = warp * 32 + lane
                row_group = txl.bitwise_or(
                    txl.bitwise_and(thread, txl.int32(192)), txl.bitwise_and(warp, txl.int32(1))
                )
                scalar_base = (
                    smem_base
                    + region_offset
                    + stage * stage_bytes
                    + (row_group << 6)
                    + txl.bitwise_and(thread << 1, txl.int32(62))
                )
                for index in range(32):
                    unswizzled = scalar_base + (index % 16) * 128 + (index // 16) * 2048
                    swizzled = txl.bitwise_xor(
                        unswizzled,
                        txl.bitwise_and(
                            txl.shift_right(unswizzled, txl.uint32(3)), txl.uint32(112)
                        ),
                    )
                    txl.ptx.st.shared.b16(
                        smem.ptr_to([txl.cast(swizzled - smem_base, "int32")]), halves[index]
                    )

            def stage_outputs(ab12_stage0, ab12_stage1, c_stage):
                if c_major == "n":
                    ab12_row_bytes = 32 * ab12_bits // 8
                    ab12_word_count = 32 * ab12_bits // 32
                    c_row_bytes = epi_n * c_bits // 8
                    c_word_count = epi_n * c_bits // 32
                    for vector in range(ab12_word_count // 4):
                        txl.assign(
                            ab12_x_offsets[vector],
                            n_major_offset(
                                ab12_offset, ab12_stage0, ab12_stage_bytes, ab12_row_bytes, vector
                            ),
                        )
                        txl.assign(
                            ab12_gate_offsets[vector],
                            n_major_offset(
                                ab12_offset, ab12_stage1, ab12_stage_bytes, ab12_row_bytes, vector
                            ),
                        )
                    for vector in range(c_word_count // 4):
                        txl.assign(
                            c_offsets[vector],
                            n_major_offset(c_offset, c_stage, c_stage_bytes, c_row_bytes, vector),
                        )
                    store_n_major(ab12_x_words, ab12_x_offsets, ab12_word_count)
                    store_n_major(ab12_gate_words, ab12_gate_offsets, ab12_word_count)
                    store_n_major(c_words, c_offsets, c_word_count)
                else:
                    store_m_major(
                        ab12_x_words, ab12_offset, ab12_stage0, ab12_stage_bytes, ab12_bits, 32
                    )
                    store_m_major(
                        ab12_gate_words, ab12_offset, ab12_stage1, ab12_stage_bytes, ab12_bits, 32
                    )
                    if scalar_c_store:
                        store_m_major_scalar_b16(c_halves, c_offset, c_stage, c_stage_bytes)
                    else:
                        store_m_major(c_words, c_offset, c_stage, c_stage_bytes, c_bits, epi_n)

            def tma_store_output(
                map_ptr, region_offset, stage, stage_bytes, bits, columns, n_coord
            ):
                if c_major == "n":
                    txl.ptx[
                        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint"
                    ](
                        txl.address_of(map_ptr),
                        txl.cast(n_coord, "int32"),
                        txl.cast(tile_m_idx * cta_m, "int32"),
                        txl.cast(batch_idx, "int32"),
                        smem.ptr_to([region_offset + stage * stage_bytes]),
                        txl.uint64(tma_cache_hint),
                    )
                else:
                    for row_copy in range(bits // 8):
                        txl.ptx[
                            "cp.async.bulk.tensor.3d.global.shared::cta.tile"
                            ".bulk_group.L2::cache_hint"
                        ](
                            txl.address_of(map_ptr),
                            txl.cast(
                                tile_m_idx * cta_m + row_copy * (cta_m // (bits // 8)), "int32"
                            ),
                            txl.cast(n_coord, "int32"),
                            txl.cast(batch_idx, "int32"),
                            smem.ptr_to([region_offset + stage * stage_bytes + row_copy * 4096]),
                            txl.uint64(tma_cache_hint),
                        )
                del columns

            with txl.while_(work < cluster_work):
                tile_m_idx, tile_n_idx, batch_idx = scheduler_coords(work)
                with mk.task("swiglu_output", 0):
                    mk.take(acc_full, ordinal(work), at=(acc_state.stage, acc_state.phase),
                                owns=acc_slot(acc_state.stage, R, row_lo=warp * 32, row_hi=(warp + 1) * 32))
                    txl.ptx.tcgen05.fence__after_thread_sync()
                    output = output_regions(tile_m_idx, tile_n_idx, batch_idx)
                    # The TMA store ring and the output windows stay in this Tile until the final bulk wait.
                    with txl.if_(work == cluster_work_id), txl.then_():
                        mk.take(launcher, 0, owns=epilogue_ring())
                    mk.take(launcher, ordinal(work), owns=output)
                    subtile = txl.local_scalar("int32", init=0)
                    with txl.while_(subtile < epilogue_subtiles):
                        load_accumulator_pair(subtile)
                        apply_swiglu()
                        pack_outputs()
                        previous_subtiles = executed_tiles * epilogue_subtiles
                        ab12_stage0 = txl.bitwise_and(previous_subtiles + subtile, txl.int32(3))
                        ab12_stage1 = txl.bitwise_and(previous_subtiles + subtile + 1, txl.int32(3))
                        c_stage = txl.bitwise_and((previous_subtiles + subtile) // 2, txl.int32(1))
                        stage_outputs(ab12_stage0, ab12_stage1, c_stage)
                        txl.ptx.fence.proxy.async_.shared__cta()
                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                        with txl.if_(warp == 0):
                            with txl.then_():
                                with txl.if_(lane == 0):
                                    with txl.then_():
                                        ab12_n = tile_n_idx * n_tile + subtile * epi_n
                                        c_n = tile_n_idx * (n_tile // 2) + (subtile // 2) * epi_n
                                        tma_store_output(
                                            ab12_map,
                                            ab12_offset,
                                            ab12_stage0,
                                            ab12_stage_bytes,
                                            ab12_bits,
                                            N,
                                            ab12_n,
                                        )
                                        tma_store_output(
                                            ab12_map,
                                            ab12_offset,
                                            ab12_stage1,
                                            ab12_stage_bytes,
                                            ab12_bits,
                                            N,
                                            ab12_n + epi_n,
                                        )
                                        tma_store_output(
                                            c_map,
                                            c_offset,
                                            c_stage,
                                            c_stage_bytes,
                                            c_bits,
                                            N // 2,
                                            c_n,
                                        )
                                txl.ptx.cp.async_.bulk.commit_group()
                                txl.ptx.cp.async_.bulk.wait_group.read(1)
                        txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                        txl.assign(subtile, subtile + 2)
                    txl.ptx.tcgen05.wait__ld.sync.aligned()
                    # Each lane fences its own TMEM loads before the elected lane returns the accumulator (records/cudnn_sm100_dense_gemm_persistent_swiglu/plan.md).
                    txl.ptx.tcgen05.fence__before_thread_sync()
                    txl.cuda.warp_sync()
                    with txl.if_(_elected()):
                        with txl.then_():
                            mk.give(acc_empty, ordinal(work), at=(acc_state.stage, acc_state.phase),
                                        owns=acc_slot(acc_state.stage, row_lo=warp * 32, row_hi=(warp + 1) * 32))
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
            with mk.task("swiglu_output", 0):
                # Only a full wait completes the output writes, and it precedes the closing barrier so every
                # epilogue thread observes it (records/cudnn_sm100_dense_gemm_persistent_swiglu/plan.md: the original's trailing .read wait does neither).
                txl.ptx.cp.async_.bulk.wait_group(0)
                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))
                with txl.if_(cluster_work_id < cluster_work), txl.then_():
                    returned = txl.local_scalar("int32", init=cluster_work_id)
                    with txl.while_(returned < cluster_work):
                        mk.give(launcher, ordinal(returned), owns=output_regions(*scheduler_coords(returned)))
                        advance_work(returned)
                    mk.give(launcher, 0, owns=epilogue_ring())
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
        "ab12": txl.Tensor((M * N * L * ab12_bits // 8,), "uint8"),
        "c": txl.Tensor((M * (N // 2) * L * c_bits // 8,), "uint8"),
        "alpha": "float32",
    }
    return txl.kernel()(kernel)


def get_kernel(
    M,
    N,
    K,
    L,
    ab_dtype,
    acc_dtype,
    ab12_dtype,
    c_dtype,
    a_major,
    b_major,
    c_major,
    mma_tiler_mn,
    cluster_shape_mn,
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
        acc_dtype,
        ab12_dtype,
        c_dtype,
        a_major,
        b_major,
        c_major,
        tuple(mma_tiler_mn),
        tuple(cluster_shape_mn),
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
    }[dtype]


def _regular_tensor(torch, rows, columns, batch, dtype, first_major):
    bits = _dtype_bits(dtype)
    raw = torch.empty(rows * columns * batch * bits // 8, dtype=torch.uint8, device="cuda")
    storage = raw.view(_torch_dtype(torch, dtype))
    strides = (1, rows, rows * columns) if first_major else (columns, 1, rows * columns)
    logical = torch.as_strided(storage, (rows, columns, batch), strides)
    return raw, logical


def _sparse_input(torch, rows, K_dim, batch, dtype, major, salt):
    raw, logical = _regular_tensor(torch, rows, K_dim, batch, dtype, first_major=major != "k")
    logical.zero_()
    row_ids = torch.arange(rows, device="cuda", dtype=torch.int64)
    k_indices = []
    values = []
    for batch_index in range(batch):
        source_row = row_ids % 32
        k_index = (source_row * (1 + salt) + batch_index * 7) % K_dim
        value = 1 + ((row_ids + batch_index + salt) % 2)
        logical[row_ids, k_index, batch_index] = value.to(logical.dtype)
        k_indices.append(k_index)
        values.append(value.to(torch.float32))
    return {"raw": raw, "source": logical, "k_indices": k_indices, "values": values}


def _output_tensor(torch, rows, columns, batch, dtype, major):
    raw, logical = _regular_tensor(torch, rows, columns, batch, dtype, first_major=major == "m")
    logical.zero_()
    return {"raw": raw, "source": logical}


def prepare_data(**config):
    """Allocate one deterministic input set shared by TIRx and cuDNN Frontend."""
    import torch

    config = _without_label(config)
    M, N, K_dim, L = (config[key] for key in ("M", "N", "K", "L"))
    a_data = _sparse_input(torch, M, K_dim, L, config["ab_dtype"], config["a_major"], 0)
    b_data = _sparse_input(torch, N, K_dim, L, config["ab_dtype"], config["b_major"], 0)
    tirx_ab12 = _output_tensor(torch, M, N, L, config["ab12_dtype"], config["c_major"])
    source_ab12 = _output_tensor(torch, M, N, L, config["ab12_dtype"], config["c_major"])
    tirx_c = _output_tensor(torch, M, N // 2, L, config["c_dtype"], config["c_major"])
    source_c = _output_tensor(torch, M, N // 2, L, config["c_dtype"], config["c_major"])
    return {
        "a": a_data,
        "b": b_data,
        "tirx_ab12": tirx_ab12,
        "source_ab12": source_ab12,
        "tirx_c": tirx_c,
        "source_c": source_c,
    }


def _load_reference_source():
    from tirx_kernels.ported.cudnn._reference import load_reference_module

    return load_reference_module("cudnn.gemm.cutedsl.dense.swiglu.dense_gemm_persistent_swiglu")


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
    ab12 = data["source_ab12"]["source"]
    c = data["source_c"]["source"]
    a_cute = from_dlpack(a, assumed_align=16).mark_layout_dynamic(
        leading_dim=0 if config["a_major"] == "m" else 1
    )
    b_cute = from_dlpack(b, assumed_align=16).mark_layout_dynamic(
        leading_dim=0 if config["b_major"] == "n" else 1
    )
    ab12_cute = from_dlpack(ab12, assumed_align=16).mark_layout_dynamic(
        leading_dim=0 if config["c_major"] == "m" else 1
    )
    c_cute = from_dlpack(c, assumed_align=16).mark_layout_dynamic(
        leading_dim=0 if config["c_major"] == "m" else 1
    )
    kernel = module.PersistentDenseGemmKernel(
        acc_dtype={"float16": cutlass.Float16, "float32": cutlass.Float32}[config["acc_dtype"]],
        use_2cta_instrs=config["mma_tiler_mn"][0] == 256,
        mma_tiler_mn=tuple(config["mma_tiler_mn"]),
        cluster_shape_mn=tuple(config["cluster_shape_mn"]),
    )
    cluster_size = config["cluster_shape_mn"][0] * config["cluster_shape_mn"][1]
    max_active_clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_size)
    executable = cute.compile(
        kernel,
        a=a_cute,
        b=b_cute,
        ab12=ab12_cute,
        c=c_cute,
        alpha=config["alpha"],
        max_active_clusters=max_active_clusters,
        stream=make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
    )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def launch():
        executable(a, b, ab12, c, config["alpha"], stream)

    launch._keep_alive = (executable, a, b, ab12, c, stream)
    return launch


def _tirx_launch(executable, data, alpha):
    a = data["a"]["raw"]
    b = data["b"]["raw"]
    ab12 = data["tirx_ab12"]["raw"]
    c = data["tirx_c"]["raw"]

    def launch():
        executable(a, b, ab12, c, alpha)

    launch._keep_alive = (a, b, ab12, c)
    return launch


def _assert_close(torch, actual, expected, *, label):
    actual_f32 = actual.float()
    if actual_f32.shape != expected.shape:
        raise AssertionError(f"{label} shape mismatch: {actual_f32.shape} != {expected.shape}")
    close = torch.isclose(actual_f32, expected, atol=0.01, rtol=0.01)
    if bool(torch.all(close).item()):
        return
    absolute_error = torch.abs(actual_f32 - expected)
    allowed_error = 0.01 + 0.01 * torch.abs(expected)
    excess = absolute_error - allowed_error
    worst_index = int(torch.argmax(excess).item())
    raise AssertionError(
        f"{label} mismatch: value={float(actual_f32.reshape(-1)[worst_index].item())}, "
        f"expected={float(expected.reshape(-1)[worst_index].item())}, "
        f"absolute_error={float(absolute_error.reshape(-1)[worst_index].item())}"
    )


def _validate_outputs(data, *, with_source):
    """Hold TIRx to the upstream kernel's outputs on the same bytes.

    The upstream implementation is the sole arbiter. Without it (references
    disabled in a bench run) there is nothing to compare against, so numeric
    validation only runs when the source ran.
    """
    import torch

    if not with_source:
        return
    _assert_close(
        torch,
        data["tirx_ab12"]["source"],
        data["source_ab12"]["source"].float(),
        label="TIRx AB12 versus source",
    )
    _assert_close(
        torch,
        data["tirx_c"]["source"],
        data["source_c"]["source"].float(),
        label="TIRx C versus source",
    )


def run_test(*, backend_config=None, **config):
    """Compare TIRx with the cuDNN Frontend kernel on identical inputs."""
    import torch

    from tirx_kernels.runner import compile_kernel

    kernel_config = _without_label(config)
    data = prepare_data(**kernel_config)
    tirx_launch = _tirx_launch(
        compile_kernel(
            get_kernel(**kernel_config, backend_config=backend_config),
            backend_config=backend_config,
        ),
        data,
        kernel_config["alpha"],
    )
    source_launch = _compile_reference(data, kernel_config)
    tirx_launch()
    source_launch()
    torch.cuda.synchronize()
    _validate_outputs(data, with_source=True)
    return {"max_abs": float(data["source_ab12"]["source"].float().abs().amax().item())}


def prepare_bench(*, backend_config=None, **config):
    """Compile only TIRx; reference imports and CUDA work stay in ``run_gpu``."""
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
    """Validate once, then time pure launches with the canonical timer."""
    import torch

    from tirx_kernels.runner import bench, external_references_enabled

    config = {**prepared["config"], **kwargs}
    kernel_config = _without_label(config)
    data = prepare_data(**kernel_config)
    tirx_launch = _tirx_launch(prepared["executable"], data, kernel_config["alpha"])
    tirx_launch()
    torch.cuda.synchronize()
    with_source = external_references_enabled()
    references = None
    if with_source:
        source_launch = _compile_reference(data, kernel_config)
        source_launch()
        torch.cuda.synchronize()
        references = {"cudnn_frontend": lambda: source_launch}
    _validate_outputs(data, with_source=with_source)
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
