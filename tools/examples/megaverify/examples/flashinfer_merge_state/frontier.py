# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2023 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the pinned FlashInfer merge-state source."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.cascade import merge_state as original


def case(
    label,
    *,
    dtype="float16",
    seq_len=3,
    num_heads=1,
    head_dim=64,
    arch="sm_100a",
):
    return {
        "label": label,
        "dtype": dtype,
        "seq_len": seq_len,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "arch": arch,
    }


_CASE_CONFIGS = (
    case("fp16_partial_warp_d64", seq_len=3, num_heads=1, head_dim=64),
    case(
        "bf16_partial_warp_d128",
        dtype="bfloat16",
        seq_len=3,
        num_heads=3,
        head_dim=128,
    ),
    case("fp16_full_warps_d256", seq_len=5, num_heads=2, head_dim=256),
    case(
        "bf16_vec16_d512",
        dtype="bfloat16",
        seq_len=5,
        num_heads=2,
        head_dim=512,
    ),
    case("fp16_max_block_d64", seq_len=1, num_heads=128, head_dim=64),
    case(
        "bf16_max_block_d128", dtype="bfloat16", seq_len=1, num_heads=64, head_dim=128
    ),
    case("fp16_max_block_d256", seq_len=1, num_heads=32, head_dim=256),
    case(
        "fp16_int64_offset",
        seq_len=4_194_305,
        num_heads=1,
        head_dim=512,
    ),
    case(
        "bf16_thor_flat_index",
        dtype="bfloat16",
        seq_len=3,
        num_heads=3,
        head_dim=128,
        arch="sm_110a",
    ),
)


_SMALL_CASES = tuple(
    {**config, "label": config["label"] + "_check"} for config in _CASE_CONFIGS[:1]
)
# The benchmark's per-CTA work (one position of 32 heads at d 128 / 256, 8 heads at d 512) on 16 CTAs.
_LARGE_CASES = (
    case(
        "large_bf16_s16_h32_d128",
        dtype="bfloat16",
        seq_len=16,
        num_heads=32,
        head_dim=128,
    ),
    case("large_fp16_s16_h32_d256", seq_len=16, num_heads=32, head_dim=256),
    case("large_fp16_s16_h8_d512", seq_len=16, num_heads=8, head_dim=512),
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark's largest grid (16384 positions at d 128) and its heaviest CTA (32 heads at d 256).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("fp16_s16384_h32_d128", "fp16_s2048_h32_d256")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(
        f"cost_positions_s{seq_len}",
        series="positions",
        size=seq_len,
        seq_len=seq_len,
        num_heads=8,
        head_dim=128,
    )
    for seq_len in (1, 16, 64)
) + tuple(
    _cost(
        f"cost_heads_h{num_heads}",
        series="heads",
        size=num_heads,
        seq_len=16,
        num_heads=num_heads,
        head_dim=128,
    )
    for num_heads in (1, 8, 32)
)


_GPU_CASES = tuple(original.CONFIGS)
_GPU_LABELS = {config["label"] for config in _GPU_CASES}
_GPU_BENCH_CASES = tuple(
    config for config in original.BENCH_CONFIGS if config["label"] not in _GPU_LABELS
)


_ACCEPTANCE_KEYS = {"label", "series", "size", "arch", "expected_verdicts"}


def _config(config):
    return {key: value for key, value in config.items() if key not in _ACCEPTANCE_KEYS}


# The original's configurations that, with the frontiers, take every value of every parameter (example.covering).
_GPU_ONLY = covering(_GPU_CASES, covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES), view=_config)


def _backend(config):
    return {"cuda": {"arch": str(config.get("arch", "sm_100a"))}}


_FAULTS = {
    'missing_vector_take': Fault(
        '                mk.take(launcher, item, owns=owns)\n',
        '                pass  # fault: vector-item loan is absent\n',
        {'fp16_partial_warp_d64_check': {'verdict': 'error'}}),
    'missing_scalar_take': Fault(
        '                    mk.take(launcher, item, owns=scalar_output)\n',
        '                    pass  # fault: scalar-output loan is absent\n',
        {'fp16_partial_warp_d64_check': {'verdict': 'error'}}),
    # The padding threads of the last warp (they would alias head num_heads) stay idle.
    'padding_threads_merge': Fault(
        '            with txl.if_(tid < nthreads), txl.then_():\n',
        '            with txl.if_(tid < nthreads + bdx), txl.then_():\n',
        {'fp16_partial_warp_d64_check': {'verdict': 'error'}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferMergeState(Example):
    original, program = original, program
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def get_kernel(self, module, config):
        values = _config(config)
        backend = _backend(config)
        return module.get_kernel(**values, backend_config=backend)

    def checker_inputs(self, config):
        c = _config(config)
        seq_len = int(c["seq_len"])
        num_heads = int(c["num_heads"])
        head_dim = int(c["head_dim"])
        host_dtype = np.float16 if c["dtype"] == "float16" else ml_dtypes.bfloat16
        vector_count = seq_len * num_heads * head_dim
        scalar_count = seq_len * num_heads
        return {
            "v_a": np.linspace(-2, 2, vector_count, dtype=np.float32).astype(host_dtype),
            "s_a": np.linspace(-1, 1, scalar_count, dtype=np.float32),
            "v_b": np.linspace(2, -2, vector_count, dtype=np.float32).astype(host_dtype),
            "s_b": np.linspace(1, -1, scalar_count, dtype=np.float32),
            "v_merged": np.zeros(vector_count, dtype=host_dtype),
            "s_merged": np.zeros(scalar_count, dtype=np.float32),
        }





EXAMPLE = FlashinferMergeState()
