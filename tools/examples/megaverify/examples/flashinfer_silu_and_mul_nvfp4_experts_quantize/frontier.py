# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400),
# Copyright (c) 2019-2023, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for fused expert SiLU/multiply NVFP4 quantization."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.activation import silu_and_mul_nvfp4_experts_quantize as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}


def case(
    label,
    *,
    dtype="float16",
    n_experts=2,
    m=3,
    k=256,
    mask_mode="rand",
):
    return {
        "label": label,
        "dtype": dtype,
        "n_experts": n_experts,
        "m": m,
        "k": k,
        "mask_mode": mask_mode,
    }


_CASE_CONFIGS = (
    case("fp16_uneven_partition", n_experts=2, m=3, k=256),
    case("fp16_full_mask", n_experts=2, m=128, k=64, mask_mode="full"),
    case("fp16_padded_k_subwarp", n_experts=2, m=64, k=16),
)


_SMALL_CASES = tuple({**config, "label": config["label"] + "_check"} for config in _CASE_CONFIGS)
# Two benchmark rows at their real shape (decode rows; 512-thread CTAs), and the grid capped at 4 x 148 CTAs with
# 2048 threads of each of two experts running a second grid-stride round.
_LARGE_CASES = (
    case("large_decode_fp16", n_experts=8, m=16, k=2048),
    case("large_k4096", n_experts=4, m=128, k=4096),
    case("large_fp16_two_rounds", n_experts=2, m=600, k=4096, mask_mode="full"),
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark's heaviest row (the source's largest test shape: up to 44 grid-stride rounds per thread).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] == "fp16_b128_m2048_k2048"
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(
        f"cost_rows_m{m}",
        series="rows",
        size=m,
        n_experts=4,
        m=m,
        k=256,
        mask_mode="full",
    )
    for m in (1, 16, 64)
) + tuple(
    _cost(
        f"cost_hidden_k{k}",
        series="hidden",
        size=k,
        n_experts=4,
        m=32,
        k=k,
        mask_mode="full",
    )
    for k in (16, 256, 1024)
)


_GPU_CASES = tuple(original.CONFIGS)
_GPU_LABELS = {config["label"] for config in _GPU_CASES}
_GPU_BENCH_CASES = tuple(
    config for config in original.BENCH_CONFIGS if config["label"] not in _GPU_LABELS
)


_ACCEPTANCE_KEYS = {"label", "series", "size", "expected_verdicts"}


def _config(config):
    return {key: value for key, value in config.items() if key not in _ACCEPTANCE_KEYS}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(_GPU_CASES, pairs=("dtype", "mask_mode"), covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES), view=_config)


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


def _mask_values(n_experts, m, mode):
    if mode == "full":
        return np.full(n_experts, m, dtype=np.int32)
    return (np.arange(n_experts, dtype=np.int32) * 7 % m) + 1



def _accepted(fault):
    """A control that is not a defect: clean on its frontiers."""
    import dataclasses

    return dataclasses.replace(fault, expect={f: {"verdict": "clean"} for f in fault.expect})

_FAULTS = {
    'missing_input_take': Fault(
        '                    mk.take(launcher, item, owns=input_owns)\n',
        '                    pass  # fault: first input loan is absent\n',
        {'fp16_uneven_partition_check': {'verdict': 'error'}}),
    # ---- idle threads (S2): past block_x in a warp-rounded CTA (2 or 8 threads), past the expert's last chunk ----
    "threads_past_block_x_work": _without(
        "        if block_x % 32:\n            with txl.if_(tx < block_x), txl.then_():\n",
        ("fp16_padded_k_subwarp_check", "fp16_full_mask_check"),
        new="        if block_x % 32:\n            with txl.if_(tx < block_x + 32), txl.then_():\n"),
    # Not a defect on any input: the extra iteration's row is past the expert's mask (every input masks within m)
    # and breaks before the task.
    "idle_threads_take_chunk": _accepted(_without(
        "            with txl.while_(global_idx < loop_bound):\n",
        ("fp16_full_mask_check",),
        new="            with txl.while_(global_idx < loop_bound + 1):\n")),
    # ---- schedule (S6): the grid stride one chunk short, so a thread's second chunk is another thread's ----
    "grid_stride_overlap": _without(
        "txl.assign(global_idx, global_idx + actual_stride)",
        ("large_fp16_two_rounds",),
        new="txl.assign(global_idx, global_idx + actual_stride - 1)"),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferSiluAndMulNvfp4ExpertsQuantize(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def checker_inputs(self, config):
        c = _config(config)
        n, m, k = int(c["n_experts"]), int(c["m"]), int(c["k"])
        host_dtype = np.float16 if c["dtype"] == "float16" else ml_dtypes.bfloat16
        return {
            "input_global": np.linspace(-2, 2, n * m * 2 * k, dtype=np.float32).astype(
                host_dtype
            ),
            "sf_scale": np.linspace(0.5, 1.5, n, dtype=np.float32),
            "out_global": np.zeros(n * m * k // 16, dtype=np.uint64),
            "sf_out": np.zeros(
                n * original._padded_m(m) * original._padded_k_sf(k), dtype=np.uint8
            ),
            "mask": _mask_values(n, m, str(c["mask_mode"])),
            "num_rows": n * m,
            "num_cols": k,
            "num_experts": n,
            "use_silu_and_mul": 1,
        }





EXAMPLE = FlashinferSiluAndMulNvfp4ExpertsQuantize()
