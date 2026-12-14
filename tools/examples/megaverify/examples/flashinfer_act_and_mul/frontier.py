# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2024 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the pinned FlashInfer activation-and-multiply source."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.activation import act_and_mul as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_SOURCE_REMAINDER_RACE = {
    "racecheck": "error",
    "synccheck": "clean",
    "racecheck-port": "clean",
    "synccheck-port": "clean",
}
_UPSTREAM_ERF_INCOMPLETE = {
    checker: "incomplete"
    for checker in ("racecheck", "synccheck", "racecheck-port", "synccheck-port")
}


def case(label, *, act="silu", dtype="float16", num_tokens=2, d=128):
    return {
        "label": label,
        "act": act,
        "dtype": dtype,
        "num_tokens": num_tokens,
        "d": d,
    }


_CASE_CONFIGS = (
    case("silu_fp16_subwarp", d=128, num_tokens=17),
    case("silu_fp16_remainder_race", d=11008, num_tokens=1),
    case(
        "gelu_tanh_bf16_remainder_race",
        act="gelu_tanh",
        dtype="bfloat16",
        d=11008,
        num_tokens=1,
    ),
)


# The cases that reach the source's racing scalar remainder (the port removes it).
_REMAINDER_RACE = {"silu_fp16_remainder_race", "gelu_tanh_bf16_remainder_race"}


def _checker_case(config):
    checked = {**config, "label": config["label"] + "_check"}
    if config["label"] in _REMAINDER_RACE:
        checked["expected_verdicts"] = _SOURCE_REMAINDER_RACE
    elif config["act"] == "gelu":
        checked["expected_verdicts"] = _UPSTREAM_ERF_INCOMPLETE
    return checked


_SMALL_CASES = tuple(
    _checker_case(config)
    for config in _CASE_CONFIGS
    if config["label"] != "gelu_tanh_bf16_remainder_race"
)
# The benchmark's per-CTA work (one token of d = 4096, 11008, 16384) on 128 CTAs.
_LARGE_CASES = (
    case("large_silu_fp16_d4096_t128", d=4096, num_tokens=128),
    case("large_silu_fp16_d11008_t128", d=11008, num_tokens=128),
    case("large_silu_fp16_d16384_t128", d=16384, num_tokens=128),
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark's heaviest row on its largest grid (d 16384, 32768 tokens) and its uneven-loop row (d 11008).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("silu_fp16_d16384_t32768", "silu_fp16_d11008_t8192")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(
        f"cost_tokens_t{tokens}",
        series="tokens",
        size=tokens,
        num_tokens=tokens,
        d=4096,
    )
    for tokens in (1, 32, 128)
) + tuple(
    _cost(f"cost_hidden_d{d}", series="hidden", size=d, num_tokens=32, d=d)
    for d in (128, 4096, 16384)
)


_GPU_CASES = tuple(original.CONFIGS)
_GPU_LABELS = {config["label"] for config in _GPU_CASES}
_GPU_BENCH_CASES = tuple(
    config for config in original.BENCH_CONFIGS if config["label"] not in _GPU_LABELS
)


_ACCEPTANCE_KEYS = {
    "label",
    "series",
    "size",
    "expected_verdicts",
}


def _config(config):
    return {key: value for key, value in config.items() if key not in _ACCEPTANCE_KEYS}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(_GPU_CASES, pairs=("act", "dtype"), covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES), view=_config)


_FAULTS = {
    'missing_vector_take': Fault(
        '                mk.take(launcher, item, owns=owns)\n',
        '                pass  # fault: vector loan is absent\n',
        {'silu_fp16_subwarp_check': {'verdict': 'error'}}),
    'restore_source_remainder': Fault(
        '    rem = d - rem_off\n',
        '    rem = d % (block_size * VEC_SIZE)\n',
        {'silu_fp16_remainder_race_check': {'verdict': 'error'}}),
    # Lanes past the last vector (16 of the 32 at d = 128) stay out of the loop.
    'idle_lanes_take_vector': Fault(
        '        with txl.while_(idx < n_vec):\n',
        '        with txl.while_(idx < n_vec + 1):\n',
        {'silu_fp16_subwarp_check': {'verdict': 'error'}}),
    # The launch is not programmatic (enable_pdl=False upstream): the wait orders nothing, so MK may accept this.
    # The entry launches without programmatic stream serialization (enable_pdl=False, as the reference): the grid
    # starts after its prerequisite completes, so the wait orders nothing (PTX 9.7.15.14 binds it to a dependent grid).
    'no_pdl_wait': Fault(
        '        txl.ptx.griddepcontrol.wait()\n',
        '',
        {'silu_fp16_subwarp_check': {'verdict': 'clean'}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferActAndMul(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_act_and_mul/plan.md).
    defects = (
        Defect('scalar remainder loop re-stores vector outputs (write/write race)', kind='same-value', ptx='8.7.1', control='restore_source_remainder', upstream='racecheck'),
    )

    def checker_inputs(self, config):
        c = _config(config)
        tokens, d = int(c["num_tokens"]), int(c["d"])
        host_dtype = np.float16 if c["dtype"] == "float16" else ml_dtypes.bfloat16
        return {
            "input_global": np.linspace(-2, 2, tokens * 2 * d, dtype=np.float32)
            .astype(host_dtype)
            .reshape(tokens, 2 * d),
            "out_global": np.zeros((tokens, d), dtype=host_dtype),
        }





EXAMPLE = FlashinferActAndMul()
