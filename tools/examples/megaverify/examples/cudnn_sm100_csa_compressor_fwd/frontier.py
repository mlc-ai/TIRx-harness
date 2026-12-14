# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 CSA compressor forward kernel."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.cudnn.csa import compressor_fwd_sm100 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run"}


def case(label, seq_lens, head_dim=128, coff=2, capacity_pad=0):
    return original._cfg(label, tuple(seq_lens), head_dim, coff, capacity_pad)


_SMALL_CASES = (
    case("c2_d128_two_seqs", (40, 23)),
    case("c1_d128_two_seqs", (40, 23), coff=1),
    case("c2_d65_vec1", (24,), head_dim=65),
    case("c1_d65_vec1", (24,), head_dim=65, coff=1),
    case("c2_d512_four_col_groups", (12,), head_dim=512),
    case("c2_short_and_empty", (3, 0, 17, 9)),
    case("c2_padding_blocks", (13, 9), capacity_pad=3),
    case("c1_padding_blocks", (13, 9), coff=1, capacity_pad=3),
)
# A thread's work is one block's columns: no shape is deeper than the small frontiers.
_LARGE_CASES = ()
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The original's largest benchmark shape: three 8192-token sequences, head dim 512, coff 2 (6144 x 4 CTAs).
_PRESSURE_CASES = ({**case("pressure_b3_s8192_d512_c2", (8192, 8192, 8192), head_dim=512),
                   "upstream_not_run": "Racecheck exceeds the 1200 s cell limit at this shape (Synccheck is clean in "
                                       "68 s)"},)


def _cost(n):
    return {**case(f"cost_seqs{n}", (2048,) * n), "series": "sequences", "size": n}


_COST_CASES = tuple(_cost(n) for n in (1, 2, 4))
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=("head_dim", "coff", "capacity_pad"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_config)


_FAULTS = {
    # The score and kv rows of the window, read without their permissions.
    "no_window_take": Fault(
        "                mk.take(launcher, item, owns=window_owns(column, token, block_in_sequence))\n",
        "",
        {"c2_d128_two_seqs": {"verdict": "error"}}),
    # The out slice declared one element short.
    "short_out": Fault(
        "W(out[bb * txl.int32(head_dim) + column : bb * txl.int32(head_dim) + column + vec])",
        "W(out[bb * txl.int32(head_dim) + column : bb * txl.int32(head_dim) + column + vec - 1])",
        {"c1_d128_two_seqs": {"verdict": "error"}, "c2_padding_blocks": {"verdict": "error"},
         "c2_short_and_empty": {"verdict": "error"}}),
    # A block that is not its sequence's first: the four previous-block rows it reads (coff 2) left undeclared (S3).
    "previous_rows_undeclared": Fault("present = block_in_sequence > 0", "present = block_in_sequence < 0",
                                      {"c2_d128_two_seqs": {"verdict": "error"}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class CudnnSm100CsaCompressorFwd(Example):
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
        seq_lens, head_dim, coff = c["seq_lens"], c["head_dim"], c["coff"]
        width = coff * head_dim
        tokens = [0]
        blocks = [0]
        for length in seq_lens:
            tokens.append(tokens[-1] + length)
            blocks.append(blocks[-1] + length // 4)
        nb_total = blocks[-1] + c["capacity_pad"]
        rng = np.random.default_rng(1234)
        bf16 = lambda n: rng.standard_normal(n, dtype=np.float32).astype(ml_dtypes.bfloat16)
        return {
            "kv": bf16(tokens[-1] * width),
            "score": bf16(tokens[-1] * width),
            "ape": rng.standard_normal(4 * width, dtype=np.float32),
            "cu_seqlens": np.array(tokens, np.int32),
            "cu_seqlens_comp": np.array(blocks, np.int32),
            "out": np.zeros(nb_total * head_dim, ml_dtypes.bfloat16),
            "nb_total": np.int32(nb_total),
            "n_seq": np.int32(len(seq_lens)),
        }




EXAMPLE = CudnnSm100CsaCompressorFwd()
