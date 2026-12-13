# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar,
# Pradeep Ramani, Tri Dao.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
# SPDX-License-Identifier: Apache-2.0 AND MIT AND BSD-3-Clause
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 blk64 split-attention forward combine kernel."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.cudnn.bsa import block_sparse_attention_forward_combine_sm100_blk64 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run"}


def case(label, *, batch=1, num_heads=1, seqlen_q, kv_splits, data_pattern="mixed"):
    return original._config(label, batch=batch, num_heads=num_heads, seqlen_q=seqlen_q, kv_splits=kv_splits,
                            seed=0, data_pattern=data_pattern)


# A partial tile's threads read their out-of-range rows' ring fragments, never loaded, and discard them, as the
# original does: upstream asks for review; MK checks the permissions.
_REVIEW = {"racecheck": "review", "synccheck": "review", "racecheck-port": "review", "synccheck-port": "review"}
# Upstream Racecheck sometimes stops before that with "analysis incomplete" (retired_records_unobserved), on both
# kernels and depending on the schedule (about one run in four on b2_h3_sq20_s4).
_REVIEW_OR_STOP = {**_REVIEW, "racecheck": ("review", "incomplete"), "racecheck-port": ("review", "incomplete")}

_SMALL_CASES = (
    {**case("sq17_s3_tail_tile", seqlen_q=17, kv_splits=3), "expected_verdicts": _REVIEW_OR_STOP},
    {**case("b2_h3_sq20_s4", batch=2, num_heads=3, seqlen_q=20, kv_splits=4), "expected_verdicts": _REVIEW_OR_STOP},
    case("sq16_s2_all_dead", seqlen_q=16, kv_splits=2, data_pattern="all_dead"),
    # More splits than the four-stage ring: the ring wraps.
    case("h2_sq16_s9", num_heads=2, seqlen_q=16, kv_splits=9),
    # 256 splits: 32 LSE slots per stats thread.
    # Upstream Racecheck stops with "analysis incomplete" here.
    {**case("sq5_s256", seqlen_q=5, kv_splits=256),
     "expected_verdicts": {**_REVIEW, "racecheck": "incomplete", "racecheck-port": "incomplete"}},
)
# A CTA's work is one tile over its splits: the small frontiers' 9 and 256 splits are deeper than any benchmark row.
_LARGE_CASES = ()
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The original's largest benchmark shape: 8 heads x 2048 queries, 8 splits (1024 x 2 CTAs).
_PRESSURE_CASES = (case("pressure_h8_sq2048_s8", num_heads=8, seqlen_q=2048, kv_splits=8),)


def _cost(n):
    return {**case(f"cost_sq{n}", num_heads=4, seqlen_q=n, kv_splits=4), "series": "queries", "size": n}


_COST_CASES = tuple(_cost(n) for n in (256, 512, 1024))
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = covering(original.CONFIGS, pairs=("kv_splits", "data_pattern"),
                     covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES,
                     view=lambda case: {key: value for key, value in _config(case).items() if key != "seed"})


_FAULTS = {
    # The stats threads write the normalized weights the other threads read after the CTA barrier: without the
    # barrier, MK sees the CTA's threads race.
    "no_weights_barrier": Fault(
        '''        txl.ptx.bar.sync(txl.uint32(0))

        max0_bits = txl.local_scalar("uint32")''',
        '''        max0_bits = txl.local_scalar("uint32")''',
        {"b2_h3_sq20_s4": {"verdict": "error"}, "sq16_s2_all_dead": {"verdict": "error"}}),
    # S1: the four-stage ring over nine splits: a stage read before its cp.async group completed.
    "no_ring_wait": Fault(
        """            txl.ptx.cp.async_.wait_group(_STAGES - 1)

            part0 = """,
        """            part0 = """,
        {"h2_sq16_s9": {"verdict": "error"}}),
    # The thread's output fragments declared one element short.
    "short_out": Fault(
        "owns += (W(out[at : at + txl.if_then_else(flat < row_extent, 4, 0)]),)",
        "owns += (W(out[at : at + txl.if_then_else(flat < row_extent, 3, 0)]),)",
        {"sq17_s3_tail_tile": {"verdict": "error"}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class CudnnSm100BsaForwardCombineBlk64(Example):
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
        b, h, s, n = c["batch"], c["num_heads"], c["seqlen_q"], c["kv_splits"]
        rng = np.random.default_rng(1234)
        lse = 2.0 * rng.standard_normal((b, n, h, s), dtype=np.float32)
        split = np.arange(n).reshape(1, -1, 1, 1)
        head = np.arange(h).reshape(1, 1, -1, 1)
        query = np.arange(s).reshape(1, 1, 1, -1)
        batch = np.arange(b).reshape(-1, 1, 1, 1)
        if c["data_pattern"] == "all_dead":
            dead = np.ones(lse.shape, bool)
        else:
            dead = (split > 0) & (((3 * split + 5 * head + query + batch) % 11) == 0)
        lse = np.where(dead, np.float32(-np.inf), lse).astype(np.float32)
        o = rng.standard_normal((b, n, h, s, original._HEAD_DIM), dtype=np.float32)
        o = np.where(dead[..., None], np.float32(np.nan), o).astype(np.float32)
        mul, s1, s2 = original._fast_divmod(s)
        return {
            "o_partial": o.reshape(-1),
            "lse_partial": lse.reshape(-1),
            "out": np.zeros(b * s * h * original._HEAD_DIM, ml_dtypes.bfloat16),
            "lse": np.zeros(b * s * h, np.float32),
            "batch": np.int32(b),
            "num_heads": np.int32(h),
            "seqlen_q": np.int32(s),
            "num_splits": np.int32(n),
            "seqlen_div_mul": np.uint32(mul).view(np.int32),
            "seqlen_div_s1": np.int32(s1),
            "seqlen_div_s2": np.int32(s2),
        }




EXAMPLE = CudnnSm100BsaForwardCombineBlk64()
