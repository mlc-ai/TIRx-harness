# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the pinned FlashInfer LayerNorm source."""

from __future__ import annotations


import ml_dtypes
import numpy as np
from tvm_tirx.ir.stmt import RegionStmt, SeqStmt
from tvm_tirx.tirx import const as tirx_const

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.norm import layernorm as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}


def case(
    label,
    *,
    M=2,
    H=128,
    input_layout="compact",
    output_layout="compact",
    enable_pdl=False,
    eps=1e-6,
    x_row_stride=None,
    y_row_stride=None,
):
    result = {
        "label": label,
        "M": M,
        "H": H,
        "input_layout": input_layout,
        "output_layout": output_layout,
        "enable_pdl": enable_pdl,
        "eps": eps,
    }
    if x_row_stride is not None:
        result["x_row_stride"] = x_row_stride
    if y_row_stride is not None:
        result["y_row_stride"] = y_row_stride
    return result




_SMALL_CASES = (
    case("one_warp_full_check", H=128),
    case(
        "strided_tail_check",
        M=3,
        H=500,
        input_layout="strided",
        output_layout="strided",
        eps=1e-4,
        x_row_stride=1000,
        y_row_stride=1500,
    ),
)


_LARGE_CASES = tuple(
    {**config, "label": "large_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if not config["enable_pdl"] and config["M"] == 128 and config["H"] in (128, 16384)
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(f"cost_rows_m{M}", series="rows", size=M, M=M, H=1024) for M in (1, 3, 128)
) + tuple(
    _cost(f"cost_hidden_h{H}", series="hidden", size=H, M=3, H=H)
    for H in (128, 1024, 16384)
)


_GPU_BENCH_CASES = tuple(
    config
    for config in original.BENCH_CONFIGS
    if not config["enable_pdl"]
)


def _config(config):
    return {
        key: value
        for key, value in config.items()
        if key not in {"label", "series", "size", "expected_verdicts"}
    }


def _bind_cost_launch(kernel, config):
    """Bind the dynamic row-grid extent for NumSim's non-analysis cost floor."""
    if len(kernel.body.seq) != 1:
        raise RuntimeError("expected one LayerNorm device-entry region")
    entry = kernel.body.seq[0]
    args = list(entry.args)
    args[0] = tirx_const(int(config["M"]), "int32")
    rebound = RegionStmt(
        entry.op,
        args,
        entry.body_params,
        entry.attrs,
        entry.body,
        entry.result_vars,
        entry.loc,
    )
    return kernel.with_body(SeqStmt([rebound], loc=kernel.body.loc))


def _storage_size(M, H, stride):
    return (M - 1) * stride + H


_PDL_CASES = tuple({**c, "label": c["label"] + "_pdl", "enable_pdl": True} for c in _SMALL_CASES[:1])
_CHECKER_CASES = _CHECKER_CASES + _PDL_CASES
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)
# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("input_layout", "output_layout", "enable_pdl"),
    covered=_CHECKER_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


_FAULTS = {
    'missing_statistics_take': Fault(
        '            mk.take(launcher, thread_item, owns=statistics_owns)\n',
        '            pass  # fault: statistics input loan is absent\n',
        {'strided_tail_check': {'verdict': 'error'}}),
    'missing_affine_take': Fault(
        '            mk.take(launcher, thread_item, owns=affine_owns)\n',
        '            pass  # fault: affine loans are absent\n',
        {'strided_tail_check': {'verdict': 'error'}}),
    'missing_statistics_close_barrier': Fault(
        ('            rstd = _rsqrt_approx_ftz(shifted_var)\n'
         '            txl.ptx.bar.sync(txl.uint32(0))\n'
         '\n'),
        ('            rstd = _rsqrt_approx_ftz(shifted_var)\n'
         '            pass  # fault: statistics closing barrier is absent\n'
         '\n'),
        {'strided_tail_check': {'verdict': 'error'}}),
    'missing_pdl_wait': Fault(
        '            txl.ptx.griddepcontrol.wait()\n',
        '            pass  # fault: no griddepcontrol.wait\n',
        {'one_warp_full_check_pdl': {'verdict': 'error'}}),
    'no_mean_reduce_bar_sync': Fault(
        '                txl.ptx.bar.sync(txl.uint32(0))\n                block_sum = ',
        '                block_sum = ',
        {'strided_tail_check': {'verdict': 'error'}}),
    # the boundary: the output store's column guard
    'store_past_columns': Fault(
        '                y_offset = row * y_row_stride + txl.cast(col, "int64")\n                with txl.if_(col < H), txl.then_():\n',
        '                y_offset = row * y_row_stride + txl.cast(col, "int64")\n                with txl.if_(col < H + vec), txl.then_():\n',
        {'strided_tail_check': {'verdict': 'error'}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferLayernorm(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS

    def kernel(self, config):
        values = _config(config)
        migrated = program.get_kernel(**values, backend_config=_OFFLINE_BACKEND)
        if "series" in config:
            migrated = _bind_cost_launch(migrated, config)
        return migrated

    def checker_inputs(self, config):
        c = _config(config)
        M, H = int(c["M"]), int(c["H"])
        x_stride = int(
            c.get("x_row_stride", H if c["input_layout"] == "compact" else 2 * H)
        )
        y_stride = int(
            c.get("y_row_stride", H if c["output_layout"] == "compact" else 2 * H)
        )
        return {
            "out": np.zeros(_storage_size(M, H, y_stride), dtype=ml_dtypes.bfloat16),
            "x": np.linspace(-1, 1, _storage_size(M, H, x_stride), dtype=np.float32).astype(
                ml_dtypes.bfloat16
            ),
            "gamma": np.linspace(0.5, 1.5, H, dtype=np.float32),
            "beta": np.linspace(-0.25, 0.25, H, dtype=np.float32),
            "runtime_M": M,
            "runtime_eps": float(c["eps"]),
            "y_row_stride": y_stride,
            "x_row_stride": x_stride,
        }





EXAMPLE = FlashinferLayernorm()
