# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the pinned FlashInfer QK RMSNorm source."""

from __future__ import annotations


import ml_dtypes
import numpy as np
from tvm_tirx.ir.stmt import RegionStmt, SeqStmt
from tvm_tirx.tirx import const as tirx_const

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.norm import qk_rmsnorm as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}


def case(
    label,
    *,
    variant="rmsnorm",
    dtype="float16",
    B=2,
    N=3,
    H=128,
    input_layout="compact",
    output_layout="compact",
    enable_pdl=False,
    eps=1e-6,
    **strides,
):
    return {
        "label": label,
        "variant": variant,
        "dtype": dtype,
        "B": B,
        "N": N,
        "H": H,
        "input_layout": input_layout,
        "output_layout": output_layout,
        "enable_pdl": enable_pdl,
        "eps": eps,
        **strides,
    }


_CASE_CONFIGS = (
    case("h64_async_vec8", H=64),
    case("h111_sync_vec1", dtype="bfloat16", H=111),
    case("h4096_multiwarp", variant="gemma_rmsnorm", dtype="bfloat16", H=4096),
    case("h16385_sync_multiwarp", H=16385, B=1, N=2),
    case(
        "strided_abi",
        variant="gemma_rmsnorm",
        dtype="bfloat16",
        B=3,
        N=5,
        H=66,
        input_layout="strided",
        output_layout="strided",
        x_head_stride=70,
        x_batch_stride=364,
        y_head_stride=76,
        y_batch_stride=398,
    ),
)


_UPSTREAM_REVIEW = {
    "h64_async_vec8",
    "h111_sync_vec1",
    "h16385_sync_multiwarp",
    "strided_abi",
}


def _checker_case(config):
    checked = {**config, "label": config["label"] + "_check"}
    if config["label"] in _UPSTREAM_REVIEW:
        checked["expected_verdicts"] = {
            checker: "review"
            for checker in (
                "racecheck",
                "synccheck",
                "racecheck-port",
                "synccheck-port",
            )
        }
    return checked


_SMALL_CASES = tuple(_checker_case(config) for config in _CASE_CONFIGS)
_LARGE_CASES = tuple(
    {**config, "label": "large_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] == "rms_bf16_b32_n32_h128_xc_yc_pdl0"
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(f"cost_rows_b{B}", series="rows", size=B * 4, B=B, N=4, H=128)
    for B in (1, 99, 989)
) + tuple(
    _cost(f"cost_hidden_h{H}", series="hidden", size=H, B=19, N=7, H=H)
    for H in (64, 256, 512)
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
    if len(kernel.body.seq) != 1:
        raise RuntimeError("expected one QK RMSNorm device-entry region")
    entry = kernel.body.seq[0]
    rows = int(original._source_config(int(config["H"]))["rows"])
    grid = (int(config["B"]) * int(config["N"]) + rows - 1) // rows
    args = list(entry.args)
    args[0] = tirx_const(grid, "int32")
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


_PDL_CASES = tuple({**c, "label": c["label"] + "_pdl", "enable_pdl": True} for c in _SMALL_CASES[:1])
_CHECKER_CASES = _CHECKER_CASES + _PDL_CASES
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)
# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("dtype", "variant", "input_layout", "output_layout", "enable_pdl"),
    covered=_CHECKER_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


_FAULTS = {
    'missing_statistics_take': Fault(
        '            mk.take(launcher, thread_item, owns=statistics_owns)\n',
        '            pass  # fault: statistics loan is absent\n',
        {'h4096_multiwarp_check': {'verdict': 'error'}}),
    'missing_staged_take': Fault(
        '                mk.take(launcher, thread_item, owns=staged_owns)\n',
        '                pass  # fault: staged-input loan is absent\n',
        {'h64_async_vec8_check': {'verdict': 'error'}}),
    'missing_output_take': Fault(
        '            mk.take(launcher, thread_item, owns=output_owns)\n',
        '            pass  # fault: output loan is absent\n',
        {'strided_abi_check': {'verdict': 'error'}, 'h16385_sync_multiwarp_check': {'verdict': 'error'}}),
    'missing_statistics_close_barrier': Fault(
        ('\n'
         '            txl.ptx.bar.sync(txl.uint32(0))\n'
         '\n'),
        ('\n'
         '            pass  # fault: statistics closing barrier is absent\n'
         '\n'),
        {'h4096_multiwarp_check': {'verdict': 'error'}}),
    'missing_pdl_wait': Fault(
        '            txl.ptx.griddepcontrol.wait()\n',
        '            pass  # fault: no griddepcontrol.wait\n',
        {'h64_async_vec8_check_pdl': {'verdict': 'error'}}),
    'no_block_reduce_bar_sync': Fault(
        '                txl.ptx.bar.sync(txl.uint32(0))\n                final_sum = ',
        '                final_sum = ',
        {'h4096_multiwarp_check': {'verdict': 'error'}}),
    'no_cp_async_wait': Fault(
        '                txl.ptx.cp.async_.wait_group(0)\n',
        '',
        {'h64_async_vec8_check': {'verdict': 'error'}}),
    # ---- the boundaries: the output store's row and column guards ----
    'store_past_rows': Fault(
        '                predicate = txl.And(row_valid, col_valid)\n',
        '                predicate = col_valid\n',
        {'strided_abi_check': {'verdict': 'error'}}),
    'store_past_columns': Fault(
        '                predicate = txl.And(row_valid, col_valid)\n',
        '                predicate = row_valid\n',
        {'strided_abi_check': {'verdict': 'error'}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferQkRmsnorm(Example):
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
        B, N, H = int(c["B"]), int(c["N"]), int(c["H"])
        x_batch, x_head, y_batch, y_head = original._tensor_strides(c)
        host_dtype = np.float16 if c["dtype"] == "float16" else ml_dtypes.bfloat16
        x_size = original._storage_size(B, N, H, x_batch, x_head)
        y_size = original._storage_size(B, N, H, y_batch, y_head)
        return {
            "x": np.linspace(-1, 1, x_size, dtype=np.float32).astype(host_dtype),
            "weight": np.linspace(0.5, 1.5, H, dtype=np.float32).astype(host_dtype),
            "y": np.zeros(y_size, dtype=host_dtype),
            "runtime_B": B,
            "runtime_N": N,
            "runtime_eps": float(c.get("eps", original._DEFAULT_EPS)),
            "x_batch_stride": x_batch,
            "x_head_stride": x_head,
            "y_batch_stride": y_batch,
            "y_head_stride": y_head,
        }





EXAMPLE = FlashinferQkRmsnorm()
