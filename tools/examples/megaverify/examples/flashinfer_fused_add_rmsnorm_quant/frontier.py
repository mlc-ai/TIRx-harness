# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for pinned fused-add RMSNorm FP8 quantization."""

from __future__ import annotations


import ml_dtypes
import numpy as np
from tvm_tirx.ir.stmt import RegionStmt, SeqStmt
from tvm_tirx.tirx import const as tirx_const

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.norm import fused_add_rmsnorm_quant as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_UPSTREAM_TAIL_REVIEW = {
    "racecheck": "review",
    "synccheck": "review",
    "racecheck-port": "review",
    "synccheck-port": "review",
}
_META = {
    "label",
    "series",
    "size",
    "expected_verdicts",
}


def case(
    label,
    *,
    input_dtype="float16",
    output_dtype="float8_e4m3fn",
    M=3,
    H=64,
    input_layout="compact",
    residual_layout="compact",
    output_layout="compact",
    enable_pdl=False,
    scale=1.0,
    eps=1e-6,
    x_row_stride=None,
    residual_row_stride=None,
    y_row_stride=None,
):
    result = {
        "label": label,
        "input_dtype": input_dtype,
        "output_dtype": output_dtype,
        "M": M,
        "H": H,
        "input_layout": input_layout,
        "residual_layout": residual_layout,
        "output_layout": output_layout,
        "enable_pdl": enable_pdl,
        "scale": scale,
        "eps": eps,
    }
    for name, value in (
        ("x_row_stride", x_row_stride),
        ("residual_row_stride", residual_row_stride),
        ("y_row_stride", y_row_stride),
    ):
        if value is not None:
            result[name] = value
    return result


def review_case(label, **kwargs):
    return {
        **case(label, **kwargs),
        "expected_verdicts": _UPSTREAM_TAIL_REVIEW,
    }


_SMALL_CASES = (
    case("fp16_e4m3_tpr8_check", M=16, H=64, scale=0.01),
    case("fp16_e4m3_warp_reduce", M=4, H=4096),
    review_case("fp16_e4m3_sync_vec1_check", H=16385),
    case("fp16_e4m3_cluster2_check", H=32768),
    case(
        "bf16_e4m3_cluster4_check",
        input_dtype="bfloat16",
        H=65536,
    ),
    case("fp16_e4m3_cluster8_check", H=131072),
    case(
        "bf16_e4m3_cluster16_check",
        input_dtype="bfloat16",
        H=262144,
    ),
    case(
        "bf16_e4m3_cluster1_fallback_check",
        input_dtype="bfloat16",
        M=1,
        H=1048576,
    ),
    review_case(
        "bf16_e4m3_full_strided_check",
        input_dtype="bfloat16",
        M=19,
        H=500,
        input_layout="strided",
        residual_layout="strided",
        output_layout="strided",
        scale=10.0,
        eps=1e-4,
        x_row_stride=1000,
        residual_row_stride=1500,
        y_row_stride=2000,
    ),
)


_LARGE_CASES = tuple(
    {**config, "label": "large_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if not config["enable_pdl"]
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(
        f"cost_rows_m{M}",
        series="rows",
        size=M,
        input_dtype="bfloat16",
        M=M,
        H=4096,
    )
    for M in (2, 32, 98)
) + tuple(
    _cost(
        f"cost_hidden_h{H}",
        series="hidden",
        size=H,
        input_dtype="bfloat16",
        M=32,
        H=H,
    )
    for H in (1024, 4096, 8192)
)


_GPU_BENCH_CASES = tuple(config for config in original.BENCH_CONFIGS if not config["enable_pdl"])


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def _bind_cost_launch(kernel, config):
    if len(kernel.body.seq) != 1:
        raise RuntimeError("expected one fused-add RMSNorm quant device entry")
    entry = kernel.body.seq[0]
    rows = int(original._source_config(int(config["H"]))["rows"])
    args = list(entry.args)
    args[0] = tirx_const((int(config["M"]) + rows - 1) // rows, "int32")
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


_PDL_CASES = tuple(
    {**c, "label": c["label"] + "_pdl", "enable_pdl": True}
    for c in _SMALL_CASES
    if c["label"] in ("fp16_e4m3_tpr8_check", "fp16_e4m3_cluster2_check")
)
_CHECKER_CASES = _CHECKER_CASES + _PDL_CASES
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)
# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("input_dtype", "output_dtype", "input_layout", "residual_layout", "output_layout", "enable_pdl"),
    covered=_CHECKER_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


_FAULTS = {
    'missing_partial_target_give': Fault(
        ('                    mk.give(\n'
         '                        sums, block_x, at=(0, 0), owns=partial_owns, completion="target"\n'
         '                    )\n'),
        '                    pass  # fault: target payload is not given\n',
        {'fp16_e4m3_cluster2_check': {'verdict': 'error'}}),
    'missing_sum_take': Fault(
        '                mk.take(sums, block_x, at=(0, 0), owns=reduction_owns)\n',
        '                pass  # fault: source mbarrier wait is absent\n',
        {'fp16_e4m3_cluster2_check': {'verdict': 'error'}}),
    'missing_output_take': Fault(
        '            mk.take(launcher, thread_item, owns=output_owns)\n',
        '            pass  # fault: output loan is absent\n',
        {'fp16_e4m3_tpr8_check': {'verdict': 'error'}}),
    'missing_pdl_wait': Fault(
        '            txl.ptx.griddepcontrol.wait()\n',
        '            pass  # fault: no griddepcontrol.wait\n',
        {'fp16_e4m3_tpr8_check_pdl': {'verdict': 'error'}}),
    # ---- the original's synchronization removed ----
    'no_mbarrier_init_fence': _without(
        '            txl.ptx.fence.mbarrier_init.release.cluster()\n', ('fp16_e4m3_cluster2_check',)),
    # The cluster's only cross-CTA traffic is the partials' st.async into each peer, which every CTA's sums wait
    # completes (complete_tx) before it reads them or exits; the barrier's arrive is relaxed (it releases nothing) and
    # a CTA handles one row block (no slot is reused). Removing it is not a defect.
    'no_final_cluster_barrier': Fault(
        ('            if cluster_n > 1:\n'
         '                txl.ptx.barrier.cluster.arrive.relaxed()\n'
         '                txl.ptx.barrier.cluster.wait()\n'),
        '            if cluster_n > 1:\n                pass\n',
        {'fp16_e4m3_cluster2_check': {'verdict': 'clean'}}),
    'no_block_reduce_bar_sync': _without(
        '                txl.ptx.bar.sync(txl.uint32(0))\n                final_sum = ',
        ('fp16_e4m3_warp_reduce',), new='                final_sum = '),
    'no_cp_async_wait': _without(
        '                txl.ptx.cp.async_.wait_group(0)\n', ('fp16_e4m3_tpr8_check',)),
    'no_sums_expect_tx_give': _without(
        ('                        mk.give(\n'
         '                            sums,\n'),
        ('fp16_e4m3_cluster2_check',),
        new=('                        (lambda *_, **__: None)(\n'
             '                            sums,\n')),
    # ---- the boundaries: the vector output store's row and column guards ----
    'store_past_rows': _without(
        '                vector_guard = txl.And(absolute_col + vec <= H, row_valid)\n',
        ('bf16_e4m3_full_strided_check',), new='                vector_guard = absolute_col + vec <= H\n'),
    'store_past_columns': _without(
        '                vector_guard = txl.And(absolute_col + vec <= H, row_valid)\n',
        ('bf16_e4m3_full_strided_check',), new='                vector_guard = row_valid\n'),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferFusedAddRmsnormQuant(Example):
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
        x_stride, residual_stride, y_stride = original._row_strides(c)
        host_dtype = np.float16 if c["input_dtype"] == "float16" else ml_dtypes.bfloat16
        output_dtype = (
            ml_dtypes.float8_e4m3fn
            if c["output_dtype"] == "float8_e4m3fn"
            else ml_dtypes.float8_e5m2
        )
        result = {
            "output": np.zeros(original._storage_size(M, H, y_stride), dtype=output_dtype),
            "input_buffer": np.linspace(
                -1, 1, original._storage_size(M, H, x_stride), dtype=np.float32
            ).astype(host_dtype),
            "residual": np.linspace(
                0.25,
                -0.75,
                original._storage_size(M, H, residual_stride),
                dtype=np.float32,
            ).astype(host_dtype),
            "weight": np.linspace(0.5, 1.5, H, dtype=np.float32).astype(host_dtype),
            "runtime_M": M,
            "scale_buffer": np.array([float(c["scale"])], dtype=np.float32),
            "runtime_eps": float(c["eps"]),
        }
        if not original._uses_compact_specialization(
            M,
            H,
            c["input_layout"],
            c["residual_layout"],
            c["output_layout"],
        ):
            result.update(
                y_row_stride=y_stride,
                x_row_stride=x_stride,
                residual_row_stride=residual_stride,
            )
        return result





EXAMPLE = FlashinferFusedAddRmsnormQuant()
