# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the pinned FlashInfer RMSNorm source."""

from __future__ import annotations


import ml_dtypes
import numpy as np
from tvm_tirx.ir.stmt import RegionStmt, SeqStmt
from tvm_tirx.tirx import const as tirx_const

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.norm import rmsnorm as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_UPSTREAM_TAIL_REVIEW = {
    "racecheck": "review",
    "synccheck": "review",
    "racecheck-port": "review",
    "synccheck-port": "review",
}


def case(
    label,
    *,
    variant="rmsnorm",
    dtype="float16",
    M=3,
    H=64,
    input_layout="compact",
    output_layout="compact",
    enable_pdl=False,
    eps=1e-6,
    x_row_stride=None,
    y_row_stride=None,
):
    result = {
        "label": label,
        "variant": variant,
        "dtype": dtype,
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
    case("rms_fp16_tpr8_check", M=19, H=64),
    case("rms_fp16_warp_reduce", M=4, H=4096),
    {
        **case(
            "gemma_bf16_sync_vec1",
            variant="gemma_rmsnorm",
            dtype="bfloat16",
            H=16385,
        ),
        "expected_verdicts": _UPSTREAM_TAIL_REVIEW,
    },
    case("rms_fp16_cluster2_check", H=131072),
    case(
        "gemma_bf16_cluster4_check",
        variant="gemma_rmsnorm",
        dtype="bfloat16",
        H=262144,
    ),
    case("rms_fp16_cluster8_check", H=524288),
    case(
        "gemma_bf16_cluster16_check",
        variant="gemma_rmsnorm",
        dtype="bfloat16",
        H=1048576,
    ),
    {
        **case(
            "rms_fp16_strided_check",
            M=4,
            H=500,
            input_layout="strided",
            output_layout="strided",
            eps=1e-4,
            x_row_stride=1000,
            y_row_stride=1000,
        ),
        "expected_verdicts": _UPSTREAM_TAIL_REVIEW,
    },
)


_LARGE_CASES = tuple(
    {**config, "label": "large_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if not config["enable_pdl"] and config["variant"] == "rmsnorm"
)
# The programmatic-dependent-launch specialization (TIRx-harness tools/docs/megaverify/checker-design.md §3.17): every thread waits before its first global
# access, so nothing is declared launch-available. One single-CTA and one cluster case.
_PDL_CASES = tuple(
    {**config, "label": config["label"] + "_pdl", "enable_pdl": True}
    for config in _SMALL_CASES
    if config["label"] in ("rms_fp16_tpr8_check", "rms_fp16_cluster2_check")
)
_CHECKER_CASES = _SMALL_CASES + _PDL_CASES + _LARGE_CASES


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


# Fixed-H row scaling and fixed-M hidden-size scaling, using shapes from the pinned source's test/benchmark
# matrices. Each series contains at least three sizes and includes a source benchmark shape where available.
_COST_CASES = tuple(
    _cost(
        f"cost_{short}_m{M}",
        series=f"{short}_rows",
        size=M,
        variant=variant,
        dtype="bfloat16",
        M=M,
        H=4096,
        enable_pdl=False,
    )
    for short, variant in (
        ("rms", "rmsnorm"),
        ("gemma", "gemma_rmsnorm"),
    )
    for M in (2, 32, 98)
) + tuple(
    _cost(
        f"cost_{short}_h{H}",
        series=f"{short}_hidden",
        size=H,
        variant=variant,
        dtype="bfloat16",
        M=32,
        H=H,
        enable_pdl=False,
    )
    for short, variant in (
        ("rms", "rmsnorm"),
        ("gemma", "gemma_rmsnorm"),
    )
    for H in (1024, 4096, 8192)
)


_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {
        key: value
        for key, value in config.items()
        if key
        not in {
            "label",
            "series",
            "size",
            "expected_verdicts",
        }
    }


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("dtype", "variant", "input_layout", "output_layout", "enable_pdl"),
    covered=_CHECKER_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


def _bind_cost_launch(kernel, config):
    """Give NumSim's non-analysis floor the exact launch extent for this cost input.

    The source launch is ``ceildiv(runtime_M, rows)`` and every cost input passes
    ``runtime_M == M``.  The analysis-capable checkers can evaluate that dynamic
    launch, while the floor compiler requires the equivalent constant extent.
    """
    if len(kernel.body.seq) != 1:
        raise RuntimeError("expected one RMSNorm device-entry region")
    entry = kernel.body.seq[0]
    rows = original._source_config(int(config["H"]), backend_config=_OFFLINE_BACKEND)[
        "rows"
    ]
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


def _storage_size(M, H, stride):
    return (M - 1) * stride + H


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


_FAULTS = {
    'missing_partial_target_give': Fault(
        ('                    mk.give(\n'
         '                        sums, block_x, at=(0, 0), owns=partial_owns, completion="target"\n'
         '                    )\n'),
        '                    pass  # fault: target payload is not given\n',
        {'rms_fp16_cluster2_check': {'verdict': 'error'}}),
    'missing_sum_take': Fault(
        '                mk.take(sums, block_x, at=(0, 0), owns=reduction_owns)\n',
        '                pass  # fault: source mbarrier wait is absent\n',
        {'rms_fp16_cluster2_check': {'verdict': 'error'}}),
    'missing_pdl_wait': Fault(
        ('        if enable_pdl:\n'
         '            txl.ptx.griddepcontrol.wait()\n'),
        '        pass  # fault: no griddepcontrol.wait\n',
        {'rms_fp16_tpr8_check_pdl': {'verdict': 'error'}}),
    # ---- the original's synchronization removed, every launch take removed ----
    'no_mbarrier_init_fence': _without(
        '            txl.ptx.fence.mbarrier_init.release.cluster()\n', ('rms_fp16_cluster2_check',)),
    # The cluster's only cross-CTA traffic is the partials' st.async into each peer, which every CTA's sums wait
    # completes (complete_tx) before it reads them or exits; the barrier's arrive is relaxed (it releases nothing) and
    # a CTA handles one row block (no slot is reused). Removing it is not a defect.
    'no_final_cluster_barrier': Fault(
        ('            if cluster_n > 1:\n'
         '                txl.ptx.barrier.cluster.arrive.relaxed()\n'
         '                txl.ptx.barrier.cluster.wait()\n'),
        '            if cluster_n > 1:\n                pass\n',
        {'rms_fp16_cluster2_check': {'verdict': 'clean'}}),
    'no_block_reduce_bar_sync': _without(
        '                    )\n                txl.ptx.bar.sync(txl.uint32(0))\n                final_sum = ',
        ('rms_fp16_warp_reduce',), new='                    )\n                final_sum = '),
    'no_cp_async_wait': _without(
        '                txl.ptx.cp.async_.wait_group(0)\n', ('rms_fp16_tpr8_check',)),
    'no_sums_expect_tx_give': _without(
        ('                        mk.give(\n'
         '                            sums,\n'),
        ('rms_fp16_cluster2_check',),
        new=('                        (lambda *_, **__: None)(\n'
             '                            sums,\n')),
    'no_launch_take': _without(
        'mk.take(launcher, ', ('rms_fp16_tpr8_check',), new='(lambda *_, **__: None)(launcher, ', count=None),
    # ---- the boundaries: the output store's row and column guards ----
    'store_past_rows': _without(
        '                    else txl.And(row_valid, col_valid)\n                )\n                _store_global_fragment(\n',
        ('rms_fp16_tpr8_check',),
        new='                    else col_valid\n                )\n                _store_global_fragment(\n'),
    'store_past_columns': _without(
        '                    else txl.And(row_valid, col_valid)\n                )\n                _store_global_fragment(\n',
        ('rms_fp16_strided_check',),
        new='                    else row_valid\n                )\n                _store_global_fragment(\n'),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferRmsnorm(Example):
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
            c.get("x_row_stride", 2 * H if c["input_layout"] == "strided" else H)
        )
        y_stride = int(
            c.get("y_row_stride", 2 * H if c["output_layout"] == "strided" else H)
        )
        host_dtype = np.float16 if c["dtype"] == "float16" else ml_dtypes.bfloat16
        result = {
            "x": np.linspace(-1, 1, _storage_size(M, H, x_stride), dtype=np.float32).astype(
                host_dtype
            ),
            "weight": np.linspace(0.5, 1.5, H, dtype=np.float32).astype(host_dtype),
            "y": np.zeros(_storage_size(M, H, y_stride), dtype=host_dtype),
            "runtime_M": M,
            "runtime_eps": float(c["eps"]),
        }
        if not original._uses_compact_specialization(
            M, H, c["input_layout"], c["output_layout"]
        ):
            result.update(x_row_stride=x_stride, y_row_stride=y_stride)
        return result





EXAMPLE = FlashinferRmsnorm()
