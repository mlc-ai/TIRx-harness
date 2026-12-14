# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400e330fb2debe0bf8730d9424a1d37927f), Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for the pinned FlashInfer fused DIT LayerNorm source."""

from __future__ import annotations


import ml_dtypes
import numpy as np
from tvm_tirx.ir.stmt import RegionStmt, SeqStmt
from tvm_tirx.tirx import const as tirx_const

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.norm import fused_dit_layernorm as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_QUANT_SOURCE_RACE = {
    "racecheck": "error",
    "synccheck": "clean",
    "racecheck-port": "clean",
    "synccheck-port": "clean",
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
    mode="grgb",
    batch_size=2,
    num_rows=1,
    output_format="bf16",
    use_input_sf_scale=False,
    input_sf_scale=1.0,
    has_residual=True,
    destination_passing=False,
    auxiliary_ndim=3,
    bias_ndim=2,
    epsilon=1e-6,
):
    return {
        "label": label,
        "mode": mode,
        "batch_size": batch_size,
        "num_rows": num_rows,
        "output_format": output_format,
        "use_input_sf_scale": use_input_sf_scale,
        "input_sf_scale": input_sf_scale,
        "has_residual": has_residual,
        "destination_passing": destination_passing,
        "auxiliary_ndim": auxiliary_ndim,
        "bias_ndim": bias_ndim,
        "epsilon": epsilon,
    }


def quant_case(label, **kwargs):
    return {
        **case(label, **kwargs),
        "expected_verdicts": _QUANT_SOURCE_RACE,
    }


_SMALL_CASES = (
    case("grgb_bf16_single_check", batch_size=1),
    case(
        "grss_bf16_b4_aux2_bias1_check",
        mode="grss",
        batch_size=4,
        use_input_sf_scale=True,
        input_sf_scale=0.75,
        auxiliary_ndim=2,
        bias_ndim=1,
    ),
    quant_case("grgb_nvfp4_b2_check", output_format="nvfp4"),
    quant_case("rss_mxfp8_b2_check", mode="rss", output_format="mxfp8"),
)


# The benchmark's heaviest per-CTA work (four batch items of one row, b4_r1920) on 192 CTAs.
_LARGE_CASES = (
    {
        **original._cfg("grgb", 4, 192, "bf16"),
        "label": "large_grgb_bf16_b4_r192",
    },
)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark's heaviest per-CTA work on its largest grid (four items on 1920 CTAs), and one row per quantized
# output format (the scale-group shuffles and the elected writer).
_PRESSURE_CASES = tuple(
    {
        **config,
        "label": "pressure_" + config["label"],
        **({"expected_verdicts": _QUANT_SOURCE_RACE} if config["output_format"] != "bf16" else {}),
    }
    for config in original.BENCH_CONFIGS
    if config["label"] in ("grgb_bf16_b4_r1920", "grgb_nvfp4_b1_r768", "rss_mxfp8_b1_r768")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(
        f"cost_rows_r{num_rows}",
        series="rows",
        size=num_rows,
        batch_size=1,
        num_rows=num_rows,
    )
    for num_rows in (1, 32, 129)
) + tuple(
    _cost(
        f"cost_batch_b{batch_size}",
        series="batch",
        size=batch_size,
        mode="grss",
        batch_size=batch_size,
        num_rows=8,
        use_input_sf_scale=True,
        input_sf_scale=0.75,
    )
    for batch_size in (1, 2, 4)
)


_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=(
        "mode", "output_format", "has_residual", "use_input_sf_scale", "destination_passing", "auxiliary_ndim",
        "bias_ndim",
    ),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


def _bind_cost_launch(kernel, config):
    """Bind the dynamic row grid to the equal static extent for NumSim's floor."""
    if len(kernel.body.seq) != 1:
        raise RuntimeError("expected one fused DIT LayerNorm device-entry region")
    entry = kernel.body.seq[0]
    args = list(entry.args)
    args[0] = tirx_const(int(config["num_rows"]), "int32")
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


_FAULTS = {
    'missing_statistics_take': Fault(
        ('                mk.take(\n'
         '                    launcher, thread_item, owns=(*statistics_owns, *initial_moments)\n'
         '                )\n'),
        '                pass  # fault: statistics launch take is absent\n',
        {'grss_bf16_b4_aux2_bias1_check': {'verdict': 'error'}}),
    'missing_next_moments_give': Fault(
        ('                        mk.give(\n'
         '                            cta_join,\n'
         '                            (global_row + txl.cast(runtime_num_rows, "int64")) * 2,\n'
         '                            at=(0,),\n'
         '                            owns=moments_read,\n'
         '                        )\n'),
        '                        pass  # fault: next-batch moments give is absent\n',
        {'grss_bf16_b4_aux2_bias1_check': {'verdict': 'error'}}),
    'restore_nvfp4_duplicate_writer': Fault(
        '        pred=txl.EQ(txl.bitwise_and(tid, 1), 0),\n',
        '        pred=txl.bool(True),  # fault: every pair lane writes the byte\n',
        {'grgb_nvfp4_b2_check': {'verdict': 'error'}}),
    'restore_mxfp8_duplicate_writer': Fault(
        ('    with txl.if_(tid % 4 == 0), txl.then_():\n'
         '        txl.ptx.st.global_.b8(\n'
         '            sf_output.ptr_to([sf_offset]), txl.cast(sf_pair[0], "uint8")\n'
         '        )\n'),
        ('    txl.ptx.st.global_.b8(\n'
         '        sf_output.ptr_to([sf_offset]), txl.cast(sf_pair[0], "uint8")\n'
         '    )  # fault: every four-lane group member writes the byte\n'),
        {'rss_mxfp8_b2_check': {'verdict': 'error'}}),
    'missing_first_handoff_take': Fault(
        ('                mk.take(\n'
         '                    cta_join,\n'
         '                    first_handoff,\n'),
        ('                (lambda *_, **__: None)(\n'
         '                    cta_join,\n'
         '                    first_handoff,\n'),
        {'grgb_bf16_single_check': {'verdict': 'error'}}),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferFusedDitLayernorm(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_fused_dit_layernorm/plan.md).
    defects = (
        Defect('NVFP4 scale byte written by both lanes of a pair', kind='same-value', ptx='8.7.1', control='restore_nvfp4_duplicate_writer', upstream='racecheck'),
        Defect('MXFP8 scale byte written by all four group lanes', kind='same-value', ptx='8.7.1', control='restore_mxfp8_duplicate_writer', upstream='racecheck'),
    )

    def kernel(self, config):
        values = _config(config)
        migrated = program.get_kernel(**values, backend_config=_OFFLINE_BACKEND)
        if "series" in config:
            migrated = _bind_cost_launch(migrated, config)
        return migrated

    def checker_inputs(self, config):
        c = _config(config)
        batch_size = int(c["batch_size"])
        num_rows = int(c["num_rows"])
        dense_size = batch_size * num_rows * original._HIDDEN_SIZE
        auxiliary_size = batch_size * num_rows * original._AUXILIARY_STRIDE
        bf16 = ml_dtypes.bfloat16
        input_values = np.linspace(-0.25, 0.25, dense_size, dtype=np.float32).astype(bf16)
        auxiliary = np.zeros(auxiliary_size, dtype=bf16)
        output_format = str(c["output_format"])
        if output_format == "bf16":
            norm_output = np.zeros(dense_size, dtype=bf16)
            sf_size = 1
        else:
            divisor = 8 if output_format == "nvfp4" else 4
            norm_output = np.zeros(dense_size // divisor, dtype=np.int32)
            sf_tiles = 48 if output_format == "nvfp4" else 24
            sf_size = batch_size * ((num_rows + 127) // 128) * sf_tiles * 512
        return {
            "input_buffer": input_values,
            "residual_buffer": input_values.copy(),
            "gate_buffer": auxiliary.copy(),
            "gate_bias_buffer": np.ones(original._HIDDEN_SIZE, dtype=np.float32),
            "gamma_buffer": np.ones(original._HIDDEN_SIZE, dtype=np.float32),
            "beta_buffer": np.zeros(original._HIDDEN_SIZE, dtype=np.float32),
            "scale_buffer": auxiliary.copy(),
            "scale_bias_buffer": np.zeros(original._HIDDEN_SIZE, dtype=np.float32),
            "shift_buffer": auxiliary.copy(),
            "shift_bias_buffer": np.zeros(original._HIDDEN_SIZE, dtype=np.float32),
            "residual_output_buffer": np.zeros(dense_size, dtype=bf16),
            "norm_output_buffer": norm_output,
            "sf_output_buffer": np.zeros(sf_size, dtype=np.uint8),
            "output_sf_scale_buffer": np.array([1.0], dtype=np.float32),
            "input_sf_scale_buffer": np.array(
                [float(c["input_sf_scale"])], dtype=np.float32
            ),
            "runtime_batch_size": batch_size,
            "runtime_num_rows": num_rows,
            "runtime_epsilon": float(c["epsilon"]),
            "runtime_has_residual": int(bool(c["has_residual"])),
        }





EXAMPLE = FlashinferFusedDitLayernorm()
