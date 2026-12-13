# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's selective-state-update STP simple kernel."""

from __future__ import annotations


import ml_dtypes
import numpy as np
from tvm_tirx.ir.stmt import RegionStmt, SeqStmt
from tvm_tirx.tirx import const as tirx_const

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.mamba import selective_state_update_stp_simple as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts"}

# 148 SMs offline: fewer than 296 (batch, head) pairs take 4 rows per CTA, more take the whole DIM.
_TILED = {"batch": 2, "nheads": 8}
_WHOLE = {"batch": 8, "nheads": 40, "ngroups": 8}


def case(label, **overrides):
    return original._case(label, **overrides)


_SMALL_CASES = (
    case("tiled_base", **_TILED),
    case("whole_base", **_WHOLE),
    # int16 state: the scales staged with x, each warp's lanes read their row's scale and lane 0 stores the new one.
    case("tiled_int16", state_dtype="int16", **_TILED),
    # dstate 256: every lane of warps 1 and 3 stages B and C (dstate 64 and 128 leave lanes idle).
    case("whole_int16_dstate256", state_dtype="int16", dstate=256, **_WHOLE),
    case("tiled_no_update", update_state=False, **_TILED),
    case("tiled_dst2d", has_dst_indices=True, index_rank=2, index_dtype="int32", **_TILED),
    case("whole_pad4", pad_every=4, index_dtype="int32", **_WHOLE),
)
# The benchmark's heaviest per-CTA work (256 rows x 128 states, whole tiling) on 8 x 40 CTAs.
_LARGE_CASES = (case("large_whole_d256_s128", dim=256, **_WHOLE),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape: the heaviest per-CTA work on 4096 CTAs (whole) and the tiled row (1024 CTAs).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("b64_h64_d256_s128_r8", "b1_h64_d64_s128_r8_tiled")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(
    _cost(f"cost_batch{b}", series="batch", size=b, batch=b, nheads=64) for b in (8, 16, 64)
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)

_STATE_DTYPES = {"bfloat16": ml_dtypes.bfloat16, "float16": np.float16, "float32": np.float32}


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def _dim_tiles(config):
    spec = original._specialization(_config(config))
    return (spec["DIM"] + spec["ROWS_PER_BLOCK"] - 1) // spec["ROWS_PER_BLOCK"]


def _bind_cost_launch(kernel, config):
    """The grid's third extent is the runtime `dim_tiles_runtime`: bind it for NumSim's cost floor."""
    entry = kernel.body.seq[0]
    args = list(entry.args)
    args[2] = tirx_const(_dim_tiles(config), "int32")
    rebound = RegionStmt(entry.op, args, entry.body_params, entry.attrs, entry.body, entry.result_vars, entry.loc)
    return kernel.with_body(SeqStmt([rebound], loc=kernel.body.loc))


# The original's configurations that, with the frontiers, take every value of every parameter and every pair of
# values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("state_dtype", "weight_dtype", "index_dtype", "has_dst_indices", "index_rank", "update_state"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


_FAULTS = {
    # Every warp reads the x (and int16 scales) warp 0 staged, B and C warps 1 and 3 staged.
    "no_barrier_after_loads": Fault(
        "            txl.cuda.cta_sync()\n            update_rows()\n",
        "            update_rows()\n",
        {"tiled_base": {"verdict": "error"}}),
    # Whole tiling: lane l reads the partial (and int16 scale) lane 0 of its warp stored for another row. Tiled:
    # one row per warp, stored and read by lane 0.
    "no_barrier_before_outputs": Fault(
        "            update_rows()\n            txl.cuda.cta_sync()\n            store_outputs()\n",
        "            update_rows()\n            store_outputs()\n",
        {"whole_base": {"verdict": "error"}, "whole_int16_dstate256": {"verdict": "error"},
         "tiled_base": {"verdict": "clean"}}),
    # int16 state: every lane read its row's scale; lane 0 then stores the new one, after the warp barrier.
    "no_warp_sync_before_scale": Fault(
        "                        txl.cuda.warp_sync()\n",
        "",
        {"tiled_int16": {"verdict": "error"}}),
    # No update (S2): the state store's guard without the update flag writes the slot the task only reads.
    "no_update_writes_state": Fault(
        "                                    txl.And(txl.Not(SCALE_STATE), update_state != 0),\n",
        "                                    txl.Not(SCALE_STATE),\n",
        {"tiled_no_update": {"verdict": "error"}}),
    # Every launch take removed.
    "no_launch_take": Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ", {"tiled_base": {"verdict": "error"}}, None),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferMambaSsuStpSimple(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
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
        spec = original._specialization(c)
        batch, nheads, dim, dstate = spec["BATCH"], spec["NHEADS"], spec["DIM"], spec["DSTATE"]
        ngroups = int(c["ngroups"])
        rng = np.random.default_rng(int(c.get("seed", 0)) + 20260808)
        weight = {"float32": np.float32, "bfloat16": ml_dtypes.bfloat16, "float16": np.float16}[c["weight_dtype"]]
        index = {"int32": np.int32, "int64": np.int64}[c["index_dtype"]]
        state_stride = nheads * dim * dstate * int(c.get("state_stride_factor", 1))
        scale_stride = nheads * dim
        slots = spec["STATE_ELEMENTS"] // state_stride
        if c["state_dtype"] == "int16":
            state = rng.integers(-32767, 32767, spec["STATE_ELEMENTS"], dtype=np.int16)
            scale = (rng.random(spec["SCALE_ELEMENTS"], dtype=np.float32) + 0.5) / 32767.0
        else:
            state = rng.standard_normal(spec["STATE_ELEMENTS"], dtype=np.float32).astype(_STATE_DTYPES[c["state_dtype"]])
            scale = np.zeros(1, np.float32)
        if c.get("has_dst_indices"):
            src = np.arange(batch)
            dst = np.arange(batch) + batch
        else:
            src = rng.permutation(slots)[:batch]
            dst = src.copy()
        pad_every = int(c.get("pad_every", 0))
        if pad_every:
            src[::pad_every] = -1
        rank = int(c.get("index_rank", 1))

        def flat(values):
            values = values.astype(index)
            return (np.repeat(values, 2) if rank == 2 else values), (2 if rank == 2 else 1)

        src_flat, src_stride = flat(src)
        dst_flat, dst_stride = flat(dst)
        dummy = np.zeros(spec["INDEX_ELEMENTS"], index)
        has_src, has_dst = bool(c.get("has_state_indices", True)), bool(c.get("has_dst_indices", False))
        return {
            "state": state,
            "state_scale": scale,
            "x": rng.standard_normal(batch * nheads * dim, dtype=np.float32).astype(ml_dtypes.bfloat16),
            "dt": rng.standard_normal(batch * nheads, dtype=np.float32).astype(weight),
            "matrix_a": -rng.random(nheads, dtype=np.float32) - 1.0,
            "matrix_b": rng.standard_normal(batch * ngroups * dstate, dtype=np.float32).astype(ml_dtypes.bfloat16),
            "matrix_c": rng.standard_normal(batch * ngroups * dstate, dtype=np.float32).astype(ml_dtypes.bfloat16),
            "d_weight": (rng.standard_normal(nheads, dtype=np.float32) * (1.0 if c.get("has_d", True) else 0.0)).astype(weight),
            "z": rng.standard_normal(batch * nheads * dim, dtype=np.float32).astype(ml_dtypes.bfloat16),
            "dt_bias": (rng.random(nheads, dtype=np.float32) - 4.0).astype(weight),
            "state_indices": src_flat if has_src else dummy,
            "dst_indices": dst_flat if has_dst else dummy,
            "rand_seed": np.array([int(c.get("seed", 0))], np.int64),
            "output": np.zeros(batch * nheads * dim, ml_dtypes.bfloat16),
            "state_stride_batch": np.int64(state_stride),
            "state_scale_stride_batch": np.int64(scale_stride if spec["SCALE_STATE"] else 0),
            "x_stride_batch": np.int64(nheads * dim),
            "dt_stride_batch": np.int64(nheads),
            "b_stride_batch": np.int64(ngroups * dstate),
            "c_stride_batch": np.int64(ngroups * dstate),
            "z_stride_batch": np.int64(nheads * dim),
            "out_stride_batch": np.int64(nheads * dim),
            "state_indices_stride_batch": np.int64(src_stride if has_src else 1),
            "dst_indices_stride_batch": np.int64(dst_stride if has_dst else 0),
            "nheads_runtime": np.int32(nheads),
            "ngroups_runtime": np.int32(ngroups),
            "dt_softplus": np.int32(int(bool(c.get("dt_softplus", False)))),
            "update_state": np.int32(int(bool(c.get("update_state", True)))),
            "pad_slot_id": np.int32(-1),
            "dim_tiles_runtime": np.int32((dim + spec["ROWS_PER_BLOCK"] - 1) // spec["ROWS_PER_BLOCK"]),
        }




EXAMPLE = FlashinferMambaSsuStpSimple()
