# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's selective-state-update STP vertical kernel."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.mamba import selective_state_update_stp_vertical as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run"}
_SMALL = dict(batch=2, nheads=4, ngroups=2)
_REVIEW = {"racecheck": "review", "synccheck": "review", "racecheck-port": "review", "synccheck-port": "review"}


def case(label, **overrides):
    return original._case(label, **{**_SMALL, **overrides})


# Stages of 16 state rows through a 3-stage ring: dim / 16 steps. From step 3 on the producer stores a stage the
# consumers returned and reloads it. int16 state carries decode scales, which the consumers store back.
_SMALL_CASES = (
    # dim 64: 4 steps, stage 0 reused once and stages 1, 2 not (a partial round).
    case("bf16_dim64"),
    # dim 128: 8 steps, stages 0 and 1 used three times, stage 2 twice (S1).
    case("f32_dim128", state_dtype="float32", dim=128),
    # int16: upstream Racecheck reports the original's same-warp scale race (records/flashinfer_mamba_ssu_stp_vertical/plan.md); the program orders it.
    {**case("int16_scales", state_dtype="int16"), "expected_verdicts": {"racecheck": "error"}},
    {**case("int16_dst_indices", state_dtype="int16", has_dst_indices=True, index_dtype="int32"),
     "expected_verdicts": {"racecheck": "error"}},
    # z: a fourth bulk copy counted on full.
    case("z_no_bias_no_softplus", has_z=True, has_dt_bias=False, dt_softplus=False),
    case("no_update", update_state=False),
    # A padding row loads no stage, and its consumers still read the stage's (uninitialized) shared state before
    # discarding it, as the original does: upstream asks for review; MK checks the permissions.
    {**case("padded", pad_every=2, index_dtype="int32"), "expected_verdicts": _REVIEW},
)
# The benchmark's longest ring per CTA (dim 128: 8 steps) at its 64 heads, 2 sequences.
_LARGE_CASES = (case("large_b2_h64_d128_s128", nheads=64, ngroups=8, dim=128, dstate=128),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape (4096 CTAs): the longest ring and the int16 row (scales).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"],
     **({"expected_verdicts": {"racecheck": "error"}} if config["state_dtype"] == "int16" else {})}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("b64_h64_d128_s128_r8", "b64_h64_d64_s128_r8_int16")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(_cost(f"cost_batch{b}", series="batch", size=b, batch=b, nheads=16, ngroups=4)
                   for b in (8, 16, 32))

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)

_STATE_DTYPES = {"bfloat16": ml_dtypes.bfloat16, "float16": np.float16, "float32": np.float32, "int16": np.int16}


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def _aligned(n, dtype):
    storage = np.zeros(n * np.dtype(dtype).itemsize + 128, np.uint8)
    offset = -storage.ctypes.data % 128
    return storage[offset:offset + n * np.dtype(dtype).itemsize].view(dtype)


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("state_dtype", "weight_dtype", "index_dtype", "has_dst_indices", "index_rank", "update_state"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


_FAULTS = {
    # The consumers' rendezvous on full: the stage they update is the TMA's, the vectors the bulk copies'.
    "no_full_wait": Fault(
        '''                mk.take(full_link, step, at=(state_pipe.stage, state_pipe.phase),
                        owns=(stage_view(state_pipe.stage), *source_block(step), *inputs(step == 0)))
''',
        "",
        {"bf16_dim64": {"verdict": "error"}}),
    # The consumers' rendezvous before reading the other warps' output sums.
    "no_ready_wait": Fault(
        '''                mk.take(ready_link, 0, at=(0, 0), owns=finished())
''',
        "",
        {"bf16_dim64": {"verdict": "error"}}),
    # The producer's rendezvous on empty (S1): it stores and reloads a stage the consumers still update.
    "no_empty_wait": Fault(
        "            mk.take(empty_link, j, at=(stage, phase), owns=owns)\n",
        "",
        {"f32_dim128": {"verdict": "error"}}),
    # Every proxy fence (the consumers' before returning a stage, the producer's before its TMA stores): the
    # consumers' generic stores, then the TMA store and reload of the stage.
    "no_proxy_fences": Fault(
        "txl.ptx.fence.proxy.async_.shared__cta()\n",
        "(lambda: None)()\n",
        {"f32_dim128": {"verdict": "error"}}, 3),
    # The steady step's bulk wait: the reload overwrites the stage the TMA store still reads.
    "no_store_wait_steady": Fault(
        "                        txl.ptx.cp.async_.bulk.wait_group.read(0)\n                    if READ_STATE:\n",
        "                    if READ_STATE:\n",
        {"f32_dim128": {"verdict": "error"}}),
    # The port's warp barrier (records/flashinfer_mamba_ssu_stp_vertical/plan.md): every lane's read of its row's scale, then lane 0's store of the new one.
    "source_scale_race": Fault(
        "                        txl.cuda.warp_sync()\n",
        "",
        {"int16_scales": {"verdict": "error"}}),
    # A padding slot (S2): the producer's plain arrives on full for stages 1 and 2, which stand for the TMA's bytes.
    "padding_no_full_arrive": Fault(
        "                    mk.give(full_link, fill_iter, at=(fill_stage,), owns=stage_view(fill_stage))\n",
        "                    pass\n",
        {"padded": {"verdict": "error"}}),
    # The CTA barrier after thread 0 initializes the barriers.
    "no_barrier_after_init": Fault(
        "        txl.cuda.cta_sync()\n        launcher = mk.link()\n",
        "        launcher = mk.link()\n",
        {"bf16_dim64": {"verdict": "error"}}),
    # Every launch take removed.
    "no_launch_take": Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ", {"bf16_dim64": {"verdict": "error"}}, None),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferMambaSsuStpVertical(Example):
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
        from tirx_harness.numsim.cases import TensorMap  # checker inputs only

        c = _config(config)
        spec = original._specialization(c)
        batch, nheads, dim, dstate = spec["BATCH"], spec["NHEADS"], spec["DIM"], spec["DSTATE"]
        ngroups = int(c["ngroups"])
        rng = np.random.default_rng(int(c.get("seed", 0)) + 20260808)
        weight = {"float32": np.float32, "bfloat16": ml_dtypes.bfloat16, "float16": np.float16}[c["weight_dtype"]]
        index = {"int32": np.int32, "int64": np.int64}[c["index_dtype"]]
        state_t = _STATE_DTYPES[c["state_dtype"]]
        state_bytes = np.dtype(state_t).itemsize
        state_stride = nheads * dim * dstate * int(c.get("state_stride_factor", 1))
        slots = spec["STATE_ELEMENTS"] // state_stride
        state = _aligned(spec["STATE_ELEMENTS"], state_t)
        if state_t == np.int16:
            state[:] = rng.integers(-32767, 32768, spec["STATE_ELEMENTS"], dtype=np.int16)
        else:
            state[:] = (0.5 * rng.standard_normal(spec["STATE_ELEMENTS"], dtype=np.float32)).astype(state_t)
        tensor_state = TensorMap(
            base=state,
            global_shape=(dstate, dim, nheads, slots),
            global_strides=(dstate * state_bytes, dstate * dim * state_bytes, state_stride * state_bytes),
            box_shape=(dstate, 16, 1, 1),
            element_strides=(1, 1, 1, 1),
            dtype="uint16" if c["state_dtype"] == "int16" else c["state_dtype"],
            fill_mode="none",
        ).numpy()
        if c.get("has_dst_indices"):
            src = np.arange(batch)
            dst = np.arange(batch) + batch
        else:
            src = rng.permutation(slots)[:batch]
            dst = src.copy()
        pad_every = int(c.get("pad_every", 0))
        if pad_every:
            src[::pad_every] = -1
        has_src, has_dst = bool(c.get("has_state_indices", True)), bool(c.get("has_dst_indices", False))
        dummy = np.zeros(spec["INDEX_ELEMENTS"], index)
        bf16 = lambda n: rng.standard_normal(n, dtype=np.float32).astype(ml_dtypes.bfloat16)
        return {
            "tensor_state": tensor_state,
            "state": state,
            "state_scale": (rng.random(spec["SCALE_ELEMENTS"], dtype=np.float32) * 1e-4 + 1e-5),
            "x": bf16(batch * nheads * dim),
            "dt": rng.standard_normal(batch * nheads, dtype=np.float32).astype(weight),
            "matrix_a": -rng.random(nheads, dtype=np.float32) - 1.0,
            "matrix_b": bf16(batch * ngroups * dstate),
            "matrix_c": bf16(batch * ngroups * dstate),
            "d_weight": rng.standard_normal(nheads, dtype=np.float32).astype(weight),
            "z": bf16(batch * nheads * dim),
            "dt_bias": (rng.random(nheads, dtype=np.float32) - 4.0).astype(weight),
            "state_indices": src.astype(index) if has_src else dummy,
            "dst_indices": dst.astype(index) if has_dst else dummy,
            "rand_seed": np.array([int(c.get("seed", 0))], np.int64),
            "output": np.zeros(batch * nheads * dim, ml_dtypes.bfloat16),
            "state_stride_batch": np.int64(state_stride),
            "state_scale_stride_batch": np.int64(nheads * dim),
            "x_stride_batch": np.int64(nheads * dim),
            "dt_stride_batch": np.int64(nheads),
            "b_stride_batch": np.int64(ngroups * dstate),
            "c_stride_batch": np.int64(ngroups * dstate),
            "z_stride_batch": np.int64(nheads * dim),
            "out_stride_batch": np.int64(nheads * dim),
            "state_indices_stride_batch": np.int64(1),
            "dst_indices_stride_batch": np.int64(1),
            "nheads_runtime": np.int32(nheads),
            "ngroups_runtime": np.int32(ngroups),
            "dt_softplus": np.int32(int(bool(c.get("dt_softplus", True)))),
            "update_state": np.int32(int(bool(c.get("update_state", True)))),
            "pad_slot_id": np.int32(-1),
        }




EXAMPLE = FlashinferMambaSsuStpVertical()
