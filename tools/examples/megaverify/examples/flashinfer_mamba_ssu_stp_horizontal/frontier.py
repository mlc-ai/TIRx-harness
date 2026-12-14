# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's selective-state-update STP horizontal kernel."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.mamba import selective_state_update_stp_horizontal as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run"}
_SMALL = dict(batch=2, nheads=4, ngroups=2)


def case(label, **overrides):
    return original._case(label, **{**_SMALL, **overrides})


# A stage holds 64 bytes of each row: 32 columns of a 16-bit state, 16 of float32; the ring has min(4, dstate /
# columns) stages. Steps past the ring are steady: the producer TMA-stores the stage the consumers returned and
# reloads it.
_SMALL_CASES = (
    # bf16 dstate 128: four steps fill the 4-stage ring exactly (no steady step).
    case("bf16_dstate128"),
    # float32 dstate 256: 16 steps, each of the 4 stages used four times (S1).
    case("f32_dstate256_deep", state_dtype="float32", dstate=256),
    # dim 128: eight consumer warps.
    case("f16_dim128", state_dtype="float16", dim=128),
    case("dstate64_two_stages", dstate=64, ngroups=4),
    case("dstate96_three_stages", dstate=96),
    # float32 dstate 96: 6 steps through 4 stages, stages 0 and 1 reused, 2 and 3 not (a partial round); the
    # TMA stores go to the destination slot.
    case("f32_dstate96_dst_indices", state_dtype="float32", dstate=96, has_dst_indices=True, index_dtype="int32"),
    # Reads, no TMA store (the steady steps only reload).
    case("no_update", update_state=False, dstate=256),
    # A padding row loads no stage, and its consumers still read the stage's (uninitialized) shared state before
    # discarding it, as the original does: upstream asks for review; MK checks the permissions.
    {**case("padded", pad_every=2, index_dtype="int32"),
     "expected_verdicts": {"racecheck": "review", "synccheck": "review", "racecheck-port": "review",
                           "synccheck-port": "review"}},
)
# The benchmark's longest ring per CTA (dstate 256: 8 steps through 4 stages) at its 64 heads, 2 sequences.
_LARGE_CASES = (case("large_b2_h64_d64_s256", nheads=64, ngroups=8, dstate=256),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape (4096 CTAs): the longest ring and the 8-consumer-warp row.
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("b64_h64_d64_s256_r8", "b64_h64_d128_s128_r8")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(_cost(f"cost_batch{b}", series="batch", size=b, batch=b, nheads=16, ngroups=4)
                   for b in (8, 16, 32))

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)

_STATE_DTYPES = {"bfloat16": ml_dtypes.bfloat16, "float16": np.float16, "float32": np.float32}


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
    # The consumers' rendezvous on full: the stage they update is the TMA's.
    "no_full_wait": Fault(
        '''                mk.take(full_link, step, at=(state_pipe.stage, state_pipe.phase),
                        owns=(stage_view(state_pipe.stage), *source_block(step)))
''',
        "",
        {"bf16_dstate128": {"verdict": "error"}}),
    # The consumers' rendezvous after staging B and C: without it, other warps read B and C before warps 0 and 1
    # store them (the consumers no longer arrive on full, records/flashinfer_mamba_ssu_stp_horizontal/plan.md).
    "no_ready_wait": Fault(
        "                mk.take(ready_link, 0, at=(0, 0), owns=(R(s_b[:]), R(s_c[:])))\n",
        "",
        {"bf16_dstate128": {"verdict": "error"}}),
    # The producer's rendezvous on empty (S1): it stores and reloads a stage the consumers still update.
    "no_empty_wait": Fault(
        "            mk.take(empty_link, j, at=(stage, phase), owns=owns)\n",
        "",
        {"f32_dstate256_deep": {"verdict": "error"}}),
    # The steady step's proxy fence: the consumers' generic stores, then the TMA store and reload of the stage.
    "no_proxy_fence_steady": Fault(
        "                    txl.ptx.fence.proxy.async_.shared__cta()\n                    if WRITE_STATE:\n",
        "                    if WRITE_STATE:\n",
        {"f32_dstate256_deep": {"verdict": "error"}}),
    # The steady step's bulk wait: the reload overwrites the stage the TMA store still reads.
    "no_store_wait_steady": Fault(
        "                        txl.ptx.cp.async_.bulk.wait_group.read(0)\n                    if READ_STATE:\n",
        "                    if READ_STATE:\n",
        {"f32_dstate256_deep": {"verdict": "error"}}),
    # A padding slot (S2): the producer's plain arrive on full, which stands for the TMA's bytes, removed.
    "padding_no_full_arrive": Fault(
        "                    mk.give(full_link, fill_iter, at=(fill_stage,), owns=stage_view(fill_stage))\n",
        "                    pass\n",
        {"padded": {"verdict": "error"}}),
    # The CTA barrier after thread 0 initializes the barriers.
    "no_barrier_after_init": Fault(
        "        txl.cuda.cta_sync()\n        launcher = mk.link()\n",
        "        launcher = mk.link()\n",
        {"bf16_dstate128": {"verdict": "error"}}),
    # Every launch take removed.
    "no_launch_take": Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ", {"bf16_dstate128": {"verdict": "error"}}, None),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferMambaSsuStpHorizontal(Example):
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
        state[:] = (0.5 * rng.standard_normal(spec["STATE_ELEMENTS"], dtype=np.float32)).astype(state_t)
        tensor_state = TensorMap(
            base=state,
            global_shape=(dstate, dim, nheads, slots),
            global_strides=(dstate * state_bytes, dstate * dim * state_bytes, state_stride * state_bytes),
            box_shape=(spec["STAGE_COLS"], dim, 1, 1),
            element_strides=(1, 1, 1, 1),
            dtype=c["state_dtype"],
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
        return {
            "tensor_state": tensor_state,
            "state": state,
            "x": rng.standard_normal(batch * nheads * dim, dtype=np.float32).astype(ml_dtypes.bfloat16),
            "dt": rng.standard_normal(batch * nheads, dtype=np.float32).astype(weight),
            "matrix_a": -rng.random(nheads, dtype=np.float32) - 1.0,
            "matrix_b": rng.standard_normal(batch * ngroups * dstate, dtype=np.float32).astype(ml_dtypes.bfloat16),
            "matrix_c": rng.standard_normal(batch * ngroups * dstate, dtype=np.float32).astype(ml_dtypes.bfloat16),
            "d_weight": rng.standard_normal(nheads, dtype=np.float32).astype(weight),
            "z": rng.standard_normal(batch * nheads * dim, dtype=np.float32).astype(ml_dtypes.bfloat16),
            "dt_bias": (rng.random(nheads, dtype=np.float32) - 4.0).astype(weight),
            "state_indices": src.astype(index) if has_src else dummy,
            "dst_indices": dst.astype(index) if has_dst else dummy,
            "rand_seed": np.array([int(c.get("seed", 0))], np.int64),
            "output": np.zeros(batch * nheads * dim, ml_dtypes.bfloat16),
            "state_stride_batch": np.int64(state_stride),
            "x_stride_batch": np.int64(nheads * dim),
            "dt_stride_batch": np.int64(nheads),
            "b_stride_batch": np.int64(ngroups * dstate),
            "c_stride_batch": np.int64(ngroups * dstate),
            "z_stride_batch": np.int64(nheads * dim),
            "out_stride_batch": np.int64(nheads * dim),
            "state_indices_stride_batch": np.int64(1),
            "dst_indices_stride_batch": np.int64(1),
            "dt_softplus": np.int32(int(bool(c.get("dt_softplus", True)))),
            "update_state": np.int32(int(bool(c.get("update_state", True)))),
            "pad_slot_id": np.int32(-1),
        }




EXAMPLE = FlashinferMambaSsuStpHorizontal()
