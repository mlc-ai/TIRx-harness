# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's SM100 FP32-state MTP warp decode."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.support import aligned_zeros

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.gdn_decode import gdn_decode_fp32_mtp_warp as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {
    "label",
    "series",
    "size",
    "expected_verdicts",
}


def case(label, *, seq_len=4, batch=17, num_heads=2, num_v_heads=8, **kwargs):
    return original._case(
        label,
        batch=batch,
        seq_len=seq_len,
        num_heads=num_heads,
        num_v_heads=num_v_heads,
        **kwargs,
    )


# 17 requests x 8 value heads (136 work units) is the smallest grid the source picker sends to this kernel: 544
# CTAs of tile 32, ILP 4.
_CHECKER_CASES = (
    # T2, in-place update: warp 0 produces Q/K and the gate pair, every thread reads them after the CTA barrier.
    case("t2_update", seq_len=2),
    # T3 with the dense intermediate cache.
    case("t3_cache", seq_len=3, cache_intermediate_states=True),
    # Scatter onto the padded pool.
    case("t2_scatter_padded", seq_len=2, per_token_pool_scatter=True, padded_pool=True),
    # Split pools, the last request's read and write slots clamped to slot 0.
    case(
        "t4_negative_split",
        same_pool=False,
        negative_read_index=True,
        negative_write_index=True,
    ),
)
# The benchmark's per-CTA work at the smallest grids: 8 tokens with the cache (tile 32, ILP 4, 544 CTAs), and the
# ILP-8 path (2 tokens, update, tile 64: more than 1024 work units, 2064 CTAs).
_LARGE_CASES = (
    case("large_t8_b17_cache", seq_len=8, cache_intermediate_states=True),
    case("large_t2_b129_ilp8_cache", seq_len=2, batch=129, cache_intermediate_states=True),
)
_CHECKER_CASES = _CHECKER_CASES + _LARGE_CASES
# The benchmark at its real shape: 8 tokens on 4096 CTAs (tile 32), and the ILP-8 row on 4096 CTAs (tile 64).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("t8_b128_h2_hv8_tv32_ilp4_sv0", "t2_b256_h2_hv8_tv64_ilp8_sv0")
) + (
    # Shared V (the second CTA barrier, outputs_ready) at its smallest source-reachable grid: the source picker
    # takes shared V above 1024 work units with 3+ tokens: 129 requests x 8 value heads (1032 units, tile 64), 2064
    # CTAs. The port's run stopped itself at 80 GiB of checker memory; the machine has far more.
    case("pressure_shared_v_t3_b129", seq_len=3, batch=129, cache_intermediate_states=True),
)

_UPSTREAM_REGISTER_REVIEW = {
    checker: "review"
    for checker in (
        "racecheck",
        "synccheck",
        "racecheck-port",
        "synccheck-port",
    )
}
# The ILP-8 path reads no uninitialized register: upstream is clean there.
_CHECKER_CASES, _PRESSURE_CASES = (
    tuple(
        {**config, "expected_verdicts": _UPSTREAM_REGISTER_REVIEW} if config.get("ilp_rows", 4) != 8 else config
        for config in cases
    )
    for cases in (_CHECKER_CASES, _PRESSURE_CASES)
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(f"cost_tokens_t{tokens}", series="tokens", size=tokens, seq_len=tokens)
    for tokens in (2, 4, 8)
) + tuple(
    _cost(
        f"cost_batch_b{batch}",
        series="batch",
        size=batch,
        batch=batch,
        seq_len=4,
    )
    for batch in (17, 34, 68)
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


_DEFAULTS = {
    "use_qk_l2norm": True,
    "disable_state_update": False,
    "cache_intermediate_states": False,
    "same_pool": True,
    "padded_pool": False,
    "packed_qkv": False,
    "negative_read_index": False,
    "negative_write_index": False,
    "per_token_pool_scatter": False,
}


def _params(config):
    """A case's parameters with the original's defaults."""
    return {**_DEFAULTS, **_config(config)}


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering); "gpu_" keeps their labels apart from the
# frontiers'.
_GPU_ONLY = tuple(
    {**config, "label": "gpu_" + config["label"]}
    for config in covering(
        original.CONFIGS,
        pairs=("seq_len", "tile_v", "ilp_rows", "use_smem_v", "disable_state_update", "cache_intermediate_states",
               "same_pool", "padded_pool", "per_token_pool_scatter"),
        covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
        view=_params,
    )
)


_FAULTS = {
    # The repair (records/flashinfer_gdn_decode_fp32_mtp_warp/plan.md): every producer lane stores the gate and beta of the token to the same two cells, as the
    # source.
    'source_all_lanes_gate_store': Fault(
        '                            pred=txl.EQ(lane, txl.int32(0)),\n',
        '',
        {'t2_update': {'verdict': 'error'}}, 2),
    # The CTA barrier between warp 0's Q/K/gate production and every thread's reads (its take is the bar.sync).
    'no_inputs_barrier': Fault(
        '                mk.take(inputs_ready, 0, at=(0,), owns=inputs)\n',
        '                (lambda *_, **__: None)(inputs_ready, 0, at=(0,), owns=inputs)\n',
        {'t2_update': {'verdict': 'error'}}),
    # Every launch take removed.
    'no_launch_take': Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ",
        {'t2_update': {'verdict': 'error'}, 't4_negative_split': {'verdict': 'error'}}, None),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferGdnDecodeFp32MtpWarp(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_gdn_decode_fp32_mtp_warp/plan.md).
    defects = (
        Defect('all 32 lanes store the same gate/beta shared cells', kind='same-value', ptx='8.7.1',
               control='source_all_lanes_gate_store'),
    )

    def kernel(self, config):
        values = _config(config)
        analysis = {"_analysis_batch": values["batch"]} if "series" in config else {}
        return program.get_kernel(**values, **analysis, backend_config=_OFFLINE_BACKEND)

    def checker_inputs(self, config):
        c = _config(config)
        batch = int(c["batch"])
        tokens = int(c["seq_len"])
        heads = int(c["num_heads"])
        value_heads = int(c["num_v_heads"])
        padded = bool(c.get("padded_pool", False))
        scatter = bool(c.get("per_token_pool_scatter", False))
        same_pool = bool(c.get("same_pool", True))
        cache = bool(c.get("cache_intermediate_states", False))
        packed = bool(c.get("packed_qkv", False))
        negative_read = bool(c.get("negative_read_index", False))
        negative_write = bool(c.get("negative_write_index", False))
        bf16 = ml_dtypes.bfloat16

        state_head_stride = (2 if padded else 1) * program.V * program.K
        state_slot_stride = (
            (value_heads * 2 + 1 if padded else value_heads) * program.V * program.K
        )
        slots = batch * program._pool_factor(c)
        state = aligned_zeros(slots * state_slot_stride, np.float32)
        intermediate = aligned_zeros(
            batch * tokens * value_heads * program.V * program.K if cache else 1,
            np.float32,
        )

        slot_offset = int(negative_read or negative_write)
        read_indices = np.arange(batch, dtype=np.int32) + slot_offset
        if negative_read:
            read_indices[-1] = -1
        next_slot = slot_offset + batch
        scatter_indices = aligned_zeros(batch * tokens if scatter else 1, np.int32)
        if scatter:
            scatter_indices[:] = np.arange(
                next_slot, next_slot + batch * tokens, dtype=np.int32
            )
            next_slot += batch * tokens
        if same_pool:
            write_indices = read_indices.copy()
        else:
            write_indices = np.arange(next_slot, next_slot + batch, dtype=np.int32)
            if negative_write:
                write_indices[-1] = -1

        q_elements = tokens * heads * program.K
        k_elements = tokens * heads * program.K
        v_elements = tokens * value_heads * program.V
        qkv_stride = q_elements + k_elements + v_elements + 128
        q_stride = qkv_stride if packed else q_elements
        k_stride = qkv_stride if packed else k_elements
        v_stride = qkv_stride if packed else v_elements
        q = aligned_zeros(batch * q_stride, bf16)
        k = aligned_zeros(batch * k_stride, bf16)
        v = aligned_zeros(batch * v_stride, bf16)
        q.fill(ml_dtypes.bfloat16(0.125))
        k.fill(ml_dtypes.bfloat16(0.0625))
        v.fill(ml_dtypes.bfloat16(0.25))
        a = aligned_zeros(batch * tokens * value_heads, bf16)
        b_gate = aligned_zeros(batch * tokens * value_heads, bf16)
        a.fill(ml_dtypes.bfloat16(0.03125))
        b_gate.fill(ml_dtypes.bfloat16(-0.015625))
        return {
            "state": state,
            "intermediate": intermediate,
            "A_log": np.full(value_heads, -0.5, dtype=np.float32),
            "a": a,
            "dt_bias": np.full(value_heads, 0.125, dtype=np.float32),
            "q": q,
            "k": k,
            "v": v,
            "b_gate": b_gate,
            "output": aligned_zeros(batch * tokens * value_heads * program.V, bf16),
            "read_indices": read_indices,
            "write_indices": write_indices,
            "ssm_state_indices": scatter_indices,
            "state_slot_stride": np.int64(state_slot_stride),
            "state_head_stride": np.int64(state_head_stride),
            "q_batch_stride": np.int64(q_stride),
            "k_batch_stride": np.int64(k_stride),
            "v_batch_stride": np.int64(v_stride),
            "batch": np.int32(batch),
        }




EXAMPLE = FlashinferGdnDecodeFp32MtpWarp()
