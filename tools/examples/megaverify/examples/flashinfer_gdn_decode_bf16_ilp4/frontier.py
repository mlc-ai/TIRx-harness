# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's SM100 BF16 ILP4 GDN decode kernel."""

from __future__ import annotations


import ml_dtypes
import numpy as np

from examples.support import aligned_zeros

from examples.example import Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.gdn_decode import gdn_decode_bf16_ilp4 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {
    "label",
    "series",
    "size",
    "expected_verdicts",
}


def case(
    label,
    seq_len,
    *,
    batch=1,
    num_heads=2,
    num_v_heads=4,
    tile_v=16,
    use_qk_l2norm=True,
    disable_state_update=False,
    cache_intermediate_states=False,
    same_pool=True,
    disable_output=False,
    per_request_accepted_steps=False,
    accepted_steps=(),
    per_token_pool_scatter=False,
    padded_pool=False,
):
    return {
        "label": label,
        "seq_len": seq_len,
        "batch": batch,
        "num_heads": num_heads,
        "num_v_heads": num_v_heads,
        "tile_v": tile_v,
        "use_qk_l2norm": use_qk_l2norm,
        "disable_state_update": disable_state_update,
        "cache_intermediate_states": cache_intermediate_states,
        "same_pool": same_pool,
        "disable_output": disable_output,
        "per_request_accepted_steps": per_request_accepted_steps,
        "accepted_steps": tuple(accepted_steps),
        "per_token_pool_scatter": per_token_pool_scatter,
        "padded_pool": padded_pool,
    }


_CHECKER_CASES = (
    # T1: no shared staging, no CTA barrier; 16 rows a warp (four ILP4 row groups a thread), the final state commit.
    case("t1_tile64", 1, tile_v=64),
    # T2: one prefetch pass, warps 2 and 3 idle (no token); Q not staged (no output); no gate in shared.
    case("t2_state_only", 2, tile_v=32, disable_output=True),
    # T3: one pass, warp 3 idle; the gate pairs staged in shared; the dense intermediate cache.
    case("t3_cache", 3, cache_intermediate_states=True),
    # Scatter onto the flat pool (the intermediate aliases the state pool), and onto the padded pool.
    case("t4_scatter_flat", 4, per_token_pool_scatter=True),
    case("t4_scatter_padded", 4, per_token_pool_scatter=True, padded_pool=True),
    case("t4_split_padded", 4, same_pool=False, padded_pool=True),
    # T5: two prefetch passes, the second with one token (warps 1-3 idle); request 0 accepts one token (the token
    # loop stops after the first of five prefetched), request 1 all five; scatter onto the flat pool.
    case(
        "t5_accepted_scatter",
        5,
        batch=2,
        per_request_accepted_steps=True,
        accepted_steps=(0, 4),
        per_token_pool_scatter=True,
    ),
)


def _bench_case(config, prefix):
    return {**case(config["label"], config["seq_len"]), **config, "label": prefix + config["label"]}


# The benchmark's heaviest per-CTA work (8 tokens: two full prefetch passes, the cache, 4 rows a warp) on 32 CTAs.
_LARGE_CASES = tuple(
    _bench_case(config, "large_") for config in original.BENCH_CONFIGS if config["label"] == "t8_b1_h2_hv4_tv16"
)
_CHECKER_CASES = _CHECKER_CASES + _LARGE_CASES
# The benchmark at its real shape: the heaviest per-CTA work on 512 CTAs, and the T1 row on the largest grid (1024
# CTAs, tile 32).
_PRESSURE_CASES = tuple(
    _bench_case(config, "pressure_")
    for config in original.BENCH_CONFIGS
    if config["label"] in ("t8_b16_h2_hv4_tv16", "t1_b64_h2_hv4_tv32")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(f"cost_tokens_t{tokens}", series="tokens", size=tokens, seq_len=tokens)
    for tokens in (1, 4, 8)
) + tuple(
    _cost(f"cost_batch_b{batch}", series="batch", size=batch, seq_len=4, batch=batch)
    for batch in (1, 4, 16)
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


_DEFAULTS = {
    "use_qk_l2norm": True,
    "disable_state_update": False,
    "cache_intermediate_states": False,
    "same_pool": True,
    "disable_output": False,
    "per_request_accepted_steps": False,
    "accepted_steps": (),
    "per_token_pool_scatter": False,
    "padded_pool": False,
    "negative_read_index": False,
    "negative_write_index": False,
    "packed_qkv": False,
}


def _params(config):
    """A case's parameters with the original's defaults."""
    return {**_DEFAULTS, **_config(config)}


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering); "gpu_" keeps their labels apart from the
# frontiers' (several share a name with a different shape).
_GPU_ONLY = tuple(
    {**case(config["label"], config["seq_len"]), **config, "label": "gpu_" + config["label"]}
    for config in covering(
        original.CONFIGS,
        pairs=("seq_len", "disable_output", "cache_intermediate_states", "disable_state_update", "same_pool",
               "padded_pool", "per_token_pool_scatter"),
        covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
        view=_params,
    )
)


_FAULTS = {
    # The cache and scatter stores' launch take: the flat scatter writes the pool the CTAs read their state from.
    'missing_scatter_store_take': Fault(
        ('        W(buffer[base + row * K : base + row * K + ELEMS_PER_LANE])\n'
         '        for row in range(ILP_ROWS)\n'
         '    )\n'
         '    mk.take(launcher, item, owns=owned)\n'),
        ('    W(buffer[base + row * K : base + row * K + ELEMS_PER_LANE])\n'
         '    for row in range(ILP_ROWS)\n'
         '    )\n'
         '    pass  # fault: scatter/checkpoint destination loan is absent\n'),
        {'t4_scatter_flat': {'verdict': 'error'}, 't3_cache': {'verdict': 'error'}}),
    # The CTA barrier after each prefetch pass (its take is the bar.sync): every warp reads the tokens other warps
    # staged, idle warps included.
    'no_prefetch_barrier': Fault(
        '                    mk.take(prefetch_ready, pass_index, at=(0,), owns=tuple(reads))\n',
        '                    (lambda *_, **__: None)(prefetch_ready, pass_index, at=(0,), owns=tuple(reads))\n',
        {'t2_state_only': {'verdict': 'error'}, 't5_accepted_scatter': {'verdict': 'error'}}),
    # Every launch take removed.
    'no_launch_take': Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ", {'t1_tile64': {'verdict': 'error'}}, None),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferGdnDecodeBf16Ilp4(Example):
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
        analysis = {"_analysis_batch": values["batch"]} if "series" in config else {}
        return program.get_kernel(**values, **analysis, backend_config=_OFFLINE_BACKEND)

    def checker_inputs(self, config):
        c = _config(config)
        batch = int(c["batch"])
        tokens = int(c["seq_len"])
        heads = int(c["num_heads"])
        value_heads = int(c["num_v_heads"])
        padded = bool(c["padded_pool"])
        scatter = bool(c["per_token_pool_scatter"])
        same_pool = bool(c["same_pool"])
        cache = bool(c["cache_intermediate_states"])
        bf16 = ml_dtypes.bfloat16
        stride = (value_heads + int(padded)) * program.V * program.K
        slots = batch * program._pool_factor(c)
        state = aligned_zeros(slots * stride, bf16)
        if cache:
            intermediate = aligned_zeros(
                batch * tokens * value_heads * program.V * program.K, bf16
            )
        elif scatter and not padded:
            intermediate = state if same_pool else aligned_zeros(slots * stride, bf16)
        else:
            intermediate = aligned_zeros(1, bf16)

        accepted = aligned_zeros(batch if c["per_request_accepted_steps"] else 1, np.int32)
        if c["per_request_accepted_steps"]:
            values = tuple(int(value) for value in c["accepted_steps"])
            if len(values) == 1:
                values *= batch
            accepted[:] = values

        scatter_indices = aligned_zeros(batch * tokens if scatter else 1, np.int32)
        if scatter:
            scatter_indices[:] = np.arange(batch * tokens, dtype=np.int32) + batch

        read_indices = np.arange(batch, dtype=np.int32)
        write_indices = read_indices.copy() if same_pool else read_indices + batch
        q = aligned_zeros(batch * tokens * heads * program.K, bf16)
        k = aligned_zeros(batch * tokens * heads * program.K, bf16)
        v = aligned_zeros(batch * tokens * value_heads * program.V, bf16)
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
            "accepted_steps": accepted,
            "ssm_state_indices": scatter_indices,
            "state_slot_stride": np.int64(stride),
            "q_batch_stride": np.int64(tokens * heads * program.K),
            "k_batch_stride": np.int64(tokens * heads * program.K),
            "v_batch_stride": np.int64(tokens * value_heads * program.V),
            "batch": np.int32(batch),
        }




EXAMPLE = FlashinferGdnDecodeBf16Ilp4()
