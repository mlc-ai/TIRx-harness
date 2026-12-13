# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's SM100 BF16 wide-vector T1 GDN decode kernel."""

from __future__ import annotations

import ml_dtypes
import numpy as np

from examples.support import aligned_zeros

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.gdn_decode import gdn_decode_bf16_wide_vec_t1 as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {
    "label",
    "series",
    "size",
    "expected_verdicts",
}


def case(
    label,
    *,
    batch=1,
    num_heads=2,
    num_v_heads=4,
    tile_v=64,
    use_qk_l2norm=True,
    disable_state_update=False,
    cache_intermediate_states=False,
    same_pool=True,
    padded_pool=False,
):
    return {
        "label": label,
        "batch": batch,
        "num_heads": num_heads,
        "num_v_heads": num_v_heads,
        "tile_v": tile_v,
        "use_qk_l2norm": use_qk_l2norm,
        "disable_state_update": disable_state_update,
        "cache_intermediate_states": cache_intermediate_states,
        "same_pool": same_pool,
        "padded_pool": padded_pool,
    }


_CHECKER_CASES = (
    # Tile 64: 8 rows a 16-lane group; in-place update (the task writes the state it read).
    case("tile64_update"),
    # Split padded pools: the update reads one slot and writes another.
    case("tile64_split_padded", same_pool=False, padded_pool=True),
    # Tile 128 (the benchmark's per-CTA work: 16 rows a group) with the dense intermediate cache.
    case("tile128_cache", tile_v=128, cache_intermediate_states=True),
    # No update: the state is only read.
    case("tile64_disabled", disable_state_update=True),
)

_SOURCE_RUNTIME_ALIAS_INCOMPLETE = {
    "racecheck": "incomplete",
    "synccheck": "incomplete",
}
_CHECKER_CASES = tuple(
    {**config, "expected_verdicts": _SOURCE_RUNTIME_ALIAS_INCOMPLETE}
    for config in _CHECKER_CASES
)
# The benchmark at its real shape (every row has tile 128's per-CTA work or tile 64's): tile 128 on 4096 CTAs, and
# tile 64 on 1024 CTAs.
_PRESSURE_CASES = tuple(
    {**case(config["label"]), **config, "label": "pressure_" + config["label"],
     "expected_verdicts": _SOURCE_RUNTIME_ALIAS_INCOMPLETE}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("b512_h4_hv8_tv128", "b16_h16_hv32_tv64")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": size}


_COST_CASES = tuple(
    _cost(f"cost_batch_b{batch}", series="batch", size=batch, batch=batch)
    for batch in (1, 4, 16)
) + tuple(
    _cost(
        f"cost_vheads_hv{value_heads}",
        series="value_heads",
        size=value_heads,
        num_heads=value_heads // 2,
        num_v_heads=value_heads,
    )
    for value_heads in (4, 8, 16)
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def _analysis(config):
    values = _config(config)
    state_slot_stride = (
        values["num_v_heads"] + int(values["padded_pool"])
    ) * program.V * program.K
    return {
        "_analysis_batch": values["batch"],
        "_analysis_state_slot_stride": state_slot_stride,
    }


_DEFAULTS = {
    "use_qk_l2norm": True,
    "disable_state_update": False,
    "cache_intermediate_states": False,
    "same_pool": True,
    "padded_pool": False,
    "packed_qkv": False,
    "negative_read_index": False,
    "negative_write_index": False,
}


def _params(config):
    """A case's parameters with the original's defaults."""
    return {key: value for key, value in {**_DEFAULTS, **_config(config)}.items() if key != "seed"}


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = tuple(
    {**config, "label": "gpu_" + config["label"]}
    for config in covering(
        original.CONFIGS,
        pairs=("same_pool", "padded_pool", "disable_state_update", "cache_intermediate_states", "packed_qkv",
               "negative_read_index", "negative_write_index"),
        covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
        view=_params,
    )
)


_FAULTS = {
    # The repair (records/flashinfer_gdn_decode_bf16_wide_vec_t1/plan.md): both half-warps store all eight normalized Q values to the same cells, as the source.
    "source_duplicate_q_stores": Fault(
        """                for i in range(ELEMS_PER_LANE // 2):
                    txl.ptx.st.shared.b32(
                        s_q.ptr_to(
                            [
                                k_pre[0]
                                + (lane_in_warp[0] // LANES_PER_GROUP)
                                * (ELEMS_PER_LANE // 2)
                                + i
                            ]
                        ),
                        txl.reinterpret(
                            txl.if_then_else(
                                lane_in_warp[0] < LANES_PER_GROUP,
                                r_q[i],
                                r_q[i + ELEMS_PER_LANE // 2],
                            ),
                            ty="uint32",
                        ),
                    )
""",
        """                for i in range(ELEMS_PER_LANE):
                    txl.ptx.st.shared.b32(
                        s_q.ptr_to([k_pre[0] + i]), txl.reinterpret(r_q[i], ty="uint32")
                    )
""",
        {"tile64_update": {"verdict": "error"}}),
    # The CTA barrier between the producer warps (Q, K, gate, beta) and every thread's reads (its take is the
    # bar.sync).
    "no_inputs_barrier": Fault(
        "            mk.take(inputs_ready, 0, at=(0,), owns=_mk_owned)\n",
        "            (lambda *_, **__: None)(inputs_ready, 0, at=(0,), owns=_mk_owned)\n",
        {"tile64_update": {"verdict": "error"}}),
    # Every launch take removed.
    "no_launch_take": Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ",
        {"tile64_update": {"verdict": "error"}, "tile128_cache": {"verdict": "error"}}, None),
}


class FlashinferGdnDecodeBf16WideVecT1(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = _CHECKER_CASES
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_gdn_decode_bf16_wide_vec_t1/plan.md).
    defects = (
        Defect('two half-warps store identical Q/K values to same shared cells', kind='same-value', ptx='8.7.1',
               control='source_duplicate_q_stores'),
    )

    def get_kernel(self, module, config):
        # Checker and cost cases bind the launch extent and the state view to the case (records/flashinfer_gdn_decode_bf16_wide_vec_t1/plan.md); the original and
        # the GPU cases keep the dynamic ABI.
        analysis = (
            _analysis(config)
            if module is not original and ("expected_verdicts" in config or "series" in config)
            else {}
        )
        return module.get_kernel(**_config(config), **analysis, backend_config=_OFFLINE_BACKEND)

    def checker_inputs(self, config):
        c = _config(config)
        batch = int(c["batch"])
        heads = int(c["num_heads"])
        value_heads = int(c["num_v_heads"])
        padded = bool(c["padded_pool"])
        same_pool = bool(c["same_pool"])
        cache = bool(c["cache_intermediate_states"])
        bf16 = ml_dtypes.bfloat16
        stride = (value_heads + int(padded)) * program.V * program.K
        slots = batch * (1 if same_pool else 2)
        state = aligned_zeros(slots * stride, bf16)
        intermediate = aligned_zeros(
            batch * value_heads * program.V * program.K if cache else 1, bf16
        )

        read_indices = np.arange(batch, dtype=np.int32)
        write_indices = read_indices.copy() if same_pool else read_indices + batch
        q_stride = heads * program.K + (program.K if padded else 0)
        v_stride = value_heads * program.V + (program.V if padded else 0)
        q = aligned_zeros(batch * q_stride, bf16)
        k = aligned_zeros(batch * q_stride, bf16)
        v = aligned_zeros(batch * v_stride, bf16)
        q.fill(ml_dtypes.bfloat16(0.125))
        k.fill(ml_dtypes.bfloat16(0.0625))
        v.fill(ml_dtypes.bfloat16(0.25))
        a = aligned_zeros(batch * value_heads, bf16)
        b_gate = aligned_zeros(batch * value_heads, bf16)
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
            "output": aligned_zeros(batch * value_heads * program.V, bf16),
            "read_indices": read_indices,
            "write_indices": write_indices,
            "state_slot_stride": np.int64(stride),
            "q_batch_stride": np.int64(q_stride),
            "k_batch_stride": np.int64(q_stride),
            "v_batch_stride": np.int64(v_stride),
            "batch": np.int32(batch),
        }




EXAMPLE = FlashinferGdnDecodeBf16WideVecT1()
