# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's selective-state-update MTP vertical kernel."""

from __future__ import annotations


import numpy as np

from examples.flashinfer_mamba_ssu_mtp_simple import frontier as _simple_frontier

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.mamba import selective_state_update_mtp_vertical as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run"}
# A CTA serves three heads (12 update warps, 3 load warps, an epilogue warp).
_SMALL = dict(batch=2, nheads=3, dim=64, dstate=64, tokens=2, heads_per_group=1, index_dtype="int32",
              accepted_dtype="int32")


# Upstream NumSim reports the original's register reads of uninitialized local-array elements as review; MK checks
# shared and global memory only.
_REVIEW = {"racecheck": "review", "synccheck": "review", "racecheck-port": "review", "synccheck-port": "review"}


def case(label, **overrides):
    config = original._case(label, **{**_SMALL, **overrides})
    return config if not config.get("update_state", True) else {**config, "expected_verdicts": _REVIEW}


_SMALL_CASES = (
    case("bf16_two_tokens"),
    case("dstate96_grouped", nheads=6, heads_per_group=2, dstate=96),
    # 4 heads: the second CTA of a sequence has one head; its other two groups (update, load) and the epilogue's
    # turns for them are idle.
    case("partial_chunk", nheads=4),
    {**case("intermediate", has_intermediate_states=True, update_state=False, tokens=3), "expected_verdicts": _REVIEW},
    case("no_update", update_state=False),
    case("padded", pad_every=2, has_d=False, has_dt_bias=False),
    # Philox stores four halves a lane (dstate 128). The original passes cvt.rs.f16x2 an unmasked Philox word
    # (records/flashinfer_mamba_ssu_mtp_vertical/plan.md): upstream NumSim rejects it.
    {**case("philox10", state_dtype="float16", philox_rounds=10, dstate=128),
     "expected_verdicts": {"racecheck": "error", "synccheck": "error"}},
)
# The benchmark's heaviest per-CTA work (dim 128, dstate 128, 4 tokens, three heads a CTA) at 64 heads.
_LARGE_CASES = (case("large_b2_h64_d128_s128_t4", batch=2, nheads=64, dim=128, dstate=128, tokens=4,
                     heads_per_group=8),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape (64 x 22 CTAs each): the heaviest per-CTA work, and the official sweep's float32
# row at 64 sequences (6 tokens, one read-only slot shared by every sequence).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"],
     **({"expected_verdicts": _REVIEW} if config["update_state"] else {})}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("b64_h64_d128_s128_t4_r8", "b64_h64_d64_s128_t6_r8_statef32_official")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(
    _cost(f"cost_batch{b}", series="batch", size=b, batch=b, nheads=12, dim=64, dstate=128, tokens=4,
          heads_per_group=4)
    for b in (4, 8, 16)
)

_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


def _aligned(values):
    storage = np.zeros(values.nbytes + 128, np.uint8)
    offset = -storage.ctypes.data % 128
    out = storage[offset:offset + values.nbytes].view(values.dtype)
    out[:] = values
    return out


# The original's configurations that, with the frontiers and the benchmark rows, take every value of every parameter
# and every pair of values of the interacting ones (example.covering).
_GPU_ONLY = covering(
    original.CONFIGS,
    pairs=("state_dtype", "weight_dtype", "index_dtype", "has_dst_indices", "has_intermediate_states",
           "update_state"),
    covered=_CHECKER_CASES + _PRESSURE_CASES + tuple(_GPU_BENCH_CASES),
    view=_config,
)


_FAULTS = {
    # The update threads' wait on full: the state stage and x are the TMA's.
    "no_full_wait": Fault(
        '''            wait(full_link, group,
                 owns=(R(block(s_state, group, STATE_STAGE_VALUES)),
                       R(block(s_x, group, NTOKENS * DIM)), *(() if IS_PAD else state_tile(head))))
''',
        "",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # The update threads' rendezvous after the dt stores: the other warps read dt values they did not store.
    "no_dt_exchange": Fault(
        '            txl.ptx.bar.sync(txl.cast(1 + group, "uint32"), txl.uint32(128))\n',
        "",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # The epilogue's wait on out: s_out is the update threads'.
    "no_out_wait": Fault(
        '''                    wait(out_link, group, owns=R(block(s_out, group, NTOKENS * DIM)))
''',
        "                    pass\n",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # The update threads' wait on bc: B and C are the TMA's.
    "no_bc_wait": Fault(
        "            wait(bc_link, group, owns=(R(block(s_b, group, NTOKENS * DSTATE)),\n"
        "                                       R(block(s_c, group, NTOKENS * DSTATE))))\n",
        "",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # The load lane's expect_tx on bc: the barrier completes on its 32 arrivals before B's and C's bytes land.
    "no_bc_expect_tx": Fault(
        "                mk.arm(bc_link, group, at=(group,), tx=2 * NTOKENS * DSTATE * 2)\n",
        "",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # A padding slot (S2): the load lane's arrive on full, with x's bytes only.
    "padding_no_full_arrive": Fault(
        '''                    mk.give(full_link, group, at=(group,), completion="target", tx=NTOKENS * DIM * 2,
                            owns=loaded)
''',
        "                    pass\n",
        {"padded": {"verdict": "error"}}),
    # A partial chunk (S2, S3): the epilogue waits on the out barrier of a group past the last head, which no update
    # thread arrives on.
    "epilogue_past_last_head": Fault(
        "                with txl.if_(head < NHEADS), txl.then_():\n                    wait(out_link",
        "                with txl.if_(head < head_base + 3), txl.then_():\n                    wait(out_link",
        {"partial_chunk": {"verdict": "error"}}),
    # The repair (records/flashinfer_mamba_ssu_mtp_vertical/plan.md): the Philox words unmasked, as the source passes them to cvt.rs.f16x2.
    "source_unmasked_rbits": Fault(
        "txl.bitwise_and(random_words[ri], txl.uint32(0x1FFF1FFF))",
        "random_words[ri]",
        {"philox10": {"verdict": "error"}}),
    # The CTA barrier after thread 0 initializes the barriers.
    "no_barrier_after_init": Fault(
        "        txl.cuda.cta_sync()\n",
        "",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # Every launch take removed.
    "no_launch_take": Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ", {"bf16_two_tokens": {"verdict": "error"}}, None),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferMambaSsuMtpVertical(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_mamba_ssu_mtp_vertical/plan.md).
    defects = (
        Defect('unmasked Philox rbits to cvt.rs.f16x2 (reserved bits nonzero)', kind='usage', ptx='9.7.10.24', control='source_unmasked_rbits', upstream='racecheck,synccheck'),
    )

    def checker_inputs(self, config):
        from tirx_harness.numsim.cases import TensorMap  # checker inputs only

        c = _config(config)
        spec = original._specialization(c)
        inputs = _simple_frontier.EXAMPLE.checker_inputs(config)
        b, h, dim, ds, t = (spec[k] for k in ("BATCH", "NHEADS", "DIM", "DSTATE", "NTOKENS"))
        groups = h // spec["HEADS_PER_GROUP"]
        state_stride = int(inputs["state_stride_batch"])
        for name in ("state", "x", "matrix_b", "matrix_c"):
            inputs[name] = _aligned(inputs[name])

        def tensor_map(base, dtype, shape, strides, box):
            size = base.dtype.itemsize
            return TensorMap(base=base, global_shape=shape, global_strides=tuple(s * size for s in strides),
                             box_shape=box, element_strides=(1, 1, 1, 1), dtype=dtype, fill_mode="none").numpy()

        maps = {
            "tensor_state": tensor_map(inputs["state"], spec["STATE_DTYPE"], (ds, dim, h, spec["STATE_ELEMENTS"] // state_stride),
                                       (ds, ds * dim, state_stride), (ds, dim, 1, 1)),
            "tensor_b": tensor_map(inputs["matrix_b"], "bfloat16", (ds, groups, t, b), (ds, groups * ds, t * groups * ds),
                                   (ds, 1, t, 1)),
            "tensor_c": tensor_map(inputs["matrix_c"], "bfloat16", (ds, groups, t, b), (ds, groups * ds, t * groups * ds),
                                   (ds, 1, t, 1)),
            "tensor_x": tensor_map(inputs["x"], "bfloat16", (dim, h, t, b), (dim, h * dim, t * h * dim), (dim, 1, t, 1)),
        }
        return {**maps, **inputs}


EXAMPLE = FlashinferMambaSsuMtpVertical()
