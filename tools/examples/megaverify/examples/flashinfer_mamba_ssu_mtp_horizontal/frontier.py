# This file is a TIRx port of code from FlashInfer
# (https://github.com/flashinfer-ai/flashinfer @ f2e04400), Copyright (c) 2025 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for FlashInfer's selective-state-update MTP horizontal kernel."""

from __future__ import annotations


import numpy as np

from examples.flashinfer_mamba_ssu_mtp_simple import frontier as _simple_frontier

from examples.example import Defect, Example, Fault, covering
from . import program
from tirx_kernels.ported.flashinfer.mamba import selective_state_update_mtp_horizontal as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run"}
# A CTA per (sequence, head): 4 update warps and a load warp; dim / 32 state stages through a 2-stage ring.
_SMALL = dict(batch=2, nheads=2, dim=64, dstate=64, tokens=2, heads_per_group=1, index_dtype="int32",
              accepted_dtype="int32")


def case(label, **overrides):
    return original._case(label, **{**_SMALL, **overrides})


_SMALL_CASES = (
    case("bf16_two_tokens"),
    # dim 128: four stages through the 2-stage ring. Upstream Racecheck reports the original's missing proxy fence
    # before the TMA overwrites a stage the update threads read (records/flashinfer_mamba_ssu_mtp_horizontal/plan.md); the program adds it. The original's own
    # dim-128 configuration (b64_h64_d128_s128_t4_r8); it faults on the GPU with a float32 state at dim 128.
    {**case("dim128_s128", dim=128, dstate=128, tokens=4),
     "expected_verdicts": {"racecheck": "error"}},
    # dstate 96: B, C and the stage rows are padded to 128 bytes (the TMA boxes read past dstate).
    case("dstate96_grouped", nheads=4, heads_per_group=2, dstate=96),
    # Even token counts, as the original's configurations: it faults on the GPU (misaligned address) for odd counts
    # above one.
    case("six_tokens", tokens=6),
    case("intermediate", has_intermediate_states=True, update_state=False, tokens=4),
    case("no_update", update_state=False),
    case("padded", pad_every=2, has_d=False, has_dt_bias=False),
    # Philox stores four halves a lane (dstate 128). The original passes cvt.rs.f16x2 an unmasked Philox word
    # (records/flashinfer_mamba_ssu_mtp_horizontal/plan.md): upstream NumSim rejects it.
    {**case("philox10", state_dtype="float16", philox_rounds=10, dstate=128),
     "expected_verdicts": {"racecheck": "error", "synccheck": "error"}},
)
# The benchmark's heaviest per-CTA work (dim 128: four stages through the ring, 4 tokens) at 64 heads.
_LARGE_CASES = (case("large_b2_h64_d128_s128_t4", batch=2, nheads=64, dim=128, dstate=128, tokens=4,
                     heads_per_group=8),)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape (4096 CTAs each): the heaviest per-CTA work, and the official sweep's float32 row
# at 64 sequences (6 tokens, one read-only slot shared by every sequence).
_PRESSURE_CASES = tuple(
    {**config, "label": "pressure_" + config["label"]}
    for config in original.BENCH_CONFIGS
    if config["label"] in ("b64_h64_d128_s128_t4_r8", "b64_h64_d64_s128_t6_r8_statef32_official")
)


def _cost(label, *, series, size, **kwargs):
    return {**case(label, **kwargs), "series": series, "size": int(size)}


_COST_CASES = tuple(
    _cost(f"cost_batch{b}", series="batch", size=b, batch=b, nheads=8, dim=64, dstate=128, tokens=4,
          heads_per_group=4)
    for b in (16, 32, 64)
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
    # The update threads' wait on full: the stage, B, C and x are the TMA's.
    "no_full_wait": Fault(
        '''                mk.take(full_link, tl, at=(state_pipe.stage, state_pipe.phase),
                        owns=(*(() if IS_PAD else (stage_view(state_pipe.stage), state_rows(tl))),
                              R(first(tl, "s_b")), R(first(tl, "s_c")), R(first(tl, "s_x"))))
''',
        "",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # The update threads' wait on out_ready: each warp stores outputs other warps summed.
    "no_ready_wait": Fault(
        "            mk.take(ready_link, 0, at=(0, 0), owns=R(s_out[:]))\n",
        "",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # The update threads' rendezvous after the dt stores: the other warps read dt values they did not store.
    "no_dt_exchange": Fault(
        '            txl.ptx.bar.sync(txl.cast(1, "uint32"), txl.uint32(128))\n',
        "",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # The load warp's wait on empty (S1): the TMA reloads a stage the update threads still read.
    "no_empty_wait": Fault(
        "mk.take(empty_link, tl, ",
        "(lambda *_, **__: None)(empty_link, tl, ",
        {"dim128_s128": {"verdict": "error"}}),
    # The repair (records/flashinfer_mamba_ssu_mtp_horizontal/plan.md): no proxy fence between the update threads' generic reads of a stage and its TMA reload.
    "source_no_proxy_fence": Fault(
        "                                txl.ptx.fence.proxy.async_.shared__cta()\n",
        "                                pass\n",
        {"dim128_s128": {"verdict": "error"}}),
    # The repair (records/flashinfer_mamba_ssu_mtp_horizontal/plan.md): the Philox words unmasked, as the source passes them to cvt.rs.f16x2.
    "source_unmasked_rbits": Fault(
        "txl.bitwise_and(group_words[random_word], txl.uint32(0x1FFF1FFF))",
        "group_words[random_word]",
        {"philox10": {"verdict": "error"}}),
    # A padding slot (S2): the load lane's arrive on full, with B, C and x's bytes on the first stage only.
    "padding_no_full_arrive": Fault(
        '''                        mk.give(full_link, tl, at=(state_pipe.stage,), completion="target", tx=transaction_bytes,
                                owns=loaded_inputs(tl))
''',
        "                        pass\n",
        {"padded": {"verdict": "error"}}),
    # Six tokens on four warps (S3): the output loop past the last token stores into the next sequence's rows.
    "output_past_tokens": Fault(
        "                step: txl.int32 = compute_warp + episode * 4\n"
        "                with txl.if_(step < NTOKENS), txl.then_():\n",
        "                step: txl.int32 = compute_warp + episode * 4\n"
        "                with txl.if_(step < 4 * ((NTOKENS + 3) // 4)), txl.then_():\n",
        {"six_tokens": {"verdict": "error"}}),
    # The CTA barrier after thread 0 initializes the barriers.
    "no_barrier_after_init": Fault(
        "        txl.cuda.cta_sync()\n        # The source's",
        "        # The source's",
        {"bf16_two_tokens": {"verdict": "error"}}),
    # Every launch take removed.
    "no_launch_take": Fault(
        "mk.take(launcher, ", "(lambda *_, **__: None)(launcher, ", {"bf16_two_tokens": {"verdict": "error"}}, None),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class FlashinferMambaSsuMtpHorizontal(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    # The original itself faults on the GPU here (misaligned address; float32 state at dim 128 is outside its own
    # CONFIGS): there is nothing to compare against.
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/flashinfer_mamba_ssu_mtp_horizontal/plan.md).
    defects = (
        Defect('TMA reloads stage after generic reads, no proxy fence', kind='proxy', ptx='8.6', control='source_no_proxy_fence', upstream='racecheck'),
        Defect('unmasked Philox rbits to cvt.rs.f16x2 (reserved bits)', kind='usage', ptx='9.7.10.24', control='source_unmasked_rbits', upstream='racecheck,synccheck'),
    )

    def checker_inputs(self, config):
        from tirx_harness.numsim.cases import TensorMap  # checker inputs only

        c = _config(config)
        spec = original._specialization(c)
        inputs = _simple_frontier.EXAMPLE.checker_inputs(config)
        b, h, dim, ds, t = (spec[k] for k in ("BATCH", "NHEADS", "DIM", "DSTATE", "NTOKENS"))
        groups = h // spec["HEADS_PER_GROUP"]
        pad = spec["DSTATE_PAD"]
        state_stride = int(inputs["state_stride_batch"])
        for name in ("state", "x", "matrix_b", "matrix_c"):
            inputs[name] = _aligned(inputs[name])

        def tensor_map(base, dtype, shape, strides, box):
            size = base.dtype.itemsize
            return TensorMap(base=base, global_shape=shape, global_strides=tuple(s * size for s in strides),
                             box_shape=box, element_strides=(1, 1, 1, 1), dtype=dtype, fill_mode="none").numpy()

        maps = {
            "tensor_state": tensor_map(inputs["state"], spec["STATE_DTYPE"], (ds, dim, h, spec["STATE_ELEMENTS"] // state_stride),
                                       (ds, ds * dim, state_stride), (pad, 32, 1, 1)),
            "tensor_b": tensor_map(inputs["matrix_b"], "bfloat16", (ds, groups, t, b), (ds, groups * ds, t * groups * ds),
                                   (pad, 1, t, 1)),
            "tensor_c": tensor_map(inputs["matrix_c"], "bfloat16", (ds, groups, t, b), (ds, groups * ds, t * groups * ds),
                                   (pad, 1, t, 1)),
            "tensor_x": tensor_map(inputs["x"], "bfloat16", (dim, h, t, b), (dim, h * dim, t * h * dim), (dim, 1, t, 1)),
        }
        return {**maps, **inputs}


EXAMPLE = FlashinferMambaSsuMtpHorizontal()
