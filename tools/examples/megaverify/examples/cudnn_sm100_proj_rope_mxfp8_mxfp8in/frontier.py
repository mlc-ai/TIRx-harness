# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for cuDNN's SM100 projection GEMM with RoPE and MXFP8 outputs (MXFP8 input)."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, warned
from . import program
from tirx_kernels.ported.cudnn.proj_rope_mxfp8 import gemm_proj_rope_mxfp8_mxfp8in as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run"}


def case(tokens, ctas=None):
    """``ctas``: the CTA count the launch plan assumes (the module's ``_MAX_ACTIVE_CLUSTERS``, 148), set while the
    kernel is built: the work items loop over fewer CTAs."""
    c = original._config(f"t{tokens}", tokens)
    return c if ctas is None else {**c, "label": f"{c['label']}_ctas{ctas}", "ctas": ctas}


@contextmanager
def _ctas(module, config):
    count = config.get("ctas")
    if count is None:
        yield
        return
    table = module._MAX_ACTIVE_CLUSTERS
    module._MAX_ACTIVE_CLUSTERS = count
    clear = getattr(module._make_kernel, "cache_clear", lambda: None)
    clear()
    try:
        yield
    finally:
        module._MAX_ACTIVE_CLUSTERS = table
        clear()


# The specialization fixes k_dim 1536 and 128 heads: 128 tokens are 128 work items (12 K tiles each, every stage of
# the three-stage ring reused four times). On 26 CTAs a CTA takes 4 or 5 items: each accumulator stage and sACC
# reused.
_SMALL_CASES = (case(128, ctas=26),)
# From 2048 tokens the epilogue loads TMEM with x8 loads. 2048 items on 74 CTAs: 28 items a CTA, the benchmark's
# most (4096 tokens on 148 CTAs).
_LARGE_CASES = ({**case(2048, ctas=74), "expected_verdicts": {"racecheck": "review"}},)
_CHECKER_CASES = _SMALL_CASES + _LARGE_CASES
# The benchmark at its real shape: 4096 and 2048 tokens on 148 CTAs.
_PRESSURE_CASES = tuple({**c, "label": "pressure_" + c["label"], "expected_verdicts": {"racecheck": "review"}}
                        for c in original.BENCH_CONFIGS)
_COST_CASES = tuple({**case(t), "series": "tokens", "size": t} for t in (128, 256))
_GPU_BENCH_CASES = tuple(original.BENCH_CONFIGS)


def _config(config):
    return {key: value for key, value in config.items() if key not in _META and key != "ctas"}


# The original's configurations that, with the frontiers, pressure and benchmark rows, take every value of every
# parameter (example.covering).
_GPU_ONLY = covering(original.CONFIGS, covered=_CHECKER_CASES + _PRESSURE_CASES + _GPU_BENCH_CASES, view=_config)


def _aligned(values):
    storage = np.zeros(values.nbytes + 1024, np.uint8)
    offset = -storage.ctypes.data % 1024
    out = storage[offset:offset + values.nbytes].view(values.dtype)
    out[:] = values
    return out


_S = "t128_ctas26"
_L = "t2048_ctas74"


def _error(*frontiers):
    return {f: {"verdict": "error"} for f in frontiers}


def _arm_before_copies():
    """Change 1 undone: the TMA warp arms ab_full before it issues the stage's copies, as the source does."""
    src = Path(program.__file__).read_text()
    head = ("                    txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))\n"
            "                    txl.ptx[\"fence.proxy.async.shared::cta\"]()\n")
    give = ("                    # Port: the source arms ab_full before the stage's copies (records/cudnn_sm100_proj_rope_mxfp8_mxfp8in/plan.md).\n"
            "                    with txl.if_(_elected()):\n"
            "                        with txl.then_():\n"
            "                            mk.give(ab_full, item, at=(handle_stage,), completion=\"target\", tx=40_960,\n"
            "                                    owns=ab_slot(handle_stage))\n")
    old = src[src.index(head):src.index(give) + len(give)]
    return Fault(old, head + give + old[len(head):-len(give)], _error(_S))


_FAULTS = {
    # ---- the port difference and the repairs (records/cudnn_sm100_proj_rope_mxfp8_mxfp8in/plan.md, changes 1-3) ----
    "arm_before_copies": _arm_before_copies(),
    "no_acc_fence": warned(Fault(
        "                        txl.ptx.tcgen05.fence__before_thread_sync()\n", "", _error(_S)), 'W-tcgen'),
    # The epilogue lanes' fences, not ordered before the elected lane's acc_empty arrive: a reused accumulator.
    "no_fence_warp_sync": Fault(
        """                        txl.ptx.tcgen05.fence__before_thread_sync()
                        txl.cuda.warp_sync()
""",
        """                        txl.ptx.tcgen05.fence__before_thread_sync()
""",
        _error(_S)),
    "no_load_wait": Fault(
        "                        txl.ptx.tcgen05.wait__ld.sync.aligned()\n", "", _error(_S, _L)),
    # ---- S1: the input ring (12 K tiles an item on 3 stages) and the accumulator ring (4-5 items on 2) ----
    "no_ab_empty_wait": Fault("mk.take(ab_empty, ", "(lambda *_, **__: None)(ab_empty, ", _error(_S)),
    "no_acc_empty_wait": Fault("mk.take(acc_empty, ", "(lambda *_, **__: None)(acc_empty, ", _error(_S)),
    # The epilogue's wait on acc_full: warps 0-3 load the accumulator the MMAs write.
    "no_acc_wait": Fault(
        '''                        mk.take(acc_full, ordinal(work), at=(acc_stage, acc_phase),
                                owns=acc_slot(acc_stage, warp * 32, warp * 32 + 32))
''',
        "",
        _error(_S)),
    # The input stage's TMA completion.
    "no_ab_full_wait": Fault("mk.take(ab_full, ", "(lambda *_, **__: None)(ab_full, ", _error(_S)),
    # ---- the scale factors the TMA warp's lanes store (generic proxy) for tcgen05.cp (async proxy) ----
    "no_sf_proxy_fence": Fault(
        '''                    txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                    txl.ptx["fence.proxy.async.shared::cta"]()
''',
        '''                    txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
''',
        _error(_S)),
    "no_sf_warp_sync": Fault(
        '''                    txl.ptx.bar.warp.sync(txl.uint32(0xFFFFFFFF))
                    txl.ptx["fence.proxy.async.shared::cta"]()
''',
        '''                    txl.ptx["fence.proxy.async.shared::cta"]()
''',
        _error(_S)),
    # ---- sACC: its hand-off between the epilogue warps, and its reuse by the next item ----
    "no_sacc_barrier": Fault(
        '''                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(384))
                cb = warp // 3''',
        '''                cb = warp // 3''',
        _error(_S)),
    "no_sacc_free_barrier": Fault(
        '''                txl.ptx.bar.sync(txl.uint32(1), txl.uint32(384))
                advance_work(work)''',
        '''                advance_work(work)''',
        _error(_S)),
}


_LARGE_LABELS = {c["label"] for c in _LARGE_CASES}


class CudnnSm100ProjRopeMxfp8Mxfp8in(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    small = tuple(c for c in _CHECKER_CASES if c["label"] not in _LARGE_LABELS)
    large = tuple(c for c in _CHECKER_CASES if c["label"] in _LARGE_LABELS)
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    meta = frozenset(["ctas"])
    cost = _COST_CASES
    bench = _GPU_BENCH_CASES
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/cudnn_sm100_proj_rope_mxfp8_mxfp8in/plan.md).
    defects = (
        Defect('no tcgen05 fences around the accumulator handoff', kind='tcgen05', ptx='9.7.17.6.4.4',
               control='no_acc_fence'),
        Defect('no tcgen05.wait::ld before acc_empty arrive', kind='async', ptx='9.7.17.6.4.5',
               control='no_load_wait'),
    )

    def get_kernel(self, module, config):
        with _ctas(module, config):
            return module.get_kernel(**_config(config), backend_config=self.backend)

    def checker_inputs(self, config):
        c = _config(config)
        t, k, h = c["tokens"], c["k_dim"], c["num_heads"]
        rng = np.random.default_rng(0)
        bf16 = lambda n, scale: _aligned((scale * rng.standard_normal(n, dtype=np.float32)).astype(ml_dtypes.bfloat16))
        code = lambda n: _aligned(rng.integers(0, 256, n, dtype=np.uint8) & np.uint8(0x77))  # finite e4m3 codes
        return {
            "x_code": code(t * k),
            "x_scale": rng.integers(120, 130, t * (k // original._BLOCK), dtype=np.uint8),
            "w_code": code(h * original._HEAD_DIM * k),
            "w_scale": rng.integers(120, 130, h * original._HEAD_DIM * (k // original._BLOCK), dtype=np.uint8),
            "cos": bf16(t * original._QK_ROPE, 1.0),
            "sin": bf16(t * original._QK_ROPE, 1.0),
            "out_fp8_row": np.zeros(t * h * original._HEAD_DIM, np.uint8),
            "out_scales_row": np.zeros(t * h * (original._HEAD_DIM // original._BLOCK), np.uint8),
            "out_fp8_col": np.zeros(t * h * original._HEAD_DIM, np.uint8),
            "out_scales_col": np.zeros((t // original._BLOCK) * h * original._HEAD_DIM, np.uint8),
        }




EXAMPLE = CudnnSm100ProjRopeMxfp8Mxfp8in()
