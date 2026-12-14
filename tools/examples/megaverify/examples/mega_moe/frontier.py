# This file is a TIRx port of code from DeepGEMM
# (https://github.com/deepseek-ai/DeepGEMM @ 559d79fb), Copyright (c) 2025 DeepSeek
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""mega_moe frontiers: single-rank launches with the kernel's real descriptor ABI; every task on one cluster, the
grid of 148 SMs, the release model's sizes as pressure.

The SM count is pinned with TIRX_DEEPGEMM_NUM_SMS_OVERRIDE (the launch plan reads it) while the kernel is built and,
on the GPU, prepared and launched. At 148 SMs every cluster is co-resident; the two-SM cases run one cluster.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import importlib
import os
from pathlib import Path
import sys
import types

import numpy as np

from examples.example import Defect, Example, covering
from tirx_kernels.ported.deepgemm import sm100_fp8_fp4_mega_moe as O
from tirx_kernels.ported.deepgemm._sm100_fp8_fp4_mega_moe import kernel as original_kernel
from . import program as program_module
from .program_impl import kernel as program_kernel, spec as S


def case(label, *, tokens, sms, max_tokens=128, hidden=1024, inter=512, experts=2, topk=2, shared=0, stats=False,
         spread=False):
    """spread: token t's k-th route goes to expert (t * topk + k) % experts, as upstream's registry cases; otherwise
    every token routes to experts 0..topk-1."""
    return {"label": label, "tokens": tokens, "sms": sms, "max_tokens": max_tokens, "hidden": hidden,
            "inter": inter, "experts": experts, "topk": topk, "shared": shared, "stats": stats, "spread": spread}


# One cluster (num_sm=2) claims every task of the dynamic scheduler: 32 tasks (2 experts x (8 L1 + 8 L2 n-blocks)) of
# 4-8 K blocks, so the task slots, the operand stages, both TMEM accumulator stages and the store stages all turn (S1,
# S6). The scheduler's task count, the grid barrier, the ring counters and the dispatch protocol run on every CTA.
_CHECKER_CASES = (
    # One token: one partial 16-row block per expert (S2, S3).
    case("rank1-sm2-token1", tokens=1, sms=2),
    # 97 of 192 rows (a partial block; the SFA chunk past 97 rows is read by no MMA).
    case("rank1-sm2-token97", tokens=97, sms=2),
    # The FP8 shared expert (shared L1 first, shared L2 last; S5).
    case("rank1-sm2-token97-shared1", tokens=97, sms=2, shared=1),
    # 74 clusters, most without a task: the dispatch, ring counters and grid barrier across clusters (S2, S4).
    case("rank1-sm148-token97", tokens=97, sms=148),
    # More routed tokens than the ring holds at two SMs: ring blocks are reused (L1/L2 empty handoffs; S1).
    case("rank1-sm2-token512-wrap", tokens=512, sms=2, max_tokens=512),
)
# The release model's sizes (h7168 i3072 e384 k6 g1) on 148 SMs, every cluster co-resident: the bench row t64_m64
# (tokens to experts 0-5), and 4096 tokens spread over all 384 experts. One cluster's share of the benchmark's
# tasks (t8192: about 350 tasks of 24-56 K blocks a cluster) is far over the large limit: no large tier.
_PRESSURE_CASES = (
    case("rank1-sm148-t64-e384", tokens=64, sms=148, max_tokens=64, hidden=7168, inter=3072, experts=384, topk=6),
    case("rank1-sm148-t4096-e384", tokens=4096, sms=148, max_tokens=4096, hidden=7168, inter=3072, experts=384,
         topk=6, spread=True),
)

_T1, _T97, _SHARED, _SM148, _WRAP = (c["label"] for c in _CHECKER_CASES)


def _topk_idx(c, rows):
    """A frontier's routing of ``rows`` tokens (flat, row-major): (t * topk + k) % experts with ``spread``, else
    experts 0..topk-1."""
    if c.get("spread"):
        return np.arange(rows * c["topk"], dtype=np.int64) % c["experts"]
    return np.tile(np.arange(c["topk"], dtype=np.int64), rows)


# A control: the program's kernel source with each edit applied (every occurrence of ``old`` inside the section from
# ``start`` to ``end``; None: the file's start or end, ``expected`` occurrences), and its frontiers.
_FAULT_EDITS = {
    # ---- the repairs undone (records/mega_moe/plan.md, the defects of the original) ----
    # The L1 / L2 ring-empty increments back to the source's relaxed red (no release): fault_kernel patches the
    # two Counters' give (S1 ring reuse).
    "l1_l2_freed_relaxed_red": ((_WRAP,), (
        (None, None,
         "        l1_freed = mk.link(mk.contracts.Counter, workspace_l1_empty_count)\n"
         "        l2_freed = mk.link(mk.contracts.Counter, workspace_l2_empty_count)\n",
         "        l1_freed = mk.link(mk.contracts.Counter, workspace_l1_empty_count)\n"
         "        l2_freed = mk.link(mk.contracts.Counter, workspace_l2_empty_count)\n"
         "        l1_freed.contract.relaxed_fault = l2_freed.contract.relaxed_fault = True  # validation fault\n", 1),)),
    "no_tmem_release_fence": ((_T97,), tuple(
        (None, None,
         " " * indent + "# Orders this lane's TMEM loads before its arrival; the original has no fence (records/mega_moe/plan.md).\n"
         + " " * indent + "txl.ptx.tcgen05.fence__before_thread_sync()\n",
         " " * indent + "pass  # validation fault: no tcgen05.fence::before_thread_sync\n", 2)
        for indent in (36, 40))),
    # Every SFA chunk copied each k block, also past the task's rows (97 of 192: the second chunk; S3).
    "copy_unread_sfa_chunks": ((_T97,), (
        (None, None, "sfa_chunk_idx * 128 < get_valid_m_true", "sfa_chunk_idx >= 0", 1),)),
    # The combine warp's last store left in flight at exit.
    "no_combine_last_store_wait": ((_T1, _T97), (
        (None, None,
         "                    mk.take(combine_stored, 0, at=(0,), owns=last_store)\n"
         "                    mk.give(launcher, 9002, owns=last_store)\n",
         "                    pass  # validation fault: no wait_group 0 after the last combine store\n", 1),)),
    # ---- the original's synchronization, one per (situation, mechanism) ----
    # The L1 epilogue's wait::ld before the warp returns its accumulator (S1 accumulator).
    "missing_l1_tmem_load_wait": ((_T97,), (
        ("                                    fence_view_async_tmem_load()\n"
         "                                with txl.if_(j == wg_block_m // atom_m - 1)",
         "with txl.if_(j == wg_block_m // atom_m - 1)",
         "                                    fence_view_async_tmem_load()\n",
         "                                    pass  # validation fault: removed tcgen05.wait::ld\n", 1),)),
    # The warpgroup barrier between one L2 store's reads of the stage and the next store's writes (S1 stores).
    "missing_l2_store_turn": ((_T97,), (
        ("                                    with mk.task(\n"
         "                                        \"epilogue_store\", (consumer_task_seq, s, epilogue_wg_idx)\n"
         "                                    ):\n"
         "                                        mk.take(store_turn, s, at=l2_turn_at, owns=l2_chain)",
         "owns=l2_chain)",
         "mk.take(store_turn, s, at=l2_turn_at,",
         "mk.take(launcher, 5698,  # validation fault: removed the warpgroup barrier\n"
         "                                       ", 1),)),
    # The drain's bulk wait for the task's last store (bulk wait_group).
    "missing_last_store_wait": ((_T97,), (
        ('                        with mk.task("epilogue_store_drain", (consumer_task_seq, epilogue_wg_idx)):',
         "                                with txl.else_():",
         "                                    mk.take(\n                                        cd_stored,\n"
         "                                        0,\n                                        at=(0,),",
         "                                    mk.take(\n                                        launcher,\n"
         "                                        5299,  # validation fault: removed wait_group 0", 1),)),
    # The dispatch-and-epilogue barrier before combine reuses the shared pool (named barrier).
    "missing_combine_reuse_join": ((_T1,), tuple(
        (take, "\n", take, take.replace("mk.take(combine_reuse, 0, at=reuse_at,", "mk.take(launcher, 9399,"), 1)
        for take in ("mk.take(combine_reuse, 0, at=reuse_at, owns=counter_words(on=epilogue_words))",
                     "mk.take(combine_reuse, 0, at=reuse_at, owns=combine_slots(epilogue_warp_idx))"))),
    # S1 operand stages: load-A's wait for the MMA's commit; its global proxy fence after the acquired ring counters.
    "no_operand_free_wait": ((_T97,), (
        ("                    txl.ptx.fence.proxy.async_.global_()\n"
         "                    with txl.serial(0, num_k_blocks) as k_block_idx:\n",
         "txl.assign(m_idx, block_idx * kernel_config.block_m)",
         "                        mk.take(\n                            operand_free,\n"
         "                            pipeline_state.stage,\n"
         "                            at=(pipeline_state.stage, pipeline_state.phase ^ 1),\n"
         "                            owns=activation_stage(pipeline_state.stage),\n                        )\n",
         "", 1),)),
    "no_load_a_proxy_fence": ((_T97,), (
        (None, None,
         "                    txl.ptx.fence.proxy.async_.global_()\n"
         "                    with txl.serial(0, num_k_blocks) as k_block_idx:\n"
         "                        mk.take(\n                            operand_free,\n",
         "                    with txl.serial(0, num_k_blocks) as k_block_idx:\n"
         "                        mk.take(\n                            operand_free,\n", 1),)),
    # S4: load-A's acquire of the dispatched L1 ring block (the dispatch counter across CTAs).
    "no_dispatched_l1_wait": ((_SM148, _T97), (
        ("        def load_a_wait_l1_full():\n", "        def load_a_wait_l2_full():\n",
         "            mk.take(\n                dispatched_l1,\n                pool_block_idx,\n"
         "                at=(block_idx, (pool_block_idx // num_ring_blocks + 1) * kernel_config.block_m),\n"
         "                owns=l1_block_inputs() + l1_topk_task(cta_idx_in_cluster == 0),\n            )\n",
         "            pass  # validation fault: no dispatched L1 acquire\n", 1),)),
}

# The controls the checker accepts with a warning (W-tcgen: a missing tcgen05 fence).
_WARNED = {"no_tmem_release_fence": "W-tcgen"}
# The controls that are not defects: a bulk store still running when the launch ends needs no wait
# (checker-design.md §4: no PTX requirement).
_ACCEPTED = {"no_combine_last_store_wait"}
_FAULT_CASES = tuple({"label": label, "expected": {
    f: ({"verdict": "warning", "pattern": f"accepted: {_WARNED[label]}"} if label in _WARNED else
        {"verdict": "clean"} if label in _ACCEPTED else {"verdict": "error"})
    for f in frontiers}} for label, (frontiers, _) in _FAULT_EDITS.items())


def _config(c):
    return S.MegaMoeConfig(num_max_tokens_per_rank=c["max_tokens"], num_tokens=c["tokens"], hidden=c["hidden"],
                           intermediate_hidden=c["inter"], num_experts=c["experts"], num_topk=c["topk"],
                           num_shared_experts=c["shared"])


@contextmanager
def _sms(count):
    """The SM count the launch plan reads (``TIRX_DEEPGEMM_NUM_SMS_OVERRIDE``), when ``count`` is not None."""
    name = "TIRX_DEEPGEMM_NUM_SMS_OVERRIDE"
    old = os.environ.get(name)
    if count is None:
        yield
        return
    os.environ[name] = str(count)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def _aligned_zeros(size, dtype):
    dtype = np.dtype(dtype)
    storage = np.zeros(size * dtype.itemsize + 128, dtype=np.uint8)
    offset = (-storage.ctypes.data) % 128
    return storage[offset : offset + size * dtype.itemsize].view(dtype)


def _descriptor(base, shape, stride, box, dtype, swizzle=None):
    from tirx_harness.numsim.cases import TensorMap

    return TensorMap(base=base, global_shape=shape, global_strides=(stride,), box_shape=box,
                     element_strides=(1, 1), dtype=dtype,
                     fp4_shared_layout=("align16_padded" if dtype == "float4_e2m1fn" else None),
                     swizzle=swizzle, fill_mode="none").numpy()


# GPU cases: the release CONFIGS with and without statistics, single rank only (multi-rank cases need a multi-GPU
# lease and are not tested); the timed ones are the release's bench shapes without statistics.
_GPU_CASES = tuple({**c, "collect_stats": stats, "label": c["label"] + ("_stats" if stats else "_no_stats")}
                   for c in O.CONFIGS for stats in (False, True) if c["num_processes"] == 1)
_BENCH_LABELS = ("p1_tok16_h1024_i512_e2_k2_bm32", "p1_tok192_h1024_i512_e2_k2_bm192", "t8_h1024_i512_e24_k2_g1",
                 "t64_m64_h7168_i3072_e384_k6_g1", "t8192_h7168_i3072_e64_k6_g1")
_GPU_BENCH_CASES = tuple(c for c in _GPU_CASES
                         if not c["collect_stats"] and c["label"].removesuffix("_no_stats") in _BENCH_LABELS)
# Cross-launch state is part of the source's launcher contract: one workspace and cumulative statistics,
# alternating original and port.


def _as_gpu(case):
    """A checker frontier in the GPU entry's keys, with its SM count: the GPU builds and launches the kernel MK
    checked (the launch plan reads the override at both)."""
    if "tokens" not in case:
        return case
    return {"label": case["label"], "num_processes": 1, "num_max_tokens_per_rank": case["max_tokens"],
            "num_tokens": case["tokens"], "hidden": case["hidden"], "intermediate_hidden": case["inter"],
            "num_experts": case["experts"], "num_topk": case["topk"], "num_shared_experts": case["shared"],
            "activation_clamp": 10.0, "fast_math": 1, "collect_stats": case["stats"], "sms": case["sms"]}


def _gpu_config(case):
    return {k: v for k, v in case.items() if k not in ("label", "collect_stats", "sms")}


def _gpu_view(case):
    return {**_gpu_config(case), "collect_stats": case["collect_stats"]}


# The release's single-rank CONFIGS (with and without statistics) that, with the frontiers, pressure and benchmark
# rows, take every value of every parameter and every pair of statistics and shared experts (example.covering).
_GPU_ONLY = covering(_GPU_CASES, pairs=("collect_stats", "num_shared_experts"),
                     covered=tuple(_as_gpu(c) for c in _CHECKER_CASES + _PRESSURE_CASES) + _GPU_BENCH_CASES,
                     view=_gpu_view)


class MegaMoe(Example):
    original, program = original_kernel, program_kernel

    def call(self, function, case, ours=True, **kwargs):
        """program.py's own ``function`` (it runs program_impl's kernel), or the original's public module's, with the
        case's SM count; both build the kernel without statistics."""
        module = program_module if ours else importlib.import_module("tirx_kernels.ported.deepgemm.sm100_fp8_fp4_mega_moe")
        with _sms(case.get("sms")):
            return getattr(module, function)(**_gpu_config(case), backend_config=self.backend, **kwargs)
    small = _CHECKER_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    FAULTS = _FAULT_CASES
    # The original's defects the checker found (the port repairs them; records/mega_moe/plan.md).
    defects = (
        Defect('l1/l2 ring-empty counters use relaxed red, no release', kind='sync', ptx='8.7.1',
               control='l1_l2_freed_relaxed_red'),
        Defect('CTA 1 task-slot reads rely on .cta operand_ready pair', kind='scope', ptx='9.7.15.16.16',
               control=None),
        Defect('CTA 1 tmem_empty arrive at .cta scope (no sync)', kind='scope', ptx='',
               control=None),
        Defect('no tcgen05.fence::before_thread_sync before tmem_empty arrive', kind='tcgen05', ptx='',
               control='no_tmem_release_fence'),
        Defect('unread SFA chunk tcgen05.cp copies race', kind='async', ptx='9.7.18.6.2',
               control='copy_unread_sfa_chunks'),
        Defect('combine warp exits with last bulk store still reading smem', kind='lifetime', ptx='',
               control='no_combine_last_store_wait'),
    )
    bench = _GPU_BENCH_CASES

    def kernel(self, c):
        config = _config(c)
        with _sms(c["sms"]):
            args = dict(asdict(config), collect_stats=c["stats"], emit_nvl_barrier_timeout_printf=False)
            return program_kernel.get_kernel(**args)

    def checker_inputs(self, c):
        config = _config(c)
        with _sms(c["sms"]):
            launch = S.get_deepgemm_launch_config(config)
            workspace = S.get_deepgemm_workspace_layout(config)
            layout = S.get_deepgemm_symm_buffer_layout(config)
        h, inter, e = config.hidden, config.intermediate_hidden, config.num_experts_per_rank
        symm = _aligned_zeros(layout.total_bytes, np.int8)
        nmax = workspace.num_max_tokens_per_rank
        symm[layout.input_token_offset : layout.input_token_offset + nmax * h].view(np.uint8).fill(0x30)
        symm[layout.input_sf_offset : layout.input_sf_offset + nmax * (h // 32)].view(np.uint8).fill(127)
        ids = symm[layout.input_topk_idx_offset : layout.input_topk_idx_offset + nmax * config.num_topk * 8].view(np.int64)
        ids[:] = _topk_idx(c, nmax)
        weights = layout.input_topk_weights_offset
        symm[weights : weights + nmax * config.num_topk * 4].view(np.float32).fill(1 / config.num_topk)
        l1w = _aligned_zeros(e * inter * 2 * h // 2, np.uint8)
        l2w = _aligned_zeros(e * h * inter // 2, np.uint8)
        l1sf = _aligned_zeros(e * inter * 2 * (h // 128), np.uint32)
        l2sf = _aligned_zeros(e * h * (inter // 128), np.uint32)
        # Tokens route to experts 0..topk-1 only; the other experts' weights stay unread zero pages.
        routed = min(config.num_topk, e)
        l1w[: routed * inter * 2 * h // 2].fill(0x11)
        l2w[: routed * h * inter // 2].fill(0x11)
        l1sf[: routed * inter * 2 * (h // 128)].fill(0x7F7F7F7F)
        l2sf[: routed * h * (inter // 128)].fill(0x7F7F7F7F)

        def activation(offset, inner, outer, box_inner, box_outer, swizzle="128B"):
            data = symm[offset : offset + inner * outer].view(np.uint8)
            return _descriptor(data, (inner, outer), inner, (box_inner, box_outer), "float8_e4m3fn", swizzle)

        def scales(offset, rows, cols, box_rows):
            data = symm[offset : offset + rows * cols * 4].view(np.uint32)
            return _descriptor(data, (rows, cols), rows * 4, (box_rows, launch.block_k // 128), "uint32")

        nr, nsf = workspace.num_ring_tokens, workspace.num_sf_ring_tokens
        maps = dict(
            l1_acts=activation(layout.l1_token_offset, h, nr, 128, launch.load_block_m),
            l1_acts_sf=scales(layout.l1_sf_offset, nsf, h // 128, launch.sf_block_m),
            l1_weights=_descriptor(l1w, (h, e * inter * 2), h // 2, (128, launch.load_block_n), "float4_e2m1fn", "128B"),
            l1_weights_sf=_descriptor(l1sf, (inter * 2, e * h // 128), inter * 2 * 4, (128, launch.block_k // 128), "uint32"),
            l1_output=activation(layout.l2_token_offset, inter, nr, 64, launch.store_block_m, "64B"),
            l2_acts=activation(layout.l2_token_offset, inter, nr, 128, launch.load_block_m),
            l2_acts_sf=scales(layout.l2_sf_offset, nsf, inter // 128, launch.sf_block_m),
            l2_weights=_descriptor(l2w, (inter, e * h), inter // 2, (128, launch.load_block_n), "float4_e2m1fn", "128B"),
            l2_weights_sf=_descriptor(l2sf, (h, e * inter // 128), h * 4, (128, launch.block_k // 128), "uint32"),
        )
        shared_maps = maps
        if config.has_shared_experts:
            si, ns = config.shared_intermediate_hidden, layout.num_max_shared_sf_tokens
            symm[layout.shared_l1_sf_offset : layout.shared_l1_sf_offset + ns * (h // 32)].view(np.uint8).fill(127)
            shared_w1 = _aligned_zeros(si * 2 * h, np.uint8)
            shared_w2 = _aligned_zeros(h * si, np.uint8)
            shared_sf1 = _aligned_zeros(si * 2 * (h // 128), np.uint32)
            shared_sf2 = _aligned_zeros(h * (si // 128), np.uint32)
            shared_w1.fill(0x20)
            shared_w2.fill(0x20)
            shared_sf1.fill(0x7F7F7F7F)
            shared_sf2.fill(0x7F7F7F7F)
            shared_maps = dict(
                l1_acts=activation(layout.shared_l1_token_offset, h, nmax, 128, launch.load_block_m),
                l1_acts_sf=scales(layout.shared_l1_sf_offset, ns, h // 128, launch.sf_block_m),
                l1_weights=_descriptor(shared_w1, (h, si * 2), h, (128, launch.load_block_n), "float8_e4m3fn", "128B"),
                l1_weights_sf=_descriptor(shared_sf1, (si * 2, h // 128), si * 2 * 4, (128, launch.block_k // 128), "uint32"),
                l1_output=activation(layout.shared_l2_token_offset, si, nmax, 64, launch.store_block_m, "64B"),
                l2_acts=activation(layout.shared_l2_token_offset, si, nmax, 128, launch.load_block_m),
                l2_acts_sf=scales(layout.shared_l2_sf_offset, ns, si // 128, launch.sf_block_m),
                l2_weights=_descriptor(shared_w2, (si, h), si, (128, launch.load_block_n), "float8_e4m3fn", "128B"),
                l2_weights_sf=_descriptor(shared_sf2, (h, si // 128), h * 4, (128, launch.block_k // 128), "uint32"),
            )

        # NumSim descriptor arrays keep their base arrays and register the backing allocations,
        # including the views into the symmetric workspace.
        result = dict(y=_aligned_zeros(config.num_tokens * h, np.uint16),
                      cumulative_local_expert_recv_stats=_aligned_zeros(e, np.int32),
                      symm_buffer=symm, num_tokens=np.int32(config.num_tokens), rank_idx=np.int32(0))
        result.update({f"symm_rank_offset_{rank}": np.int64(0) for rank in range(72)})
        for name, value in maps.items():
            result["tensor_map_" + name] = value
            result["tensor_map_shared_" + name] = shared_maps[name]
        return result

    def checker_options(self, c):
        # The scheduler and dispatch spin on grid-wide counts; at 148 SMs under the checker a spin can exceed NumSim's
        # default 1M iterations. Upstream's own maximum mega_moe NumSim test uses 10M.
        options = {"native_loop_iteration_budget": 10_000_000}
        if c["sms"] < 148:
            options["num_sm"] = c["sms"]
        return options

    def fault_kernel(self, fault, c):
        """A transient source mutant of the program's kernel (the edits of ``_FAULT_EDITS``); the accepted program
        stays unchanged."""
        from tirx_harness import megaverify as mk
        import tirx_kernels.tirx_lite as txl

        source = Path(program_kernel.__file__).read_text()
        label = fault["label"]
        for start, end, old, new, expected in _FAULT_EDITS[label][1]:
            begin = 0 if start is None else source.index(start)
            finish = len(source) if end is None else source.index(end, begin)
            section = source[begin:finish]
            if section.count(old) != expected:
                raise RuntimeError(f"{label}: expected {expected} matches, found {section.count(old)}: {old!r}")
            source = source[:begin] + section.replace(old, new) + source[finish:]

        name = f"examples.mega_moe.program_impl.kernel_{label}"
        mutant = types.ModuleType(name)
        mutant.__file__ = program_kernel.__file__
        mutant.__package__ = "examples.mega_moe.program_impl"
        sys.modules[name] = mutant
        exec(compile(source, program_kernel.__file__, "exec", dont_inherit=True), mutant.__dict__)
        config = _config(c)
        give = mk.contracts.Counter._give

        def relaxed_give(counter, id, *, at=None, completion, **kwargs):
            """The source's ring-empty increment: a relaxed ``red.gpu.add`` (marked by the edit), no release."""
            if not getattr(counter, "relaxed_fault", False) or completion != "thread":
                return give(counter, id, at=at, completion=completion, **kwargs)
            ptr, _ = counter._position(at)
            txl.ptx.red.gpu.global_.add.u32(ptr, txl.uint32(1))
            return None

        mk.contracts.Counter._give = relaxed_give
        try:
            with _sms(c["sms"]):
                return mutant.get_kernel(**asdict(config), collect_stats=c["stats"],
                                         emit_nvl_barrier_timeout_printf=False)
        finally:
            mk.contracts.Counter._give = give

    def fault_witness(self, fault, c, baseline, mutated):
        """The mutant differs from the program (link numbering canonical)."""
        import tvm_ffi
        from tirx_harness.megaverify._marker import canonical_markers

        a, b = canonical_markers([baseline])[0], canonical_markers([mutated])[0]
        changed = not tvm_ffi.structural_equal(a, b, map_free_vars=True)
        return {"kind": "source_patch_and_structural_change", "structural_changed": changed, "passed": changed}

    @property
    def GPU_CASES(self):
        return tuple(_as_gpu(c) for c in super().GPU_CASES)


EXAMPLE = MegaMoe()
