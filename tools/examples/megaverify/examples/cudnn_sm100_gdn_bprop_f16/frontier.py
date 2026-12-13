# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN backward frontiers: the original's correctness configurations (its synchronization parameters),
persistent and dynamic schedules on one CTA, split rows, the prologue's paths, and its benchmark shapes. Every case
is the ordered launch sequence (prologue, main)."""

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.linear_attention import gdn_bprop_f16 as original

_BACKEND = {"cuda": {"arch": "sm_100a"}}
_ARRAYS = ("q", "k", "v", "do", "checkpoint", "dq", "dk", "dv")


def _config(case):
    return original._normalized_config({k: v for k, v in case.items()
                                        if k not in ("label", "expected_verdicts", "series", "size",
                                                     "upstream_not_run")})


# An explicit grid for the original's CONFIGS (the original launches ``num_sms`` CTAs, 152 by default, most of them
# without rows at these sizes); `beta_sigmoid` keeps one CTA without rows.
_GRIDS = {"basic_bf16_full": 1, "basic_fp16_full": 1, "tail_zero": 2, "gqa": 8, "gva": 8, "safe_gate": 1,
          "beta_sigmoid": 3, "state_io": 2, "initial_state_only": 2, "final_state_only": 1, "raw_gate": 2,
          "dynamic_scheduler": 2, "order_scratch": 2, "order_generate": 2, "split_scratch": 2,
          "nondefault_scale": 1, "multi_tile": 64, "strong_decay_ragged": 3, "int64_cu": 2}

_CUSTOM = (
    # one CTA, rows of 6 and 2 chunks (1-token tails): the K, gate and beta rings wrap and every one-stage buffer
    # and TMEM handoff is reused across chunks and rows
    dict(label="ring_wrap_one_cta", seq_lens=(321, 65), heads=1, num_sms=1),
    # the dynamic ticket on one CTA with an initial state, dstate in and out: all 6 rows (2 of no chunks: the
    # d_initial_state copy) and 8 chunks on it, the two-slot ticket ring reused; the seed at every row
    dict(label="dynamic_state_one_cta", seq_lens=(193, 0, 65, 1, 0, 17), heads=1, num_sms=1, dynamic_scheduler=True,
         use_initial_state=True, use_dstate_in=True, use_dstate0=True),
    # split rows that really split (7 chunks: halves 0-3 and 3-7), dstate in, the dynamic ticket on two CTAs
    dict(label="split_dstate_dynamic", seq_lens=(385, 1), heads=2, num_sms=2, run_order=True, split=True,
         dynamic_scheduler=True,
         use_initial_state=True, use_dstate_in=True, use_dstate0=True, cu_dtype="int64"),
    # 64 rows of 0-2 chunks, the longest last: the prologue's sorting network moves rows across its two warps
    dict(label="sort_64_rows", seq_lens=(0, 0, 65, 1), heads=16, num_sms=16, run_order=True,
         order_generate=True),
    # more than 4096 rows: the prologue writes them in order without the sorting network; 64 rows of one chunk
    dict(label="over_capacity_direct", seq_lens=(1,) + (0,) * 64, heads=64, num_sms=16, run_order=True,
         order_generate=True),
)
# The parameters that change the synchronization (the others change values: dtypes, cu_seqlens width, gate modes,
# strong decay, scale, GQA and GVA ratios); a CTA count of one or more.
_SYNC_PARAMS = ("use_initial_state", "use_dstate_in", "use_dstate0", "beta_sigmoid", "dynamic_scheduler",
                "run_order", "order_generate", "split", "multi_cta")


def _sized(case):
    return {**case, "num_sms": _GRIDS[case["label"]]}


def _params(case):
    c = _config(case)
    rows = original._work_rows(c["seq_lens"], c["heads"], split=c["split"])
    return {**c, "multi_cta": min(int(c["num_sms"]), max(len(rows), 1)) > 1}


# The original's CONFIGS (with their grids) that, with the cases above, take every value and every pair of values of
# the synchronization parameters (example.covering): 6 of the 19.
_SMALL = covering(tuple(_sized(c) for c in original.CONFIGS), pairs=_SYNC_PARAMS, covered=_CUSTOM,
                  view=lambda c: {k: _params(c)[k] for k in _SYNC_PARAMS}) + _CUSTOM + (
    # dynamic_state_one_cta without trailing empty rows: CG1's last TMEM tile is the terminal ticket's, so nothing
    # after it orders CG1's last loads before the MMA warp's dealloc but TMEM_DONE (S3).
    dict(label="dynamic_state_tail_one_cta", seq_lens=(193, 65, 1, 17), heads=1, num_sms=1, dynamic_scheduler=True,
         use_initial_state=True, use_dstate_in=True, use_dstate0=True),
)


# Upstream verdicts (each launch alone): the prologue is clean on both; on the
# original's main kernel Racecheck stops at the Q-stage proxy race (change 4) and Synccheck at the STATE_DOT_DONE
# generation (change 13); on the erased program Racecheck asks for review of TMEM reuse after tcgen05.ld and
# Synccheck is clean.
_UPSTREAM_RUN = {"state_io", "ring_wrap_one_cta", "split_dstate_dynamic"}


def _upstream(case):
    if case["label"] not in _UPSTREAM_RUN:
        return {**case, "upstream_not_run": "each upstream checker takes tens of minutes per launch here; run on the "
                                            "frontiers in _UPSTREAM_RUN"}
    return {**case, "expected_verdicts": {"racecheck": "error", "synccheck": "error",
                                          "racecheck-port": "review", "synccheck-port": "clean"}}


_SMALL = tuple(_upstream(c) for c in _SMALL)

_F1 = "ring_wrap_one_cta"            # no state: a row's first chunk without dstate, chunk 0 without a checkpoint; rings wrap
_F2 = "dynamic_state_one_cta"        # initial state, dstate in (the seed) and out, empty rows, the ticket on one CTA
_F3 = "split_dstate_dynamic"         # the dynamic ticket on two CTAs
_F5 = "sort_64_rows"                 # the sorting network across warps
_I = "                    "         # a chunk body's indentation
_S = "                        "     # the seed's and the restage's indentation


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


def _no_take(link, frontiers):
    """Every take of ``link`` removed: its wait (and its permission) gone."""
    return _without(f'mk.take(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_give(link, frontiers):
    """Every give of ``link`` removed: its arrive or commit gone."""
    return _without(f'mk.give(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_fence_before(link, frontiers, count=1, indent=_I):
    """The tcgen05.fence::before_thread_sync right before a give of ``link`` removed."""
    return _without(f"{indent}txl.ptx.tcgen05.fence__before_thread_sync()\n{indent}mk.give(links[\"{link}\"]",
                    frontiers, new=f"{indent}mk.give(links[\"{link}\"]", count=count)


_SEED_INP = _S + 'mk.give(links["dstate_inp_ready"], inp_stage, at=(inp_stage,), owns=tq(DSI))\n' + _S + "stage_dstate_smem()\n"
_RESTAGE_INP = _S + 'mk.give(links["dstate_inp_ready"], inp_stage, at=(inp_stage,), owns=tq(DSI))\n\n'
_FAULTS = {
    # ---- the repairs and port differences undone (records/cudnn_sm100_gdn_bprop_f16/plan.md; one per situation and mechanism of each change) ----
    # Change 1: a thread's take of TMEM a commit filled; the MMA warp's take of TMEM threads released.
    "kk_ready_take_no_fence": without_after_fence(_PROGRAM, 'owns=tq(ACC0) + sm(*k_s(k_cursor.stage), R))', {f: "warning" for f in (_F1,)}),
    "dstate_scale_take_no_fence": without_after_fence(_PROGRAM, 'at=(dstate_stage, dstate_acc.phase), owns=tm(DST))', {f: "warning" for f in (_F1,)}),
    # Change 2: CG0's release after its loads (wait::ld and fence), and a fence-only release.
    "kk_release": _without(_I + "# The KK loads complete and fenced before the accumulator is released (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 2).\n"
                           + _I + "txl.ptx.tcgen05.wait__ld.sync.aligned()\n" + _I + "txl.ptx.tcgen05.fence__before_thread_sync()\n",
                           (_F1,)),
    "dq_scale_done_fence": warned(_no_fence_before("dq_scale_done", (_F1,), indent=_I + "    "), 'W-tcgen'),
    # Change 3: CG1's per-chunk release after its loads (wait::ld), a fence-only release, the seed's release of
    # DSTATE_INP (use_dstate_in), the d_initial_state loads at a row's end (use_dstate0).
    "du_inp_load_wait": _without(_I + "txl.ptx.tcgen05.wait__ld.sync.aligned()\n" + _I + "txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                 + _I + 'mk.give(links["du_inp_ready"]', (_F1,),
                                 new=_I + "txl.ptx.tcgen05.fence__before_thread_sync()\n" + _I + 'mk.give(links["du_inp_ready"]'),
    "y_ready_fence": warned(_no_fence_before("y_ready", (_F1,)), 'W-tcgen'),
    "seed_dstate_inp_fence": warned(_without(_S + "txl.ptx.tcgen05.fence__before_thread_sync()\n" + _SEED_INP, (_F2,),
                                      new=_SEED_INP), 'W-tcgen'),
    "dstate0_load_wait": _without("                            # The next row's GEMM 7 or seed rewrites DSTATE (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 3).\n"
                                  "                            txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                  "                            txl.ptx.tcgen05.fence__before_thread_sync()\n", (_F2,)),
    # Change 4: a TMA rewrite after CG1's generic read.
    "q_cg1_proxy_fence": _without(_I + "# The Q stage's ldmatrix reads before the next TMA load rewrites it (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 4).\n"
                                  + _I + "txl.ptx.fence.proxy.async_.shared__cta()\n", (_F1,)),
    # Change 7 (the ticket across CTAs and on one CTA), 11, 12, 13.
    "sched_warp_sync": _without("                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn_bprop_f16/plan.md).\n"
                                "                txl.cuda.warp_sync()\n", (_F3, _F2)),
    "dot_unguarded": _without("                    with txl.if_(dot_used), txl.then_():\n", (_F1,),
                              new="                    with txl.if_(txl.bool(True)), txl.then_():\n"),
    "dstate_partials_join": _without(_I + "txl.ptx.bar.sync(txl.uint32(5), txl.uint32(128))\n"
                                     + _I + "with txl.if_(chunk >= wstart + 1), txl.then_():\n"
                                     + _I + '    mk.take(links["state_dot_done"]', (_F1, _F2),
                                     new=_I + "with txl.if_(chunk >= wstart + 1), txl.then_():\n"
                                         + _I + '    mk.take(links["state_dot_done"]'),
    "state_dot_done_every_chunk": _without(_I + "# Only where CG1 waits it (records/cudnn_sm100_gdn_bprop_f16/plan.md, change 13).\n"
                                           + _I + "with txl.if_(chunk >= wstart + 1), txl.then_():\n"
                                           + _I + '    mk.give(links["state_dot_done"]', (_F1,),
                                           new=_I + "with txl.if_(txl.bool(True)), txl.then_():\n"
                                               + _I + '    mk.give(links["state_dot_done"]'),
    # ---- the original's own synchronization removed (one per mechanism and situation) ----
    # Named barriers: inside a chunk task (CG0's inverse), and the rendezvous that hands KK to the next chunk.
    "no_inverse_first_barrier": _without(_I + "txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n"
                                         + _I + "with txl.if_(warp_in_group < 2), txl.then_():\n"
                                         + _I + "    _invert_diagonal_8x8(", (_F1,),
                                         new=_I + "with txl.if_(warp_in_group < 2), txl.then_():\n"
                                             + _I + "    _invert_diagonal_8x8("),
    "no_dgate_scratch_barrier": _without(_I + "txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n" + _I + "token0 = ",
                                         (_F1,), new=_I + "token0 = "),
    # Proxy fences: a generic write the MMA warp reads; a generic read before the TMA rewrite.
    "no_a_tile_fence": _without(_I + "txl.ptx.fence.proxy.async_.shared__cta()\n" + _I + "# The A loads complete",
                                (_F1,), new=_I + "# The A loads complete"),
    "no_k_read_fence": _without(_I + "txl.ptx.fence.proxy.async_.shared__cta()\n" + _I + 'mk.give(links["k_cg0_done"]',
                                (_F1,), new=_I + 'mk.give(links["k_cg0_done"]'),
    # wait::ld, wait::st, bulk wait_group.read, the tensormap acquire (the prologue's descriptors, S4).
    "no_dk_attn_load_wait": _without(_I + "_tcgen_wait_load()\n" + _I + "# Also the dM loads", (_F1,),
                                     new=_I + "# Also the dM loads"),
    "no_restage_store_wait": _without(_S + "_tcgen_wait_store()\n" + _S + "txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                      + _RESTAGE_INP, (_F1,),
                                      new=_S + "txl.ptx.tcgen05.fence__before_thread_sync()\n" + _RESTAGE_INP),
    "no_dv_read_wait": _without(_I + "txl.ptx.cp.async_.bulk.wait_group.read(2)\n", (_F1,)),
    "no_load_tensormap_acquire": _without("                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(descriptor)\n",
                                          (_F1,), new="                        pass\n", count=2),
    # The prologue's CTA barriers (S5).
    "no_sort_barrier": _without("                            txl.cuda.cta_sync()\n                            txl.assign(distance, distance // 2)\n",
                                (_F5,), new="                            txl.assign(distance, distance // 2)\n"),
    # S6: the TMA warp writes the next ticket into a slot whose readers have not released it (the two-slot ring).
    "sched_no_done_wait": _without("                _wait_barrier(arena, _BAR_SCHED_DONE, state.stage, state.phase)\n",
                                   (_F2,), new="                pass\n"),
    # S3: the MMA warp deallocates TMEM before CG1's last row-end loads (d_initial_state) are complete.
    "no_tmem_done_wait": _without("            _wait_barrier(arena, _BAR_TMEM_DONE, 0, 0)\n", ("dynamic_state_tail_one_cta",)),
    # ---- the declared memory ----
    # A row of no chunks (S2): CG1's copy of d_initial_state declares one element short.
    "empty_row_dstate0_short": _without("owns=(W(dstate0[state_base : state_base + _DV * _DK]),) + (", (_F2,),
                                        new="owns=(W(dstate0[state_base : state_base + _DV * _DK - 1]),) + ("),
}
# The links: one take and one give per (situation, mechanism) (records/cudnn_sm100_gdn_bprop_f16/plan.md, Frontiers). Takes: a TMA-filled stage
# (`k_ready`, the two-stage ring), a stage a commit frees (`k_mma_done`) or threads free (`k_cg0_done`), a stage
# threads fill (`gate_ready`), TMEM a commit fills (`kk_ready`) or threads hand back (`du_inp_ready`). Gives: the TMA
# arming (`k_ready`), thread arrivals (`k_cg0_done`), a commit (`kk_ready`), the cp.async arrive (`beta_ready`).
for _link in ("k_ready", "k_mma_done", "k_cg0_done", "gate_ready", "kk_ready", "du_inp_ready"):
    _FAULTS["no_take_" + _link] = _no_take(_link, (_F1,))
for _link in ("k_ready", "k_cg0_done", "kk_ready", "beta_ready"):
    _FAULTS["no_give_" + _link] = _no_give(_link, (_F1,))


_GPU_PAIRS = ("io_dtype", "cu_dtype", "use_initial_state", "use_dstate_in", "use_dstate0", "log_gate", "safe_gate",
              "beta_sigmoid", "strong_decay", "dynamic_scheduler", "run_order", "order_generate", "split")


class CudnnSm100GdnBpropF16(Example):
    original, program = original, program
    backend = _BACKEND
    small = _SMALL
    # The benchmark rows' per-CTA work on fewer CTAs: perf_b4_s2048_h64 (256 rows on 152 CTAs: up to two rows of 32
    # chunks per CTA) as 32 rows on 16 CTAs, static and with the dynamic ticket (243-255 s recorded).
    large = (
        dict(label="large_b4_s2048_h8_16cta", seq_lens=(2048,) * 4, heads=8, num_sms=16),
        dict(label="large_dynamic_b4_s2048_h8_16cta", seq_lens=(2048,) * 4, heads=8, num_sms=16,
             dynamic_scheduler=True),
    )
    large = tuple(_upstream(c) for c in large)
    # perf_b1_s8192_h64 and perf_state_b1_s8192_h16 at 4 of their heads (one row of 128 chunks per CTA, the longest
    # item; 627-634 s recorded: a CTA's benchmark work is over 300 s), and perf_basic_b1_s2048_h16 at its real shape
    # (152 CTAs, 16 rows of 32 chunks; est. 120 s).
    pressure = tuple(_upstream(c) for c in (
        dict(label="pressure_b1_s8192_h4_4cta", seq_lens=(8192,), heads=4, num_sms=4),
        dict(label="pressure_state_b1_s8192_h4_4cta", seq_lens=(8192,), heads=4, num_sms=4, use_initial_state=True,
             use_dstate_in=True, use_dstate0=True),
        {**next(c for c in original.BENCH_CONFIGS if c["label"] == "perf_basic_b1_s2048_h16"),
         "label": "pressure_perf_basic_b1_s2048_h16"},
    ))
    # The benchmark rows along the sequence length (perf_b4_s{2048,4096,8192}_h64), each CTA's work on 16 CTAs.
    cost = tuple(dict(label=f"cost_b4_s{length}_h8_16cta", seq_lens=(length,) * 4, heads=8, num_sms=16,
                      series="seqlen", size=length)
                 for length in (2048, 4096, 8192))
    bench = tuple(original.BENCH_CONFIGS)
    # The original's CONFIGS (at their own 152 CTAs) that, with the frontiers, pressure and benchmark rows, take every
    # value of every parameter and every pair of values of the interacting ones (example.covering).
    gpu_only = covering(original.CONFIGS, pairs=_GPU_PAIRS, covered=small + large + pressure + bench, view=_params)
    faults = _FAULTS
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st",
               kind="tcgen05", ptx="9.7.18.6.4.2", control="kk_ready_take_no_fence"),
        Defect("CG0 releases ACC0, ACC1, DSTATE_INP and DVDK without tcgen05.wait::ld and "
               "tcgen05.fence::before_thread_sync", kind="async", ptx="9.7.18.6.4.4", control="kk_release"),
        Defect("CG1 releases ACC0, ACC1, DVDK, DSTATE, DSTATE_INP, INP0, INP1 and Y without tcgen05.wait::ld and "
               "tcgen05.fence::before_thread_sync", kind="async", ptx="9.7.18.6.4.4", control="du_inp_load_wait"),
        Defect("Q stage rewritten by TMA after ldmatrix reads, without fence.proxy.async", kind="proxy",
               ptx="9.7.9.26.2", control="q_cg1_proxy_fence"),
        Defect("scheduler slot released by the elected lane before the warp's other lanes' reads are ordered",
               kind="sync", ptx="9.7.14.15 / 9.7.14.2", control="sched_warp_sync"),
        Defect("CG1's dQ*Q partials in DSTATE smem read by threads 0-63 and overwritten by the packed dstate of "
               "threads 0-7 with no CG1 join between", kind="sync", ptx="8.7.1", control="dstate_partials_join"),
    )

    def get_kernel(self, module, case):
        return tuple(module.get_kernel(**self.arguments(case), backend_config=self.backend))

    def launch_inputs(self, case):
        """The two launches' inputs over one memory: the prologue's base TensorMap images name the same Q, K, V, dO,
        checkpoint, dQ, dK and dV allocations the main kernel reads and writes through the descriptors; the main kernel
        reads the descriptors, work rows, count and ticket the prologue writes."""
        c = _config(case)
        rng = np.random.default_rng(20260831)
        lens = c["seq_lens"]
        total, heads, batch = sum(lens), c["heads"], len(lens)
        io = np.float16 if c["io_dtype"] == "float16" else ml_dtypes.bfloat16
        tensors = {name: aligned_copy((rng.normal(size=(total, c[name + "_heads"], 128)) * 0.2).astype(io))
                   for name in ("q", "k", "v")}
        tensors["do"] = aligned_copy((rng.normal(size=(total, heads, 128)) * 0.2).astype(io))
        for name in ("dq", "dk", "dv"):
            tensors[name] = aligned_copy(np.full((total, heads, 128), np.nan, io))
        ckpts = max(original._checkpoint_count(lens), 1)
        tensors["checkpoint"] = aligned_copy((rng.normal(size=(ckpts, heads, 128, 128)) * 0.02).astype(io))
        from tirx_harness.numsim.cases import TensorMap

        maps = []
        for name in _ARRAYS:
            data = tensors[name]
            if name == "checkpoint":
                image = TensorMap(data, (128, 128, ckpts, heads), (data.strides[2], data.strides[0], data.strides[1]),
                                  (64, 128, 1, 1), (1, 1, 1, 1), dtype=c["io_dtype"], swizzle="128B")
            else:
                image = TensorMap(data, (128, data.shape[1], total), (data.strides[1], data.strides[0]),
                                  (64, 1, 64), (1, 1, 1), dtype=c["io_dtype"], swizzle="128B")
            maps.append(image.numpy().view(np.int64))
        cu = aligned_copy(np.array([0, *np.cumsum(lens)], np.int32 if c["cu_dtype"] == "int32" else np.int64))
        rows = np.array(original._work_rows(lens, heads, split=c["split"]), np.int32).reshape(-1, 8)
        workspace = aligned_copy(np.zeros(16 * (8 * batch + 1), np.int64))
        count = np.array([len(rows)], np.int32)
        # Without the order pass the host passes ordered rows; with it the prologue writes them (and resets the four
        # scheduler cells, the main kernel's ticket among them).
        work = np.full(rows.size, -999, np.int32) if c["run_order"] else rows.reshape(-1).copy()
        scheduler = np.array([11, 12, 13, 14] if c["run_order"] else [0, 0, 0, 0], np.int32)
        prologue = {f"base_{name}": image for name, image in zip(_ARRAYS, maps)}
        prologue.update(
            descriptor_workspace=workspace, cu_seqlens=cu,
            **{name: tensors[name].view(np.uint8).reshape(-1) for name in _ARRAYS},
            work_item_staging=(rows.reshape(-1).copy() if c["run_order"] and not c["order_generate"]
                               else np.zeros(8, np.int32)),
            work_count=count, work_items=work, scheduler_all=scheduler, n_batch=batch,
            **{f"{name}_row_stride_bytes": tensors[name].strides[0] for name in _ARRAYS},
            checkpoint_every_n=64)
        gate = (rng.normal(0, 0.2, (total, heads)) if c["safe_gate"]
                else rng.uniform(-5.0, -1.5, (total, heads)) if c["strong_decay"] and c["log_gate"]
                else rng.uniform(-0.9, -0.01, (total, heads)) if c["log_gate"]
                else rng.uniform(0.01, 0.25, (total, heads)) if c["strong_decay"]
                else rng.uniform(0.4, 0.99, (total, heads)))
        beta = rng.normal(0, 0.3, (total, heads))
        beta = beta.astype(io) if c["beta_sigmoid"] else (1 / (1 + np.exp(-beta))).astype(np.float32)
        state = batch * heads * 128 * 128
        main = dict(
            descriptor_workspace=workspace, n_desc=batch,
            gate=aligned_copy(gate.astype(np.float32).reshape(-1)),
            a_log=aligned_copy(rng.normal(0, 0.1, heads).astype(np.float32)),
            dt_bias=aligned_copy(rng.normal(-4, 0.1, heads).astype(np.float32)),
            beta=aligned_copy(beta.reshape(-1)),
            dgate=aligned_copy(np.full(total * heads, np.nan, np.float32)),
            dbeta=aligned_copy(np.full(total * heads, np.nan, beta.dtype)),
            cu_seqlens=cu,
            dstate0=(aligned_copy(np.full(state, np.nan, np.float32)) if c["use_dstate0"]
                     else np.zeros(heads, np.float32)),
            dstate_in=(aligned_copy(rng.normal(0, 0.02, state).astype(np.float32)) if c["use_dstate_in"]
                       else np.zeros(heads, np.float32)),
            work_items=work, work_count=count, scheduler=scheduler, scale=np.float32(c["scale"]))
        return prologue, main, tensors


    def checker_inputs(self, case):
        return list(self.launch_inputs(case)[:2])

    def checker_options(self, case):
        return {}


EXAMPLE = CudnnSm100GdnBpropF16()
