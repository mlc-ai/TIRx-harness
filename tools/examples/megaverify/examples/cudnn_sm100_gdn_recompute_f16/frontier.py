# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN state-recompute frontiers: the original's pairwise correctness matrix (its synchronization
parameters), split, persistent and dynamic schedules, the prologue's direct path, and its benchmark shapes. Every
case is the ordered launch sequence (prologue, main)."""

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.linear_attention import gdn_recompute_f16 as original

_BACKEND = {"cuda": {"arch": "sm_100a"}}
_DATA_KEYS = ("k", "v", "checkpoint")


def _config(case):
    return original._normalized_config({k: v for k, v in case.items()
                                        if k not in ("label", "expected_verdicts", "series", "size",
                                                     "upstream_not_run")}, backend_config=_BACKEND)


_CUSTOM = (
    # split rows that really split (5 chunks: 0-2 and 2-5, the second recomputing 0-1), with 128-token checkpoints,
    # an initial state and the dynamic ticket, both halves of a head on one CTA among others
    dict(label="split_ckpt128_dynamic", seq_lens=(257, 1), heads=2, split=True, order_generate=False,
         checkpoint_every_n_tokens=128, dynamic_scheduler=True, use_initial_state=True, num_sms=2),
    # the same without an initial state and with 64-token checkpoints, the static schedule on one CTA: the second
    # half of a split row (no checkpoint 0) and the zero checkpoint of a first half
    dict(label="split_ckpt64_static", seq_lens=(257, 130), heads=1, split=True, order_generate=False,
         checkpoint_every_n_tokens=64, num_sms=1),
    # one CTA, several rows of 6 chunks without checkpoints: every ring wraps, the 4-stage K ring and the CG0
    # accumulators repeat
    dict(label="ring_wrap_one_cta", seq_lens=(321, 65), heads=2, num_sms=1, checkpoint_every_n_tokens=0,
         store_final_state=True),
    # the dynamic ticket on one CTA with an initial state, checkpoints and the final state: all 8 rows (2 of no
    # chunks) and 18 chunks on it, the two-slot ticket ring and every chunk ring wrap; the MMA warp's empty
    # STATE_ACC_READY commit at each row
    dict(label="dynamic_init_one_cta", seq_lens=(321, 0, 65, 1), heads=2, num_sms=1, dynamic_scheduler=True,
         use_initial_state=True, store_final_state=True),
    # 64 rows of 1-4 chunks: the prologue's sorting network spans two warps
    dict(label="sort_64_rows", seq_lens=(65, 1, 200, 130), heads=16),
    # more than 4096 rows: the prologue writes them in order without the sorting network; 64 rows of one chunk
    dict(label="over_capacity_direct", seq_lens=(1,) + (0,) * 64, heads=64),
)
# The parameters that change the synchronization (the others change values: dtypes, cu_seqlens width, gate modes,
# GQA ratios); a CTA count of one or more.
_SYNC_PARAMS = ("use_initial_state", "store_final_state", "checkpoint_every_n_tokens", "beta_sigmoid",
                "dynamic_scheduler", "order_generate", "run_order", "split", "multi_cta")


def _params(case):
    c = _config(case)
    rows = original._work_rows(c["seq_lens"], c["heads"], split=c["split"])
    return {**{k: v for k, v in c.items() if k != "scale"},
            "multi_cta": min(int(c["num_sms"]), max(len(rows), 1)) > 1}


# The original's pairwise CONFIGS that, with the cases above, take every value and every pair of values of the
# synchronization parameters (example.covering).
_SMALL = covering(original.CONFIGS, pairs=_SYNC_PARAMS, covered=_CUSTOM,
                  view=lambda c: {k: _params(c)[k] for k in _SYNC_PARAMS}) + _CUSTOM


_F1 = "ring_wrap_one_cta"            # no initial state, no checkpoints, cp.async beta, static, sorted rows, 4-stage K ring
_F2 = "dynamic_init_one_cta"         # initial state, dynamic ticket on one CTA: seeds, the empty commit, empty rows
_F3 = "pairwise_00"                  # initial state, 64-token checkpoints, dynamic ticket on two CTAs, split rows
_F4 = "split_ckpt64_static"          # checkpoints without an initial state: the zero checkpoint
_F5 = "sort_64_rows"                 # the sorting network across warps


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


def _no_take(link, frontiers):
    """Every take of ``link`` removed: its wait (and its permission) gone."""
    return _without(f'mk.take(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_give(link, frontiers):
    """Every give of ``link`` removed: its arrive or commit gone."""
    return _without(f'mk.give(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


_FAULTS = {
    # ---- the repairs and port differences undone (records/cudnn_sm100_gdn_recompute_f16/plan.md) ----
    "kk_no_release_fence": warned(_without("                        # The loads completed; fenced before the release (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 2).\n"
                                    "                        txl.ptx.tcgen05.fence__before_thread_sync()\n", (_F1,)), 'W-tcgen'),
    "v_no_proxy_fence": _without("                        txl.ptx.fence.proxy.async_.shared__cta()\n"
                                 "                        txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                 '                        mk.give(links["y_inp_ready"]', (_F1,),
                                 new="                        txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                     '                        mk.give(links["y_inp_ready"]'),
    "y_inp_no_load_wait": _without("                        txl.ptx.tcgen05.wait__st.sync.aligned()\n"
                                   "                        txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                   "                        # The V stage", (_F1,),
                                   new="                        txl.ptx.tcgen05.wait__st.sync.aligned()\n"
                                       "                        # The V stage"),
    "y_inp_no_fence": warned(_without("                        txl.ptx.tcgen05.fence__before_thread_sync()\n"
                               '                        mk.give(links["y_inp_ready"]', (_F1,),
                               new='                        mk.give(links["y_inp_ready"]'), 'W-tcgen'),
    "final_state_no_load_wait": _without("                            txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                         "                            txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                         "                    mk.give(links[\"state_scale_done\"], 0, at=(0,), owns=())", (_F1,),
                                         new="                    mk.give(links[\"state_scale_done\"], 0, at=(0,), owns=())"),
    "tmem_done_no_fence": warned(_without("            txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                   "            _arrive_barrier(arena, _BAR_TMEM_DONE, 0)", (_F4,),
                                   new="            _arrive_barrier(arena, _BAR_TMEM_DONE, 0)"), 'W-tcgen'),
    "zero_ckpt_no_warp_sync": _without("                                txl.ptx.fence.proxy.async_.shared__cta()\n"
                                       "                                # Every lane wrote the tile: joined before the elected lane releases it (records/cudnn_sm100_gdn_recompute_f16/plan.md,\n"
                                       "                                # change 9).\n"
                                       "                                txl.cuda.warp_sync()\n", (_F4,),
                                       new="                                txl.ptx.fence.proxy.async_.shared__cta()\n"),
    "ckpt_no_warp_sync": _without("                                    txl.ptx.fence.proxy.async_.shared__cta()\n"
                                  "                                    txl.cuda.warp_sync()\n", (_F3, _F4),
                                  new="                                    txl.ptx.fence.proxy.async_.shared__cta()\n"),
    "sched_no_warp_sync": _without("                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 7).\n"
                                   "                txl.cuda.warp_sync()\n", (_F3, _F2)),
    "empty_commit_no_wait": _without("                            with txl.if_(scale_generations > 0), txl.then_():\n"
                                     "                                mk.take(links[\"state_scale_done\"], 0, at=(0, (scale_generations - 1) & 1), owns=())\n"
                                     "                            mk.give(", (_F2, _F3), new="                            mk.give("),
    "scale_no_generation_wait": _without("                mk.take(links[\"state_scale_done\"], 0, at=(0, state_ps.phase), owns=())",
                                         (_F1, _F2), new="                pass"),
    "u_acc_take_no_fence": without_after_fence(_PROGRAM, 'owns=tq(*CG1, R) + tq(*Y))', {f: "warning" for f in (_F1,)}),
    "decay_u_take_no_fence": without_after_fence(_PROGRAM, 'owns=tm(*DECAY_U, R) + tm(*STATE) + tm(*CG1))', {f: "warning" for f in (_F1,)}),
    "ckpt_store_all_lanes": _without('                                        pred=txl.cast(_elected(), "bool"),\n', (_F3, _F4)),
    # ---- the original's own synchronization removed ----
    "no_inverse_last_barrier": _without("                    _blockwise_32_to_64(arena, inv_byte_base, inv_warp, lane, io_dtype, do_inv)\n"
                                        "                    txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n", (_F1,),
                                        new="                    _blockwise_32_to_64(arena, inv_byte_base, inv_warp, lane, io_dtype, do_inv)\n"),
    "no_tinv_publish_fence": _without("                            txl.ptx.fence.proxy.async_.shared__cta()\n"
                                      '                            mk.give(links["t_inv_ready"]', (_F1,),
                                      new='                            mk.give(links["t_inv_ready"]'),
    "no_ckpt_staging_fence": _without("                                    txl.ptx.fence.proxy.async_.shared__cta()\n"
                                      "                                    txl.cuda.warp_sync()\n", (_F3,),
                                      new="                                    txl.cuda.warp_sync()\n"),
    "no_zero_ckpt_staging_fence": _without("                                txl.ptx.fence.proxy.async_.shared__cta()\n"
                                           "                                # Every lane wrote the tile", (_F4,),
                                           new="                                # Every lane wrote the tile"),
    "no_kk_load_wait": _without("                        txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                "                        # The loads completed; fenced before the release (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 2).\n",
                                (_F1,), new="                        # The loads completed; fenced before the release (records/cudnn_sm100_gdn_recompute_f16/plan.md, change 2).\n"),
    "no_state_inp_store_wait": _without("                            txl.ptx.tcgen05.wait__st.sync.aligned()\n"
                                        "                            txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                        '                            mk.give(links["state_inp_ready"]', (_F1,),
                                        new="                            txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                            '                            mk.give(links["state_inp_ready"]'),
    "no_ckpt_read_wait": _without("                                txl.ptx.cp.async_.bulk.wait_group.read(0)\n", (_F3,),
                                  new="                                pass\n"),
    "no_kv_tensormap_acquire": _without("                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(slot)\n", (_F1,),
                                        new="                        pass\n"),
    "no_sort_barrier": _without("                            txl.cuda.cta_sync()\n                            txl.assign(distance, distance // 2)\n",
                                (_F5,), new="                            txl.assign(distance, distance // 2)\n"),
    # The TMA warp writes the next ticket into a slot whose readers have not released it (the two-slot ring, S6).
    "sched_no_done_wait": _without("                    _wait_barrier(\n                        arena,\n"
                                   "                        _BAR_SCHED_DONE,\n", (_F2,),
                                   new="                    (lambda *_, **__: None)(\n                        arena,\n"
                                       "                        _BAR_SCHED_DONE,\n"),
    # ---- the declared memory ----
    # A row of no chunks (S2): CG1's copy of the final state declares one element short.
    "empty_row_final_state_short": _without("owns=(W(final_state[state_block : state_block + 16384]),) + (", (_F2,),
                                            new="owns=(W(final_state[state_block : state_block + 16383]),) + ("),
}
# The links: one take and one give per (situation, mechanism) (records/cudnn_sm100_gdn_recompute_f16/plan.md, Frontiers). Takes: a TMA-filled stage
# (`kq_ready`), a stage a commit frees (`kq_done`) or threads free (`v_done`), a stage threads fill (`gate_ready`),
# TMEM a commit fills (`cg0_acc_ready`) or threads hand back (`cg0_acc_done`), the checkpoint staging (`ckpt_ready`,
# `ckpt_done`). Gives: the TMA arming (`kq_ready`), a commit (`kq_done`), thread arrivals (`v_done`), the cp.async
# arrive (`beta_ready`, the cp.async beta path).
for _link, _where in (("kq_ready", (_F1,)), ("kq_done", (_F1, _F2)), ("v_done", (_F1,)), ("gate_ready", (_F1,)),
                      ("cg0_acc_ready", (_F1,)), ("cg0_acc_done", (_F1,)), ("ckpt_ready", (_F3, _F4)),
                      ("ckpt_done", (_F3, _F4))):
    _FAULTS["no_take_" + _link] = _no_take(_link, _where)
for _link, _where in (("kq_ready", (_F1,)), ("kq_done", (_F1,)), ("v_done", (_F1,)), ("beta_ready", (_F1,))):
    _FAULTS["no_give_" + _link] = _no_give(_link, _where)


def _upstream(case):
    """Upstream verdicts (each launch alone: the prologue, clean on both, then the main kernel on the
    prologue's work rows and host-encoded per-sequence descriptors). On the original Racecheck reports the checkpoint
    store through an unacquired descriptor (change 10) or, without checkpoints, the V-stage proxy race (change 4),
    Synccheck the `STATE_SCALE_DONE` arrives (change 6); on the erased program Racecheck asks for review of TMEM reuse
    after `tcgen05.ld` (register dependency) and Synccheck of the fused KK's read of the stage's unloaded member box.
    The one-chunk rows of the direct prologue path arrive `STATE_SCALE_DONE` once per row: Synccheck asks only for
    review there."""
    direct = case["label"] == "over_capacity_direct"
    return {**case, "expected_verdicts": {"racecheck": "error", "synccheck": "review" if direct else "error",
                                          "racecheck-port": "review", "synccheck-port": "review"}}


_SMALL = tuple(_upstream(c) for c in _SMALL)


_GPU_PAIRS = ("io_dtype", "state_dtype", "cu_dtype", "use_initial_state", "store_final_state",
              "checkpoint_every_n_tokens", "log_gate", "safe_gate", "beta_sigmoid", "dynamic_scheduler",
              "order_generate", "run_order", "split")


class CudnnSm100GdnRecomputeF16(Example):
    original, program = original, program
    backend = _BACKEND
    small = _SMALL
    # The benchmark rows' per-CTA work on fewer CTAs (the dynamic ticket, 64-token checkpoints, as the benchmark):
    # perf_b4_s2048 (256 rows on 148 CTAs: up to two rows of 32 chunks per CTA) as 32 rows on 16 CTAs, with and
    # without state; perf_b1_s8192 (one row of 128 chunks per CTA, the longest item) on 4 CTAs.
    large = (
        dict(label="large_b4_s2048_h8_16cta_nostate", seq_lens=(2048,) * 4, heads=8, num_sms=16,
             dynamic_scheduler=True),
        dict(label="large_b4_s2048_h8_16cta_state", seq_lens=(2048,) * 4, heads=8, num_sms=16,
             dynamic_scheduler=True, use_initial_state=True, store_final_state=True),
        dict(label="large_b1_s8192_h4_4cta_nostate", seq_lens=(8192,), heads=4, num_sms=4, dynamic_scheduler=True),
    )
    large = tuple(_upstream(c) for c in large)
    # The benchmark at its real shape (148 SMs): perf_b4_s2048 without and with state (256 rows, up to two of 32
    # chunks a CTA: the smallest benchmark rows, on the full grid; est. 200 s, the large rows x 8). perf_b1_s8192's
    # per-CTA work is the large frontier's (64 CTAs: est. 610 s); the longer and larger rows stay GPU benchmark rows.
    pressure = tuple(_upstream({**c, "label": "pressure_" + c["label"]}) for c in original.BENCH_CONFIGS
                     if c["label"] in ("perf_b4_s2048_h64_nostate", "perf_b4_s2048_h64_state"))
    # The benchmark rows along the sequence length (perf_b4_s{2048,4096,8192}_h64_nostate), each CTA's work on 16
    # CTAs (32 rows: up to two rows per CTA, as on 148 CTAs).
    cost = tuple(dict(label=f"cost_b4_s{length}_h8_16cta", seq_lens=(length,) * 4, heads=8, num_sms=16,
                      dynamic_scheduler=True, series="seqlen", size=length)
                 for length in (2048, 4096, 8192))
    bench = tuple(original.BENCH_CONFIGS)
    # The original's CONFIGS that, with the frontiers and the benchmark rows, take every value of every parameter
    # and every pair of values of the interacting ones (example.covering).
    gpu_only = covering(original.CONFIGS, pairs=_GPU_PAIRS, covered=small + large + pressure + bench, view=_params)
    faults = _FAULTS
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st",
               kind="tcgen05", ptx="9.7.17.6.4.2", control="u_acc_take_no_fence"),
        Defect("CG0 releases its accumulator stage after tcgen05.wait::ld without tcgen05.fence::before_thread_sync",
               kind="tcgen05", ptx="9.7.17.6.4.4", control="kk_no_release_fence"),
        Defect("CG1 releases TMEM without tcgen05.fence::before_thread_sync (and without wait::ld for K*S and U)",
               kind="async", ptx="9.7.17.6.4.4", control="y_inp_no_load_wait"),
        Defect("V stage rewritten by TMA after ldmatrix reads, without fence.proxy.async", kind="proxy", ptx="9.7.9.26.2",
               control="v_no_proxy_fence", upstream="racecheck"),
        Defect("scheduler slot released by the elected lane before the warp's other lanes' reads are ordered",
               kind="sync", ptx="9.7.14.15 / 9.7.14.2", control="sched_no_warp_sync"),
        Defect("STATE_ACC_READY can complete two phases ahead of CG1's parity wait (initial state, several rows)",
               kind="phase", ptx="9.7.14.16.19", control="empty_commit_no_wait"),
        Defect("checkpoint staging released by one elected lane per warp before the other lanes' stores are ordered",
               kind="sync", ptx="9.7.14.15 / 9.7.14.2", control="ckpt_no_warp_sync"),
        Defect("every epilogue lane issues the checkpoint bulk stores through a descriptor only the elected lane "
               "acquired (and the 32 copies write the same bytes)", kind="proxy", ptx="8.9.4",
               control="ckpt_store_all_lanes", upstream="racecheck"),
    )

    def get_kernel(self, module, case):
        return tuple(module.get_kernel(**self.arguments(case), backend_config=self.backend))

    def checker_inputs(self, case):
        """The two launches' inputs over one memory: the prologue's base TensorMap images name the same K, V and
        checkpoint allocations the main kernel reads and writes; the main kernel reads the descriptors, work rows,
        count and ticket the prologue writes."""
        c = _config(case)
        rng = np.random.default_rng(20260827)
        lens = c["seq_lens"]
        total, heads, batch = sum(lens), c["heads"], len(lens)
        io = np.float16 if c["io_dtype"] == "float16" else ml_dtypes.bfloat16
        state = np.float32 if c["state_dtype"] == "float32" else ml_dtypes.bfloat16
        tensors = {name: aligned_copy((rng.normal(size=(total, c[name + "_heads"], 128)) * 0.2).astype(io))
                   for name in ("k", "v")}
        cadence = c["checkpoint_every_n_tokens"]
        ckpts = original._checkpoint_count(lens, cadence)
        tensors["checkpoint"] = (aligned_copy(np.full((ckpts, heads, 128, 128), np.nan, io)) if ckpts
                                 else aligned_copy(np.zeros(1, io)))
        from tirx_harness.numsim.cases import TensorMap

        maps = []
        for name in ("k", "v"):
            data = tensors[name]
            maps.append(TensorMap(data, (128, data.shape[1], total), (data.strides[1], data.strides[0]),
                                  (64, 1, 64), (1, 1, 1), dtype=c["io_dtype"], swizzle="128B")
                        .numpy().view(np.int64))
        if ckpts:
            data = tensors["checkpoint"]
            maps.append(TensorMap(data, (128, 128, ckpts, heads), (data.strides[2], data.strides[0], data.strides[1]),
                                  (64, 128, 1, 1), (1, 1, 1, 1), dtype=c["io_dtype"], swizzle="128B")
                        .numpy().view(np.int64))
        else:
            # The original passes V's map again; a copy of its image (upstream checkers bind one image once).
            maps.append(maps[-1].copy())
        cu = aligned_copy(np.array([0, *np.cumsum(lens)], np.int32 if c["cu_dtype"] == "int32" else np.int64))
        rows = np.array(original._work_rows(lens, heads, split=c["split"]), np.int32).reshape(-1, 8)
        workspace = aligned_copy(np.zeros(16 * (3 * batch + 1), np.int64))
        count = np.array([len(rows)], np.int32)
        # Without the order pass the host passes ordered rows; with it the prologue writes them (and resets the four
        # scheduler cells).
        work = np.full(rows.size, -999, np.int32) if c["run_order"] else rows.reshape(-1).copy()
        scheduler = np.array([11, 12, 13, 14] if c["run_order"] else [0, 0, 0, 0], np.int32)
        prologue = dict(zip(("base_k", "base_v", "base_checkpoint"), maps))
        prologue.update(
            descriptor_workspace=workspace, cu_seqlens=cu,
            **{name: tensors[name].view(np.uint8).reshape(-1) for name in _DATA_KEYS},
            work_item_staging=rows.reshape(-1).copy() if not c["order_generate"] else np.zeros(8, np.int32),
            work_count=count, work_items=work, scheduler=scheduler, n_batch=batch,
            k_row_stride_bytes=tensors["k"].strides[0], v_row_stride_bytes=tensors["v"].strides[0],
            checkpoint_row_stride_bytes=tensors["checkpoint"].strides[0] if ckpts else 0,
            checkpoint_every_n=cadence)
        gate = (rng.normal(0, 0.2, (total, heads)) if c["safe_gate"]
                else rng.uniform(-0.9, -0.01, (total, heads)) if c["log_gate"]
                else rng.uniform(0.4, 0.99, (total, heads)))
        beta = rng.normal(0, 0.3, (total, heads))
        beta = beta.astype(io) if c["beta_sigmoid"] else (1 / (1 + np.exp(-beta))).astype(np.float32)
        main = dict(
            descriptor_workspace=workspace, n_desc=batch,
            **{name: tensors[name].reshape(-1) for name in ("k", "v")},
            gate=aligned_copy(gate.astype(np.float32).reshape(-1)), beta=aligned_copy(beta.reshape(-1)),
            a_log=aligned_copy(rng.normal(0, 0.1, heads).astype(np.float32)),
            dt_bias=aligned_copy(rng.normal(-4, 0.1, heads).astype(np.float32)), cu_seqlens=cu,
            initial_state=(aligned_copy(rng.normal(0, 0.01, (batch, heads, 128, 128)).astype(state).reshape(-1))
                           if c["use_initial_state"] else np.zeros(1, state)),
            final_state=(aligned_copy(np.full(batch * heads * 128 * 128, np.nan, state))
                         if c["store_final_state"] else np.zeros(1, state)),
            work_items=work, work_count=count, scheduler=scheduler, checkpoint_every_n=cadence)
        return [prologue, main]

    def checker_options(self, case):
        return {}




EXAMPLE = CudnnSm100GdnRecomputeF16()
