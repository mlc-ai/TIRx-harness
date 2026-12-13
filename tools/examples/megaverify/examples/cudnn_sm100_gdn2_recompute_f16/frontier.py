# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN2 state-recompute frontiers: the original's pairwise correctness matrix (its synchronization
parameters), persistent and dynamic schedules, the prologue's paths, and its benchmark shapes. Every case is the
ordered launch sequence (prologue, main)."""

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.linear_attention import gdn2_recompute_f16 as original

_BACKEND = {"cuda": {"arch": "sm_100a"}}
_ARRAYS = ("k", "v", "gate", "beta", "w")


def _config(case):
    return original._normalized_config({k: v for k, v in case.items()
                                        if k not in ("label", "expected_verdicts", "series", "size",
                                                     "upstream_not_run")}, backend_config=_BACKEND)


_CUSTOM = (
    # one CTA, rows of 11, 8 and 5 chunks without an initial state or checkpoints: every ring wraps, both CG0 groups
    # take first uses of the diagonal stages, and rows start on either group
    dict(label="ring_wrap_one_cta", seq_lens=(161, 120, 65), heads=2, num_sms=1),
    # the dynamic ticket on one CTA with an initial state, 32-token checkpoints (the seed and the checkpoint staging
    # ring) and the final state: all 18 rows (3 of no chunks) and 51 chunks on it, the eight-slot ticket ring reused
    dict(label="dynamic_init_ckpt_one_cta", seq_lens=(161, 0, 17, 1, 20, 16), heads=3, num_sms=1,
         dynamic_scheduler=True, use_initial_state=True, checkpoint_every_n_tokens=32, store_final_state=True),
    # every length a multiple of 16 (no gate masking), 16-token checkpoints, the final state
    dict(label="full_tiles", seq_lens=(64, 32), heads=2, num_sms=1, checkpoint_every_n_tokens=16),
    # 64 rows of 1-5 chunks: the prologue's sorting network spans two warps; the dynamic ticket on four CTAs
    dict(label="sort_64_rows", seq_lens=(33, 1, 70, 17), heads=16, num_sms=4, dynamic_scheduler=True,
         checkpoint_every_n_tokens=48, store_final_state=False),
    # more than 4096 rows: the prologue writes them in order without the sorting network; 64 rows of one chunk
    dict(label="over_capacity_direct", seq_lens=(1,) + (0,) * 64, heads=64, num_sms=8,
         checkpoint_every_n_tokens=16, store_final_state=False),
)
# The parameters that change the synchronization (the others change values: dtypes, cu_seqlens width, L2 norm, safe
# gate, beta sigmoid, GQA ratios); a CTA count of one or more.
_SYNC_PARAMS = ("use_initial_state", "store_final_state", "checkpoint_every_n_tokens", "dynamic_scheduler",
                "order_generate", "split", "multi_cta")


def _params(case):
    c = _config(case)
    return {**{k: v for k, v in c.items() if k not in ("scale", "run_order")}, "multi_cta": int(c["num_sms"]) > 1}


# The original's pairwise CONFIGS that, with the cases above, take every value and every pair of values of the
# synchronization parameters (example.covering).
_SMALL = covering(original.CONFIGS, pairs=_SYNC_PARAMS, covered=_CUSTOM,
                  view=lambda c: {k: _params(c)[k] for k in _SYNC_PARAMS}) + _CUSTOM


_F1 = "ring_wrap_one_cta"            # no initial state or checkpoints, the final state, one CTA, every ring wraps
_F2 = "dynamic_init_ckpt_one_cta"    # initial state, 32-token checkpoints, the dynamic ticket, empty rows, one CTA
_F3 = "pairwise_00"                  # initial state, 16-token checkpoints, split rows, the dynamic ticket, two CTAs
_F4 = "pairwise_03"                  # checkpoints without an initial state: the zero checkpoint
_F5 = "sort_64_rows"                 # the prologue's sorting network across warps
_F6 = "pairwise_04"                  # initial state without checkpoints: the seed hands STATE with STATE_INP


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


def _no_take(link, frontiers):
    """Every take of ``link`` removed: its wait (and its permission) gone."""
    return _without(f'mk.take(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_give(link, frontiers):
    """Every give of ``link`` removed: its arrive or commit gone."""
    return _without(f'mk.give(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_fence(link, frontiers, owns):
    """A TMEM take of ``link`` without its tcgen05.fence::after_thread_sync: a warning (W-tcgen)."""
    return without_after_fence(_PROGRAM, owns + ")", {f: "warning" for f in frontiers})


_I24, _I28 = " " * 24, " " * 28

def _accepted(fault):
    """A control that is not a defect: clean on its frontiers."""
    import dataclasses

    return dataclasses.replace(fault, expect={f: {"verdict": "clean"} for f in fault.expect})

_FAULTS = {
    # ---- the repairs and port differences undone (records/cudnn_sm100_gdn2_recompute_f16/plan.md) ----
    "seed_state_inp_no_load_wait": _without(f"{_I24}# The state loads completed before STATE goes on (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).\n"
                                            f"{_I24}txl.ptx.tcgen05.wait__ld.sync.aligned()\n", (_F6,)),
    "seed_state_inp_no_fence": warned(_without(f"{_I24}txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                        f"{_I24}txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                        f'{_I24}mk.give(links["state_inp_ready"]', (_F6,),
                                        new=f"{_I24}txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                            f'{_I24}mk.give(links["state_inp_ready"]'), 'W-tcgen'),
    "state_read_no_fence": warned(_without("                                # The checkpoint's state loads completed (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).\n"
                                    "                                txl.ptx.tcgen05.fence__before_thread_sync()\n", (_F2,)), 'W-tcgen'),
    "y_inp_no_load_wait": _without("                # The K*S loads completed before KSTATE goes back (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).\n"
                                   "                txl.ptx.tcgen05.wait__ld.sync.aligned()\n", (_F1,)),
    "y_inp_no_fence": warned(_without("                txl.ptx.tcgen05.fence__before_thread_sync()\n"
                               '                mk.give(links["y_inp_ready"]', (_F1,),
                               new='                mk.give(links["y_inp_ready"]'), 'W-tcgen'),
    "final_state_no_load_wait": _without("                            # The final-state loads completed before STATE goes on (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 1).\n"
                                         "                            txl.ptx.tcgen05.wait__ld.sync.aligned()\n", (_F1,)),
    # Not a defect: every CG1 tcgen05.ld path already ends in wait::ld and fence::before_thread_sync before later
    # synchronization (PTX 9.7.18.6.3: the fence orders prior tcgen05 operations before any subsequent sync).
    "tmem_done_no_fence": _accepted(_without("            txl.ptx.tcgen05.fence__before_thread_sync()\n"
                                   "            _arrive_barrier(arena, protocol[17][0])", (_F2,),
                                   new="            _arrive_barrier(arena, protocol[17][0])")),
    "u_acc_take_no_fence": _no_fence("u_acc_ready", (_F1,), "owns=tq(*UACC) + tq(*Y)"),
    "restore_take_no_fence": _no_fence("restore_done", (_F1,), "owns=tq(*STATE) + tq(*STATE_INP, when=state_when) + tq(*UP)"),
    "y_inp_take_no_fence": _no_fence("y_inp_ready", (_F1,), "owns=tm(*Y, R) + tm(*KSTATE, when=state_when)"),
    "state_read_take_no_fence": without_after_fence(_PROGRAM, 'owns=tm(*STATE))', {f: "warning" for f in (_F2,)}),
    "v_no_proxy_fence": _without("                # after Y_INP_READY, off the recurrence (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 3).\n"
                                 "                txl.ptx.fence.proxy.async_.shared__cta()\n", (_F1,),
                                 new="                # after Y_INP_READY, off the recurrence (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 3).\n"),
    "sched_no_warp_sync": _without("                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn2_recompute_f16/plan.md, change 4).\n"
                                   "                txl.cuda.warp_sync()\n", (_F3, _F2)),
    "state_update_no_diag_wait": _without(
        '                            mk.take(links["diag_done"], diag_stage, at=(diag_stage, qk_scale.phase), owns=diagonal_written)\n',
        (_F1, _F2), new="                            pass\n"),
    # ---- the original's own synchronization removed ----
    "no_decay_publish_fence": _without("                    txl.ptx.fence.proxy.async_.shared__cta()\n"
                                       '                    mk.give(links["decay_ready"]', (_F1,),
                                       new='                    mk.give(links["decay_ready"]'),
    "no_seed_ckpt_staging_fence": _without("                                txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                           "                                txl.ptx.fence.proxy.async_.shared__cta()\n", (_F2,),
                                           new="                                txl.ptx.tcgen05.wait__ld.sync.aligned()\n"),
    "no_ckpt_staging_fence": _without("                                    txl.ptx.fence.proxy.async_.shared__cta()\n"
                                      '                                    mk.give(links["ckpt_ready"]', (_F2,),
                                      new='                                    mk.give(links["ckpt_ready"]'),
    "no_zero_ckpt_staging_fence": _without("                            txl.ptx.fence.proxy.async_.shared__cta()\n"
                                           '                            mk.give(links["ckpt_ready"]', (_F4,),
                                           new='                            mk.give(links["ckpt_ready"]'),
    "no_y_store_wait": _without("                txl.ptx.tcgen05.wait__st.sync.aligned()\n"
                                "                # The K*S loads", (_F1,), new="                # The K*S loads"),
    "no_seed_state_inp_store_wait": _without(f"{_I24}txl.ptx.tcgen05.wait__st.sync.aligned()\n"
                                             f"{_I24}# The state loads", (_F6,), new=f"{_I24}# The state loads"),
    "no_ckpt_load_wait": _without("                                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n"
                                  "                                # The checkpoint's state loads", (_F2,),
                                  new="                                # The checkpoint's state loads"),
    "no_ckpt_read_wait": _without("                                txl.ptx.cp.async_.bulk.wait_group.read(0)\n", (_F2,),
                                  new="                                pass\n"),
    "no_raw_tensormap_acquire": _without("                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc)\n", (_F1,),
                                         new="                        pass\n"),
    "no_group_barrier": _without('                    txl.ptx.bar.sync(txl.cast(1 + group, "uint32"), txl.uint32(128))\n', (_F1,)),
    "no_row_barrier": _without("                mk.take(cg0_row, ", (_F1,), new="                (lambda *_, **__: None)(cg0_row, "),
    "no_diagonal_init_barrier": _without("            mk.take(diagonal_init, ", (_F1,),
                                         new="            (lambda *_, **__: None)(diagonal_init, "),
    "no_sort_barrier": _without("                            txl.cuda.cta_sync()\n                            txl.assign(distance, distance // 2)\n",
                                (_F5,), new="                            txl.assign(distance, distance // 2)\n"),
    # The TMA warp writes the next ticket into a slot whose readers have not released it (the eight-slot ring, S6).
    "sched_no_done_wait": _without("                    _wait_barrier(\n"
                                   "                        arena, protocol[19][1], sched_producer.stage, sched_producer.phase\n"
                                   "                    )\n", (_F2,), new="                    pass\n"),
    # ---- the declared memory ----
    # A row of no chunks (S2): CG1's copy of the final state declares one element short.
    "empty_row_final_state_short": _without("owns=(W(final_state[state_block : state_block + 16384]),) + (", (_F2,),
                                            new="owns=(W(final_state[state_block : state_block + 16383]),) + ("),
}
# The TMA warp's raw-ring waits and arrives name their link through the array (one site for all five).
# The links: one take and one give per (situation, mechanism) (records/cudnn_sm100_gdn2_recompute_f16/plan.md, Frontiers). Takes: a raw stage threads free
# (the TMA warp's one wait site for the five arrays), a TMA-filled raw stage (`k_ready`), a stage threads fill
# (`decay_ready`), a stage a commit frees (`decay_done`), TMEM a commit fills (`k_state_ready`) or threads hand back
# (`y_inp_ready`), the checkpoint path's `state_read`, `ckpt_ready`, `ckpt_done`. Gives: the TMA arming (one site for
# the five arrays), thread arrivals (`k_done`), a commit (`decay_done`).
_FAULTS["no_take_raw_done"] = _without('mk.take(links[name + "_done"], ', (_F1, _F2),
                                       new='(lambda *_, **__: None)(links[name + "_done"], ')
_FAULTS["no_give_raw_ready_arm"] = _without('mk.give(links[name + "_ready"], ready_stage, at=(ready_stage,), owns=(),',
                                            (_F1,), new='(lambda *_, **__: None)(links[name + "_ready"], ready_stage, '
                                                        'at=(ready_stage,), owns=(),')
for _link, _where in (("k_ready", (_F1,)), ("decay_ready", (_F1,)), ("decay_done", (_F1,)),
                      ("k_state_ready", (_F1,)), ("y_inp_ready", (_F1,)), ("state_read", (_F2,)),
                      ("ckpt_ready", (_F2, _F4)), ("ckpt_done", (_F2, _F4))):
    _FAULTS["no_take_" + _link] = _no_take(_link, _where)
for _link, _where in (("k_done", (_F1,)), ("decay_done", (_F1,))):
    _FAULTS["no_give_" + _link] = _no_give(_link, _where)


def _upstream(case):
    """Upstream verdicts (each launch alone: the prologue, clean on both, then the main kernel on the
    prologue's work rows and host-encoded per-sequence descriptors). On the original Racecheck reports a proxy race:
    the TCGEN warp's K-state GEMM read of K_DECAY and CG0's rewrite (change 2), or CG1's ldmatrix read of a V stage
    and the next TMA load (change 3); Synccheck is clean. The marker-erased program is clean on both."""
    return {**case, "expected_verdicts": {"racecheck": "error"}}


_GPU_PAIRS = ("io_dtype", "state_dtype", "cu_dtype", "use_initial_state", "store_final_state",
              "checkpoint_every_n_tokens", "l2norm", "safe_gate", "beta_sigmoid", "dynamic_scheduler",
              "order_generate", "split")


class CudnnSm100Gdn2RecomputeF16(Example):
    original, program = original, program
    backend = _BACKEND
    small = tuple(_upstream(c) for c in _SMALL)
    # The benchmark rows' per-CTA work on fewer CTAs (L2 norm, the dynamic ticket, 16-token checkpoints, as the
    # benchmark): perf_b4_s2048 (256 rows on 148 CTAs: up to two rows of 128 chunks per CTA) as 32 rows on 16 CTAs,
    # with and without state; perf_b1_s8192 (one row of 512 chunks per CTA, the longest item) on 4 CTAs.
    large = tuple(dict(label=label, seq_lens=lens, heads=heads, num_sms=ctas, l2norm=True, dynamic_scheduler=True,
                       checkpoint_every_n_tokens=16,
                       **({"use_initial_state": True, "store_final_state": True} if state
                          else {"store_final_state": False}))
                  for label, lens, heads, ctas, state in (
                      ("large_b4_s2048_h8_16cta_nostate", (2048,) * 4, 8, 16, False),
                      ("large_b4_s2048_h8_16cta_state", (2048,) * 4, 8, 16, True),
                      ("large_b1_s8192_h4_4cta_nostate", (8192,), 4, 4, False)))
    large = tuple({**c, "upstream_not_run": True} for c in large)
    # The benchmark at its real shape (148 SMs): perf_b4_s2048 without and with state (256 rows, up to two of 128
    # chunks a CTA: the smallest benchmark rows, on the full grid; est. 520-530 s, the large rows x 8). The longer and
    # larger rows stay GPU benchmark rows (perf_b1_s8192 at 64 CTAs: est. 1680 s).
    pressure = tuple({**c, "label": "pressure_" + c["label"], "upstream_not_run": True} for c in original.BENCH_CONFIGS
                     if c["label"] in ("perf_b4_s2048_h64_nostate", "perf_b4_s2048_h64_state"))
    # The benchmark rows along the sequence length (perf_b4_s{2048,4096,8192}_h64_nostate), each CTA's work on 16
    # CTAs (32 rows: up to two rows per CTA, as on 148 CTAs).
    cost = tuple(dict(label=f"cost_b4_s{length}_h8_16cta", seq_lens=(length,) * 4, heads=8, num_sms=16, l2norm=True,
                      dynamic_scheduler=True, checkpoint_every_n_tokens=16, store_final_state=False,
                      series="seqlen", size=length)
                 for length in (2048, 4096, 8192))
    bench = tuple(original.BENCH_CONFIGS)
    # The original's CONFIGS that, with the frontiers and the benchmark rows, take every value of every parameter
    # and every pair of values of the interacting ones (example.covering).
    gpu_only = covering(original.CONFIGS, pairs=_GPU_PAIRS, covered=small + large + pressure + bench, view=_params)
    faults = _FAULTS
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st",
               kind="tcgen05", ptx="9.7.18.6.4.2", control="u_acc_take_no_fence"),
        Defect("CG1 hands TMEM on without tcgen05.wait::ld for its loads and tcgen05.fence::before_thread_sync",
               kind="async", ptx="9.7.18.6.4.4", control="y_inp_no_load_wait"),
        Defect("V and w stages rewritten by TMA after CG1's ldmatrix reads, without fence.proxy.async", kind="proxy",
               ptx="9.7.9.26.2", control="v_no_proxy_fence"),
        Defect("scheduler slot released by the elected lane before the warp's other lanes' reads are ordered",
               kind="sync", ptx="9.7.14.15 / 9.7.14.2", control="sched_no_warp_sync"),
        Defect("the state update (N=128) issued after the diagonal GEMMs (N=16) on the same STATE columns without "
               "waiting them: no pipelined pair", kind="async", ptx="9.7.18.6.2", control="state_update_no_diag_wait"),
    )

    def get_kernel(self, module, case):
        return tuple(module.get_kernel(**self.arguments(case), backend_config=self.backend))

    def checker_inputs(self, case):
        """The two launches' inputs over one memory: the prologue's base TensorMap images name the same K, V, gate,
        beta, w and checkpoint allocations the main kernel reads and writes; the main kernel reads the descriptors,
        work rows, count and ticket the prologue writes."""
        c = _config(case)
        rng = np.random.default_rng(20261120)
        lens = c["seq_lens"]
        total, heads, batch = sum(lens), c["heads"], len(lens)
        io = np.float16 if c["io_dtype"] == "float16" else ml_dtypes.bfloat16
        state = np.float32 if c["state_dtype"] == "float32" else ml_dtypes.bfloat16
        tensors = {name: aligned_copy((rng.normal(size=(total, c[name + "_heads"], 128)) * 0.2).astype(io))
                   for name in ("k", "v")}
        gate = (rng.normal(0, 0.2, (total, heads, 128)) if c["safe_gate"]
                else rng.uniform(-0.08, -0.01, (total, heads, 128)))
        tensors["gate"] = aligned_copy(gate.astype(np.float32))
        beta = rng.normal(0, 0.3, (total, heads, 128))
        tensors["beta"] = aligned_copy((beta if c["beta_sigmoid"] else 1 / (1 + np.exp(-beta))).astype(io))
        tensors["w"] = aligned_copy((1 / (1 + np.exp(-rng.normal(0, 0.3, (total, heads, 128))))).astype(io))
        cadence = c["checkpoint_every_n_tokens"]
        ckpts = original._checkpoint_count(lens, cadence)
        tensors["checkpoint"] = (aligned_copy(np.full((ckpts, heads, 128, 128), np.nan, io)) if ckpts
                                 else aligned_copy(np.zeros(1, io)))
        from tirx_harness.numsim.cases import TensorMap

        maps = []
        for name in _ARRAYS:
            data = tensors[name]
            maps.append(TensorMap(data, (128, data.shape[1], total), (data.strides[1], data.strides[0]),
                                  (32 if name == "gate" else 64, 1, original._BT), (1, 1, 1),
                                  dtype="float32" if name == "gate" else c["io_dtype"], swizzle="128B").numpy())
        if ckpts:
            data = tensors["checkpoint"]
            maps.append(TensorMap(data, (128, 128, ckpts, heads), (data.strides[2], data.strides[0], data.strides[1]),
                                  (64, 128, 1, 1), (1, 1, 1, 1), dtype=c["io_dtype"], swizzle="128B").numpy())
        cu = aligned_copy(np.array([0, *np.cumsum(lens)], np.int32 if c["cu_dtype"] == "int32" else np.int64))
        rows = np.array(original._work_rows(lens, heads, split=c["split"]), np.int32).reshape(-1, 8)
        workspace = aligned_copy(np.zeros(16 * original._TENSOR_MAP_ARRAYS * batch, np.int64))
        count = np.array([len(rows)], np.int32)
        work = np.full(rows.size, -999, np.int32)
        scheduler = np.array([11, 12, 13, 14], np.int32)
        # Without checkpoints the original passes w's map again for base_checkpoint, a parameter the prologue then
        # never reads (the checker's launch omits it).
        prologue = dict(zip(("base_k", "base_v", "base_gate", "base_beta", "base_w", "base_checkpoint"), maps))
        prologue.update(
            descriptor_workspace=workspace, cu_seqlens=cu,
            **{name: tensors[name].view(np.uint8).reshape(-1) for name in _ARRAYS + ("checkpoint",)},
            work_item_staging=rows.reshape(-1).copy() if not c["order_generate"] else np.zeros(8, np.int32),
            work_count=count, work_items=work, scheduler=scheduler, n_batch=batch,
            **{name + "_row_stride_bytes": tensors[name].strides[0] for name in _ARRAYS},
            checkpoint_row_stride_bytes=tensors["checkpoint"].strides[0] if ckpts else 0,
            checkpoint_every_n=cadence)
        main = dict(
            descriptor_workspace=workspace, n_desc=batch,
            **{name: tensors[name].reshape(-1) for name in _ARRAYS},
            a_log=aligned_copy(rng.normal(0, 0.1, heads).astype(np.float32)),
            dt_bias=aligned_copy(rng.normal(-4, 0.1, heads * 128).astype(np.float32)), cu_seqlens=cu,
            initial_state=(aligned_copy(rng.normal(0, 0.01, (batch, heads, 128, 128)).astype(state).reshape(-1))
                           if c["use_initial_state"] else np.zeros(1, state)),
            final_state=(aligned_copy(np.full(batch * heads * 128 * 128, np.nan, state))
                         if c["store_final_state"] else np.zeros(1, state)),
            work_items=work, work_count=count, scheduler=scheduler, checkpoint_every_n=cadence)
        return [prologue, main]

    def checker_options(self, case):
        return {}




EXAMPLE = CudnnSm100Gdn2RecomputeF16()
