# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN2 prefill frontiers: the original's pairwise correctness matrix (its synchronization parameters),
persistent and dynamic schedules on one CTA, the unpeeled CG1 loop, the prologue's sorting network and direct path,
and its benchmark shapes. Every case is the ordered launch sequence (prologue, main)."""

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.linear_attention import gdn2_prefill_f16 as original

_BACKEND = {"cuda": {"arch": "sm_100a"}}
_ARRAYS = ("q", "k", "v", "gate", "beta", "w", "o")


def _config(case):
    return original._normalized_config(
        {k: v for k, v in case.items() if k not in ("label", "expected_verdicts", "series", "size",
                                                     "upstream_not_run")},
        backend_config=_BACKEND)


_CUSTOM = (
    # one CTA, rows of 11 and 9 chunks (odd: CG0's group 1 takes first uses of diagonal stages): every ring wraps and
    # is reused across rows
    dict(label="ring_wrap_one_cta", seq_lens=(161, 129), heads=2, num_sms=1),
    # the same with an initial state and 16-token checkpoints (the seed's checkpoint, every chunk staged)
    dict(label="ring_wrap_init_ckpt_one_cta", seq_lens=(161, 129), heads=2, num_sms=1, use_initial_state=True,
         checkpoint_every_n_tokens=16),
    # rows of two chunks on one CTA: a diagonal stage first used by group 1 in the second row
    dict(label="two_chunk_rows", seq_lens=(32, 17), heads=2, num_sms=1),
    # checkpoints with more than four sequences: CG1's unpeeled chunk loop, with and without an initial state
    dict(label="unpeeled_ckpt", seq_lens=(33, 16, 0, 47, 1, 20), heads=1, num_sms=1,
         checkpoint_every_n_tokens=16),
    # ... with an initial state, the dynamic ticket on one CTA: all 18 rows (3 empty), the eight-slot ticket ring
    # reused twice and more
    dict(label="unpeeled_ckpt_init_dynamic_one_cta", seq_lens=(33, 16, 0, 47, 1, 20), heads=3, num_sms=1,
         checkpoint_every_n_tokens=32, use_initial_state=True, dynamic_scheduler=True),
    # every length a multiple of 16: the gate prefix without the tail mask
    dict(label="full_tiles", seq_lens=(64, 32), heads=2, num_sms=1, l2norm=True),
    # 64 rows of 1-13 chunks: the prologue's sorting network spans two warps
    dict(label="sort_64_rows", seq_lens=(65, 1, 200, 130), heads=16),
    # more than 4096 rows: the prologue writes them in order without the sorting network; 64 rows of one chunk
    dict(label="over_capacity_direct", seq_lens=(1,) + (0,) * 64, heads=64, store_final_state=False),
)
# The parameters that change the synchronization (the others change values: dtypes, cu_seqlens width, L2 norm, safe
# gate, beta sigmoid, GQA ratios); a CTA count of one or more.
_SYNC_PARAMS = ("use_initial_state", "store_final_state", "checkpoint_every_n_tokens", "dynamic_scheduler",
                "order_generate", "split", "multi_cta")


def _params(case):
    c = _config(case)
    rows = original._work_rows(c["seq_lens"], c["heads"], split=c["split"])
    return {**{k: v for k, v in c.items() if k not in ("scale", "run_order")},
            "multi_cta": min(int(c["num_sms"]), max(len(rows), 1)) > 1}


# The original's pairwise CONFIGS that, with the cases above, take every value and every pair of values of the
# synchronization parameters (example.covering).
_SMALL = covering(original.CONFIGS, pairs=_SYNC_PARAMS, covered=_CUSTOM,
                  view=lambda c: {k: _params(c)[k] for k in _SYNC_PARAMS}) + _CUSTOM


_F1 = "ring_wrap_one_cta"            # no initial state, no checkpoints, static, rows of 11 and 9 chunks on one CTA
_F2 = "ring_wrap_init_ckpt_one_cta"  # initial state (seeds), 16-token checkpoints (STATE_READ, staging every chunk)
_F3 = "pairwise_00"                  # dynamic ticket on two CTAs, split rows, initial state, checkpoints
_F4 = "unpeeled_ckpt"                # checkpoints without an initial state: the zero checkpoint, the unpeeled loop
_F5 = "sort_64_rows"                 # the sorting network across warps
_F6 = "unpeeled_ckpt_init_dynamic_one_cta"  # the dynamic ticket on one CTA, initial state, empty rows
_F7 = "two_chunk_rows"               # a diagonal stage first used by CG0 group 1 in a later row


def _without(old, frontiers, new="", count=1):
    if old[:1] not in (" ", "\n"):
        # ``old`` starts after a line's indentation, which stays: ``new`` continues that line.
        new = new.lstrip(" ") if new else ("pass\n" if old.endswith("\n") else "pass")
    return Fault(old, new, {f: "error" for f in frontiers}, count)


def _no_take(link, frontiers):
    """Every take of ``link`` removed: its wait (and its permission) gone."""
    return _without(f'mk.take(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_give(link, frontiers):
    """Every give of ``link`` removed: its arrive or commit gone."""
    return _without(f'mk.give(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_fence(owns, frontiers, count=1):
    """The take's tcgen05.fence::after_thread_sync removed: a warning (W-tcgen)."""
    return without_after_fence(_PROGRAM, owns, {f: "warning" for f in frontiers}, count=count)


_TB = "txl.ptx.tcgen05.fence__before_thread_sync()\n"
_PF = "txl.ptx.fence.proxy.async_.shared__cta()\n"
_FAULTS = {
    # ---- the repairs undone (records/cudnn_sm100_gdn2_prefill_f16/plan.md) ----
    "y_inp_no_fence": warned(_without(_TB + '                mk.give(links["y_inp_ready"]', (_F1,),
                               new='                mk.give(links["y_inp_ready"]'), 'W-tcgen'),
    "seed_no_fence": warned(_without("# The seed's state loads and STATE_INP stores completed (records/cudnn_sm100_gdn2_prefill_f16/plan.md, change 1).\n"
                              "                        " + _TB, (_F2,)), 'W-tcgen'),
    "tmem_done_no_fence": warned(_without("            " + _TB + "            _arrive_barrier(arena, protocol[19][0])", (_F1,),
                                   new="            _arrive_barrier(arena, protocol[19][0])"), 'W-tcgen'),
    "k_state_take_no_fence": _no_fence("owns=tq(*KSTATE))", (_F1,), count=None),
    "restore_take_no_fence": _no_fence("owns=tq(*STATE) + tq(*STATE_INP, when=state_when))", (_F1,)),
    "y_inp_take_no_fence": _no_fence("owns=tm(*Y, R) + tm(*KSTATE, when=state_when))", (_F1,)),
    "state_read_take_no_fence": without_after_fence(_PROGRAM, 'owns=tm(*STATE))', {f: "warning" for f in (_F2,)}),
    "vw_no_proxy_fence": _without("                            # CG1 read the stage with ldmatrix (generic proxy); this copy "
                                  "rewrites it (records/cudnn_sm100_gdn2_prefill_f16/plan.md,\n                            # change 3).\n"
                                  "                            " + _PF, (_F1,), new="                            pass\n"),
    "sched_no_warp_sync": _without("# Every lane read the ticket: joined before the elected lane releases the slot "
                                   "(records/cudnn_sm100_gdn2_prefill_f16/plan.md, change 4).\n                txl.cuda.warp_sync()\n", (_F3, _F6)),
    "state_update_no_diag_wait": _without(
        '                            mk.take(links["diag_done"], diag_stage, at=(diag_stage, qk_scale.phase), owns=diagonal_written)\n',
        (_F1,), new="                            pass\n"),
    # ---- the original's own synchronization removed ----
    "no_group_barrier": _without("txl.ptx.bar.sync(txl.cast(1 + group, \"uint32\"), txl.uint32(128))", (_F1,),
                                 new="pass"),
    "no_decay_publish_fence": _without(_PF + '                    mk.give(links["decay_ready"]', (_F1,),
                                       new='                    mk.give(links["decay_ready"]'),
    "no_ckpt_staging_fence": _without(_PF + "                                    mk.give(links[\"ckpt_ready\"]", (_F2,),
                                      new="                                    mk.give(links[\"ckpt_ready\"]"),
    "no_zero_ckpt_fence": _without(_PF + "                            mk.give(links[\"ckpt_ready\"]", (_F4,),
                                   new="                            mk.give(links[\"ckpt_ready\"]"),
    "no_output_read_wait": _without("                    txl.ptx.cp.async_.bulk.wait_group.read(0)\n"
                                    '                    mk.give(links["o_stg_done"]', (_F1,),
                                    new='                    mk.give(links["o_stg_done"]'),
    "no_u_load_wait": _without("txl.cast(tmem_col + 240 + txl.shift_left(row_id, txl.int32(16)), \"uint32\"),\n"
                               "                )\n                txl.ptx.tcgen05.wait__ld.sync.aligned()\n", (_F1,),
                               new="txl.cast(tmem_col + 240 + txl.shift_left(row_id, txl.int32(16)), \"uint32\"),\n"
                                   "                )\n"),
    "no_y_store_wait": _without("                txl.ptx.tcgen05.wait__st.sync.aligned()\n"
                                '                mk.give(links["v_done"]', (_F1,),
                                new='                mk.give(links["v_done"]'),
    "no_kqv_tensormap_acquire": _without("                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc)\n",
                                         (_F1,), new="                        pass\n"),
    "no_sort_barrier": _without("                            txl.cuda.cta_sync()\n                            txl.assign(distance, distance // 2)\n",
                                (_F5,), new="                            txl.assign(distance, distance // 2)\n"),
    "no_diagonal_init_barrier": _without("mk.take(diagonal_init, ", (_F1,),
                                         new="(lambda *_, **__: None)(diagonal_init, "),
    "no_cg0_row_barrier": _without("                mk.take(cg0_row, tile, at=(5,), owns=tuple(", (_F1, _F7),
                                   new="                (lambda *_, **__: None)(cg0_row, tile, at=(5,), owns=tuple("),
    # The TMA warp writes the next ticket into a slot whose readers have not released it (the eight-slot ring, S6).
    "sched_no_done_wait": _without("                    _wait_barrier(\n"
                                   "                        arena, protocol[23][1], sched_producer.stage, sched_producer.phase\n"
                                   "                    )\n", (_F6,), new="                    pass\n"),
    # ---- the declared memory ----
    # A row of no chunks (S2): CG1's copy of the final state declares one element short.
    "empty_row_final_state_short": _without("owns=(W(final_state[state_block : state_block + 16384]),) + (", (_F6,),
                                            new="owns=(W(final_state[state_block : state_block + 16383]),) + ("),
}
# The links: one take and one give per (situation, mechanism) (records/cudnn_sm100_gdn2_prefill_f16/plan.md, Frontiers). Takes: a TMA-filled raw stage
# (`q_ready`), a raw stage threads free (`q_done`, the TMA warp's shared load body), a stage a commit frees
# (`decay_done`), a stage threads fill (`decay_ready`), TMEM a commit fills (`k_state_ready`) or threads hand back
# (`y_inp_ready`), the checkpoint path's `state_read`, `ckpt_ready`, `ckpt_done`. Gives: the TMA arming and payload
# (`q_ready`), thread arrivals (`q_done`), a commit (`decay_done`).
for _link, _where in (("q_ready", (_F1,)), ("decay_done", (_F1,)), ("decay_ready", (_F1,)),
                      ("k_state_ready", (_F1,)), ("y_inp_ready", (_F1,)), ("state_read", (_F2,)),
                      ("ckpt_ready", (_F2, _F4)), ("ckpt_done", (_F2, _F4))):
    _FAULTS["no_take_" + _link] = _no_take(_link, _where)
for _link, _where in (("q_done", (_F1,)), ("decay_done", (_F1,))):
    _FAULTS["no_give_" + _link] = _no_give(_link, _where)
_SKIP = "(mk.{} if name != \"{}\" else (lambda *_, **__: None))(links[name + \"_{}\"], "
_FAULTS["no_take_q_done"] = _without('mk.take(links[name + "_done"], ', (_F1, _F6), new=_SKIP.format("take", "q", "done"))
_FAULTS["no_give_q_ready"] = _without('mk.give(links[name + "_ready"], ', (_F1,), new=_SKIP.format("give", "q", "ready"),
                                      count=2)


def _upstream(case, run=True):
    """Upstream verdicts (each launch alone: the prologue, then the main kernel on the prologue's work rows
    and host-encoded per-sequence descriptors). On the original Racecheck reports a proxy race, the V stage's (CG1's
    ldmatrix, the next TMA load; change 3) or K_DECAY's (the K-state GEMM's read, CG0's rewrite; change 2); Synccheck
    is clean. The marker-erased program is clean on both, as are the prologues. Rows of one chunk on their own CTAs
    (the direct prologue path) reuse no stage: clean."""
    if case["label"] == "over_capacity_direct":
        return case
    return {**case, "expected_verdicts": {"racecheck": "error"}, **({} if run else {"upstream_not_run": True})}


_SMALL = tuple(_upstream(c) for c in _SMALL)


_GPU_PAIRS = ("io_dtype", "state_dtype", "cu_dtype", "use_initial_state", "store_final_state",
              "checkpoint_every_n_tokens", "l2norm", "safe_gate", "beta_sigmoid", "dynamic_scheduler",
              "order_generate", "split")


class CudnnSm100Gdn2PrefillF16(Example):
    original, program = original, program
    backend = _BACKEND
    small = _SMALL
    # The benchmark rows' per-CTA work on fewer CTAs: perf_b4_s2048 (256 rows of 128 chunks on 148 CTAs: up to two
    # rows per CTA) as 32 rows on 16 CTAs, without and with state (16-token checkpoints, final state);
    # perf_b1_s8192 (one row of 512 chunks per CTA, the longest item) on 4 CTAs.
    large = (
        dict(label="large_b4_s2048_h8_16cta_nostate", seq_lens=(2048,) * 4, heads=8, num_sms=16, l2norm=True),
        dict(label="large_b4_s2048_h8_16cta_state", seq_lens=(2048,) * 4, heads=8, num_sms=16, l2norm=True,
             store_final_state=True, checkpoint_every_n_tokens=16),
        dict(label="large_b1_s8192_h4_4cta_nostate", seq_lens=(8192,), heads=4, num_sms=4, l2norm=True),
    )
    large = tuple(_upstream(c, run=False) for c in large)
    # The benchmark at its real shape (148 SMs): perf_b4_s2048 without and with state (256 rows, up to two of 128
    # chunks a CTA: the smallest benchmark rows, on the full grid; est. 560-600 s, the large rows x 8). The longer and
    # larger rows stay GPU benchmark rows (perf_b1_s8192 at 64 CTAs: est. 1950 s).
    pressure = tuple(_upstream({**c, "label": "pressure_" + c["label"]}, run=False) for c in original.BENCH_CONFIGS
                     if c["label"] in ("perf_b4_s2048_h64_nostate", "perf_b4_s2048_h64_state"))
    # The benchmark rows along the sequence length (perf_b4_s{2048,4096,8192}_h64_nostate), each CTA's work on 16
    # CTAs (32 rows: two rows per CTA, as on 148 CTAs).
    cost = tuple(dict(label=f"cost_b4_s{length}_h8_16cta", seq_lens=(length,) * 4, heads=8, num_sms=16, l2norm=True,
                      series="seqlen", size=length)
                 for length in (2048, 4096, 8192))
    bench = tuple(original.BENCH_CONFIGS)
    # The original's CONFIGS that, with the frontiers and the benchmark rows, take every value of every parameter
    # and every pair of values of the interacting ones (example.covering).
    gpu_only = covering(original.CONFIGS, pairs=_GPU_PAIRS, covered=small + large + pressure + bench, view=_params)
    faults = _FAULTS
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st, "
               "no tcgen05.fence::before_thread_sync before CG1's TMEM releases", kind="tcgen05",
               ptx="9.7.18.6.4.2 / 9.7.18.6.4.4", control="y_inp_no_fence"),
        Defect("V and w stages rewritten by TMA after CG1's ldmatrix reads, without fence.proxy.async", kind="proxy",
               ptx="9.7.9.26.2", control="vw_no_proxy_fence"),
        Defect("scheduler slot released by the elected lane before the warp's other lanes' reads are ordered",
               kind="sync", ptx="9.7.14.15 / 9.7.14.2", control="sched_no_warp_sync"),
    )

    def get_kernel(self, module, case):
        return tuple(module.get_kernel(**self.arguments(case), backend_config=self.backend))

    def checker_inputs(self, case):
        """The two launches' inputs over one memory: the prologue's base TensorMap images name the same input,
        output and checkpoint allocations the main kernel reads and writes; the main kernel reads the descriptors,
        work rows, count and ticket the prologue writes."""
        c = _config(case)
        rng = np.random.default_rng(20261022)
        lens = c["seq_lens"]
        total, heads, batch = sum(lens), c["heads"], len(lens)
        io = np.float16 if c["io_dtype"] == "float16" else ml_dtypes.bfloat16
        state = np.float32 if c["state_dtype"] == "float32" else ml_dtypes.bfloat16
        tensors = {name: aligned_copy((rng.normal(size=(total, c[name + "_heads"], 128)) * 0.2).astype(io))
                   for name in ("q", "k", "v")}
        gate = (rng.normal(0, 0.2, (total, heads, 128)) if c["safe_gate"]
                else rng.uniform(-0.08, -0.01, (total, heads, 128)))
        tensors["gate"] = aligned_copy(gate.astype(np.float32))
        beta = rng.normal(0, 0.3, (total, heads, 128))
        tensors["beta"] = aligned_copy((beta if c["beta_sigmoid"] else 1 / (1 + np.exp(-beta))).astype(io))
        tensors["w"] = aligned_copy((1 / (1 + np.exp(-rng.normal(0, 0.3, (total, heads, 128))))).astype(io))
        tensors["o"] = aligned_copy(np.full((total, heads, 128), np.nan, io))
        cadence = c["checkpoint_every_n_tokens"]
        ckpts = original._checkpoint_count(lens, cadence)
        checkpoint = (aligned_copy(np.full((ckpts, heads, 128, 128), np.nan, io)) if cadence
                      else aligned_copy(np.zeros(1, io)))
        from tirx_harness.numsim.cases import TensorMap

        maps = []
        for name in _ARRAYS:
            data = tensors[name]
            maps.append(TensorMap(data, (128, data.shape[1], total), (data.strides[1], data.strides[0]),
                                  (32 if name == "gate" else 64, 1, 16), (1, 1, 1),
                                  dtype="float32" if name == "gate" else c["io_dtype"], swizzle="128B")
                        .numpy().view(np.int64))
        if cadence:
            maps.append(TensorMap(checkpoint, (128, 128, ckpts, heads),
                                  (checkpoint.strides[2], checkpoint.strides[0], checkpoint.strides[1]),
                                  (64, 128, 1, 1), (1, 1, 1, 1), dtype=c["io_dtype"], swizzle="128B")
                        .numpy().view(np.int64))
        else:
            # The original passes the O map again; a copy of its image (upstream checkers bind one image once).
            maps.append(maps[-1].copy())
        cu = aligned_copy(np.array([0, *np.cumsum(lens)], np.int32 if c["cu_dtype"] == "int32" else np.int64))
        rows = np.array(original._work_rows(lens, heads, split=c["split"]), np.int32).reshape(-1, 8)
        workspace = aligned_copy(np.zeros(16 * original._TENSOR_MAP_ARRAYS * batch, np.int64))
        count = np.array([len(rows)], np.int32)
        work = np.full(rows.size, -999, np.int32)
        scheduler = np.array([11 if c["dynamic_scheduler"] else 0], np.int32)
        prologue = dict(zip(("base_" + name for name in _ARRAYS + ("checkpoint",)), maps))
        prologue.update(
            descriptor_workspace=workspace, cu_seqlens=cu,
            **{name: tensors[name].view(np.uint8).reshape(-1) for name in _ARRAYS},
            checkpoint=checkpoint.view(np.uint8).reshape(-1),
            work_item_staging=rows.reshape(-1).copy() if not c["order_generate"] else np.zeros(8, np.int32),
            work_count=count, work_items=work, scheduler=scheduler, n_batch=batch,
            **{name + "_row_stride_bytes": tensors[name].strides[0] for name in _ARRAYS},
            checkpoint_row_stride_bytes=checkpoint.strides[0] if cadence else 0,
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
            work_items=work, work_count=count, scheduler=scheduler, scale=c["scale"], checkpoint_every_n=cadence)
        return [prologue, main]

    def checker_options(self, case):
        return {}




EXAMPLE = CudnnSm100Gdn2PrefillF16()
