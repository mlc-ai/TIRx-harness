# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 KDA backward frontiers: the original's correctness configurations on two CTAs (its synchronization
parameters), rows of no chunks between rows with chunks, the rings and the ticket wrapped on one CTA, and the benchmark
rows' per-CTA work. Every case is the ordered launch sequence (prologue, main)."""

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.linear_attention import kda_bprop_f16 as original

_BACKEND = {"cuda": {"arch": "sm_100a"}}
_HEADED = ("q", "k", "v", "gate", "do", "dq", "dk", "dv", "dgate")


def _config(case):
    return original._normalized_config({k: v for k, v in case.items()
                                        if k not in ("label", "expected_verdicts", "series", "size",
                                                     "upstream_not_run")}, backend_config=_BACKEND)


_CUSTOM = (
    # rows of no chunks between rows with chunks on one CTA (ROW_DONE, change 11; the d_initial_state copy), with
    # every state option, static
    dict(label="empty_rows_state", seq_lens=(33, 0, 17, 0), heads=2, num_sms=1, use_initial_state=True,
         use_dstate_in=True, use_dstate0=True),
    # the same with the dynamic ticket and the generated order on one CTA: 21 rows (6 of no chunks, after the rows
    # with chunks), more tickets than twice the 8-slot ring
    dict(label="empty_rows_dynamic", seq_lens=(0, 33, 0, 17, 16, 16, 16), heads=3, num_sms=1,
         dynamic_scheduler=True, use_dstate0=True, run_order=True, order_generate=True),
    # one CTA, two 7-chunk rows: the 4-stage rings wrap within a row, every ring is reused across rows
    dict(label="ring_wrap_one_cta", seq_lens=(100,), heads=2, num_sms=1, l2norm=True, safe_gate=True,
         beta_sigmoid=True),
    # the original's basic configuration on three CTAs: two of them without rows
    dict(label="basic_3cta", seq_lens=(64,), heads=1, num_sms=3),
)
# The parameters that change the synchronization (the others change values: gate modes, beta sigmoid, full tiles,
# GQA ratios, scale); a CTA count of one or more.
_SYNC_PARAMS = ("use_initial_state", "use_dstate_in", "use_dstate0", "l2norm", "dynamic_scheduler", "run_order",
                "order_generate", "multi_cta")


def _params(case):
    c = _config(case)
    return {**c, "multi_cta": min(int(c["num_sms"]), len(c["seq_lens"]) * int(c["heads"])) > 1}


# The original's CONFIGS on two CTAs (every CTA runs several rows) that, with the cases above, take every value and
# every pair of values of the synchronization parameters (example.covering): 5 of the 10.
_SMALL = covering(tuple({**c, "label": c["label"] + "_2cta", "num_sms": 2} for c in original.CONFIGS),
                  pairs=_SYNC_PARAMS, covered=_CUSTOM,
                  view=lambda c: {k: _params(c)[k] for k in _SYNC_PARAMS}) + _CUSTOM + (
    # The dynamic ticket with ten heads on two CTAs: about ten tickets per CTA, the 8-slot ticket ring reused.
    dict(label="dynamic_h10_2cta", seq_lens=(32, 48), heads=10, num_sms=2, dynamic_scheduler=True),
)


_F1 = "ring_wrap_one_cta"            # every ring wrapped on one CTA: the reuse situations (S1)
_F2 = "state_2cta"                   # every state option
_F3 = "dynamic_2cta"                 # the dynamic ticket
_F4 = "l2norm_2cta"                  # L2 norms (NORM, CG2's reduction)
_F5 = "empty_rows_state"             # rows of no chunks between rows with chunks


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


def _no_take(link, frontiers):
    """Every take of ``link`` removed: its wait (and its permission) gone."""
    return _without(f'mk.take(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_give(link, frontiers):
    """Every give of ``link`` removed: its arrive or commit gone."""
    return _without(f'mk.give(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


_F6 = "order_scratch_2cta"           # the sorting network of the order pass

_FAULTS = {
    # ---- the repairs and port differences undone, the original's fences, waits and joins removed (records/cudnn_sm100_kda_bprop_f16/plan.md) ----
    'qk_ready_no_fence': warned(_without('                    txl.ptx.tcgen05.fence__before_thread_sync()\n                    mk.give(links["qk_ready"], qk_stage, at=(qk_stage,),\n',
        (_F1,), new='                    mk.give(links["qk_ready"], qk_stage, at=(qk_stage,),\n'), 'W-tcgen'),
    'dqk_done_no_fence': warned(_without('                    txl.ptx.tcgen05.fence__before_thread_sync()\n                    mk.give(links["dqk_done"], 0, at=(0,), owns=tq(*DQ_T, R) + tq(*DKD, R) + tq(*DKI, R) + tq(*DKR, R))\n',
        (_F1,), new='                    mk.give(links["dqk_done"], 0, at=(0,), owns=tq(*DQ_T, R) + tq(*DKD, R) + tq(*DKI, R) + tq(*DKR, R))\n'), 'W-tcgen'),
    'seed_no_fence': warned(_without('                        txl.ptx.tcgen05.fence__before_thread_sync()\n                        # The MMA warp reads DSTATE_INPUT while this warp reads it back: one read share each.\n',
        (_F2,), new='                        # The MMA warp reads DSTATE_INPUT while this warp reads it back: one read share each.\n'), 'W-tcgen'),
    'y_ready_no_fence': warned(_without('                    txl.ptx.tcgen05.fence__before_thread_sync()\n                    mk.give(links["y_ready"], 0, at=(0,), owns=tq(*YN) + tq(*SKD, R, when=state_chunk))\n',
        (_F1,), new='                    mk.give(links["y_ready"], 0, at=(0,), owns=tq(*YN) + tq(*SKD, R, when=state_chunk))\n'), 'W-tcgen'),
    'finish_row_no_fence': warned(_without('                            txl.ptx.tcgen05.fence__before_thread_sync()\n                    mk.give(links["row_done"], 0, at=(0,), owns=() if use_dstate_in else tq(*DSTATE))\n',
        (_F2,), new='                    mk.give(links["row_done"], 0, at=(0,), owns=() if use_dstate_in else tq(*DSTATE))\n'), 'W-tcgen'),
    'no_tinv_publish_fence': _without('                    txl.ptx.fence.proxy.async_.shared__cta()\n                    mk.give(links["tinv_ready"], inter_stage, at=(inter_stage,),\n',
        (_F1,), new='                    mk.give(links["tinv_ready"], inter_stage, at=(inter_stage,),\n'),
    'no_qk_release_fence': _without('                    txl.ptx.fence.proxy.async_.shared__cta()\n                    mk.give(links["q_done"], raw_stage, at=(raw_stage,), owns=sm(*q_s(raw_stage), R))\n',
        (_F1,), new='                    mk.give(links["q_done"], raw_stage, at=(raw_stage,), owns=sm(*q_s(raw_stage), R))\n'),
    'no_qk_raw_load_wait': _without('                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n                    # The loads completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 2).\n',
        (_F1,), new='                    # The loads completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 2).\n'),
    'no_y_store_wait': _without('                    txl.ptx.tcgen05.wait__st.sync.aligned()\n                    # The state-K loads and the Y stores completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 3).\n',
        (_F1,), new='                    # The state-K loads and the Y stores completed; fenced before the release (records/cudnn_sm100_kda_bprop_f16/plan.md, change 3).\n'),
    'no_cg0_bar1': _without('                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))\n\n',
        (_F1,), new='\n'),
    'no_cg2_bar2_first': _without('                            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n                            for half in range(2):\n',
        (_F4,), new='                            for half in range(2):\n'),
    # the checkpoint stage's proxy fence (change 14)
    "state_no_proxy_fence": Fault("""                        # The checkpoint was read through the generic proxy; the TMA rewrites it (records/cudnn_sm100_kda_bprop_f16/plan.md, change 14).
                        txl.ptx.fence.proxy.async_.shared__cta()
""", "", {_F2: "error"}),
    # TMEM fences after a wait (change 1)
    "cg2_state_input_take_no_fence": without_after_fence(_PROGRAM, 'mk.take(links["state_input_ready"], input_stage, at=(input_stage, (serial // 2) & 1),', {f: "warning" for f in (_F1,)}),
    "mma_dstate_input_take_no_fence": without_after_fence(_PROGRAM, 'owns=tm(*DSTATE) + tm(*DSI, R))', {f: "warning" for f in (_F1,)}),
    "cg1_du_take_no_fence": without_after_fence(_PROGRAM, 'owns=tq(*DU_T, R))', {f: "warning" for f in (_F1,)}),
    # scheduler slot release (change 7): every consumer's __syncwarp
    "sched_no_warp_sync": _without("                    # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_kda_bprop_f16/plan.md, change 7).\n"
                                   "                    txl.cuda.warp_sync()\n", ("empty_rows_dynamic", "dynamic_h10_2cta"),
                                   count=None),
    # ROW_DONE after rows of no chunks too, as the original (change 11)
    "row_done_after_empty_rows": _without("    return num_chunks > 0\n", (_F5, "empty_rows_dynamic"),
                                          new="    return num_chunks >= 0\n"),
    # the joined waits (change 12)
    "epilogue_no_decay_ready_wait": _without("""                    mk.take(links["decay_ready"], decay_stage, at=(decay_stage, (serial // 2) & 1),
                            owns=sm(*k_inv_s(decay_stage), R))
                    mk.take(links["restore_ready"]""", (_F1,), new="""                    mk.take(links["restore_ready"]"""),
    # the MMA warp's wait between the block-diagonal MMAs and the N=128 MMA (change 13)
    "mma_no_diagonal_wait": _without('                            mk.take(links["du_ready"], 0, at=(0, serial & 1), owns=tm(*DSTATE))\n',
                                     (_F1,), new="                            pass\n"),
    # the original's bulk read wait, tensormap acquires and prologue barriers
    "no_dv_store_read_wait": _without("                txl.ptx.cp.async_.bulk.wait_group.read(0)\n", (_F1,)),
    "no_load_tensormap_acquire": _without("""                    for desc in (desc_q, desc_k, desc_v, desc_gate, desc_do, desc_state):
                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc)
""", (_F1,), new="""                    for desc in (desc_q, desc_k, desc_v, desc_gate, desc_do, desc_state):
                        pass
"""),
    "no_sort_barrier": _without("                            txl.cuda.cta_sync()\n                            txl.assign(distance, distance // 2)\n",
                                (_F6,), new="                            txl.assign(distance, distance // 2)\n"),
}
# S6: the TMA warp writes the next ticket into a slot whose readers have not released it (the eight-slot ring).
_FAULTS["sched_no_done_wait"] = _without("                    _wait_barrier(arena, 856, sched_producer.stage, sched_producer.phase)\n",
                                         ("empty_rows_dynamic",), new="                    pass\n")
# S3: the MMA warp deallocates TMEM before CG2's last loads are complete (784, the TMEM drain).
_FAULTS["no_tmem_done_wait"] = _without("            _wait_barrier(arena, 784, 0, 0)\n", (_F1,))
# S2, the declared memory: a row of no chunks; CG1's copy of d_initial_state declares one element short.
_FAULTS["empty_row_dstate0_short"] = _without(
    "owns=(W(d_initial_state[state_block : state_block + 16384]),) + (", (_F5, "empty_rows_dynamic"),
    new="owns=(W(d_initial_state[state_block : state_block + 16383]),) + (")
# The links: one take and one give per (situation, mechanism) (records/cudnn_sm100_kda_bprop_f16/plan.md, Frontiers). Takes: a TMA-filled stage
# (`q_ready`), a stage a commit frees (`decay_done`) or threads free (`q_done`), a stage threads fill
# (`tinv_ready`), TMEM a commit fills (`du_ready`), TMEM threads hand to the MMA warp (`y_ready`) or to other threads
# (`qk_ready`, the four-stage ring). Gives: the TMA arming (`q_ready`), thread arrivals (`q_done`), a commit
# (`decay_done`).
for _link in ("q_ready", "decay_done", "q_done", "tinv_ready", "du_ready", "y_ready", "qk_ready"):
    _FAULTS["no_take_" + _link] = _no_take(_link, (_F1,))
for _link in ("q_ready", "q_done", "decay_done"):
    _FAULTS["no_give_" + _link] = _no_give(_link, (_F1,))
# The diagonal stages' zero fill handed to CG0 at the CTA barrier (S3, their first use).
_FAULTS["no_take_diagonal_join"] = _without("            mk.take(diagonal_join, 0, at=(0,), owns=sm(_SMEM_DIAG, 8192, when=warp < 4))\n",
                                            (_F1,), new="")


_GPU_PAIRS = ("use_initial_state", "use_dstate_in", "use_dstate0", "l2norm", "safe_gate", "beta_sigmoid",
              "dynamic_scheduler", "run_order", "order_generate")


class CudnnSm100KdaBpropF16(Example):
    original, program = original, program
    backend = _BACKEND
    small = _SMALL
    # The benchmark rows' per-CTA work on fewer CTAs: perf_l2_b1_s8192_h16 (16 rows on 148 CTAs: one row of 512
    # chunks per CTA) on one CTA; perf_state_b1_s8192_h16 (one row of 512 chunks per CTA, every state option) on one
    # CTA; perf_dynamic_b4_s2048_h64 (up to two rows of 128 chunks per CTA, the dynamic ticket) as four rows on two
    # CTAs.
    large = (
        dict(label="large_l2_s8192_h1_1cta", seq_lens=(8192,), heads=1, num_sms=1, l2norm=True),
        dict(label="large_state_s8192_h1_1cta", seq_lens=(8192,), heads=1, num_sms=1, use_initial_state=True,
             use_dstate_in=True, use_dstate0=True),
        dict(label="large_dynamic_b2_s2048_h2_2cta", seq_lens=(2048, 2048), heads=2, num_sms=2,
             dynamic_scheduler=True),
    )
    # The benchmark rows along the sequence length (perf_basic_b1_s2048_h16, perf_l2_b1_s8192_h16): one row per CTA,
    # on one CTA.
    # perf_l2_b4_s8192_h64's two rows of 512 chunks a CTA, on one CTA (415 s recorded: a CTA's benchmark work over
    # 300 s), and perf_basic_b1_s2048_h16 at its real shape (148 CTAs, 16 rows of 128 chunks; est. 175-350 s).
    pressure = (
        dict(label="pressure_l2_b2_s8192_h1_1cta", seq_lens=(8192, 8192), heads=1, num_sms=1, l2norm=True),
        {**next(c for c in original.BENCH_CONFIGS if c["label"] == "perf_basic_b1_s2048_h16"),
         "label": "pressure_perf_basic_b1_s2048_h16"},
    )
    cost = tuple(dict(label=f"cost_s{length}_h1_1cta", seq_lens=(length,), heads=1, num_sms=1, series="seqlen",
                      size=length)
                 for length in (2048, 4096, 8192))
    bench = tuple(original.BENCH_CONFIGS)
    # The original's CONFIGS (at its 148 CTAs) that, with the frontiers, pressure and benchmark rows, take every value
    # of every parameter and every pair of values of the interacting ones (example.covering).
    gpu_only = covering(original.CONFIGS, pairs=_GPU_PAIRS, covered=small + large + pressure + bench, view=_params)
    faults = _FAULTS
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st",
               kind="tcgen05", ptx="9.7.18.6.4.2", control="cg2_state_input_take_no_fence"),
        Defect("CG0 and CG2 release TMEM after their tcgen05 waits without tcgen05.fence::before_thread_sync",
               kind="tcgen05", ptx="9.7.18.6.4.4", control="dqk_done_no_fence"),
        Defect("CG1 releases TMEM after its tcgen05 waits without tcgen05.fence::before_thread_sync",
               kind="tcgen05", ptx="9.7.18.6.4.4", control="y_ready_no_fence"),
        Defect("scheduler slot released by the elected lane before the warp's other lanes' reads are ordered",
               kind="sync", ptx="9.7.14.15 / 9.7.14.2", control="sched_no_warp_sync"),
        Defect("ROW_DONE can complete two phases ahead of the MMA warp's parity wait (a row of no chunks after a row "
               "with chunks)", kind="phase", ptx="9.7.14.16.19", control="row_done_after_empty_rows"),
        Defect("the checkpoint stage read by CG0 through the generic proxy is rewritten by the TMA after its arrive "
               "without fence.proxy.async", kind="proxy", ptx="9.7.18.6.5 / 9.7.9.26.2", control="state_no_proxy_fence",
               upstream="racecheck"),
        Defect("the block-diagonal N=16 MMAs into DSTATE and the N=128 MMA accumulating into it are not a pipelined "
               "pair: unordered TMEM accesses", kind="async", ptx="9.7.18.6.1 / 9.7.18.6.2",
               control="mma_no_diagonal_wait"),
    )

    def get_kernel(self, module, case):
        return tuple(module.get_kernel(**self.arguments(case), backend_config=self.backend))

    def checker_inputs(self, case):
        """The two launches' inputs over one memory: the prologue's base TensorMap images name the same Q, K, V, gate,
        dO, dQ, dK, dV, dgate and checkpoint allocations the main kernel reads and writes; the main kernel reads the
        descriptors and work rows the prologue writes."""
        c = _config(case)
        rng = np.random.default_rng(20261120)
        lens = c["seq_lens"]
        total, heads, batch = sum(lens), c["heads"], len(lens)
        rows_total = max(total, 1)
        io = ml_dtypes.bfloat16
        tensors = {}
        for name in _HEADED:
            h = c[name + "_heads"] if name in ("q", "k", "v") else heads
            dtype = np.float32 if name in ("gate", "dgate") else io
            if name == "gate":
                values = (rng.normal(0, 0.2, (rows_total, h, 128)) if c["safe_gate"]
                          else rng.uniform(-1.5, -0.5, (rows_total, h, 128)))
            elif name in ("dq", "dk", "dv", "dgate"):
                values = np.zeros((rows_total, h, 128))
            else:
                values = rng.normal(0, 0.2, (rows_total, h, 128))
            tensors[name] = aligned_copy(values.astype(dtype))
        checkpoint_rows = max(total // original._BT + batch, 1)
        tensors["checkpoints"] = aligned_copy(rng.normal(0, 0.02, (checkpoint_rows, heads, 128, 128)).astype(io))
        from tirx_harness.numsim.cases import TensorMap

        maps = []
        for name in _HEADED:
            data = tensors[name]
            f32 = name in ("gate", "dgate")
            maps.append(TensorMap(data, (128, data.shape[1], rows_total), (data.strides[1], data.strides[0]),
                                  (32 if f32 else 64, 1, original._BT), (1, 1, 1),
                                  dtype="float32" if f32 else "bfloat16", swizzle="128B").numpy().view(np.int64))
        data = tensors["checkpoints"]
        maps.append(TensorMap(data, (128, 128, checkpoint_rows, heads), (data.strides[2], data.strides[0],
                                                                        data.strides[1]),
                              (64, 128, 1, 1), (1, 1, 1, 1), dtype="bfloat16", swizzle="128B").numpy().view(np.int64))
        rows, begin = [], 0
        for b, length in enumerate(lens):
            chunks = (length + original._BT - 1) // original._BT
            rows.extend((b, h, 0, chunks, 0, chunks, begin, begin + length) for h in range(heads))
            begin += length
        rows = np.asarray(rows, np.int32)
        cu = aligned_copy(np.array([0, *np.cumsum(lens)], np.int32))
        workspace = aligned_copy(np.zeros(original._TENSOR_MAP_WORDS * (original._TENSOR_MAP_ARRAYS * batch + 1),
                                          np.int64))
        count = np.array([len(rows)], np.int32)
        work = np.full(rows.size, -999, np.int32) if c["run_order"] else rows.reshape(-1).copy()
        # The original's host code: the order pass resets its own four scheduler words; the main kernel's dynamic
        # ticket is a separate two-word counter.
        sched_all = np.full(4, 17, np.int32) if c["run_order"] else np.zeros(8, np.int32)
        sched_ctr = np.zeros(2, np.int32) if c["dynamic_scheduler"] else np.zeros(8, np.int32)
        staging = rows.reshape(-1).copy() if c["run_order"] and not c["order_generate"] else np.zeros(8, np.int32)
        prologue = dict(zip(("base_" + n for n in _HEADED), maps[:-1]))
        prologue.update(
            base_checkpoint=maps[-1], descriptor_workspace=workspace, cu_seqlens=cu,
            **{n: tensors[n].view(np.uint8).reshape(-1) for n in _HEADED},
            checkpoints=tensors["checkpoints"].view(np.uint8).reshape(-1),
            work_item_staging=staging, work_count=count, work_items=work, scheduler=sched_all, n_batch=batch,
            **{n + "_row_stride_bytes": tensors[n].strides[0] for n in _HEADED},
            checkpoint_row_stride_bytes=tensors["checkpoints"].strides[0], checkpoint_every_n=original._BT)
        beta_t = io if c["beta_sigmoid"] else np.float32
        beta = rng.normal(0, 0.3, rows_total * heads)
        beta = beta.astype(io) if c["beta_sigmoid"] else (1 / (1 + np.exp(-beta))).astype(np.float32)
        state_size = batch * heads * 128 * 128
        main = dict(
            descriptor_workspace=workspace, n_desc=batch,
            a_log=aligned_copy(rng.normal(0, 0.1, heads).astype(np.float32)),
            dt_bias=aligned_copy(rng.normal(-4, 0.1, heads * 128).astype(np.float32)),
            beta=aligned_copy(beta), cu_seqlens=cu, dgate=tensors["dgate"].reshape(-1),
            dbeta=aligned_copy(np.zeros(rows_total * heads, beta_t)),
            d_initial_state=aligned_copy(np.zeros(state_size if c["use_dstate0"] else 1, np.float32)),
            d_final_state=aligned_copy(rng.normal(0, 0.02, state_size if c["use_dstate_in"] else 1)
                                       .astype(np.float32)),
            work_items=work, work_count=count, scheduler=sched_ctr, scale=np.float32(c["scale"]))
        return [prologue, main]

    def checker_options(self, case):
        return {}




EXAMPLE = CudnnSm100KdaBpropF16()
