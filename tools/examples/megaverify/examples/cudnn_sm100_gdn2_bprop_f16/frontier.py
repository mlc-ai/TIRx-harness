# This file is a TIRx port of code from cuDNN Frontend
# (https://github.com/NVIDIA/cudnn-frontend @ aded9909c3c2a897fdbc7b5fd79fa53bc915f4f5), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""cuDNN SM100 GDN2 backward frontiers: the original's correctness configurations (its synchronization parameters),
persistent and dynamic schedules on one CTA, the prologue's paths, and its benchmark shapes. Every case is the ordered
launch sequence (prologue, main)."""

import ml_dtypes
import numpy as np

from examples.example import Defect, Example, Fault, covering, without_after_fence, warned

_PROGRAM = __import__("pathlib").Path(__file__).with_name("program.py")
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.cudnn.linear_attention import gdn2_bprop_f16 as original

_BACKEND = {"cuda": {"arch": "sm_100a"}}
# The prologue's arrays in the source's index order (q0 k1 v2 gate3 do4 beta5 w6 dq7 dk8 dv9 dgate10 dwo11 db12).
_ARRAYS = ("q", "k", "v", "gate", "do", "beta", "w", "dq", "dk", "dv", "dgate", "dwo", "db")


def _config(case):
    return original._normalized_config({k: v for k, v in case.items()
                                        if k not in ("label", "expected_verdicts", "series", "size",
                                                     "upstream_not_run")})


_CUSTOM = (
    # one CTA: rows of 4, 4, 0, 0, 3, 3 chunks (every ring wraps and is reused across rows; two empty rows after a row
    # with chunks, records/cudnn_sm100_gdn2_bprop_f16/plan.md change 7), d_initial_state
    dict(label="ring_wrap_one_cta", seq_lens=(49, 0, 33), heads=2, num_sms=1, use_dstate0=True),
    # the dynamic ticket on one CTA with every state option (the dstate seed, the initial state): all 18 rows (9 of no
    # chunks, after the rows with chunks) and 18 chunks on it, the eight-slot ticket ring reused
    dict(label="dynamic_state_one_cta", seq_lens=(33, 0, 17, 1, 0, 0), heads=3, num_sms=1, dynamic_scheduler=True,
         use_initial_state=True, use_dstate_in=True, use_dstate0=True),
    # the dynamic ticket over two CTAs and uneven rows, with L2 norm, the safe gate and the beta sigmoid
    dict(label="dynamic_two_cta", seq_lens=(81, 17, 50), heads=2, num_sms=2, dynamic_scheduler=True, l2norm=True,
         safe_gate=True, beta_sigmoid=True),
    # 64 rows of 0-2 chunks, the longest last: the prologue's sorting network moves rows across its two warps; the
    # generated order and the dynamic ticket on four CTAs
    dict(label="sort_64_rows", seq_lens=(0,) * 14 + (17, 1), heads=4, num_sms=4, run_order=True, order_generate=True,
         dynamic_scheduler=True),
    # more than 4096 rows: the prologue writes them in order without the sorting network; 64 rows of one chunk
    dict(label="over_capacity_direct", seq_lens=(1,) + (0,) * 64, heads=64, num_sms=8, run_order=True,
         order_generate=True),
)
# The parameters that change the synchronization (the others change values: gate modes, beta sigmoid, full tiles,
# GQA ratios, scale); a CTA count of one or more.
_SYNC_PARAMS = ("use_initial_state", "use_dstate_in", "use_dstate0", "l2norm", "dynamic_scheduler", "run_order",
                "order_generate", "multi_cta")


def _params(case):
    c = _config(case)
    return {**c, "multi_cta": min(int(c["num_sms"]), len(c["seq_lens"]) * int(c["heads"])) > 1}


# The original's CONFIGS (at its 148 CTAs) that, with the cases above, take every value and every pair of values of
# the synchronization parameters (example.covering): 4 of the 10.
_SMALL = covering(original.CONFIGS, pairs=_SYNC_PARAMS, covered=_CUSTOM,
                  view=lambda c: {k: _params(c)[k] for k in _SYNC_PARAMS}) + _CUSTOM


# Upstream verdicts (each launch alone: the prologue, clean on both, then the main kernel on host-ordered
# work rows and host-encoded per-sequence descriptors). On the original Racecheck reports the STATE proxy race (CG0's
# ld.shared read, the TMA warp's rewrite: change 3), or first, with many empty rows, the DSTATE0_ACC_STORED
# generation (change 7), which Synccheck reports wherever rows without chunks follow a row with chunks on one CTA.
# Both ask for review of a register read of an uninitialized local (materialized zero) on four frontiers, the
# original and the marker-erased program alike; the erased program is otherwise clean.
_UNINITIALIZED_REGISTER = {"tail", "dynamic", "order_scratch", "order_generate"}
_GENERATION = {"ring_wrap_one_cta", "over_capacity_direct"}
# Shapes new in the frontier re-organisation: the upstream checkers did not run on them.
_NOT_RUN = {"dynamic_state_one_cta", "sort_64_rows"}


def _upstream(case):
    label = case["label"]
    if label in _NOT_RUN:
        return {**case, "upstream_not_run": "a shape of the frontier re-organisation; upstream ran on the earlier ones"}
    port = "review" if label in _UNINITIALIZED_REGISTER else "clean"
    return {**case, "expected_verdicts": {
        "racecheck": "error",
        "synccheck": "error" if label in _GENERATION else port,
        "racecheck-port": port, "synccheck-port": port}}


_SMALL = tuple(_upstream(c) for c in _SMALL)

_F1 = "ring_wrap_one_cta"
_F2 = "dynamic_state_one_cta"
_F3 = "dynamic_two_cta"
_F5 = "sort_64_rows"


def _without(old, frontiers, new="", count=1):
    return Fault(old, new, {f: "error" for f in frontiers}, count)


def _no_take(link, frontiers):
    """Every take of ``link`` removed: its wait (and its permission) gone."""
    return _without(f'mk.take(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_give(link, frontiers):
    """Every give of ``link`` removed: its arrive or commit gone."""
    return _without(f'mk.give(links["{link}"], ', frontiers, new=f'(lambda *_, **__: None)(links["{link}"], ', count=None)


def _no_take_fence(link, frontiers):
    """Every take of ``link`` without its tcgen05.fence::after_thread_sync: a warning (W-tcgen)."""
    return without_after_fence(_PROGRAM, f'mk.take(links["{link}"], ', {f: "warning" for f in frontiers}, count=None)


_FAULTS = {
    # ---- the repairs and port differences undone (records/cudnn_sm100_gdn2_bprop_f16/plan.md); the original's own synchronization removed ----
    'state_tma_proxy_fence': _without('                        # CG0 read STATE with ld.shared; the TMA rewrites it (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 3).\n                        txl.ptx.fence.proxy.async_.shared__cta()\n',
        (_F1,), new='                        # CG0 read STATE with ld.shared; the TMA rewrites it (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 3).\n'),
    'qk_raw_ready_tcgen_fence': warned(_without('                    # The raw Q/K stores completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).\n                    txl.ptx.tcgen05.fence__before_thread_sync()\n',
        (_F1,), new='                    # The raw Q/K stores completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).\n'), 'W-tcgen'),
    'seed_dstate_inp_tcgen_fence': warned(_without('                        # The seed stores completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).\n                        txl.ptx.tcgen05.fence__before_thread_sync()\n',
        (_F2,), new='                        # The seed stores completed (wait above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).\n'), 'W-tcgen'),
    'y_inp_tcgen_fence': warned(_without('                    # The K*S loads and the Y stores completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).\n                    txl.ptx.tcgen05.fence__before_thread_sync()\n',
        (_F1,), new='                    # The K*S loads and the Y stores completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).\n'), 'W-tcgen'),
    'dstate0_stored_tcgen_fence': warned(_without('                    # The DSTATE loads completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).\n                    txl.ptx.tcgen05.fence__before_thread_sync()\n',
        (_F1,), new='                    # The DSTATE loads completed (waits above) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 1).\n'), 'W-tcgen'),
    'sched_warp_sync': _without('                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 4).\n                txl.cuda.warp_sync()\n',
        (_F5, _F2), new='                # Every lane read the ticket: joined before the elected lane releases the slot (records/cudnn_sm100_gdn2_bprop_f16/plan.md, change 4).\n'),
    'dy_share_warp_sync': _without('                    # seed) (records/cudnn_sm100_gdn2_bprop_f16/plan.md).\n                    txl.cuda.warp_sync()\n',
        (_F1,), new='                    # seed) (records/cudnn_sm100_gdn2_bprop_f16/plan.md).\n'),
    'no_t_inv_ready_fence': _without('                        tinv_out[3],\n                    )\n                    txl.ptx.fence.proxy.async_.shared__cta()\n',
        (_F1,), new='                        tinv_out[3],\n                    )\n'),
    'no_qk_done_fence': _without('                                    txl.assign(qk1_hi, next_k)\n                    txl.ptx.fence.proxy.async_.shared__cta()\n',
        (_F1,), new='                                    txl.assign(qk1_hi, next_k)\n'),
    'no_y_wait_st': _without('                        *[y_pack1[i] for i in range(4)],\n                    )\n                    txl.ptx.tcgen05.wait__st.sync.aligned()\n',
        (_F1,), new='                        *[y_pack1[i] for i in range(4)],\n                    )\n'),
    'no_du_wait_ld': _without('                            tmem_col + _TMEM_DU + txl.shift_left(projection_row1, txl.int32(16)),\n                            "uint32",\n                        ),\n                    )\n                    txl.ptx.tcgen05.wait__ld.sync.aligned()\n',
        (_F1,), new='                            tmem_col + _TMEM_DU + txl.shift_left(projection_row1, txl.int32(16)),\n                            "uint32",\n                        ),\n                    )\n'),
    'no_cg0_bar3': _without('        with cg2:\n            txl.ptx.bar.sync(txl.uint32(3), txl.uint32(416))\n',
        (_F1,), new='        with cg2:\n'),
    'no_cg0_bar1': _without('                            owns=tq(q_raw(qk_stage)) + tq(k_raw(qk_stage)))\n                    txl.ptx.bar.sync(txl.uint32(1), txl.uint32(128))\n',
        (_F1,), new='                            owns=tq(q_raw(qk_stage)) + tq(k_raw(qk_stage)))\n'),
    'no_cg2_norm_bar2_first': _without('                                    )\n                            txl.ptx.bar.sync(txl.uint32(2), txl.uint32(128))\n',
        (_F3,), new='                                    )\n'),
    'no_dq_read_wait': _without('                # Six staged releases, one staging buffer freed per step.\n                txl.ptx.cp.async_.bulk.wait_group.read(5)\n',
        (_F1,), new='                # Six staged releases, one staging buffer freed per step.\n'),
    'no_sort_barrier': _without('                                        )\n                            txl.cuda.cta_sync()\n',
        (_F5,), new='                                        )\n'),
    "no_load_tensormap_acquire": _without(
        "                        desc_state,\n                    ):\n"
        "                        txl.ptx.fence.proxy.tensormap__generic.acquire.gpu(desc)\n", (_F1,),
        new="                        desc_state,\n                    ):\n                        pass\n"),
    # change 5: the TCGEN warp's wait of its own DU_ACC_READY commit before G6
    "dstate_update_no_diag_wait": _without(
        '                            mk.take(links["du_acc_ready"], 0, at=(0, serial & 1), owns=tm(DSTATE))\n', (_F1,),
        new="                            pass\n"),
    # change 7: DSTATE0_ACC_STORED arrived and waited after every row, as the original
    "dstate0_every_row": _without('txl.if_(num_chunks > 0), txl.then_(), mk.task("', (_F1,),
                                  new='txl.if_(txl.bool(True)), txl.then_(), mk.task("', count=None),
    # the zero fill's CTA barrier
    "no_diagonal_init_barrier": _without("mk.take(diagonal_init, ", (_F1,),
                                         new="(lambda *_, **__: None)(diagonal_init, "),
    # S6: the TMA warp writes the next ticket into a slot whose readers have not released it (the eight-slot ring).
    "sched_no_done_wait": _without("                    _wait_barrier(\n"
                                   "                        arena, _BAR_SCHED_DONE, sched_producer.stage, sched_producer.phase\n"
                                   "                    )\n", (_F2,), new="                    pass\n"),
    # S3: the TCGEN warp deallocates TMEM before CG2's last loads of the last chunk are complete.
    "no_tmem_done_wait": _without("            _wait_barrier(arena, _BAR_TMEM_DONE, 0, 0)\n", (_F1,)),
    # S2, the declared memory: a row of no chunks; CG1's copy of d_initial_state declares one element short.
    "empty_row_dstate0_short": _without("owns=(W(d_initial_state[state_slice : state_slice + 16384]),) + (", (_F1, _F2),
                                        new="owns=(W(d_initial_state[state_slice : state_slice + 16383]),) + ("),
}
# The raw rings' arming arrive (arrive.expect_tx), one site in the TMA warp's load().
_FAULTS["no_give_raw_ready_arm"] = _without(
    '                        mk.give(links[name + "_ready"], raw_stage, at=(raw_stage,), owns=(), completion="target",\n'
    '                                tx=nbytes, pred=tma_leader)\n', (_F1,), new="")
# The links: one take and one give per (situation, mechanism) (records/cudnn_sm100_gdn2_bprop_f16/plan.md, Frontiers). Takes: a TMA-filled stage
# (`q_ready`), a stage a commit frees (`decay_done`) or threads free (`q_done`), a stage threads fill
# (`t_inv_ready`), TMEM a commit fills (`u_acc_ready`), TMEM threads hand to the TCGEN warp (`y_inp_ready`) or to
# other threads (`qk_raw_ready`, the four-stage ring). Gives: the TMA arming (above), thread arrivals (`q_done`), a
# commit (`decay_done`). Change 1's fence after a take: after a commit (`u_acc_ready`), after threads' TMEM accesses
# by the TCGEN warp (`y_inp_ready`) and by threads (`state_inp_ready`).
for _link in ("q_ready", "decay_done", "q_done", "t_inv_ready", "u_acc_ready", "y_inp_ready", "qk_raw_ready"):
    _FAULTS["no_take_" + _link] = _no_take(_link, (_F1,))
for _link in ("q_done", "decay_done"):
    _FAULTS["no_give_" + _link] = _no_give(_link, (_F1,))
for _link in ("u_acc_ready", "y_inp_ready", "state_inp_ready"):
    _FAULTS["no_fence_" + _link] = _no_take_fence(_link, (_F1,))


_GPU_PAIRS = ("use_initial_state", "use_dstate_in", "use_dstate0", "l2norm", "safe_gate", "beta_sigmoid",
              "dynamic_scheduler", "run_order", "order_generate")


class CudnnSm100Gdn2BpropF16(Example):
    original, program = original, program
    backend = _BACKEND
    small = _SMALL
    # A CTA's smallest benchmark work: one row of 128 chunks (perf_basic_b1_s2048_h16, and the CTAs with one row of
    # perf_l2_b4_s2048_h64), with L2 norm, on one CTA (est. 190-460 s: the two-row large frontiers' 372-926 s halved).
    large = (dict(label="large_l2_b1_s2048_h1_1cta", seq_lens=(2048,), heads=1, num_sms=1, l2norm=True),)
    large = tuple({**c, "upstream_not_run": "the upstream checkers were run on the small frontiers only"} for c in large)
    # A CTA's benchmark work over 300 s: perf_l2_b4_s2048_h64 and perf_dynamic_b4_s2048_h64 (two rows of 128 chunks a
    # CTA) as 8 rows on 4 CTAs (372-960 s recorded), perf_state_b1_s8192_h16 (one row of 512 chunks) on one CTA
    # (1827 s recorded).
    pressure = (
        dict(label="pressure_l2_b4_s2048_h2_4cta", seq_lens=(2048,) * 4, heads=2, num_sms=4, l2norm=True),
        dict(label="pressure_dynamic_b4_s2048_h2_4cta", seq_lens=(2048,) * 4, heads=2, num_sms=4,
             dynamic_scheduler=True),
        dict(label="pressure_state_b1_s8192_h1_1cta", seq_lens=(8192,), heads=1, num_sms=1, use_initial_state=True,
             use_dstate_in=True, use_dstate0=True),
        # The real-budget backstop: the smallest benchmark row at its real shape on the original's 148 CTAs (16 rows of
        # 128 chunks, one a CTA; 132 CTAs without a row).
        {**original.BENCH_CONFIGS[0], "label": "pressure_basic_b1_s2048_h16"},
    )
    pressure = tuple({**c, "upstream_not_run": "the upstream checkers were run on the small frontiers only"}
                     for c in pressure)
    # The benchmark rows along the sequence length (perf_l2_b4_s{2048,4096,8192}_h64), each CTA's work on 16 CTAs.
    cost = tuple(dict(label=f"cost_l2_b4_s{length}_h8_16cta", seq_lens=(length,) * 4, heads=8, num_sms=16,
                      l2norm=True, series="seqlen", size=length)
                 for length in (2048, 4096, 8192))
    bench = tuple(original.BENCH_CONFIGS)
    # The original's CONFIGS that, with the frontiers, pressure and benchmark rows, take every value of every parameter
    # and every pair of values of the interacting ones (example.covering).
    gpu_only = covering(original.CONFIGS, pairs=_GPU_PAIRS, covered=small + large + pressure + bench, view=_params)
    faults = _FAULTS
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits that observe a commit or a peer's tcgen05.ld/st",
               kind="tcgen05", ptx="9.7.18.6.4.2", control="no_fence_u_acc_ready"),
        Defect("CG0, CG1 and CG2 hand TMEM on (and deallocate it) without tcgen05.fence::before_thread_sync",
               kind="tcgen05", ptx="9.7.18.6.4.4", control="y_inp_tcgen_fence"),
        Defect("STATE rewritten by TMA after CG0's ld.shared reads, without fence.proxy.async", kind="proxy",
               ptx="9.7.10.28.2", control="state_tma_proxy_fence", upstream="racecheck"),
        Defect("scheduler slot released by the elected lane before the warp's other lanes' ticket reads are ordered",
               kind="sync", ptx="9.7.15.15 / 9.7.15.2", control="sched_warp_sync"),
        Defect("eight M128 N16 diagonal GEMMs and the M128 N128 dstate GEMM into the same TMEM columns without a wait "
               "(no pipelined pair)", kind="async", ptx="9.7.18.6.2", control="dstate_update_no_diag_wait"),
        Defect("DSTATE0_ACC_STORED arrived after rows without chunks, phases ahead of the TCGEN warp's parity wait",
               kind="phase", ptx="9.7.15.16.19", control="dstate0_every_row", upstream="synccheck"),
    )

    def get_kernel(self, module, case):
        return tuple(module.get_kernel(**self.arguments(case), backend_config=self.backend))

    def checker_inputs(self, case):
        """The two launches' inputs over one memory: the prologue's base TensorMap images name the same input and
        output allocations the main kernel reads and writes through the descriptors; the main kernel reads the
        descriptors, work rows, count and ticket the prologue writes."""
        from tirx_harness.numsim.cases import TensorMap

        c = _config(case)
        rng = np.random.default_rng(20261120)
        lens = c["seq_lens"]
        total, heads, batch = sum(lens), c["heads"], len(lens)
        bf16 = ml_dtypes.bfloat16
        tensors = {}
        for name in _ARRAYS:
            h = c[name + "_heads"] if name in ("q", "k", "v") else heads
            gate_like = name in ("gate", "dgate")
            if name in ("dq", "dk", "dv", "dgate", "dwo", "db"):
                values = np.full((max(total, 1), h, 128), np.nan)
            elif name == "gate":
                values = (rng.normal(0, 0.2, (max(total, 1), h, 128)) if c["safe_gate"]
                          else rng.uniform(-1.5, -0.5, (max(total, 1), h, 128)))
            elif name == "beta":
                values = rng.normal(0, 0.3, (max(total, 1), h, 128))
                if not c["beta_sigmoid"]:
                    values = 1 / (1 + np.exp(-values))
            elif name == "w":
                values = rng.uniform(0, 1, (max(total, 1), h, 128))
            else:
                values = rng.normal(0, 0.2, (max(total, 1), h, 128))
            tensors[name] = aligned_copy(values.astype(np.float32 if gate_like else bf16))
        checkpoint_rows = max(total // original._BT + batch, 1)
        tensors["checkpoints"] = aligned_copy(
            (rng.normal(0, 0.02, (checkpoint_rows, heads, 128, 128))).astype(bf16))
        maps = []
        for name in _ARRAYS:
            data = tensors[name]
            gate_like = name in ("gate", "dgate")
            maps.append(TensorMap(data, (128, data.shape[1], total), (data.strides[1], data.strides[0]),
                                  (32 if gate_like else 64, 1, original._BT), (1, 1, 1),
                                  dtype="float32" if gate_like else "bfloat16", swizzle="128B")
                        .numpy().view(np.int64))
        data = tensors["checkpoints"]
        maps.append(TensorMap(data, (128, 128, checkpoint_rows, heads),
                              (data.strides[2], data.strides[0], data.strides[1]),
                              (64, 128, 1, 1), (1, 1, 1, 1), dtype="bfloat16", swizzle="128B")
                    .numpy().view(np.int64))
        cu = aligned_copy(np.array([0, *np.cumsum(lens)], np.int32))
        rows, begin = [], 0
        for b, length in enumerate(lens):
            chunks = (length + original._BT - 1) // original._BT
            rows.extend((b, h, 0, chunks, 0, chunks, begin, begin + length) for h in range(heads))
            begin += length
        rows = np.asarray(rows, np.int32)
        workspace = aligned_copy(np.zeros(16 * original._TENSOR_MAP_ARRAYS * batch, np.int64))
        count = np.array([len(rows)], np.int32)
        # Without the order pass the host passes the rows; with it the prologue writes them and zeroes its four
        # scheduler words.
        work = np.full(rows.size, -999, np.int32) if c["run_order"] else rows.reshape(-1).copy()
        sched_all = np.array([11, 12, 13, 14], np.int32)
        sched_ctr = np.zeros(2, np.int32)
        prologue = dict(zip(tuple("base_" + name for name in _ARRAYS) + ("base_checkpoint",), maps))
        prologue.update(
            descriptor_workspace=workspace, cu_seqlens=cu,
            **{name: tensors[name].view(np.uint8).reshape(-1) for name in _ARRAYS + ("checkpoints",)},
            work_item_staging=rows.reshape(-1).copy() if not c["order_generate"] else np.zeros(8, np.int32),
            work_count=count, work_items=work, scheduler=sched_all, n_batch=batch,
            **{name + "_row_stride_bytes": tensors[name].strides[0] for name in _ARRAYS},
            checkpoint_row_stride_bytes=tensors["checkpoints"].strides[0], checkpoint_every_n=original._BT)
        state = batch * heads * 128 * 128
        main = dict(
            descriptor_workspace=workspace, n_desc=batch,
            a_log=aligned_copy(rng.normal(0, 0.1, heads).astype(np.float32)),
            dt_bias=aligned_copy(rng.normal(-4, 0.1, heads * 128).astype(np.float32)), cu_seqlens=cu,
            dgate=tensors["dgate"].reshape(-1),
            d_initial_state=aligned_copy(np.full(state if c["use_dstate0"] else 1, np.nan, np.float32)),
            d_final_state=aligned_copy((rng.normal(0, 0.02, state) if c["use_dstate_in"] else np.zeros(1))
                                       .astype(np.float32)),
            work_items=work, work_count=count, scheduler=sched_ctr, scale=np.float32(c["scale"]))
        return [prologue, main]

    def checker_options(self, case):
        return {}




EXAMPLE = CudnnSm100Gdn2BpropF16()
