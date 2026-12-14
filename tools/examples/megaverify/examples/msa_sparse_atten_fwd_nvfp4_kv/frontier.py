# This file is a TIRx port of code from MSA
# (https://github.com/MiniMax-AI/MSA @ 80434d7f), Copyright (c) 2026 MiniMax
# SPDX-License-Identifier: Apache-2.0 AND MIT
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Acceptance frontiers for MSA's sparse-attention forward over NVFP4 K/V (split partials)."""

from __future__ import annotations

import math

import ml_dtypes
import numpy as np
from tirx_kernels.ported.msa import sparse_prepare_flat_schedule as schedule
from tirx_kernels.ported.msa.sparse_atten_fwd import _seqused_trim

from examples.example import warned, Defect, Example, Fault, covering
from examples.support import aligned_copy
from . import program
from tirx_kernels.ported.msa import sparse_atten_fwd_nvfp4_kv as original

_OFFLINE_BACKEND = {"cuda": {"arch": "sm_100a"}}
_META = {"label", "series", "size", "expected_verdicts", "upstream_not_run", "sms", "seed", "extra_ctas",
         "empty_items", "items"}
_NP = {"bfloat16": ml_dtypes.bfloat16, "float16": np.float16, "float32": np.float32,
       "float8_e4m3": ml_dtypes.float8_e4m3fn}
_K_GLOBAL_SCALE = 0.75  # original.prepare_data's (upstream's benchmark value)


def case(label, *, sms=148, seed=0, extra_ctas=0, empty_items=0, items=None, **overrides):
    """``sms``: the SM count the schedule is sized for (fewer SMs: longer items, more Q groups a CTA). ``extra_ctas``:
    grid CTAs past the work list. ``empty_items``: work records of no queries appended to the work list (the
    schedule never emits one; every role skips its work for it, the dequantizing warpgroups included). ``items``:
    the work records kept (by index; None: all), then one CTA past the work list."""
    config = original._case(label=label, **{"batch": 1, "head_kv": 1, **overrides})
    return {**config, "sms": sms, "seed": seed, "extra_ctas": extra_ctas, "empty_items": empty_items, "items": items}


def _config(config):
    return {key: value for key, value in config.items() if key not in _META}


# ---------------------------------------------------------------------------------------------------------------
# The checker inputs: the original's data preparation (prepare_data and the split-atomic module's CSR builder) on
# the CPU, in numpy, with the work records' KV block completed (complete_kv_blocks).
# ---------------------------------------------------------------------------------------------------------------
def _select_blocks(rng, q_len, rows, topk, blk, k_len):
    """``sparse_prepare_fwd_split_atomic._select_blocks``: the sink plus a causal random sample, per query."""
    queries = np.arange(q_len)
    last_visible = np.clip((k_len - q_len + queries) // blk, 0, rows - 1)
    keep = np.minimum(last_visible + 1, topk)
    priority = rng.random((q_len, rows))
    blocks = np.arange(rows)[None, :]
    priority = np.where(blocks == 0, -1.0, priority)
    priority = np.where(blocks <= last_visible[:, None], priority, 2.0)
    rank = priority.argsort(axis=1, kind="stable").argsort(axis=1, kind="stable")
    return np.nonzero(rank < keep[:, None])


def _csr(c, sms, seed):
    """The CSR payload, work list and frozen split slots of ``original.prepare_data`` for config ``c``."""
    rng = np.random.default_rng(1234 + seed)
    blk, head_kv, topk, qh = c["blk_kv"], c["head_kv"], c["topk"], c["qhead_per_kv"]
    seqlens_k = schedule._seqlens_k(c["batch"], c["seqlen_k"], blk, c["seqlen_pattern"])
    seqlens_q = schedule._seqlens_q(seqlens_k, c["seqlen_q"])
    total_q = sum(seqlens_q)
    q_offsets = np.concatenate([[0], np.cumsum(seqlens_q)]).astype(np.int64)
    batch_of_row, level_of_row = schedule.row_coords(seqlens_k, blk)
    total_rows = len(batch_of_row)
    row_of = {(b, lv): r for r, (b, lv) in enumerate(zip(batch_of_row, level_of_row))}
    nnz = total_q * topk
    row_ptr = np.zeros((head_kv, total_rows + 1), np.int32)
    q_indices = np.full((head_kv, nnz), -1, np.int32)
    qsplit = np.full((head_kv, nnz), -1, np.int32)
    degrees = np.zeros((total_q, head_kv), np.int64)
    for h in range(head_kv):
        rows, q_idx = [], []
        for b, (k_len, q_len) in enumerate(zip(seqlens_k, seqlens_q)):
            rows_in_batch = (k_len + blk - 1) // blk
            qi, block = _select_blocks(rng, q_len, rows_in_batch, topk, blk, k_len)
            lookup = np.array([row_of[(b, lv)] for lv in range(rows_in_batch)], np.int64)
            rows.append(lookup[block])
            q_idx.append(qi.astype(np.int64))
        rows_cat, q_idx_cat = np.concatenate(rows), np.concatenate(q_idx)
        order = np.argsort(rows_cat * (max(seqlens_q) + 1) + q_idx_cat, kind="stable")
        rows_sorted, q_sorted = rows_cat[order], q_idx_cat[order]
        row_ptr[h, 1:] = np.cumsum(np.bincount(rows_sorted, minlength=total_rows))
        live = order.size
        q_indices[h, :live] = q_sorted
        # forward._frozen_qsplit: slots in CSR order within each (q_abs, head) group.
        q_abs = q_sorted + q_offsets[np.asarray(batch_of_row)[rows_sorted]]
        degrees[:, h] = np.bincount(q_abs, minlength=total_q)
        by_query = np.argsort(q_abs, kind="stable")
        starts = np.cumsum(degrees[:, h]) - degrees[:, h]
        slots = np.empty(live, np.int64)
        slots[by_query] = np.arange(live) - starts[q_abs[by_query]]
        qsplit[h, :live] = q_sorted | (slots << original.SLOT_SHIFT)
    target = schedule.target_q_per_cta(total_q=total_q, topk=topk, blk_kv=blk, head_kv=head_kv,
                                       qhead_per_kv=qh, num_sms=sms)
    capacity = schedule.flat_schedule_capacity(total_rows=total_rows, total_q=total_q, topk=topk,
                                               head_kv=head_kv, target=target)
    counts = (row_ptr[:, 1:] - row_ptr[:, :-1]).astype(np.int64)
    work = []
    for r in range(total_rows):
        for h in range(head_kv):
            for begin in range(0, counts[h, r], target):
                # The sixth field is the item's KV block (complete_kv_blocks).
                work.append((h, r, begin, min(target, counts[h, r] - begin), batch_of_row[r], level_of_row[r]))
    metadata = np.zeros((capacity, original.WORK_FIELDS), np.int32)
    metadata[: len(work)] = np.array(work, np.int32).reshape(-1, original.WORK_FIELDS)
    return dict(seqlens_k=seqlens_k, seqlens_q=seqlens_q, total_q=total_q, total_rows=total_rows, nnz=nnz,
                row_ptr=row_ptr, q_indices=q_indices, qsplit=qsplit, metadata=metadata, work_count=len(work),
                capacity=capacity)


def _bits(values, dtype):
    """``values`` in ``dtype``, fp8 as its raw bytes (the kernel declares fp8 as uint8)."""
    out = np.asarray(values, np.float32).astype(_NP[dtype])
    return out.view(np.uint8) if dtype == "float8_e4m3" else out


# Small frontiers. ``sms=1`` sizes the schedule for two items: a CTA runs many Q groups, so the Q ring, the S/O
# slots and (past 16 groups) the s_qidx_meta ring are reused. Every schedule has more grid CTAs than work items
# (inactive CTAs). Query counts that are not a multiple of a group end in a partial group; causal prefill runs put
# queries on the diagonal of their block. BF16 Q dequantizes through the rolled 16-value loop (the K tensor scale
# folded into it), FP8 Q through the batched pair loop (the K tensor scale on S).
_SMALL_CASES = (
    # TMA Q (8 tokens a group): 34 groups on the sink's item (the 16-slot split-word ring used a third time), two
    # of 17; the last group partial.
    case("tma_qh16_bf16_f32", seqlen_q=270, seqlen_k=384, qhead_per_kv=16, topk=2, sms=1),
    # gather4, two tokens a gather; bf16 partials.
    case("gather4_qh2_bf16_bf16", seqlen_q=300, seqlen_k=384, qhead_per_kv=2, topk=3, partial_dtype="bfloat16",
         sms=1),
    # gather4, four rows a token: the sink's item of 34 groups alone (every ring used a third time).
    case("gather4_qh4_item34", seqlen_q=1060, seqlen_k=1152, qhead_per_kv=4, topk=8, sms=1, items=(0,)),
    # gather4, one token a gather, two KV heads.
    case("gather4_qh1_kv2", seqlen_q=200, seqlen_k=256, head_kv=2, qhead_per_kv=1, topk=2, sms=1),
    # fp8 Q (fp8 MMAs, one Q subtile, the K tensor scale on S), fp8 partials, temperature.
    case("fp8_qh16_fp8_temp", seqlen_q=200, seqlen_k=256, qhead_per_kv=16, topk=2, dtype="fp8q",
         partial_dtype="float8_e4m3", temperature=2.0, sms=1),
    # fp8 Q through gather4, bf16 partials, temperature.
    case("fp8_gather4_qh4_temp", seqlen_q=200, seqlen_k=256, qhead_per_kv=4, topk=2, dtype="fp8q",
         partial_dtype="bfloat16", temperature=1.0, sms=1),
    # No K tensor scale: fp8 Q (no multiply on S) at qhead_per_kv 8, bf16 Q (no fold) through gather4.
    case("fp8_kgs0_qh8", seqlen_q=200, seqlen_k=256, qhead_per_kv=8, topk=2, dtype="fp8q", k_global=False, sms=1),
    case("bf16_kgs0_qh4", seqlen_q=200, seqlen_k=256, head_kv=2, qhead_per_kv=4, topk=2, k_global=False, sms=1),
    # Paged K/V with seqused_k trims (column limits inside the last page), three batches of different lengths.
    case("paged_seqused_varlen_qh8", batch=3, seqlen_q=256, seqlen_k=256, head_kv=2, qhead_per_kv=8, topk=2,
         paged=True, seqused=True, seqlen_pattern="varlen", sms=1),
    # Paged fp8 Q (the paged scale rows of the pair loop).
    case("paged_fp8_qh16", batch=2, seqlen_q=256, seqlen_k=256, head_kv=2, qhead_per_kv=16, topk=2, dtype="fp8q",
         partial_dtype="bfloat16", paged=True, sms=1),
    # An item of no queries (every role skips its work; the dequantizing warpgroups too) beside a real one.
    case("empty_item_qh16", seqlen_q=128, seqlen_k=128, qhead_per_kv=16, topk=1, empty_items=1, sms=1),
    # Non-causal (MUFU-only exponentials, no diagonal search), fp16 partials, two batches.
    case("noncausal_qh4_f16", batch=2, seqlen_q=256, seqlen_k=256, qhead_per_kv=4, topk=2, causal=False,
         partial_dtype="float16", seqlen_pattern="varlen", sms=1),
)


def _bench(label):
    return next(c for c in original.BENCH_CONFIGS if c["label"] == label)


# The kernel is not persistent: a CTA's work is its item's. The benchmark's heaviest item (the 49152-query rows at
# qhead_per_kv 16: 333 groups of 8 tokens) alone: the sink's item of 2664 queries.
_LARGE_CASES = (case("large_item333_qh16", seqlen_q=2664, seqlen_k=2688, qhead_per_kv=16, topk=16, sms=1,
                     items=(0,)),)
# Benchmark rows on the full 148-SM schedule (every work item, every CTA past the work count): three batches of
# different lengths at qhead_per_kv 8 (items of up to 32 groups; recorded 250 s as a large frontier) and gather4 at
# qhead_per_kv 1 over two KV heads (107 s). The rows at 49152 queries and more need gigabytes of partials.
_PRESSURE_CASES = tuple({**_bench(label), "label": f"pressure_{label}", "sms": 148, "seed": 0, "extra_ctas": 0,
                         "empty_items": 0}
                        for label in ("varlen_b3_s4096_bf16q_qh8_t8", "qh1_s8192_bf16q_t16"))
# The edge row along its sequence length.
_COST_CASES = tuple({**case(f"cost_s{n}", seqlen_q=n, seqlen_k=n, qhead_per_kv=2, topk=4), "series": "seqlen",
                     "size": n} for n in (1024, 2048, 4096))

# Upstream Racecheck stops on the original at warp 15's setmaxnreg in a CTA past the work count (every schedule has
# one; records/msa_sparse_atten_fwd_nvfp4_kv/plan.md, difference 3), where Synccheck reports incomplete; on the marker-erased program both report, at kernel
# exit, the K/V staging barriers that thread 0 arms in such a CTA and nothing completes (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md, known gaps).
_UPSTREAM = {"expected_verdicts": {"racecheck": "error", "synccheck": "incomplete", "racecheck-port": "error",
                                   "synccheck-port": "error"}}
_UPSTREAM_TOO_LONG = {"upstream_not_run": "upstream Racecheck and Synccheck take hours at this size"}
_SMALL_CASES = tuple({**c, **_UPSTREAM} for c in _SMALL_CASES)
_LARGE_CASES = tuple({**c, **_UPSTREAM} for c in _LARGE_CASES)
_PRESSURE_CASES = tuple({**c, **_UPSTREAM_TOO_LONG} for c in _PRESSURE_CASES)
_GPU_ONLY = covering(original.CONFIGS, pairs=("dtype", "partial_dtype", "qhead_per_kv", "paged", "temperature",
                                              "k_global"),
                     covered=_SMALL_CASES + _LARGE_CASES + _PRESSURE_CASES + tuple(original.BENCH_CONFIGS),
                     view=_config)

_TMA, _G2, _G1, _FP8 = "tma_qh16_bf16_f32", "gather4_qh2_bf16_bf16", "gather4_qh1_kv2", "fp8_qh16_fp8_temp"
_EMPTY = "empty_item_qh16"
_ERROR = {"verdict": "error"}
# A synchronization of the original that another one of its own already covers: removing it alone stays clean.
_CLEAN = {"verdict": "clean"}


def _drop(text, count=1):
    """A control that deletes ``text``."""
    return Fault(text, "", {_TMA: _ERROR, _G2: _ERROR}, count=count)


def _raw(old, new, frontiers, expect=_ERROR):
    """A control that replaces the original's synchronization ``old`` by ``new``."""
    return Fault(old, new, {f: expect for f in frontiers})


_FAULTS = {
    # ---- the original's code at each repair (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md, differences 1-3) ----
    # The softmax loads S right after the S-full wait, without tcgen05.fence::after_thread_sync.
    "no_s_full_fence": warned(_drop("""                    # Port: S was written by the QK the commit tracks (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
                    txl.ptx.tcgen05.fence__after_thread_sync()
"""), 'W-tcgen'),
    "no_p_full_fence": warned(_drop("""                            # Port: the stores are ordered before P is published (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
                            txl.ptx.tcgen05.fence__before_thread_sync()
"""), 'W-tcgen'),
    # The MMA warp issues PV after the P-full and O-empty waits without the fence (steady loop, drain).
    "no_pv_fence": warned(Fault("""                                owns=o_cols(pv_slot, pv_qi >= 2))
                        # Port: P and the free O slot came from the softmax threads' tcgen05.st/ld (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
""", """                                owns=o_cols(pv_slot, pv_qi >= 2))
""", {_TMA: _ERROR, _G2: _ERROR}), 'W-tcgen'),
    "no_drain_pv_fence": warned(Fault("""                                owns=o_cols(pv_slot2, pv_qi2 >= 2))
                        # Port: P and the free O slot came from the softmax threads' tcgen05.st/ld (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
                        txl.ptx.tcgen05.fence__after_thread_sync()
""", """                                owns=o_cols(pv_slot2, pv_qi2 >= 2))
""", {_TMA: _ERROR, _G2: _ERROR}), 'W-tcgen'),
    # The epilogue frees O without tcgen05.fence::before_thread_sync after its loads.
    "no_o_empty_fence": warned(_drop("""            # Port: this thread's O loads are ordered before the free O slot is published (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
            txl.ptx.tcgen05.fence__before_thread_sync()
"""), 'W-tcgen'),
    # Warp 15's setmaxnreg ungated: alone in its warpgroup in a CTA past the work list.
    "ungated_idle_setmaxnreg": Fault("""            # warp of the warpgroup to execute setmaxnreg (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
            with txl.if_(cta_valid_work != 0), txl.then_():
                txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(NUM_REGS_OTHER))
""", """            # warp of the warpgroup to execute setmaxnreg (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
            txl.ptx.setmaxnreg.dec.sync.aligned.u32(txl.uint32(NUM_REGS_OTHER))
""", {_TMA: _ERROR, _G2: _ERROR}),
    # The softmax hands S back without waiting for its S loads (the original's code; records/msa_sparse_atten_fwd_nvfp4_kv/plan.md, difference 5).
    "no_s_load_wait": _drop("""                            # Port: the S loads complete before S is handed back to the MMA warp (the S columns are
                            # rewritten by QK(qi + 2)); their values are already consumed here (records/msa_sparse_atten_fwd_nvfp4_kv/plan.md).
                            txl.ptx.tcgen05.wait__ld.sync.aligned()
"""),
    # ---- the original's own synchronization, each removed where the frontiers execute it ----
    # K/V staging: the dequantization reads the packed tile before its TMA lands.
    "no_kv_tma_wait": _raw("""        take_src()
""", "", (_TMA, _FP8)),
    # The dequantized tile published to the tensor cores without fence.proxy.async (rolled and pair loops).
    "no_dequant_proxy_fence": _raw("""        txl.ptx.fence.proxy.async_.shared__cta()
        bar_sync_named(bar_id, DEQUANT_THREADS)
""", """        bar_sync_named(bar_id, DEQUANT_THREADS)
""", (_TMA, _FP8)),
    # The warpgroup's thread 0 never marks the dequantized tile ready: the MMA warp waits for it forever.
    "no_kv_ready_arrive": _raw("""            give_dst()""", """            pass""", (_TMA,)),
    # The MMA warp's PV waits: P published by the softmax threads, the O slot freed by the epilogue.
    "no_p_full_wait": _raw("""                        mk.take(p_full_link, pv_qi, at=(pv_slot, pv_phase), owns=p_head(pv_slot))
""", "", (_TMA,)),
    "no_o_empty_wait": _raw("""                        mk.take(o_empty_link, pv_qi - 2, at=(pv_slot, pv_phase ^ 1),
                                owns=o_cols(pv_slot, pv_qi >= 2))
""", "", (_TMA,)),
    # The PV commits (O full, P free), and the softmax's wait for the P columns' release before storing P.
    "no_o_full_commit": _raw("""                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(o_full_link, pv_qi, at=(pv_slot,), completion="tcgen05", owns=o_cols(pv_slot))
""", "", (_TMA,)),
    "no_p_empty_commit": _raw("""                        with txl.if_(txl.cuda.elect_sync()), txl.then_():
                            mk.give(p_empty_link, pv_qi, at=(pv_slot,), completion="tcgen05", owns=())
""", "", (_TMA,)),
    "no_p_empty_wait": _raw("""                    mk.take(p_empty_link, qi_group - 2, at=(stage, producer_phase), owns=())
""", "", (_TMA,)),
    # The softmax's P stores published without tcgen05.wait::st (first three quarters).
    "no_p_store_wait": _raw("""                            txl.ptx.tcgen05.wait__st.sync.aligned()
""", "", (_TMA,)),
    # The softmax's P arrives.
    "no_p_full_arrive": _raw("""                            mk.give(p_full_link, qi_group, at=(stage,), owns=p_head(stage))""",
                             """                            pass""", (_TMA,)),
    # The epilogue: its O-full wait, the bar.sync 13/14 after the split-cache decode, its TMEM-load waits (overlapped
    # form; the rolled form of FP8 Q), its O-empty arrive.
    "no_o_full_wait": _raw("""            mk.take(o_full_link, qi_group, at=(slot, phase), owns=o_cols(slot))
""", "", (_TMA,)),
    "no_epilogue_decode_bar": _raw("""                                                            count_raw, q_batch_off))
            bar_sync_named(BAR_EPILOGUE + stage, SOFTMAX_THREADS)
""", """                                                            count_raw, q_batch_off))
""", (_TMA,)),
    "no_o_load_wait": _raw("""                load_o_pass(o_regs_3, 16, 64)
                txl.ptx.tcgen05.wait__ld.sync.aligned()
""", """                load_o_pass(o_regs_3, 16, 64)
""", (_TMA,)),
    "no_o_load_wait_rolled": _raw("""                    store_o_pass(o_regs_b, 16, col_base_rt)
                txl.ptx.tcgen05.wait__ld.sync.aligned()
""", """                    store_o_pass(o_regs_b, 16, col_base_rt)
""", (_FP8,)),
    "no_o_empty_arrive": _raw("""            mk.give(o_empty_link, qi_group, at=(slot,), owns=o_cols(slot))
""", "", (_TMA,)),
    # gather4: the load warpgroup's bar.sync 9 between the metadata stores and the gathers that read them.
    "no_gather4_meta_bar": _raw("""                                    )
                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)

                            with txl.if_(txl.cuda.elect_sync()), txl.then_():""", """                                    )

                            with txl.if_(txl.cuda.elect_sync()), txl.then_():""", (_G2,)),
    # The MMA warp's bar.sync 8 before the dealloc (the softmax warpgroups may still read O).
    "no_dealloc_bar": _raw("""                txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
                bar_sync_named(BAR_TMEM_ALLOC, WARP_SIZE * (WARPS_PER_GROUP * 2 + 1))
""", """                txl.ptx.tcgen05.relinquish_alloc_permit.cta_group__1.sync.aligned()
""", (_TMA,)),
    # An item of no queries: the MMA warp no longer skips it and waits for a K tile and a Q group nobody delivers.
    "mma_ignores_empty_item": _raw("""                with txl.if_(mma_count_raw > 0), txl.then_():
""", """                with txl.if_(mma_count_raw >= 0), txl.then_():
""", (_EMPTY,)),
    # ---- the declarations ----
    # gather4: the arrive back before the gathers, which still read the split words it hands over.
    "gather4_arrive_first": Fault("""                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)

                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                with txl.unroll(gathers_per_warp) as gather_slot:""",
                                  """                            bar_sync_named(BAR_LOAD_WG, SOFTMAX_THREADS)
                            with txl.if_((warp_in_wg == 0) & (lane_idx == 0)), txl.then_():
                                mk.give(q_full_link, qi_group, at=(slot,), owns=meta_slot(qi_group))

                            with txl.if_(txl.cuda.elect_sync()), txl.then_():
                                with txl.unroll(gathers_per_warp) as gather_slot:""",
                                  {_G2: _ERROR, _G1: _ERROR}),
    # Each link's take removed (its wait with it).
    "no_q_empty_take": Fault("""                                mk.take(q_empty_link, qi_group - Q_STAGE, at=(slot, phase ^ 1),
                                        owns=(q_ring_slot(slot), meta_slot(qi_group - 6, qi_group >= 6)))
""", "", {_TMA: _ERROR, _G2: _ERROR}, count=2),
    "no_q_full_take": Fault("""                        mk.take(q_full_link, qi, at=(q_slot, q_phase), owns=(q_ring_slot(q_slot), meta_slot(qi)))
""", "", {_TMA: _ERROR, _G2: _ERROR}),
    # The row metadata read without the take of the prologue's publication (the barrier kept).
    "no_published_take": Fault("""        mk.take(published, block, at=(0,), owns=(R(s_row_meta[:]), R(s_diag_q_count[:])) + (
            (R(s_paged_kv_idx[0 : txl.if_then_else(cta_valid_work != 0, 1, 0)]),) if paged else ()))
""", """        txl.cuda.cta_sync()
""", {_TMA: _ERROR}),
    # The split words not handed to the softmax warpgroup with S.
    "s_full_without_split_words": Fault(
        """owns=(meta_slot(qi), s_cols(s_slot)))""", """owns=(s_cols(s_slot),))""", {_TMA: _ERROR}),
    # The split words not returned with S-empty before the load warpgroup rewrites them (needs > 16 groups).
    "s_empty_without_split_words": Fault(
        """owns=(meta_slot(qi_group - 2, qi_group >= 2), s_low(stage)))""", """owns=(s_low(stage),))""", {_TMA: _ERROR}),
    # ---- global memory declared short ----
    "short_output_rows": Fault(
        """owns = (W(o_partial[at * HEAD_DIM : (at + rows) * HEAD_DIM]), W(lse_partial[at : at + rows]))""",
        """owns = (W(o_partial[at * HEAD_DIM : (at + rows) * HEAD_DIM - 1]), W(lse_partial[at : at + rows]))""",
        {_TMA: _ERROR}),
    "short_k_box": Fault(
        """                              (head_kv_idx[0], head_kv_idx[0] + 1), (row_start, row_start + N_BLOCK))""",
        """                              (head_kv_idx[0], head_kv_idx[0] + 1), (row_start, row_start + N_BLOCK - 1))""",
        {_TMA: _ERROR}),
    "short_q_rows": Fault(
        """                                            (m_tile * qheadperkv, m_tile * qheadperkv + qheadperkv))))""",
        """                                            (m_tile * qheadperkv, m_tile * qheadperkv + qheadperkv - 1))))""",
        {_TMA: _ERROR}),
}


class MsaSparseAttenFwdNvfp4Kv(Example):
    original, program = original, program
    backend = _OFFLINE_BACKEND
    meta = frozenset(["sms", "seed", "extra_ctas", "empty_items", "items"])
    small = _SMALL_CASES
    large = _LARGE_CASES
    pressure = _PRESSURE_CASES
    gpu_only = _GPU_ONLY
    cost = _COST_CASES
    bench = tuple(original.BENCH_CONFIGS)
    faults = _FAULTS
    # The original's defects the checker found (the port repairs them; records/msa_sparse_atten_fwd_nvfp4_kv/plan.md, differences 1-3 and 5).
    defects = (
        Defect("no tcgen05.fence::after_thread_sync after the waits that hand over S, P and O", kind="tcgen05",
               ptx="9.7.17.6.4", control="no_s_full_fence"),
        Defect("no tcgen05.fence::before_thread_sync before the arrives that publish P and free O", kind="tcgen05",
               ptx="9.7.17.6.4", control="no_p_full_fence"),
        Defect("S handed back to the MMA warp without tcgen05.wait::ld after the softmax's S loads", kind="async",
               ptx="9.7.17.6.4.4", control="no_s_load_wait"),
        Defect("warp 15 alone executes setmaxnreg in its warpgroup in CTAs past the work list", kind="usage",
               ptx="9.7.20.5 setmaxnreg", control="ungated_idle_setmaxnreg", upstream="racecheck"),
    )

    def checker_inputs(self, config):
        c = _config(config)
        csr = _csr(c, config["sms"], config["seed"])
        rng = np.random.default_rng(9871 + config["seed"])
        mode = original.DTYPE_MODES[c["dtype"]]
        head_kv, qh, topk, blk = c["head_kv"], c["qhead_per_kv"], c["topk"], c["blk_kv"]
        packed = original.PACKED_HEAD_DIM
        head_q, total_q = head_kv * qh, csr["total_q"]
        seqlens_k = csr["seqlens_k"]
        total_k = sum(seqlens_k)
        q = rng.standard_normal((total_q * head_q, original.HEAD_DIM), dtype=np.float32)
        # Packed E2M1 pairs drawn uniformly over all 256 byte values, as original.prepare_data draws them.
        k = rng.integers(0, 256, (total_k, head_kv, packed), dtype=np.uint8)
        v = rng.integers(0, 256, (total_k, head_kv, packed), dtype=np.uint8)
        args = {}
        if c["paged"]:
            pages_per_seq = max((n + blk - 1) // blk for n in seqlens_k)
            table = rng.permutation(len(seqlens_k) * pages_per_seq).astype(np.int32)
            paged_k = np.zeros((table.size, head_kv, blk, packed), np.uint8)
            paged_v = np.zeros_like(paged_k)
            offset = 0
            for b, length in enumerate(seqlens_k):
                for page in range(pages_per_seq):
                    lo, hi = page * blk, min(page * blk + blk, length)
                    if hi > lo:
                        paged_k[table[b * pages_per_seq + page], :, : hi - lo] = k[offset + lo : offset + hi].transpose(1, 0, 2)
                        paged_v[table[b * pages_per_seq + page], :, : hi - lo] = v[offset + lo : offset + hi].transpose(1, 0, 2)
                offset += length
            k, v, total_k = paged_k, paged_v, table.size * blk
            args["page_table"] = table
            if c["seqused"]:
                trims = _seqused_trim(len(seqlens_k), blk)
                args["seqused_k"] = np.array([n - t for n, t in zip(seqlens_k, trims)], np.int32)
        # One E4M3 block scale per 16 elements in the cuBLAS 128x4 layout, over the logical KV rows (the paged
        # tensor's rows when paged), drawn from original.prepare_data's positive finite band.
        rows = k.size // packed
        scale_shape = (-(-rows // original.SCALE_TILE_ROWS) * original.SCALE_TILE_ROWS,
                       -(-(original.HEAD_DIM // original.SCALE_BLOCK) // original.SCALE_TILE_COLS)
                       * original.SCALE_TILE_COLS)
        k_scale = rng.integers(0x30, 0x41, scale_shape, dtype=np.uint8)
        v_scale = rng.integers(0x30, 0x41, scale_shape, dtype=np.uint8)
        scale = 1.0 / math.sqrt(original.HEAD_DIM)
        temperature = c["temperature"]
        shape = topk * total_q * head_q
        cu_q = np.concatenate([[0], np.cumsum(csr["seqlens_q"])]).astype(np.int32)
        cu_k = np.concatenate([[0], np.cumsum(seqlens_k)]).astype(np.int32)
        metadata = csr["metadata"]
        work_count = csr["work_count"]
        if config.get("items") is not None:
            # The kept records, then one CTA past the work list.
            metadata = np.concatenate([metadata[list(config["items"])], np.zeros((1, original.WORK_FIELDS), np.int32)])
            work_count = len(config["items"])
        if config.get("empty_items"):
            # Records of the first row's KV block with no queries, before the CTAs past the work list.
            empty = np.tile(np.array([[0, 0, 0, 0, 0, 0]], np.int32), (config["empty_items"], 1))
            metadata = np.concatenate([metadata[:work_count], empty, metadata[work_count:]])
            work_count += config["empty_items"]
        if config["extra_ctas"]:
            metadata = np.concatenate([metadata, np.zeros((config["extra_ctas"], original.WORK_FIELDS), np.int32)])
        args.update({
            "k": aligned_copy(k.reshape(-1, head_kv, packed)),
            "v": aligned_copy(v.reshape(-1, head_kv, packed)),
            "k_scale": k_scale.reshape(-1),
            "v_scale": v_scale.reshape(-1),
            "k2q_q_indices": csr["q_indices"].reshape(-1),
            "k2q_qsplit_indices": csr["qsplit"].reshape(-1),
            "k2q_row_ptr": csr["row_ptr"].reshape(-1),
            "scheduler_metadata": metadata.reshape(-1),
            "work_count": np.array([work_count], np.int32),
            "o_partial": np.zeros(shape * original.HEAD_DIM, _NP[c["partial_dtype"]]),
            "lse_partial": np.zeros(shape, np.float32),
            "q_flat": aligned_copy(_bits(q, mode["q"])),
            "cu_seqlens_q": cu_q,
            "cu_seqlens_k": cu_k,
            "softmax_scale_log2": np.float32(scale * math.log2(math.e)),
            "lse_temperature_scale_log2": np.float32(scale * math.log2(math.e) / (temperature or 1.0)),
            "lse_temperature_inv_scale": np.float32(1.0 / (temperature or 1.0)),
            "num_kv_blocks": np.int32(csr["total_rows"]),
            "num_heads_kv": np.int32(head_kv),
            "seq_len_q": np.int32(max(csr["seqlens_q"])),
            "work_capacity": np.int32(metadata.shape[0]),
            "total_k": np.int32(total_k),
            "total_q": np.int32(total_q),
            "head_q": np.int32(head_q),
            "nnz": np.int32(csr["nnz"]),
            "total_rows": np.int32(csr["total_rows"]),
            "num_batches": np.int32(len(seqlens_k)),
            "topk": np.int32(topk),
            "scale_numel": np.int32(k_scale.size),
        })
        if c["k_global"]:
            args["k_global_scale"] = np.array([_K_GLOBAL_SCALE], np.float32)
        if c["partial_dtype"] == "float8_e4m3":
            args["o_partial"] = args["o_partial"].view(np.uint8)
        if temperature is not None:
            args["lse_temperature_partial"] = np.zeros(shape, np.float32)
        return args


EXAMPLE = MsaSparseAttenFwdNvfp4Kv()
